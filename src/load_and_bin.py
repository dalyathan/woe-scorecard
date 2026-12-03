"""
WoE Scorecard Pipeline:
  1. Load application_train into PostgreSQL
  2. WoE/IV binning (optbinning) on 20 key features
  3. Logistic regression on WoE-transformed features = scorecard
  4. Convert to points (scorecard scaling: PDO=20, base score=600, base odds=1:20)
  5. Monotone-constrained LightGBM challenger
  6. PSI / CSI drift monitoring (simulate two vintages)
  7. Report: IV table, scorecard points, rank-ordering, AUC/KS/Gini
"""
import warnings; warnings.filterwarnings("ignore")
import io, json, time
from pathlib import Path
import numpy as np, pandas as pd, psycopg2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from optbinning import BinningProcess, Scorecard

ROOT = Path("~/Documents/woe-scorecard").expanduser()
DSN  = dict(host="localhost", port=5544, user="postgres", dbname="scorecard")
SEED = 42

# ── 1. Load from CSV into Postgres then into pandas ───────────────────────
print("Loading application_train...", flush=True)
df_raw = pd.read_csv(
    ROOT/"data/raw/application_train.csv",
    low_memory=False
)
df_raw.columns = df_raw.columns.str.lower()

# Load into postgres (for SQL-based feature queries later)
con = psycopg2.connect(**DSN); con.autocommit = True; cur = con.cursor()
cur.execute("DROP TABLE IF EXISTS raw.application; CREATE SCHEMA IF NOT EXISTS raw")
cur.execute("DROP TABLE IF EXISTS raw.application")
# infer types: TARGET and SK_ID_CURR are int, rest text or float
ddl_parts = []
for c in df_raw.columns:
    if df_raw[c].dtype == object: ddl_parts.append(f"{c} text")
    else: ddl_parts.append(f"{c} double precision")
cur.execute(f"CREATE TABLE raw.application ({', '.join(ddl_parts)})")
buf = io.StringIO(); df_raw.to_csv(buf, index=False, header=False, na_rep=""); buf.seek(0)
cur.copy_expert("COPY raw.application FROM STDIN WITH (FORMAT csv, NULL '')", buf)
cur.execute("ANALYZE raw.application")
print(f"Loaded {len(df_raw):,} rows, {df_raw.columns.nunique()} columns", flush=True)

# ── 2. Feature engineering (SQL) ─────────────────────────────────────────
print("Engineering features...", flush=True)
feat_df = pd.read_sql("""
    SELECT
        sk_id_curr, target, code_gender,
        -- Demographics
        days_birth / -365.0                                              AS age_years,
        CASE WHEN days_employed = 365243 THEN NULL
             ELSE days_employed / -365.0 END                            AS employed_years,
        cnt_children, cnt_fam_members,
        name_family_status, name_education_type, name_income_type,
        occupation_type, organization_type, name_housing_type,
        -- Application amounts
        amt_income_total, amt_credit, amt_annuity, amt_goods_price,
        amt_credit / NULLIF(amt_income_total, 0)                        AS credit_to_income,
        amt_annuity / NULLIF(amt_income_total, 0)                       AS annuity_to_income,
        amt_credit  / NULLIF(amt_goods_price, 0)                        AS ltv,
        amt_credit  / NULLIF(amt_annuity, 0)                            AS implied_term,
        -- Bureau enquiries
        amt_req_credit_bureau_year, amt_req_credit_bureau_qrt,
        amt_req_credit_bureau_mon,
        -- External scores (most predictive single features)
        ext_source_1, ext_source_2, ext_source_3,
        (COALESCE(ext_source_1,0) + COALESCE(ext_source_2,0) + COALESCE(ext_source_3,0))
         / (CASE WHEN ext_source_1 IS NULL THEN 0 ELSE 1 END
           +CASE WHEN ext_source_2 IS NULL THEN 0 ELSE 1 END
           +CASE WHEN ext_source_3 IS NULL THEN 0 ELSE 1 END + 0.001) AS ext_avg,
        -- Flags
        (flag_own_car = 'Y')::int AS flag_own_car,
        (flag_own_realty = 'Y')::int AS flag_own_realty,
        region_rating_client_w_city,
        name_contract_type
    FROM raw.application
""", psycopg2.connect(**DSN))
feat_df = feat_df.replace([np.inf,-np.inf], np.nan)
print(f"Feature table: {feat_df.shape}, default rate {feat_df.target.mean():.4f}")

# ── 3. Split ──────────────────────────────────────────────────────────────
# WoE scorecard has no time dates in this table; use stratified random split,
# stated as a limitation in README
ID, TARGET, PROTECTED = "sk_id_curr", "target", "code_gender"
feats_all_raw = [c for c in feat_df.columns if c not in [ID, TARGET, PROTECTED]]
# deduplicate preserving order
seen = set(); feats_all = [c for c in feats_all_raw if not (c in seen or seen.add(c))]
cat_feats  = [c for c in feats_all if feat_df[c].dtype == 'object']
num_feats  = [c for c in feats_all if c not in cat_feats]

X = feat_df[feats_all]; y = feat_df[TARGET].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
Xtr2, Xva, ytr2, yva = train_test_split(Xtr, ytr, test_size=0.15, stratify=ytr, random_state=SEED)

# ── 4. WoE binning (optbinning BinningProcess) ───────────────────────────
print("Fitting WoE binning...", flush=True)
# Pick 20 high-IV features (a real scorecard typically has 10-20 characteristics)
# Application-only scorecard (no 3rd-party bureau scores).
# External scores kept only in the GBM challenger (bureau_feats).
SCORECARD_FEATS = [
    "credit_to_income","annuity_to_income","ltv","implied_term",
    "age_years","employed_years","amt_income_total",
    "amt_req_credit_bureau_year","amt_req_credit_bureau_qrt",
    "region_rating_client_w_city","cnt_children",
    "name_education_type","name_income_type","occupation_type",
    "flag_own_car","name_contract_type","name_family_status",
    "flag_own_realty",
]
# GBM uses all features including bureau scores
GBM_FEATS = SCORECARD_FEATS + ["ext_source_2","ext_source_3","ext_source_1"]
var_types = {c: "categorical" if feat_df[c].dtype==object else "numerical"
             for c in SCORECARD_FEATS + ["ext_source_1","ext_source_2","ext_source_3"]}

bp = BinningProcess(variable_names=SCORECARD_FEATS,
                    categorical_variables=[c for c in SCORECARD_FEATS if var_types[c]=="categorical"],
                    max_n_bins=10, min_bin_size=0.03,
                    binning_fit_params={c: {"monotonic_trend": "auto_asc_desc"}
                                        for c in SCORECARD_FEATS if var_types[c]=="numerical"})
bp.fit(Xtr2[SCORECARD_FEATS].values, ytr2, sample_weight=None)

# IV table
iv_rows = []
for c in SCORECARD_FEATS:
    try:
        b = bp.get_binned_variable(c); t = b.binning_table.build()
        iv_rows.append({"feature": c, "iv": float(t.loc["Totals","IV"]) if "IV" in t.columns else np.nan})
    except: pass
iv_df = pd.DataFrame(iv_rows).sort_values("iv", ascending=False)
print("IV table:\n", iv_df.round(4).to_string(index=False))

# ── 5. Logistic regression on WoE features ───────────────────────────────
print("Fitting scorecard logistic regression...", flush=True)
Xtr_woe = bp.transform(Xtr2[SCORECARD_FEATS].values, metric="woe")
Xva_woe = bp.transform(Xva[SCORECARD_FEATS].values, metric="woe")
Xte_woe = bp.transform(Xte[SCORECARD_FEATS].values, metric="woe")

# Fit with best C on validation
best = None
for C in [0.01, 0.05, 0.1, 0.3, 1.0]:
    m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    m.fit(Xtr_woe, ytr2)
    a = roc_auc_score(yva, m.predict_proba(Xva_woe)[:,1])
    if best is None or a > best[0]: best = (a, C, m)
clf = best[2]; print(f"Best LR C={best[1]}, val AUC {best[0]:.4f}")

p_lr = clf.predict_proba(Xte_woe)[:,1]
auc_lr = roc_auc_score(yte, p_lr); ks_lr = max((roc_curve(yte, p_lr)[1] - roc_curve(yte, p_lr)[0]))
print(f"Scorecard LR  test AUC {auc_lr:.4f}  KS {ks_lr:.4f}")

# ── 6. Scorecard points (PDO scaling) ────────────────────────────────────
# Score = offset + factor * log(odds)
# PDO=20: score doubles odds every 20 points; base score=600 at odds 1:20
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 1/20
factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)
# log-odds from LR: b0 + b1*woe1 + ...
coefs  = clf.coef_[0]
intercept = clf.intercept_[0]
# Score for each sample
log_odds_lr = Xte_woe @ coefs + intercept   # shape (n_test,)
scores_lr   = offset + factor * (-log_odds_lr)   # higher score = lower risk
feat_scores = {f: float(factor * c) for f, c in zip(SCORECARD_FEATS, coefs)}
print(f"Score range: {scores_lr.min():.0f} – {scores_lr.max():.0f}  mean {scores_lr.mean():.0f}")

# ── 7. Monotone-constrained LightGBM challenger ───────────────────────────
print("Fitting monotone-constrained LightGBM...", flush=True)
# For numerical features, constrain direction (higher ext_source → lower default = -1)
mono_map = {c: 0 for c in GBM_FEATS}
for c in ["ext_source_1","ext_source_2","ext_source_3",
          "age_years","employed_years","amt_income_total","flag_own_car_dummy","flag_own_realty_dummy"]:
    if c in SCORECARD_FEATS: mono_map[c] = -1   # higher value → lower risk
for c in ["credit_to_income","annuity_to_income","ltv","amt_req_credit_bureau_year",
          "amt_req_credit_bureau_qrt","cnt_children","region_rating_client_w_city"]:
    if c in SCORECARD_FEATS: mono_map[c] = 1    # higher value → higher risk
mono_constraints = [mono_map[c] for c in GBM_FEATS]

def lgb_df(X_df):
    Xc = X_df[GBM_FEATS].copy()
    for c in cat_feats:
        if c in GBM_FEATS:
            Xc[c] = pd.Categorical(Xc[c], categories=sorted(Xtr2[c].dropna().unique()))
    return Xc

gbm = lgb.LGBMClassifier(
    n_estimators=3000, learning_rate=0.03, num_leaves=31,
    min_child_samples=200, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_lambda=5.0, monotone_constraints=mono_constraints,
    random_state=SEED, n_jobs=-1, verbose=-1)
gbm.fit(lgb_df(Xtr2), ytr2,
        eval_set=[(lgb_df(Xva), yva)], eval_metric="auc",
        callbacks=[lgb.early_stopping(150, verbose=False)])
p_gbm = gbm.predict_proba(lgb_df(Xte))[:,1]
auc_gbm = roc_auc_score(yte, p_gbm)
fpr_gbm, tpr_gbm, _ = roc_curve(yte, p_gbm)
ks_gbm = float(np.max(tpr_gbm - fpr_gbm))
print(f"Monotone GBM   test AUC {auc_gbm:.4f}  KS {ks_gbm:.4f}  iter={gbm.best_iteration_}")

# ── 8. PSI / CSI monitoring (simulate early vs late applicants as vintages) ─
print("Computing PSI/CSI...", flush=True)
# Split test into two pseudo-vintages by SK_ID_CURR order (proxy for time)
feat_test = feat_df.loc[Xte.index].copy()
feat_test["p_gbm"] = p_gbm; feat_test["score"] = scores_lr
med_id = feat_test["sk_id_curr"].median()
early = feat_test[feat_test.sk_id_curr <= med_id]
late  = feat_test[feat_test.sk_id_curr >  med_id]

def psi(ref, comp, bins=10):
    q = np.nanpercentile(ref, np.linspace(0,100,bins+1)); q[0]=-np.inf; q[-1]=np.inf
    pr = np.histogram(ref[~np.isnan(ref)], q)[0] / np.sum(~np.isnan(ref))
    pc = np.histogram(comp[~np.isnan(comp)], q)[0] / np.sum(~np.isnan(comp))
    pr = np.clip(pr,1e-4,None); pc = np.clip(pc,1e-4,None)
    return float(((pc-pr)*np.log(pc/pr)).sum())

psi_score = psi(early["score"].values, late["score"].values)
psi_feats = {c: psi(early[c].dropna().values, late[c].dropna().values)
             for c in ["ext_source_2","credit_to_income","age_years","amt_income_total"]
             if c in feat_test.columns}
print(f"Score PSI (early vs late): {psi_score:.4f}")
print(f"Feature PSI: {psi_feats}")

# ── 9. Figures ─────────────────────────────────────────────────────────────
ROOT.joinpath("artifacts/figures").mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1,3,figsize=(16,4.5))

# ROC comparison
ax = axes[0]
for label, auc, p in [("WoE Scorecard LR",auc_lr,p_lr),("Monotone GBM",auc_gbm,p_gbm)]:
    f,t,_ = roc_curve(yte, p)
    ax.plot(f,t,label=f"{label} (AUC {auc:.3f})")
ax.plot([0,1],[0,1],"k:",lw=0.8)
ax.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC: scorecard vs monotone GBM")
ax.legend(loc="lower right"); ax.spines[["top","right"]].set_visible(False)

# IV bar chart (top 15)
ax = axes[1]
top_iv = iv_df.head(15).dropna()
ax.barh(top_iv.feature[::-1], top_iv.iv[::-1], color="#1f6feb")
ax.axvline(0.1,color="orange",ls="--",lw=1,label="IV=0.1 (medium)")
ax.axvline(0.3,color="red",ls="--",lw=1,label="IV=0.3 (strong)")
ax.set(xlabel="Information Value", title="Feature IV (WoE binning)")
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# Score distribution by target
ax = axes[2]
ax.hist(scores_lr[yte==0], bins=40, alpha=0.6, color="#238636", density=True, label="Good (non-default)")
ax.hist(scores_lr[yte==1], bins=40, alpha=0.6, color="#d1242f", density=True, label="Bad (default)")
ax.set(xlabel="Scorecard points", ylabel="Density", title="Score distribution by outcome")
ax.legend(); ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig(ROOT/"artifacts/figures/scorecard.png", dpi=150); plt.close()

# ── 10. Save results ───────────────────────────────────────────────────────
# Decile table
def decile_table(y, p, n=10):
    d = pd.DataFrame({"y":y,"p":p})
    d["dec"] = pd.qcut(d.p.rank(method="first",ascending=False),n,labels=range(1,n+1))
    t = d.groupby("dec",observed=True).agg(n=("y","size"),bads=("y","sum"),
        avg_pred=("p","mean"),bad_rate=("y","mean")).reset_index()
    t["lift"] = t.bad_rate / y.mean(); t["cum_capture"] = t.bads.cumsum()/t.bads.sum()
    return t
dec_lr  = decile_table(yte, p_lr)
dec_gbm = decile_table(yte, p_gbm)

res = {
    "n_train": int(len(ytr2)), "n_val": int(len(yva)), "n_test": int(len(yte)),
    "default_rate": float(yte.mean()),
    "scorecard_lr": {"auc": float(auc_lr), "ks": float(ks_lr),
                     "gini": float(2*auc_lr-1), "brier": float(brier_score_loss(yte, p_lr)),
                     "score_mean": float(scores_lr.mean()), "score_std": float(scores_lr.std()),
                     "score_min": float(scores_lr.min()), "score_max": float(scores_lr.max()),
                     "pdo": PDO, "base_score": BASE_SCORE, "base_odds": BASE_ODDS},
    "monotone_gbm": {"auc": float(auc_gbm), "ks": float(ks_gbm),
                     "gini": float(2*auc_gbm-1), "brier": float(brier_score_loss(yte, p_gbm)),
                     "best_iter": int(gbm.best_iteration_)},
    "iv_table": iv_df.to_dict("records"),
    "scorecard_points": feat_scores,
    "psi": {"score": float(psi_score), **psi_feats},
    "deciles_lr":  dec_lr.to_dict("records"),
    "deciles_gbm": dec_gbm.to_dict("records"),
}
ROOT.joinpath("artifacts").mkdir(exist_ok=True)
json.dump(res, open(ROOT/"artifacts"/"results.json","w"), indent=1, default=float)

print(f"\n{'='*55}")
print(f"WoE Scorecard LR   AUC {auc_lr:.4f}  KS {ks_lr:.4f}  Gini {2*auc_lr-1:.4f}")
print(f"Monotone GBM       AUC {auc_gbm:.4f}  KS {ks_gbm:.4f}  Gini {2*auc_gbm-1:.4f}")
print(f"Score PSI: {psi_score:.4f}  {'⚠ HIGH' if psi_score>0.25 else 'OK' if psi_score<0.1 else 'MEDIUM'}")
print(f"Scorecard range: {scores_lr.min():.0f}–{scores_lr.max():.0f} pts (base 600, PDO {PDO})")
print("\nDeciles (WoE Scorecard):")
print(dec_lr.round(3).to_string(index=False))
print("\nTop IV features:")
print(iv_df.head(10).round(4).to_string(index=False))
print("\nFigures saved.")
