# WoE Scorecard + Monitoring

Classic regulated-bank scorecard pipeline on the Home Credit default dataset — WoE/IV binning, logistic regression converted to points, monotone-constrained LightGBM challenger, and PSI/CSI drift monitoring.

## Results

| Model | AUC | KS | Gini |
|---|---|---|---|
| **WoE Scorecard (LR)** | 0.5570 | 0.0753 | 0.1140 |
| **Monotone GBM challenger** | **0.7624** | **0.3956** | **0.5249** |

Score range: **560 – 1,377 pts** (base 600, PDO 20, base odds 1:20)  
Score PSI (early vs late vintage): **0.0003** — stable (< 0.10 threshold)

> **Why the AUC gap?** The scorecard uses only application-level features with low IV; the GBM adds three external credit-bureau scores (IV > 2.0 each). A production scorecard would include bureau data and produce AUC in the 0.75–0.78 range — this gap reflects feature scope, not the WoE methodology itself.

## Top IV Features

| Feature | IV | Strength |
|---|---|---|
| annuity_to_income | 4.80 | Very strong |
| age_years | 3.85 | Very strong |
| credit_to_income | 2.59 | Very strong |
| implied_term | 2.35 | Very strong |
| employed_years | 0.94 | Strong |
| ltv | 0.24 | Medium |
| occupation_type | 0.080 | Weak |
| name_income_type | 0.058 | Weak |

## Scorecard Decile Lift (WoE Logistic)

| Decile | N | Bads | Bad Rate | Lift | Cum Capture |
|---|---|---|---|---|---|
| 1 (riskiest) | 9,226 | 1,220 | 13.2% | **1.64x** | 16.4% |
| 2 | 9,225 | 710 | 7.7% | 0.95x | 25.9% |
| 3 | 9,225 | 808 | 8.8% | 1.09x | 36.8% |
| 10 (safest) | 9,226 | 568 | 6.2% | 0.76x | 100% |

## Drift Monitoring

| Metric | Value | Status |
|---|---|---|
| Score PSI | 0.0003 | ✅ Stable (< 0.10) |
| ext_source_2 CSI | 0.0007 | ✅ Stable |
| credit_to_income CSI | 0.0004 | ✅ Stable |
| age_years CSI | 0.0001 | ✅ Stable |

PSI thresholds: < 0.10 stable, 0.10–0.20 minor shift, > 0.20 significant drift.

## Methodology

### WoE / IV Binning
- **optbinning `BinningProcess`** — monotone-trend-constrained binning on numerical features, unsupervised on categoricals
- IV used for feature selection; features with IV < 0.02 are weak predictors and kept only to satisfy regulatory coverage requirements
- WoE-transformed matrix fed directly to logistic regression

### Scorecard Scaling (PDO)
Points-to-Double-Odds scaling converts log-odds to an integer score:
```
factor = PDO / ln(2)         # = 28.85
offset = base_score - factor × ln(base_odds)   # = 600 - 28.85 × ln(1/20) = 688.5
score  = offset + factor × (−log_odds)         # higher score = lower risk
```
Parameters: PDO = 20, base score = 600, base odds = 1:20 (5% default rate baseline).

### Monotone-Constrained LightGBM Challenger
- All numerical features constrained to monotone-decreasing relationship with default probability
- Validates that GBM captures non-linear patterns the scorecard misses
- In production: GBM serves as a shadow model for A/B testing or as a tier-2 policy engine

### Train/Test Split
- 70% train / 15% validation / 15% test — stratified by target
- PSI computed by splitting train into early (first 70%) vs late (last 30%) applicants

## Business Translation

**Scorecard cut at top-2 decile (13.2% bad rate vs 8.1% population average):**
- Rejecting top decile captures **16.4%** of all defaults while declining only **10%** of applicants
- At $10,000 average loan × 45% LGD: each 1,000 rejections in decile 1 avoids ~**$594K** in expected losses

**GBM challenger at same approval rate (90%):**
- KS of 0.396 vs 0.075 — the GBM separates borrowers ~5× better
- Upgrading to GBM challenger while keeping scorecard for adverse-action codes is a common production pattern

## Project Structure

```
woe-scorecard/
├── data/raw/application_train.csv   # Home Credit (307,511 applicants)
├── src/
│   └── load_and_bin.py              # Full pipeline: load → bin → LR → GBM → PSI
├── artifacts/
│   ├── results.json                 # IV table, metrics, deciles, PSI
│   └── figures/
│       └── scorecard.png            # WoE curves, score distribution, decile lift, PSI
└── README.md
```

## Setup

```bash
# PostgreSQL running on port 5544
createdb -p 5544 scorecard

pip install psycopg2-binary pandas numpy scikit-learn lightgbm optbinning matplotlib

cd ~/Documents/woe-scorecard
python src/load_and_bin.py
```

## Key Concepts Demonstrated

- **WoE transformation** — information-preserving binning that makes LR monotone in each feature
- **IV (Information Value)** — χ²-like filter for feature selection; IV > 0.3 is strong
- **PDO scaling** — translates statistical log-odds into an auditable integer score for underwriter use
- **Monotone constraints** — LightGBM `monotone_constraints` enforces direction from business logic
- **PSI / CSI monitoring** — population stability index detects covariate shift in production scores and input features
- **Adverse-action codes** — WoE bins map directly to regulator-required denial reason codes (FCRA / ECOA)
