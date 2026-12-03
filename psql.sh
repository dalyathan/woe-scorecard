#!/bin/sh
exec /Applications/Postgres.app/Contents/Versions/17/bin/psql -h localhost -p 5544 -U postgres -d scorecard -v ON_ERROR_STOP=1 "$@"
