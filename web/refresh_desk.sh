#!/bin/sh
# Refresh the NSE Paper Desk page: regenerate runs/dashboard.json, then render the HTML locally.
# Runs dashboard.py here by default. To build it on the machine that runs the cron jobs instead, set
# DERIV_HOST=user@host and DERIV_DIR=/path/to/repo/on/that/host. Then publish the HTML wherever you host the page.
set -e
cd "$(dirname "$0")/.."
OUT=${1:?usage: web/refresh_desk.sh /path/to/nse_paper_desk.html}
if [ -n "$DERIV_HOST" ]; then
  D=${DERIV_DIR:?set DERIV_DIR to the repo path on $DERIV_HOST}
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$DERIV_HOST" "cd '$D/src' && ../env/bin/python dashboard.py >> ../runs/dashboard.log 2>&1"
  scp -q "$DERIV_HOST:$D/runs/dashboard.json" web/dashboard.json
else
  (cd src && ${PYTHON:-python3} dashboard.py) && cp runs/dashboard.json web/dashboard.json
fi
python3 src/render_desk.py web/dashboard.json "$OUT"
if command -v node >/dev/null; then node web/render_check.js "$OUT"; fi  # a script error would blank the whole page
