#!/bin/sh
# Refresh the IN2 Scalp Lab page: export today's IN2 state (runs/in2/dash/), then render the HTML locally.
# Local by default; set DERIV_HOST=user@host and DERIV_DIR=/repo/path/there to export on the collector machine.
set -e
cd "$(dirname "$0")/.."
OUT=${1:?usage: web/refresh_in2.sh /path/to/in2_scalp_lab.html}
D="$(dirname "$OUT")/in2_dash"
mkdir -p "$D"
if [ -n "$DERIV_HOST" ]; then
  R=${DERIV_DIR:?set DERIV_DIR to the repo path on $DERIV_HOST}
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$DERIV_HOST" "cd '$R/src' && ../env/bin/python in2_dash.py"
  scp -q "$DERIV_HOST:$R/runs/in2/dash/*.json" "$D/"
else
  (cd src && ${PYTHON:-python3} in2_dash.py) && cp runs/in2/dash/*.json "$D/"
fi
python3 web/in2_desk.py "$D/in2_trades_today.json" "$D/in2_open.json" "$D/in2_days.json" "$OUT"
