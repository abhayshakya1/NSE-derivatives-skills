#!/bin/sh
# Refresh the IN2 Scalp Lab page: export today's IN2 state on the server (runs/in2/dash/), pull it, render the HTML locally.
# Then publish that HTML wherever you host the page.
set -e
cd "$(dirname "$0")/.."
OUT=${1:?usage: web/refresh_in2.sh /path/to/in2_scalp_lab.html}
D="$(dirname "$OUT")/in2_dash"
mkdir -p "$D"
ssh -o BatchMode=yes -o ConnectTimeout=15 user@research-server 'cd /srv/deriv/src && ../env/bin/python in2_dash.py'
scp -q 'user@research-server:/srv/deriv/runs/in2/dash/*.json' "$D/"
python3 web/in2_desk.py "$D/in2_trades_today.json" "$D/in2_open.json" "$D/in2_days.json" "$OUT"
