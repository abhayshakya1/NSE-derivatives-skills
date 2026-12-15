#!/bin/sh
# Refresh the NSE Paper Desk page: regenerate runs/dashboard.json on the server, pull it, render the HTML locally.
# Then publish that HTML wherever you host the page.
set -e
cd "$(dirname "$0")/.."
OUT=${1:?usage: web/refresh_desk.sh /path/to/nse_paper_desk.html}
ssh -o BatchMode=yes -o ConnectTimeout=15 user@research-server 'cd /srv/deriv/src && ../env/bin/python dashboard.py >> ../runs/dashboard.log 2>&1'
scp -q user@research-server:/srv/deriv/runs/dashboard.json web/dashboard.json
python3 src/render_desk.py web/dashboard.json "$OUT"
if command -v node >/dev/null; then node web/render_check.js "$OUT"; fi  # a script error would blank the whole page
