#!/usr/bin/env bash
# Offline self-checks: no market data, no token, no network. Run from anywhere: bash tests/selfcheck.sh
set -euo pipefail
cd "$(dirname "$0")/../src"
PY=${PYTHON:-python3}

"$PY" lib.py
"$PY" - <<'EOF'
import upstox
for p in ("/v2/order/place", "/v3/order/place", "/v2/order/cancel", "/v2/portfolio/long-term-holdings",
          "/v2/portfolio/short-term-positions", "/v2/user/get-funds-and-margin", "/v2/historical-candle/../order/place"):
    try:
        upstox.get(p)
    except PermissionError:
        continue
    raise SystemExit(f"not blocked: {p}")
print("upstox guard ok")
EOF
for s in fo_risk ch1 ob1_fwd ob1_it6 ob1_it7 ob1_it8 ob1_it9 render_desk dashboard audit1_f20 lab1 paper in2c \
         in2b_replay nse_alerts stream; do
  printf '%-14s ' "$s"; "$PY" "$s.py" demo
done
printf '%-14s ' roundtrip; "$PY" ../skills/india-fno-costs/scripts/roundtrip.py demo
printf '%-14s ' backtest_check; "$PY" ../skills/nse-fno-research/scripts/backtest_check.py demo
printf '%-14s ' nse_report; "$PY" ../skills/upstox-readonly/scripts/nse_report.py demo
echo "all self-checks passed"
