#!/bin/sh
# Cron entry point (times are IST). tape: today's 1-min option candles. eod: refresh NSE archives, minute bars, surface.
# eod and paper-enter also refresh runs/dashboard.json (the NSE Paper Desk page); the job's own exit code is kept.
# PYTHON overrides the interpreter (default: the env/ virtualenv at the repo root).
cd "$(dirname "$0")" || exit 1
P=${PYTHON:-../env/bin/python}
mkdir -p ../runs
LOG=../runs/cron_$1_$(date +%Y%m%d).log
case "$1" in
  tape) $P collect.py options >> "$LOG" 2>&1 ;;  # 15:45 and 17:30 runs share one log
  eod)  { $P fetch_bhavcopy.py "$(date -d '-10 days' +%F)" && $P build_fo.py && $P build_fo.py idx \
          && $P collect.py index && $P build_minute.py && $P fetch_bse.py "$(date -d '-10 days' +%F)" && $P build_bse.py \
          && $P build_surface.py; $P build_fo.py stock; $P paper.py settle && $P paper.py report; } > "$LOG" 2>&1
        rc=$?; $P dashboard.py >> ../runs/dashboard.log 2>&1; (exit $rc) ;;
  paper-enter) $P paper.py enter > "$LOG" 2>&1; rc=$?; $P dashboard.py >> ../runs/dashboard.log 2>&1; (exit $rc) ;;
  depth) $P depth.py run >> "$LOG" 2>&1 ;;  # needs a same-day token (401 otherwise); retried at 09:45 and 10:15
  in2) $P in2_collect.py run >> "$LOG" 2>&1 ;;  # IN2 quote stream + virtual scalp logger (it77); same-day token
  stream) $P stream.py run >> "$LOG" 2>&1 ;;  # D1 full chains (60 s) + 5-level depth ticks (5 s); same-day token
  *) echo "usage: daily.sh tape|eod|paper-enter|depth|in2|stream" >&2; exit 2 ;;
esac
echo "exit=$? $(date)" >> "$LOG"
