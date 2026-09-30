#!/bin/sh
# Server cron entry point (IST). tape: today's 1-min option candles. eod: refresh NSE archives, minute bars, surface.
cd /srv/deriv/src || exit 1
P=../env/bin/python
LOG=../runs/cron_$1_$(date +%Y%m%d).log
case "$1" in
  tape) $P collect.py options > "$LOG" 2>&1 ;;
  eod)  { $P fetch_bhavcopy.py "$(date -d '-10 days' +%F)" && $P build_fo.py && $P build_fo.py idx \
          && $P collect.py index && $P build_minute.py && $P fetch_bse.py "$(date -d '-10 days' +%F)" && $P build_bse.py \
          && $P build_surface.py; $P build_fo.py stock; $P paper.py settle && $P paper.py report; } > "$LOG" 2>&1 ;;
  paper-enter) $P paper.py enter > "$LOG" 2>&1 ;;
  depth) $P depth.py run >> "$LOG" 2>&1 ;;  # needs a same-day token (401 otherwise); retried at 09:45 and 10:15
esac
echo "exit=$? $(date)" >> "$LOG"
