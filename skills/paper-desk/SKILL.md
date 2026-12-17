---
name: paper-desk
description: >-
  Run and report a paper-trading desk for NSE/BSE options: enter registered paper strategies at live 15:28 marks,
  settle expired legs on the official close, mark the book every day, score forward results against their
  backtests, and render a one-page HTML desk (P&L, open trades with square-off dates, job health, stress panel).
  Paper only: nothing ever reaches a broker. Use when the user asks how the paper trades are doing, wants the desk
  refreshed, wants to add a paper variant, or asks what is open and when it closes.
---

# Paper desk

Paths are relative to the repository root (two levels above this file); run Python from `src/`.

## Daily cycle

| When (IST) | Command | Effect |
| --- | --- | --- |
| 15:30 | `python paper.py enter` | opens the variants due today at 15:28 marks |
| after the official close is published | `python paper.py settle` | settles expired legs on the official close |
| any time | `python paper.py report` | scoreboard with forward-vs-backtest consistency bands, `runs/paper/report.md` |
| after changing `paper.py` | `python paper.py check` | round trip on live marks in `runs/paper_check`, never counted |
| any time | `python dashboard.py && python desk_status.py` | book value, open trades, job health, next events |

Paper variants in `paper.py`: `strangle1sd` and `straddle_rich` (expiry-eve index shorts), `weekend_long` (a bought
SENSEX straddle), `sensex_n3_strangle` (3-session SENSEX strangle) and `stock_short_rich` (monthly short straddles on
IV-rich stocks). Ledger files: `runs/paper/ledger.csv` (every leg), `decisions.csv`, `nav.csv` (daily mark per
variant).

## The page

`web/refresh_desk.sh /path/to/nse_paper_desk.html` regenerates `runs/dashboard.json` and renders the page
(`src/render_desk.py` with `web/desk_template.html`). With `DERIV_HOST` and `DERIV_DIR` set it builds the JSON on
the machine that runs the cron jobs. `node web/render_check.js page.html` fails if the page's script would throw.

## Reporting

Give day and total P&L after costs, open trades with their square-off dates, any job whose log does not end in
`exit=0`, and the next scheduled events. Say when positions were marked: the desk marks at the last session's 15:28.

## Other books

- `python ob1_fwd.py run`: forward logger of the first-hour trend rule (decides at 10:30:20, exits at 15:15), one
  row per symbol per day in `runs/ob1/fwd_trades.csv`.
- `python ch1.py`: a ₹1 lakh option-buying book fed by those rows, with premium and drawdown limits.
- `python lab1.py run` then `python lab1.py board forward`: paper tournament of 70 intraday rules on recorded
  5-second quotes.

## Rules

- Paper only: a paper fill is a row in a CSV and nothing is sent anywhere.
- Never back-fill or edit a past paper fill to improve a result; a missed day is reported as missed.
- Not financial advice.
