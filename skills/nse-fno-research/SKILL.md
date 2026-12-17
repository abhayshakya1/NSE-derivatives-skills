---
name: nse-fno-research
description: >-
  Run honest research on Indian index and stock derivatives (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, SENSEX, NSE
  stock options and futures) with this repository's code: register a test before running it, keep realistic NSE/BSE
  costs on, log every trial, touch the 2025+ holdout once and only through a promotion gate, and report failures as
  results. Use when the user wants to backtest or judge an options/futures idea, asks "does this strategy work",
  wants a volatility, premium-selling, expiry-day, intraday or option-buying study, or asks what has already been
  tested (80+ published findings, most of them negative).
---

# NSE F&O research protocol

Paths are relative to the repository root (two levels above this file). The Python code lives in `src/`; run
scripts from there (`cd src`). No market data ships with the repo: build it with the pipeline below.

## First: has it been tested already?

Read `docs/FINDINGS.md`. Most simple ideas (opening-range breakouts, trend and momentum rules, skew and calendar mean
reversion, event straddles, ML direction models, intraday option scalps) have already failed here after costs. Say
so, with the finding number, instead of re-running the same test under a new name.

## The protocol

1. **Register first.** Write the hypothesis, data window, exact rule, costs, pass bar and number of variants
   (trials) in a dated note and commit it *before* the first run. Changing the rule after seeing a result is a new
   trial, and the report says so.
2. **Costs always on.** Every backtest goes through `bt.run`, which charges `lib.fees` (brokerage, exchange charges,
   SEBI fee, STT, stamp duty, GST) and `lib.slippage` on every leg. A result without costs is not a result.
3. **Count trials.** `bt.run` appends every run to `runs/trials.csv`. Judge the best variant with
   `lib.deflated_sharpe(daily, n_trials)`, never with a raw Sharpe ratio.
4. **Develop on 2016-2024; the holdout starts 2025-01-01.** `bt.run` refuses dates on or after `lib.HOLDOUT`
   unless `holdout=True`, and allows that once per strategy name. Use it only after the rule passed its bar.
5. **No look-ahead.** A signal from bar *t* trades at *t + 1 minute* or later; data published in the evening
   (participant OI, bhavcopy) is usable from the next session.
6. **Report every outcome.** Pass, fail, mixed or descriptive, with the numbers: mean per trade, t-statistic,
   years positive, costs as a share of the gross edge. A clean fail is a finding.

## Toolkit

| Piece | Where | Notes |
| --- | --- | --- |
| Black-76 price, IV, Greeks | `lib.black76`, `lib.implied_vol`, `lib.greeks` | on trading time `lib.tau` (overnight and weekend weights fitted on real option prices) |
| Costs | `lib.fees(price, qty, inst)`, `lib.slippage(price)`, `lib.exercise_stt` | see the `india-fno-costs` skill |
| Backtest engine | `bt.run(legs, name, capital, ...)` | legs: `tid, symbol, expiry, strike, opt (CE/PE/FUT), qty (signed units), entry, exit` |
| Metrics | `lib.summarize`, `lib.sharpe`, `lib.deflated_sharpe`, `lib.ols_nw` | Newey-West t-statistics for overlapping samples |
| Data | `fetch_bhavcopy.py`, `build_fo.py`, `build_surface.py`, `collect.py`, `build_minute.py`, `fetch_bse.py`, `build_bse.py` | public NSE/BSE archives and the read-only Upstox client |

Build the data once:

```bash
cd src
python fetch_bhavcopy.py 2016-01-01                 # F&O bhavcopy, index closes, participant OI -> data/raw/
python build_fo.py && python build_fo.py idx && python build_fo.py stock
python build_surface.py                             # IV surface, ATM IV, constant-maturity IV
python collect.py index && python build_minute.py   # 1-min index bars
python fetch_bse.py 2023-05-01 && python build_bse.py   # SENSEX / BANKEX
```

A study is then a script that builds legs and calls `bt.run`. The `strat_*.py`, `study_*.py` and `ob1_*.py` files
are worked examples, for instance `strat_h4c_ironfly.py` (expiry-session iron fly) or `strat_s2_short_rich.py`
(short IV-rich stock straddles).

## Is a backtest real, or luck?

Before believing any Sharpe ratio, count how many variants were tried on the same data and run (or `/backtest-check`):

```bash
python skills/nse-fno-research/scripts/backtest_check.py returns.csv 200            # daily returns, 200 trials
python skills/nse-fno-research/scripts/backtest_check.py pnl.csv 50 --capital 500000  # daily rupee P&L
```

It reports Sharpe, Sortino, drawdown, tail risk, years positive, the probabilistic Sharpe ratio (this strategy
alone) and the deflated Sharpe ratio (after picking the best of N), with a one-line verdict. A good-looking Sharpe
with a low deflated Sharpe is what selection bias looks like.

## Pitfalls met in this project

- **Time to expiry.** Weekends and holidays carry some option time value; `lib.tau` models it. If you change a
  convention in `lib.py`, find every consumer and re-run what depends on it (F103 traces one such shift).
- **Quotes vs last trades.** Bhavcopy closes of illiquid strikes can be stale. Recorded bid/ask (`depth.py`,
  `stream.py`) is the truth for fills; the slippage model was calibrated on live quotes (F6, F32, F46).
- **Contract rules change.** Weekly expiry days and lot sizes have changed over the years (`lib.LOT` holds the
  current lots). Take each contract's expiry from the data, never from a weekday rule.
- **Stock universes.** Pick names point in time (by what traded on that date), never from today's list.
- **Low power.** A 26-week forward test of a short-volatility rule is close to uninformative (F48, F49). State what
  a test can and cannot detect before running it.

## Never

- Never place, modify or cancel an order. This project is paper only, and the Upstox client is GET-only by design.
- Never present a backtest as a recommendation. Results describe the past; this is not investment advice.
