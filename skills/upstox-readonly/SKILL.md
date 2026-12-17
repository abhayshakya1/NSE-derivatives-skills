---
name: upstox-readonly
description: >-
  Read-only Indian market data through the Upstox API: index and option candles, live quotes and 5-level depth,
  full option chains, expired contracts, market status and holidays, plus recorders that save chains, depth and
  quotes to parquet for later study. GET-only by construction: an allowlist of market-data paths and no order code
  at all. Use when the user wants NSE/BSE prices, an option chain, intraday bars or a quote recorder, or asks how to
  get the daily Upstox access token.
---

# Upstox, read-only

Paths are relative to the repository root (two levels above this file).

## Setup (once)

1. Create an app at account.upstox.com → My Apps and set its redirect URL to `http://localhost:8787/callback`.
2. `cp .env.example .env` and fill in `UPSTOX_API_KEY` and `UPSTOX_API_SECRET`. `.env` is git-ignored; keep it
   mode 600.
3. Every trading morning: `python3 tools/upstox_token.py` (browser login + 2FA; tokens expire at 03:30 IST).

Historical and intraday index candles work without a token; quotes, depth and option chains need one.

## Use

```python
import upstox                                   # from src/
upstox.get("/v3/market-quote/ltp", auth=True, instrument_key="NSE_INDEX|Nifty 50")
upstox.get("/v2/option/chain", auth=True, instrument_key="NSE_INDEX|Nifty 50", expiry_date="2026-12-22")
upstox.candles("NSE_INDEX|Nifty 50", "days", 1, "2026-09-28", "2026-09-21")
upstox.intraday("NSE_INDEX|Nifty Bank")
```

Risk report (or `/nse-report`): return, max drawdown, realised volatility and, with the day's token, at-the-money
implied volatility against realised:

```bash
python skills/upstox-readonly/scripts/nse_report.py NIFTY BANKNIFTY RELIANCE    # from the repository root
```

Recorders (`cd src`; each writes under `runs/`):

| Command | What | When (IST) |
| --- | --- | --- |
| `python collect.py index` | extend the 1-min index candles | any time |
| `python collect.py options` | today's 1-min candles of near-money index options | after 15:35 |
| `python stream.py run` | full option chains every 60 s, 5-level depth every 5 s | 09:15-15:30 |
| `python depth.py run` | 5-level depth of near-money options every 5 minutes | 09:20-15:25 |
| `python in2_collect.py run` | quote stream with a virtual scalp logger | 09:16-15:25 |

`src/daily.sh` wraps them for cron; the README has a crontab.

## Rules

- `upstox.get` refuses any path outside `ALLOWED` (market quotes, candles, option chain and contracts, expired
  instruments, market status, timings and holidays) and any path containing `..`. `python src/upstox.py` checks
  that order, portfolio and funds paths are blocked.
- Never add another HTTP client for the broker, and never add order, portfolio, funds or margin endpoints. If a
  task needs them, stop and say so.
- Never print, log or commit the access token or the API secret.
- Data from the API is for your own research; do not redistribute raw ticks.
