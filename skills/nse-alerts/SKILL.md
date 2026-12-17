---
name: nse-alerts
description: >-
  NSE/BSE market clock, quotes and price alerts. Live exchange status (NSE, NFO, BSE, BFO), today's session hours,
  upcoming trading holidays, last price and previous close for indices (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY,
  SENSEX, BANKEX, VIX) or any NSE stock, and once-only price alerts (above, below, percent move). READ-ONLY. Use when
  the user asks "is the market open", "next holiday", "what is NIFTY at", "alert me if NIFTY crosses", "watch VIX",
  or before sizing or risk checks that need a fresh price.
argument-hint: "[clock | quote SYMBOLS | add ... | check]"
---

# nse-alerts

Run from `src/` (the repository root is two levels above this file). It uses the GET-only `upstox.py` client and
the day's Upstox token; a 401 means the token is missing or expired, so run `python3 tools/upstox_token.py`.

```bash
python nse_alerts.py clock                                  # NSE/NFO/BSE/BFO status, today's hours, next 3 holidays
python nse_alerts.py quote NIFTY SENSEX VIX RELIANCE        # last price + previous close
python nse_alerts.py add --symbol NIFTY --below 22400 --note "range break"
python nse_alerts.py add --symbol VIX --pct 8               # % move from the previous close
python nse_alerts.py check                                  # exit 0 = something rang (each rule rings once)
python nse_alerts.py list | reset nifty-below-22400
```

Rules and ring state live in `runs/alerts/` (`rules.json`, `state.json`).

## Rules

- **An alert is information, never an order.** Nothing here places, modifies or cancels anything.
- Quotes are the last-price snapshot at call time; say the time when you report one.
- Session hours and holidays come from Upstox's exchange calendar endpoints, not from memory. If the call fails,
  say so instead of guessing whether the market is open.
- Never predict where a price is going.
