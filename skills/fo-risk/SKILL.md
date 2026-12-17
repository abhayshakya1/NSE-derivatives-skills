---
name: fo-risk
description: >-
  Pre-trade risk gate for PROPOSED PAPER F&O orders on NSE/BSE. Checks each order against the live Upstox
  instrument master and configurable limits: the contract exists (symbol, expiry, strike, CE/PE/FUT), whole lots,
  exchange lot size and freeze quantity, tick size, max lots, max premium per order, naked short options (blocked
  unless hedged in the same group), past expiry, blocked symbols, daily order limit, and estimated statutory costs.
  Any order marked live is always BLOCKED. Prints PASS or BLOCK with reasons. Use when the user says "check these
  orders", "is this trade allowed", "risk check", "can I paper-trade this spread", or before a new paper strategy
  enters trades.
argument-hint: "[orders.json] [--config cfg.json]"
---

# fo-risk

The gate between a proposed **paper** order and the paper ledger. It never sends anything anywhere: the project's
Upstox client is GET-only and no real account is ever traded.

Run from `src/` (the repository root is two levels above this file):

```bash
python fo_risk.py check orders.json                 # writes runs/risk/verdicts_YYYYMMDD.json
python fo_risk.py check orders.json --config cfg.json --no-write
python fo_risk.py demo                               # offline self-check
```

Order file (one object per leg; `group` ties the legs of one spread so a short leg counts as hedged):

```json
[{"symbol": "NIFTY", "opt": "PE", "strike": 22500, "expiry": "2026-10-27", "side": "sell", "lots": 1, "price": 60, "group": "bps"},
 {"symbol": "NIFTY", "opt": "PE", "strike": 22400, "expiry": "2026-10-27", "side": "buy",  "lots": 1, "price": 40, "group": "bps"}]
```

Config keys (defaults): `max_lots` 2, `max_premium_per_order` 50000, `max_orders_per_day` 40,
`allow_naked_short` false, `allow_futures` true, `blocked` [].

## Steps

1. Write the proposed legs to an orders file. Prices are what the paper fill would use (ask for buys, bid for
   sells), never invented.
2. Run `check`. Exit 0 means every leg passed, 1 means at least one BLOCK.
3. Report order by order in plain words: PASS with quantity, premium and estimated fees, or BLOCK with the reason
   and the fix (split above the freeze quantity, add a hedge leg, round to the tick, fewer lots).
4. If any leg changes, run the check again. Never edit an order or loosen a limit just to make it pass.

## What it never does

- Never places, modifies or cancels an order, and never treats a PASS as permission to trade real money. A PASS
  means only: this may be paper-traded under the project's rules.
- Never lets an order marked `live` through. Live trading is outside this project.
- Not financial advice.
