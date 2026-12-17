---
name: india-fno-costs
description: >-
  Transaction costs and break-even moves for NSE/BSE futures and options trades: brokerage, exchange transaction
  charges, SEBI turnover fee, STT, stamp duty and GST, plus a slippage estimate calibrated on live quotes. Use when
  the user asks what a trade really costs, the break-even of an option scalp or spread, why small intraday option
  trades lose money, or before judging any backtest number.
---

# India F&O costs

Run from the repository root (two levels above this file):

```bash
python skills/india-fno-costs/scripts/roundtrip.py --buy 150 --sell 165 --qty 65            # one NIFTY lot
python skills/india-fno-costs/scripts/roundtrip.py --buy 150 --sell 165 --qty 65 --lots 4
python skills/india-fno-costs/scripts/roundtrip.py --buy 25000 --sell 25100 --qty 65 --fut  # futures
python skills/india-fno-costs/scripts/roundtrip.py demo                                      # self-check
```

It prints the charges of each order, the estimated slippage (options), the net result and the break-even move per
unit. `qty` is in units (one lot of NIFTY is 65 units; see `lib.LOT`).

## The model (`src/lib.py`)

| Charge | Options | Futures |
| --- | --- | --- |
| Brokerage | ₹20 per executed order | min(₹20, 0.05% of value) |
| Exchange transaction charge | 0.03553% of premium | 0.00183% of value |
| SEBI turnover fee | ₹10 per crore | ₹10 per crore |
| STT | 0.15% of premium, sell side | 0.05% of value, sell side |
| Stamp duty | 0.003%, buy side | 0.002%, buy side |
| GST | 18% of brokerage + exchange charge + SEBI fee | same |
| Exercise STT | 0.15% of intrinsic value, long ITM option held to expiry | n/a |
| Slippage | 1.5 × quoted half-spread per unit; half-spread ≈ 0.0058·(p/2.5)^0.909, at least half a tick | n/a |

These are the rates coded in `lib.fees` (late 2026, a ₹20 flat-fee broker). Check them against a current contract
note before relying on them, and change them in one place (`lib.py`): every backtest and paper book picks them up.

## What the numbers mean

- A one-lot index-option round trip costs about ₹64-68 in charges alone (F98); on a ₹100 option that is about ₹1
  per unit of move just to break even, before the spread.
- Across 34,391 simulated trades by 70 simple intraday rules, costs came to about ₹99 a trade (₹27 of quoted spread,
  ₹72 of charges) and no rule earned more than its costs (F98). Small, frequent option trades are mostly a cost
  problem.
- Stock options are wider than index options: live half-spreads of 0.4-0.55% of mid in calm sessions, more near
  expiry (F74, F80).

Not financial advice; your broker's charges may differ.
