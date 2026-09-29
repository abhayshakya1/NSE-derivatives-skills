"""H7: long options at fixed delta, held to expiry, decomposed into drift (delta-matched forward) and convexity
(everything else = vol/skew premium). Design in RESEARCH.md (it5)."""
import numpy as np, pandas as pd
import bt, lib, strat_s1_premium as s1

rows = []
for symbol in ("NIFTY", "BANKNIFTY"):
    p = s1.picks(symbol)
    S = bt.official_close().reindex(pd.MultiIndex.from_arrays([np.full(len(p), symbol), p.expiry])).to_numpy()
    call = (p.opt == "CE").to_numpy()
    delta = np.where(call, p.call_delta, p.call_delta - np.exp(-lib.R * p.tau))  # put delta = call delta - discount
    payoff = np.where(call, np.maximum(S - p.strike, 0), np.maximum(p.strike - S, 0))
    p = p.assign(gross=payoff - p.close, drift=delta * (S - p.F))
    p["conv"] = p.gross - p.drift
    for b, g in p.groupby("bucket", sort=False):
        t = lambda x: x.mean() / x.std() * np.sqrt(len(x))
        rows.append({"symbol": symbol, "bucket": b, "n": len(g), "prem": g.close.mean(), "gross": g.gross.mean(),
                     "gross_t": t(g.gross), "drift": g.drift.mean(), "drift_t": t(g.drift), "conv": g.conv.mean(),
                     "conv_t": t(g.conv), "conv_pct_prem": g.conv.sum() / g.close.sum()})
    ce40 = p[p.bucket == "CE40"]
    legs = pd.DataFrame({"tid": range(len(ce40)), "symbol": symbol, "expiry": ce40.expiry.values, "strike": ce40.strike.values,
                         "opt": "CE", "qty": lib.LOT[symbol], "entry": ce40.date.values, "exit": ce40.expiry.values})
    res, daily, trades = bt.run(legs, f"H7_long_CE40_{symbol}", 5e5, notes="long 40d call each new cycle, hold to expiry")
    bt.show(res)
print("LONG option per unit (index points): gross = drift (delta x forward move) + conv (vol/skew premium)")
print(pd.DataFrame(rows).round(3).to_string(index=False))
