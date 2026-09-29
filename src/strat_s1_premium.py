"""S1: where does the option premium live? Short single options at fixed delta, opened at each new front-expiry cycle
(first session whose front expiry differs from the previous session's), held to expiry. 1 lot, 2016-2024, EOD real prices."""
import sys
import numpy as np, pandas as pd
import bt, lib

CAPITAL, START = 5e5, "2016-01-01"
TARGETS = [("PE", 0.10), ("PE", 0.25), ("PE", 0.40), ("CE", 0.40), ("CE", 0.25), ("CE", 0.10)]


def picks(symbol):
    s = bt.surface()
    s = s[(s.symbol == symbol) & (s.date >= START)]
    s = s[s.expiry == s.groupby("date").expiry.transform("min")]
    front = s.groupby("date").expiry.first()
    s = s[s.date.isin(front[front != front.shift()].index) & (s.expiry < lib.HOLDOUT)]
    fo = bt.fo()
    px = fo[(fo.symbol == symbol) & (fo.inst == "OPT") & (fo.contracts > 0) & (fo.close >= 3 * lib.TICK)]
    out = []
    for opt, d in TARGETS:
        c = s.merge(px.loc[px.opt == opt, ["date", "expiry", "strike", "opt", "close"]], on=["date", "expiry", "strike"])
        c["dist"] = (c.call_delta - (d if opt == "CE" else 1 - d)).abs()  # put delta -d <-> call delta ~ 1-d
        c = c.loc[c.groupby("date").dist.idxmin()]
        out.append(c[c.dist < 0.05].assign(bucket=f"{opt}{int(d * 100):02d}"))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "NIFTY"
    lot = lib.LOT[symbol]
    p = picks(symbol)
    S = bt.official_close().reindex(pd.MultiIndex.from_arrays([np.full(len(p), symbol), p.expiry])).to_numpy()
    p["payoff"] = np.where(p.opt == "CE", np.maximum(S - p.strike, 0), np.maximum(p.strike - S, 0))
    p["gross_pts"] = p.close - p.payoff  # short-seller gross per unit
    rows = []
    for b, g in p.groupby("bucket", sort=False):
        legs = pd.DataFrame({"tid": range(len(g)), "symbol": symbol, "expiry": g.expiry.values, "strike": g.strike.values,
                             "opt": g.opt.values, "qty": -lot, "entry": g.date.values, "exit": g.expiry.values})
        res, daily, trades = bt.run(legs, f"S1_short_{b}_{symbol}", CAPITAL, notes=f"short 1 lot {b} at new cycle, hold to expiry")
        x = g.gross_pts
        rows.append({"bucket": b, "n": len(g), "prem": x.add(g.payoff).mean(), "payoff": g.payoff.mean(),
                     "capture": 1 - g.payoff.sum() / g.close.sum(), "gross_t": x.mean() / x.std() * np.sqrt(len(x)),
                     "net_sharpe": res["sharpe"], "net_ann": res["ann_ret"], "hit": res.get("hit"),
                     "worst_pts": x.min(), "cost_share": res["cost_share"],
                     "yrs_pos": sum(v > 0 for v in res["by_year"].values()) / len(res["by_year"])})
    print(symbol, "short single options held to expiry (points per unit; capture = share of premium kept)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
