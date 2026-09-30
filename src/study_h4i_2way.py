"""H4i part 2: one-session LONG straddle P&L by sessions-to-expiry (n) x weekend gap, 2016-2024 (diagnostic)."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb
from strat_h4gh import with_n, ses

t_ = lambda x: x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan
if __name__ == "__main__":
    nxt1 = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY"):
        s = with_n(sym)
        s = s[s.date.isin(nxt1.index)].copy()
        s["exit"] = s.date.map(nxt1)
        s = s[(s.exit < lib.HOLDOUT) & (s.n <= 6)].reset_index(drop=True)
        _, _, tr = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, 1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        s["pnl"] = tr.reindex(range(len(s))).values
        s["wkend"] = np.where((s.exit - s.date).dt.days > 1, "weekend", "weekday")
        tab = s.groupby(["n", "wkend"]).pnl.agg(n_tr="size", mean="mean", t=t_).round(1).unstack("wkend")
        print(f"\n{sym}: one-session LONG ATM straddle (net ₹/trade), by n and whether the night is a weekend/holiday")
        print(tab.to_string())
        w = s.groupby("wkend").pnl.agg(n_tr="size", mean="mean", t=t_).round(1)
        print("all n:", w.to_dict("index"))
