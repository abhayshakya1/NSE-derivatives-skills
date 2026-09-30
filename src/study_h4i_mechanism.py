"""H4i: is the early-cycle long edge (F26 H4h) a weekend effect? Split trades by calendar gap and expiry weekday."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb
from strat_h4gh import with_n, ses

t_ = lambda x: x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan
if __name__ == "__main__":
    nxt2 = pd.Series(ses[2:], index=ses[:-2])
    nxt1 = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY"):
        s = with_n(sym)
        h = s[s.n == 5].copy()
        h["exit"] = h.date.map(nxt2)
        h = h[(h.exit < lib.HOLDOUT) & (h.exit < h.expiry)].reset_index(drop=True)
        _, _, tr = bt.run(sb.legs_for(h[["date", "expiry", "strike"]], h.exit.values, 1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        h["pnl"] = tr.reindex(range(len(h))).values
        h["gap"] = np.where((h.exit - h.date).dt.days > 2, "spans weekend/holiday", "no gap")
        h["exp_wd"] = h.expiry.dt.day_name().str[:3]
        print(f"\n{sym} H4h long straddle n=5->3 (mean ₹/trade, t, n):")
        for key in ("gap", "exp_wd"):
            print(h.groupby(key).pnl.agg(n="size", mean="mean", t=t_, hit=lambda x: (x > 0).mean()).round(2).to_string())
        o = s[s.n == 4].copy()
        o["exit"] = o.date.map(nxt1)
        o = o[o.exit < lib.HOLDOUT].reset_index(drop=True)
        _, _, tr = bt.run(sb.legs_for(o[["date", "expiry", "strike"]], o.exit.values, 1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        o["pnl"] = tr.reindex(range(len(o))).values
        o["gap"] = np.where((o.exit - o.date).dt.days > 1, "spans weekend/holiday", "no gap")
        print(f"{sym} one-session LONG straddle at n=4, by gap:")
        print(o.groupby("gap").pnl.agg(n="size", mean="mean", t=t_).round(2).to_string())
