"""H2: are front ATM straddles mispriced into scheduled events? (design in RESEARCH.md, it14). B0 trades = straddle
bought at close of the session before, sold at the next close; event trades = those whose exit session is an event."""
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
import bt, lib, events, strat_baselines as sb

if __name__ == "__main__":
    ev = events.impact_sessions(bt.sessions())
    for symbol in ("NIFTY", "BANKNIFTY"):
        s = sb.atm_straddles(symbol)
        ses = bt.sessions()
        nxt = pd.Series(ses[1:], index=ses[:-1])
        s = s[s.date.isin(nxt.index)].reset_index(drop=True)
        s["exit"] = s.date.map(nxt)
        s = s[s.exit < lib.HOLDOUT].reset_index(drop=True)
        legs = sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, 1, lib.LOT[symbol], symbol)
        res, daily, trades = bt.run(legs, f"H2_diag_{symbol}", 5e5, log=False)  # diagnostic split of B0 long; not a trial
        s["pnl"] = trades.reindex(range(len(s))).values
        s = s.merge(ev, left_on="exit", right_on="session", how="left")
        S = bt.official_close().loc[symbol]
        s["abs_ret"] = np.abs(np.log(S.reindex(s.exit).values / S.reindex(s.date).values))
        base = s[s.kind.isna()].pnl.dropna()
        print(f"{symbol}: non-event long straddle mean ₹{base.mean():,.0f} (n {len(base)}, hit {np.mean(base > 0):.0%})")
        for kind, g in s.dropna(subset=["kind"]).groupby("kind"):
            x = g.pnl.dropna()
            t = ttest_ind(x, base, equal_var=False).statistic if len(x) > 2 else np.nan
            print(f"   {kind:8s} n={len(x):3d} long straddle mean ₹{x.mean():8,.0f} vs non-event (Welch t {t:5.2f}), hit {np.mean(x > 0):.0%},"
                  f" mean |r| {1e4 * g.abs_ret.mean():.0f} bp vs non-event {1e4 * s[s.kind.isna()].abs_ret.mean():.0f} bp")
