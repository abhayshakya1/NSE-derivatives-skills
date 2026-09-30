"""H10: does retail (Client) net option positioning predict the next night's short-straddle premium? (registered it25)"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import bt, lib, features, strat_baselines as sb

if __name__ == "__main__":
    po = pd.read_parquet(lib.ROOT / "data/processed/participant_oi.parquet")
    c = po[po.who == "Client"].set_index("date").sort_index()
    net = c.option_index_call_long + c.option_index_put_long - c.option_index_call_short - c.option_index_put_short
    lvl_z = ((net - net.rolling(250, min_periods=60).mean()) / net.rolling(250, min_periods=60).std()).shift(1)  # known at close t+1
    chg_z = (net.diff() / net.diff().rolling(250, min_periods=60).std()).shift(1)
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY"):
        s = sb.atm_straddles(sym)
        s = s[s.date.isin(nxt.index)].copy()
        s["exit"] = s.date.map(nxt)
        s = s[(s.exit < lib.HOLDOUT) & (s.date >= "2016-06-01")].reset_index(drop=True)
        _, daily, tr = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, -1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        s["pnl"] = tr.reindex(range(len(s))).values
        s["lvl_z"], s["chg_z"] = lvl_z.reindex(s.date).values, chg_z.reindex(s.date).values
        s["wkend"] = ((s.exit - s.date).dt.days > 1).astype(int)
        d = s.dropna(subset=["pnl", "lvl_z", "chg_z"])
        for col in ("lvl_z", "chg_z"):
            for tag, g in (("all nights", d), ("weekday nights", d[d.wkend == 0])):
                r, _ = spearmanr(g[col], g.pnl)
                print(f"{sym} {col} vs next-night short P&L ({tag}): rho {r:.3f} t {r * np.sqrt(len(g) - 1):.2f} n {len(g)}")
        q = pd.qcut(d.lvl_z, 5, labels=[f"Q{i}" for i in range(1, 6)])
        print(d.groupby(q, observed=True).pnl.agg(n="size", mean="mean").round(0).T.to_string())
        days = ses[(ses >= d.date.min()) & (ses <= d.exit.max())]
        base = d.groupby("exit").pnl.sum().reindex(days, fill_value=0) / 5e5
        filt = d[d.lvl_z > 0].groupby("exit").pnl.sum().reindex(days, fill_value=0) / 5e5
        print(f"{sym}: unfiltered short Sharpe {lib.sharpe(base):.2f} | short only when retail-level z>0: Sharpe {lib.sharpe(filt):.2f}"
              f" ({int((d.lvl_z > 0).sum())} of {len(d)} nights)\n")
