"""H4f: one-session short ATM straddle P&L by sessions-to-expiry at entry (design in RESEARCH.md, it22). Diagnostic."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb

if __name__ == "__main__":
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
        s = sb.atm_straddles(sym)
        s = s[s.date.isin(nxt.index)].reset_index(drop=True)
        s["exit"] = s.date.map(nxt)
        s = s[s.exit < lib.HOLDOUT].reset_index(drop=True)
        s["n"] = [int(((ses > d) & (ses <= e)).sum()) for d, e in zip(s.date, s.expiry)]
        _, _, tr = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, -1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        s["pnl"] = tr.reindex(range(len(s))).values
        g = s.dropna(subset=["pnl"]).groupby(s.n.clip(upper=6))
        out = g.pnl.agg(n="size", mean="mean", t=lambda x: x.mean() / x.std() * np.sqrt(len(x)), hit=lambda x: (x > 0).mean())
        rec = s[s.date >= "2021-01-01"].dropna(subset=["pnl"]).groupby(s.n.clip(upper=6)).pnl.agg(mean21="mean", t21=lambda x: x.mean() / x.std() * np.sqrt(len(x)))
        print(f"\n{sym} short straddle, one session, by sessions-to-expiry at entry (6 = 6+):")
        print(out.join(rec).round(2).to_string())
