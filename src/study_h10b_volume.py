"""H10b: does front-expiry OTM option VOLUME (retail demand proxy) predict the short-straddle premium? (registered it26)"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import bt, lib, strat_baselines as sb

if __name__ == "__main__":
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet")[["date", "symbol", "expiry", "F"]]
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY"):
        fo = bt.fo()
        o = fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.expiry > fo.date)][["date", "expiry", "strike", "opt", "contracts"]]
        o = o[o.expiry == o.groupby("date").expiry.transform("min")].merge(atm[atm.symbol == sym], on=["date", "expiry"])
        o = o[((o.opt == "CE") & (o.strike > o.F)) | ((o.opt == "PE") & (o.strike < o.F))]
        v = o.pivot_table(index="date", columns="opt", values="contracts", aggfunc="sum").fillna(0)
        tot = v.CE + v.PE
        vr = np.log(tot / tot.shift(1).rolling(20, min_periods=10).median())
        cp = np.log((v.CE + 1) / (v.PE + 1))
        s = sb.atm_straddles(sym)
        s = s[s.date.isin(nxt.index)].copy()
        s["exit"] = s.date.map(nxt)
        s = s[(s.exit < lib.HOLDOUT)].reset_index(drop=True)
        _, _, tr = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, -1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        s["pnl"] = tr.reindex(range(len(s))).values
        s["vr"], s["cp"] = vr.reindex(s.date).values, cp.reindex(s.date).values
        s["last"] = s.exit == s.expiry
        d = s.dropna(subset=["pnl", "vr"])
        days = ses[(ses >= d.date.min()) & (ses <= d.exit.max())]
        for tag, g in (("(a) every night", d), ("(b) expiry session", d[d["last"]])):
            r, _ = spearmanr(g.vr, g.pnl); rc, _ = spearmanr(g.cp, g.pnl)
            base = g.groupby("exit").pnl.sum().reindex(days, fill_value=0) / 5e5
            filt = g[g.vr > 0].groupby("exit").pnl.sum().reindex(days, fill_value=0) / 5e5
            print(f"{sym} {tag}: n {len(g)} | rho(vr) {r:.3f} (t {r * np.sqrt(len(g) - 1):.2f}) | rho(cp) {rc:.3f} | Sharpe all "
                  f"{lib.sharpe(base):.2f} -> short iff vr>0 {lib.sharpe(filt):.2f} ({int((g.vr > 0).sum())} trades)")
        q = pd.qcut(d.vr, 5, labels=[f"Q{i}" for i in range(1, 6)])
        print("   (a) mean short P&L by vr quintile:", d.groupby(q, observed=True).pnl.mean().round(0).to_dict())
