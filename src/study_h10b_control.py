"""H10b control: is the volume signal just cycle position / weekend? Within-stratum Spearman and OLS with dummies."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import bt, lib, strat_baselines as sb
from strat_h4gh import with_n

if __name__ == "__main__":
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet")[["date", "symbol", "expiry", "F"]]
    ses = bt.sessions(); nxt = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY"):
        fo = bt.fo()
        o = fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.expiry > fo.date)][["date", "expiry", "strike", "opt", "contracts"]]
        o = o[o.expiry == o.groupby("date").expiry.transform("min")].merge(atm[atm.symbol == sym], on=["date", "expiry"])
        o = o[((o.opt == "CE") & (o.strike > o.F)) | ((o.opt == "PE") & (o.strike < o.F))]
        tot = o.groupby("date").contracts.sum()
        vr = np.log(tot / tot.shift(1).rolling(20, min_periods=10).median())
        s = with_n(sym); s = s[s.date.isin(nxt.index)].copy(); s["exit"] = s.date.map(nxt)
        s = s[s.exit < lib.HOLDOUT].reset_index(drop=True)
        _, _, tr = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, -1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        s["pnl"], s["vr"] = tr.reindex(range(len(s))).values, vr.reindex(s.date).values
        s["wk"] = ((s.exit - s.date).dt.days > 1).astype(int)
        d = s.dropna(subset=["pnl", "vr"]); d = d[d.n <= 6]
        print(f"\n{sym}: within-stratum Spearman(vr, next-night short P&L)")
        rows = []
        for (n, wk), g in d.groupby(["n", "wk"]):
            if len(g) >= 40:
                r, _ = spearmanr(g.vr, g.pnl); rows.append((n, wk, len(g), r, r * np.sqrt(len(g) - 1)))
        R = pd.DataFrame(rows, columns=["n", "weekend", "count", "rho", "t"]); print(R.round(3).to_string(index=False))
        w = R["count"] / R["count"].sum()
        print(f"   count-weighted mean rho {np.sum(w * R.rho):.3f}; strata with rho>0: {int((R.rho > 0).sum())}/{len(R)}")
        X = pd.get_dummies(d.n.astype(int), prefix="n", drop_first=True).astype(float).assign(wk=d.wk, vr=d.vr)
        X.insert(0, "const", 1.0)
        b, *_ = np.linalg.lstsq(X.to_numpy(), d.pnl.to_numpy(), rcond=None)
        e = d.pnl.to_numpy() - X.to_numpy() @ b
        cov = np.linalg.inv(X.T @ X) * (e @ e / (len(e) - X.shape[1]))
        print(f"   OLS pnl ~ n dummies + weekend + vr: vr coef ₹{b[-1]:,.0f} per unit vr, t {b[-1] / np.sqrt(cov[-1, -1]):.2f}")
