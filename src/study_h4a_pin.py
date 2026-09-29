"""H4a: expiry-day pinning to the max-OI strike (design in RESEARCH.md, it8). EOD OI + official closes, 2016-2024."""
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
import bt, lib

ivd = pd.read_parquet(lib.ROOT / "data/processed/iv_daily.parquet")
rows = []
for sym in ("NIFTY", "BANKNIFTY"):
    fo = bt.fo()
    o = fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.date < lib.HOLDOUT)][["date", "expiry", "strike", "oi"]]
    oi = o.groupby(["date", "expiry", "strike"]).oi.sum().reset_index()
    S = bt.official_close().loc[sym]
    ses = bt.sessions(); ses = ses[(ses >= "2016-01-05") & (ses < lib.HOLDOUT)]
    prev = pd.Series(bt.sessions()[bt.sessions().searchsorted(ses) - 1], index=ses)
    exps = np.sort(o.expiry.unique())
    iv = ivd[ivd.symbol == sym].set_index("date").front_atm
    for t in ses:
        p = prev[t]
        E = exps[exps >= np.datetime64(t)][0]
        g = oi[(oi.date == p) & (oi.expiry == E)]
        if g.empty or p not in S.index or t not in S.index or pd.isna(iv.get(p)):
            continue
        K = g.loc[g.oi.idxmax(), "strike"]
        sd = iv[p] / np.sqrt(252) * S[p]
        rows.append({"symbol": sym, "t": t, "expiry_day": t == E, "dist0": abs(S[p] - K) / sd,
                     "dd": (abs(S[t] - K) - abs(S[p] - K)) / sd, "near": abs(S[t] - K) <= 0.25 * sd})
df = pd.DataFrame(rows)
for sym, g in df.groupby("symbol"):
    e, n = g[g.expiry_day], g[~g.expiry_day]
    t_stat = ttest_ind(e.dd, n.dd, equal_var=False).statistic
    yrs = g.groupby([g.t.dt.year, "expiry_day"]).dd.mean().unstack()
    print(f"{sym}: expiry days {len(e)}, placebo {len(n)} | mean dd expiry {e.dd.mean():+.3f} vs placebo {n.dd.mean():+.3f}"
          f" (Welch t {t_stat:.2f}) | P(settle within 0.25 sd of K*) {e.near.mean():.3f} vs {n.near.mean():.3f}"
          f" | years expiry<placebo: {(yrs[True] < yrs[False]).sum()}/{len(yrs)}")
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 99)]:
        es, ns = e[(e.dist0 >= lo) & (e.dist0 < hi)], n[(n.dist0 >= lo) & (n.dist0 < hi)]
        print(f"   start {lo}-{hi} sd from K*: expiry n={len(es):4d} dd {es.dd.mean():+.3f} | placebo n={len(ns):5d} dd {ns.dd.mean():+.3f}")
