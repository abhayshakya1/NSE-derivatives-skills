"""S3 (registered it56) feasibility check -> F53. The registered test (short Q1 of slope = log(IV_E2 / IV_E) with S2
mechanics, both next-month ATM legs traded at entry, >= 25 names) selects nothing: next-month stock options barely trade
on the first session of the cycle. This prints, per cycle, how many of the top-50 names have a usable next-month (E2)
price at entry t0. No returns are computed; no trial is logged."""
import numpy as np, pandas as pd
from strat_s1_xsvol import TOP, atm, cycles, load

if __name__ == "__main__":
    fut, opt = load()
    exps = pd.DatetimeIndex(np.sort(opt.expiry.unique()))
    rows = []
    for prev2, prev, E, t0, _, _ in cycles(opt):
        later = exps[exps > E]
        if not len(later):
            continue
        E2 = later[0]
        liq = opt[(opt.date > prev2) & (opt.date <= prev)].groupby("symbol").contracts.sum().nlargest(TOP).index
        c1 = atm(fut, opt, t0, E, liq)
        F2 = fut[(fut.date == t0) & (fut.expiry == E2)].set_index("symbol").close
        o2 = opt[(opt.date == t0) & (opt.expiry == E2) & opt.symbol.isin(liq) & opt.symbol.isin(F2.index)].copy()
        one = both = near = 0
        if len(o2):
            o2["F"] = o2.symbol.map(F2).to_numpy()
            k = o2.loc[(o2.strike - o2.F).abs().groupby(o2.symbol).idxmin(), ["symbol", "strike"]]
            a = o2.merge(k, on=["symbol", "strike"])
            t = a[a.contracts > 0].groupby("symbol").opt.nunique()
            one, both = int((t >= 1).sum()), int((t == 2).sum())
            near = o2[(o2.contracts > 0) & ((o2.strike / o2.F - 1).abs() <= 0.05)].symbol.nunique()
        rows.append(dict(t0=t0, front_ok=0 if c1 is None else len(c1), e2_any=o2[o2.contracts > 0].symbol.nunique(),
                         e2_atm_one_leg=one, e2_atm_both=both, e2_traded_within5pct=near))
    d = pd.DataFrame(rows)
    print(d.drop(columns="t0").describe().round(1).to_string())
    print(d.groupby(d.t0.dt.year).mean(numeric_only=True).round(1).to_string())
