"""S2R (follow-up of F59; analysis, no trials): does S2's per-cycle premium track option-market activity? OLS
(Newey-West 3) of S2's per-cycle net return on premium 2006-24 on the universe window's log option/futures contract ratio
across all F&O stocks (lot-size invariant) and the eligible names' mean ATM IV at t0; without and with a linear trend."""
import numpy as np, pandas as pd
import lib
from strat_s1_xsvol import BOOK, backtest, cycles, hv, load, select

if __name__ == "__main__":
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    P, info = P[P.expiry >= "2006-01-01"], info[info.cycle >= "2006-01-01"]
    y = backtest(P, opt)[1].groupby(level="expiry").sum() / (BOOK / 2)
    oc, fc = opt.groupby("date").contracts.sum(), fut.groupby("date").contracts.sum()
    win = lambda s, a, b: s[(s.index > a) & (s.index <= b)].sum()
    x1 = pd.Series({E: np.log(win(oc, a, b) / win(fc, a, b)) for a, b, E, *_ in cycles(opt)})
    D = pd.DataFrame({"y": y, "x1": x1, "x2": info.groupby("cycle").iv.mean()}).dropna()
    D["trend"] = (D.index - D.index[0]).days / 365.25
    print(f"{len(D)} cycles {D.index.min().date()} -> {D.index.max().date()}")
    print("by year (mean): ", D.groupby(D.index.year)[["y", "x1", "x2"]].mean().round(2).T.to_string())
    for xs in (["x1"], ["x1", "x2"], ["x1", "x2", "trend"], ["trend"]):
        b, t, r2 = lib.ols_nw(D.y.to_numpy(), D[xs].to_numpy(), 3)
        print(f"y ~ {' + '.join(xs):18s}", {k: f"{bb:+.3f} (t {tt:.2f})" for k, bb, tt in zip(["const"] + xs, b, t)},
              f"R2 {r2:.3f}")
