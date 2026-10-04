"""S4 (registered it57): option momentum (Heston et al. 2023) — short the ATM straddles of the top-50 liquid NSE F&O
stocks whose straddles were the most profitable to sell over the previous 12 cycles (Q5 of m), S2 mechanics; plus a
Fama–MacBeth test of whether m adds to S2's s = log(HV/IV). Research period only."""
import sys
import numpy as np, pandas as pd
from ml_m1 import log_trial
from strat_s1_xsvol import backtest, cycles, hv, load, select
from strat_s2_short_rich import HALF


def fama_macbeth(df, y, xs, min_names=25):
    """Per-cycle OLS of y on xs (+ intercept); mean coefficient and its t across cycles."""
    b = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(g))] + [g[x] for x in xs]), g[y], rcond=None)[0][1:]
                  for _, g in df.groupby("expiry") if len(g) >= min_names])
    return pd.DataFrame({"coef": b.mean(0), "t": b.mean(0) / b.std(0, ddof=1) * np.sqrt(len(b))}, index=xs), len(b)


if __name__ == "__main__":
    fut, opt = load()
    # S2 eligible universe: every name's net short-straddle return on premium per cycle (+ S2's own Q1 picks)
    P2, info2 = select(fut, opt, hv(fut), spec=(("short", (0,), -1), ("all", (0, 1, 2, 3, 4), -1)))
    ALL = P2[P2.side == "all"]
    _, t_all, _, _, _ = backtest(ALL, opt)
    n = ALL.drop_duplicates(["expiry", "symbol"]).groupby("expiry").size()
    r = t_all.reset_index()
    r["ret"] = r.pnl / (HALF / r.expiry.map(n))
    R = r.pivot(index="expiry", columns="symbol", values="ret").sort_index()
    m = R.shift(1).rolling(12, min_periods=8).mean()  # formation = the 12 cycles before; rows = cycle expiry
    M = m.rename(index={E: t0 for _, _, E, t0, _, _ in cycles(opt)})  # rows = entry t0, as select() expects

    P, info = select(fut, opt, M, spec=(("short", (4,), -1),), score=lambda c: c.hv)
    standalone = None
    if "--no-trials" in sys.argv:  # diagnostics-only rerun: the 2 trials were logged by the first run (it57)
        d4 = backtest(P, opt)[0]
    else:
        rows, base = [], None
        for name, mult in (("S4_mom_short", 1), ("S4_mom_short_slip2x", 2)):
            d, t, gross, costs, _ = backtest(P, opt, mult)
            res = log_trial(name, d / HALF, t, f"S4 option momentum: short Q5 of past-12-cycle short-straddle return; slip x{mult}")
            yrs = {y: v for y, v in res["by_year"].items() if 2018 <= y <= 2024}
            rows.append(dict(variant=name, cycles=P.expiry.nunique(), sharpe=res["sharpe"], yrs_pos=sum(v > 0 for v in yrs.values()),
                             yrs=len(yrs), cost_share=costs / abs(gross), max_dd_on_premium=res["max_dd"], dsr=res["dsr"]))
            base = base or (d, res)
        T = pd.DataFrame(rows).set_index("variant")
        print(T.round(3).to_string())
        d4, res4 = base
        print("by year:", res4["by_year"], "| first cycle:", P.expiry.min().date())
        b = T.loc["S4_mom_short"]
        standalone = (b.sharpe >= 0.7 and b.yrs_pos >= 0.7 * b.yrs and b.cost_share < 0.5
                      and T.sharpe["S4_mom_short_slip2x"] >= 0.4)

    d2 = backtest(P2[P2.side == "short"], opt)[0]
    corr = pd.concat([d4.rename("s4"), d2.rename("s2")], axis=1).fillna(0.0).corr().iloc[0, 1]
    q4 = info[info.q == 4].reset_index()[["cycle", "symbol"]]
    q2 = info2[info2.q == 0].reset_index()[["cycle", "symbol"]].assign(in_s2=True)
    overlap = q4.merge(q2, on=["cycle", "symbol"], how="left").in_s2.notna().mean()

    f = (r[["expiry", "symbol", "ret"]]
         .merge(info2.reset_index()[["cycle", "symbol", "s"]].rename(columns={"cycle": "expiry", "s": "s2"}), on=["expiry", "symbol"])
         .merge(m.stack().rename("m").reset_index(), on=["expiry", "symbol"]))
    bad = ~np.isfinite(f[["ret", "s2", "m"]]).all(axis=1)
    print(f"non-finite name-cycles dropped: {int(bad.sum())} of {len(f)}")
    if bad.any():
        print(f[bad].head(5).to_string())
    f = f[~bad].copy()
    f["rk_s2"] = f.groupby("expiry").s2.rank(pct=True)
    f["rk_m"] = f.groupby("expiry").m.rank(pct=True)
    rho = f.groupby("expiry").apply(lambda g: g.s2.corr(g.m, method="spearman")).mean()
    fm_both, k = fama_macbeth(f, "ret", ["rk_s2", "rk_m"])
    fm_m, _ = fama_macbeth(f, "ret", ["rk_m"])
    print(f"Q5 overlap with S2's Q1: {overlap:.0%} | daily P&L corr with S2: {corr:.2f} | mean within-cycle Spearman(s2, m): {rho:.2f}")
    print(f"Fama–MacBeth over {k} cycles ({len(f)} name-cycles), y = net short-straddle return on premium:")
    print("  m only:\n", fm_m.round(4).to_string(), "\n  s2 + m:\n", fm_both.round(4).to_string())
    print("mean net short return by m quintile (all eligible):",
          f.groupby(pd.qcut(f.rk_m, 5, labels=False)).ret.mean().round(4).to_dict())

    adds = fm_both.coef["rk_m"] > 0 and fm_both.t["rk_m"] >= 2
    print("S4 standalone bar:", {None: "(first run)", True: "PASS", False: "FAIL"}[standalone],
          "| m adds to S2 (FM t >= 2):", "PASS" if adds else "FAIL")
