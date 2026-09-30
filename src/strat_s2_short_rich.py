"""S2 (registered it41, post-hoc from F42): short ATM straddles on the IV-rich quintile (Q1 of log(HV/IV)) of the top-50
liquid NSE F&O stocks, S1 mechanics. Robustness checks: 2x slippage, next-session entry, vs shorting every eligible name."""
import pandas as pd
import bt, lib
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, backtest, hv, load, select

HALF = BOOK / 2  # premium deployed per cycle by one side


def sessions_of(d):
    days = bt.sessions()[(bt.sessions() >= d.index.min()) & (bt.sessions() <= d.index.max())]
    return d.reindex(days, fill_value=0.0)


if __name__ == "__main__":
    fut, opt = load()
    P, _ = select(fut, opt, hv(fut), spec=(("short", (0,), -1), ("all", (0, 1, 2, 3, 4), -1)))
    Q1, ALL = P[P.side == "short"], P[P.side == "all"]
    d, t, gross, costs, _ = backtest(Q1, opt)  # base = S1_short_Q1, already logged in F42
    r = sessions_of(d / HALF)
    halves = {h: lib.sharpe(r[(r.index.year >= a) & (r.index.year <= b)]) for h, (a, b) in
              {"2017-20": (2017, 2020), "2021-24": (2021, 2024)}.items()}
    rows, trades = [], {}
    for name, sel, mult, lag in (("S2_slip2x", Q1, 2, False), ("S2_lag1", Q1, 1, True), ("S2_all", ALL, 1, False)):
        dd, tt, g_, c_, st = backtest(sel, opt, mult, lag)
        res = log_trial(name, dd / HALF, tt, f"S2 short stock straddles; slip x{mult}, lag {lag}")
        yrs = {y: v for y, v in res["by_year"].items() if 2017 <= y <= 2024}
        rows.append(dict(variant=name, sharpe=res["sharpe"], yrs_pos=f"{sum(v > 0 for v in yrs.values())}/{len(yrs)}",
                         cost_share=c_ / abs(g_), max_dd_on_premium=res["max_dd"], dsr=res["dsr"], at_settle=st))
        trades[name] = tt
    print(pd.DataFrame(rows).set_index("variant").round(3).to_string())
    per_cycle = pd.DataFrame({"q1": t.groupby(level="expiry").sum() / HALF,
                              "all": trades["S2_all"].groupby(level="expiry").sum() / HALF})
    by_year = per_cycle.groupby(per_cycle.index.year).mean().loc[2017:2024]
    beats = int((by_year.q1 > by_year["all"]).sum())
    print("mean net return per cycle on premium, by year (Q1 vs all eligible):\n", by_year.round(3).T.to_string())
    print("halves (base):", {k: round(v, 2) for k, v in halves.items()}, "| Q1 beats all in", beats, "/ 8 years")
    notional = Q1.drop_duplicates(["expiry", "symbol"]).assign(n=lambda x: x.qty.abs() * x.F).groupby("expiry").n.sum()
    m = lib.summarize(sessions_of(d), 0.25 * notional.mean())
    print(f"on margin capital (25% of mean short notional ₹{notional.mean() / 1e7:.2f} Cr): ann {m['ann_ret']:.1%}, "
          f"maxDD {m['max_dd']:.1%}, worst day {m['worst_day']:.1%}")
    names = t.groupby(level="symbol").sum()
    print(f"top-3 names' share of net P&L: {names.nlargest(3).sum() / t.sum():.1%} {names.nlargest(3).round(-3).to_dict()}")
    print("worst 5 cycles (net, on premium):", (t.groupby(level="expiry").sum() / HALF).nsmallest(5).round(3).to_dict())
    R = pd.DataFrame(rows).set_index("variant")
    ok = (R.sharpe["S2_slip2x"] >= 0.7 and R.sharpe["S2_lag1"] >= 0.7 and min(halves.values()) >= 0.5 and beats >= 6)
    print("S2 registered bar:", "PASS" if ok else "FAIL")
