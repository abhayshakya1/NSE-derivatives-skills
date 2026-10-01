"""X1 (registered it53): cross-sectional 12-1 momentum in NSE stock futures. Each monthly cycle: long the top quintile,
short the bottom quintile (equal notional), entered at the close of the first session after the previous expiry, closed
at the close of the session before the next expiry. Research period only. Returns are per unit of one side's notional."""
import numpy as np, pandas as pd
import lib
from ml_m1 import log_trial
from strat_s1_xsvol import backtest, cycles, front_returns, hv, load, select


def cost_frac(px, mult):
    """Round-trip futures cost as a fraction of notional: fees both sides (₹10L notional) + slippage max(tick, 1 bp)/side."""
    q = 1e6 / px
    fees = (lib.fees(px, q, "FUT") + lib.fees(px, -q, "FUT")) / 1e6
    return mult * (fees + 2 * np.maximum(lib.TICK / px, 1e-4))


def book(fut, opt, R, mult=1.0):
    mom = R.shift(21).rolling(231, min_periods=200).sum()  # returns t-251 .. t-21 known at the close of t
    px = fut[fut.expiry > fut.date].sort_values("expiry").groupby(["date", "symbol"]).close.first()
    days, cyc = [], []
    for _, _, E, t0, _, tx in cycles(opt):
        if t0 not in mom.index:
            continue
        s = mom.loc[t0].dropna()
        if len(s) < 25:
            continue
        q = pd.qcut(s, 5, labels=False)
        L, S = s.index[q == 4], s.index[q == 0]
        hold = R.loc[(R.index > t0) & (R.index <= tx)]
        r_l, r_s = hold[L].fillna(0).mean(axis=1), hold[S].fillna(0).mean(axis=1)
        p0 = px.xs(t0, level="date")
        c = float(np.mean([cost_frac(float(p0.get(n, np.nan)), mult) for n in L.append(S) if np.isfinite(p0.get(n, np.nan))]))
        d = pd.DataFrame({"long": r_l, "short": -r_s})
        d["book"] = d.long + d.short
        d.loc[d.index[-1], "book"] -= 2 * c  # both sides' round trips, booked at the exit
        days.append(d)
        cyc.append(dict(expiry=E, n_long=len(L), n_short=len(S), long=r_l.sum(), short=-r_s.sum(), net=d.book.sum(), cost=2 * c))
    return pd.concat(days), pd.DataFrame(cyc).set_index("expiry")


if __name__ == "__main__":
    fut, opt = load()
    R = front_returns(fut)
    rows, keep = [], {}
    for name, mult in (("X1_mom", 1.0), ("X1_mom_cost2x", 2.0)):
        d, cy = book(fut, opt, R, mult)
        res = log_trial(name, d.book, cy.net, f"X1 12-1 momentum, stock futures, quintiles; costs x{mult}")
        yrs = {y: v for y, v in res["by_year"].items() if 2017 <= y <= 2024}
        gross = cy.long.sum() + cy.short.sum()
        rows.append(dict(variant=name, cycles=len(cy), names_per_side=cy.n_long.mean(), sharpe=res["sharpe"],
                         yrs_pos=f"{sum(v > 0 for v in yrs.values())}/{len(yrs)}", ann=res["ann_ret"], max_dd=res["max_dd"],
                         cost_share=cy.cost.sum() / abs(gross) if gross else np.nan, dsr=res["dsr"]))
        keep[name] = (d, cy, yrs)
    R_ = pd.DataFrame(rows).set_index("variant")
    print(R_.round(3).to_string())
    d, cy, yrs = keep["X1_mom"]
    print("by year (sum of daily book returns):", {y: round(v, 3) for y, v in yrs.items()})
    print(f"legs per cycle: long {cy.long.mean():+.2%}, short {cy.short.mean():+.2%}, cost {cy.cost.mean():.2%}")
    print("worst 5 cycles:", cy.net.nsmallest(5).round(3).to_dict())
    Ps, _ = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    s2 = backtest(Ps, opt)[0]
    both = pd.concat([d.book.rename("x1"), s2.rename("s2")], axis=1).fillna(0.0)
    print(f"daily correlation X1 vs S2: {both.corr().iloc[0, 1]:.2f}")
    b = R_.loc["X1_mom"]
    ok = b.sharpe >= 0.7 and int(b.yrs_pos.split("/")[0]) >= 6 and b.cost_share < 0.5 and R_.sharpe["X1_mom_cost2x"] >= 0.4
    print("X1 registered bar:", "PASS" if ok else "FAIL")
