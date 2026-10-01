"""E1 (registered it52): short ATM straddles from the close before a quarterly results date D to the close after it,
top-50 liquid NSE F&O stocks, research period only. Reports IV crush, seasons, worst events and correlation with S2."""
import numpy as np, pandas as pd
import lib
from ml_m1 import log_trial
from strat_s1_xsvol import TOP, backtest, hv, load, select

PREM, CAP = 1e5, 1e6  # equal premium per straddle; Sharpe is scale-free


def calendar_events():
    c = pd.read_parquet(lib.ROOT / "data/processed/results_calendar.parquet")
    c = c.assign(q=c.date.dt.year * 4 + (c.date.dt.month - 1) // 3).sort_values("date")
    return c.drop_duplicates(["symbol", "q"], keep="first")  # one results date per stock and quarter


def build(fut, opt, cal):
    ses = pd.DatetimeIndex(np.sort(opt.date.unique()))
    exps = pd.DatetimeIndex(np.sort(opt.expiry.unique()))
    liq_cache = {}

    def top(prev2, prev):
        if prev not in liq_cache:
            liq_cache[prev] = set(opt[(opt.date > prev2) & (opt.date <= prev)].groupby("symbol").contracts.sum().nlargest(TOP).index)
        return liq_cache[prev]

    rows = []
    for r in cal.itertuples():
        i0, j = ses.searchsorted(r.date) - 1, ses.searchsorted(r.date, side="right")
        if i0 < 0 or j >= len(ses):
            continue
        t0, tx = ses[i0], ses[j]
        done = exps[exps < t0]
        if len(done) < 2 or r.symbol not in top(done[-2], done[-1]):
            continue
        ahead = exps[exps > tx]
        if not len(ahead):
            continue
        E = ahead[0] if ((ses > tx) & (ses <= ahead[0])).sum() >= 3 else (ahead[1] if len(ahead) > 1 else None)
        if E is None or E >= lib.HOLDOUT:
            continue
        rows.append((r.symbol, r.date, t0, tx, E))
    ev = pd.DataFrame(rows, columns=["symbol", "D", "t0", "tx", "expiry"])
    key = ["date", "symbol", "expiry"]
    o = opt[opt.date.isin(ev.t0) | opt.date.isin(ev.tx)].set_index(key).sort_index()
    f = fut.set_index(key).close.sort_index()
    f = f[~f.index.duplicated()]
    legs, info = [], []
    for e in ev.itertuples():
        try:
            g, F0 = o.loc[(e.t0, e.symbol, e.expiry)], float(f.loc[(e.t0, e.symbol, e.expiry)])
        except KeyError:
            continue
        K = g.strike.iloc[(g.strike - F0).abs().argmin()]
        a = g[g.strike == K].set_index("opt")
        if not {"CE", "PE"} <= set(a.index) or (a.contracts.loc[["CE", "PE"]] <= 0).any():
            continue
        ce, pe = float(a.close["CE"]), float(a.close["PE"])
        qty = -PREM / (ce + pe)
        legs += [dict(side="short", symbol=e.symbol, expiry=e.expiry, strike=K, opt=x, qty=qty, F=F0, t0=e.t0, t1=e.tx, tx=e.tx)
                 for x in ("CE", "PE")]
        T0, T1 = float(lib.tau(e.t0, e.expiry)[0]), float(lib.tau(e.tx, e.expiry)[0])
        iv0 = (lib.implied_vol(ce, F0, K, T0, True) + lib.implied_vol(pe, F0, K, T0, False)) / 2
        try:
            b = o.loc[(e.tx, e.symbol, e.expiry)]
            b = b[b.strike == K].set_index("opt")
            F1 = float(f.loc[(e.tx, e.symbol, e.expiry)])
            iv1 = (lib.implied_vol(float(b.close["CE"]), F1, K, T1, True) + lib.implied_vol(float(b.close["PE"]), F1, K, T1, False)) / 2
            move = F1 / F0 - 1
        except KeyError:
            iv1, move = np.nan, np.nan
        info.append(dict(symbol=e.symbol, D=e.D, expiry=e.expiry, iv0=float(iv0), iv1=float(iv1), move=move))
    return pd.DataFrame(legs), pd.DataFrame(info)


if __name__ == "__main__":
    fut, opt = load()
    cal = calendar_events()
    P, info = build(fut, opt, cal)
    print(f"events traded {len(P) // 2} ({info.D.min().date()} -> {info.D.max().date()}); IV crush: mean ATM IV "
          f"{info.iv0.mean():.1%} at D-1 -> {info.iv1.mean():.1%} at D+1; median |move| {info.move.abs().median():.1%}", flush=True)
    rows, keep = [], {}
    for name, mult in (("E1_short", 1), ("E1_short_slip2x", 2)):
        d, t, gross, costs, st = backtest(P, opt, mult)
        res = log_trial(name, d / CAP, t, f"E1 earnings short straddles D-1 -> D+1; slip x{mult}")
        yrs = {y: v for y, v in res["by_year"].items() if 2017 <= y <= 2024}
        rows.append(dict(variant=name, events=len(t), sharpe=res["sharpe"], yrs_pos=f"{sum(v > 0 for v in yrs.values())}/{len(yrs)}",
                         mean_per_event_pct=float(t.mean() / PREM), hit=res["hit"], cost_share=costs / abs(gross), dsr=res["dsr"]))
        keep[name] = (d, t)
    R = pd.DataFrame(rows).set_index("variant")
    print(R.round(3).to_string())
    t = keep["E1_short"][1].reset_index()
    ev = info.assign(month=info.D.dt.month)
    season = {1: "Jan-Feb", 2: "Jan-Feb", 4: "Apr-May", 5: "Apr-May", 7: "Jul-Aug", 8: "Jul-Aug", 10: "Oct-Nov", 11: "Oct-Nov"}
    m = t.merge(ev[["symbol", "expiry", "month", "D"]], on=["symbol", "expiry"], how="left")
    m["season"] = m.month.map(season).fillna("other")
    print("net per event (% of premium) by season:", (m.groupby("season").pnl.mean() / PREM).round(3).to_dict(),
          "| counts:", m.season.value_counts().to_dict())
    print("worst 5 events:", [(r.symbol, str(r.D.date()), round(r.pnl / PREM, 2)) for r in m.nsmallest(5, "pnl").itertuples()])
    d_e1 = keep["E1_short"][0]
    Ps, _ = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    d_s2 = backtest(Ps, opt)[0]
    both = pd.concat([d_e1.rename("e1"), d_s2.rename("s2")], axis=1).fillna(0.0)
    print(f"daily P&L correlation E1 vs S2: {both.corr().iloc[0, 1]:.2f}")
    b = R.loc["E1_short"]
    ok = b.sharpe >= 0.7 and int(b.yrs_pos.split("/")[0]) >= 6 and b.cost_share < 0.5 and R.sharpe["E1_short_slip2x"] >= 0.4
    print("E1 registered bar:", "PASS" if ok else "FAIL")
