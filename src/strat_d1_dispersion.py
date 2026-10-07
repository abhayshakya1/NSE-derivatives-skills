"""D1 (registered it65, owner's pick from IDEAS-2 (b)): vega-neutral "reverse dispersion". Each S1 monthly cycle, short ATM
straddles on every eligible top-50 NSE F&O stock (both legs traded at t0, equal premium, BOOK/2 per cycle) and long the
NIFTY ATM straddle of the same monthly expiry sized to zero net vega (ATM straddle vega ~ premium / IV). Expiries
2006-2024 (fo_stock_pre + fo_stock, fo_index_pre + fo_index). Costs: fees + 1.5%/side on stock legs, lib.slippage on the
NIFTY legs. Returns on the stock premium. 2 trials (1x, 2x slippage)."""
import numpy as np, pandas as pd
import lib
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, MIN_NAMES, TOP, atm, backtest, cycles, load

HALF = BOOK / 2
START, SEAM = pd.Timestamp("2006-01-01"), pd.Timestamp("2016-01-01")


def nifty(stock_expiries):
    """NIFTY futures/options whose expiry label is within 3 days of a stock monthly expiry (the monthly contract, incl.
    holiday-shifted labels), relabelled to that expiry; weeklies (>= 7 days away) are dropped."""
    d = pd.concat([pd.read_parquet(lib.ROOT / f"data/processed/{f}.parquet") for f in ("fo_index_pre", "fo_index")],
                  ignore_index=True)
    d = d[(d.symbol == "NIFTY") & (d.date < lib.HOLDOUT)]
    lab = pd.DataFrame({"x": np.sort(d.expiry.unique()).astype("datetime64[ns]")})
    E = pd.DataFrame({"E": np.sort(np.asarray(stock_expiries)).astype("datetime64[ns]")})
    m = pd.merge_asof(lab, E, left_on="x", right_on="E", direction="nearest")
    m = m[(m.x - m.E).abs() <= pd.Timedelta(days=3)]
    d = d[d.expiry.isin(m.x)].copy()
    d["expiry"] = d.expiry.map(dict(zip(m.x, m.E)))
    return d[(d.inst == "FUT") & (d.close > 0)], d[d.inst == "OPT"]


def picks(fut, opt, nfut, nopt):
    rows, info, skipped = [], [], 0
    for prev2, prev, E, t0, t1, tx in cycles(opt):
        if E < START:
            continue
        liq = opt[(opt.date > prev2) & (opt.date <= prev)].groupby("symbol").contracts.sum().nlargest(TOP).index
        c, n = atm(fut, opt, t0, E, liq), atm(nfut, nopt, t0, E)
        c = None if c is None else c.dropna(subset=["iv"])
        if c is None or len(c) < MIN_NAMES or n is None or len(n) != 1 or not np.isfinite(n.iv.iloc[0]):
            skipped += 1
            continue
        n = n.iloc[0]
        q = -HALF / len(c) / (c.ce + c.pe)                     # short every name, equal premium
        qi = (q.abs() * (c.ce + c.pe) / c.iv).sum() / ((n.ce + n.pe) / n.iv)  # long NIFTY, zero net vega
        rows += [dict(side="stock", symbol=s, expiry=E, strike=r.strike, opt=o, qty=q[s], F=r.F, t0=t0, t1=t1, tx=tx,
                      idx=False) for s, r in c.iterrows() for o in ("CE", "PE")]
        rows += [dict(side="index", symbol="NIFTY", expiry=E, strike=n.strike, opt=o, qty=qi, F=n.F, t0=t0, t1=t1, tx=tx,
                      idx=True) for o in ("CE", "PE")]
        info.append(dict(E=E, names=len(c), iv_stock=c.iv.mean(), iv_nifty=n.iv, hedge=qi * (n.ce + n.pe) / HALF))
    return pd.DataFrame(rows), pd.DataFrame(info).set_index("E"), skipped


def on_days(d, ses):
    return (d / HALF).reindex(ses[(ses >= d.index.min()) & (ses <= d.index.max())], fill_value=0.0)


if __name__ == "__main__":
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    nfut, nopt = nifty(opt.expiry.unique())
    P, info, skipped = picks(fut, opt, nfut, nopt)
    allopt = pd.concat([opt, nopt], ignore_index=True)
    ses = pd.DatetimeIndex(np.sort(allopt.date.unique()))
    print(f"cycles {info.index.size} ({info.index.min().date()} -> {info.index.max().date()}), skipped {skipped}; by year:")
    print(info.groupby(info.index.year).mean().round(3).T.to_string())
    pre, post = P[P.expiry < SEAM], P[P.expiry >= SEAM]
    R = {}
    for name, mult in (("D1_rev", 1), ("D1_rev_slip2x", 2)):
        (dp, tp, gp, cp, _), (dq, tq, gq, cq, _) = backtest(pre, allopt, mult), backtest(post, allopt, mult)
        d, t = dp.add(dq, fill_value=0.0), pd.concat([tp, tq])
        log_trial(name, d / HALF, t, f"D1 vega-neutral short stock basket / long NIFTY straddle 2006-24; slip x{mult}",
                  sessions=ses)
        R[name] = dict(full=on_days(d, ses), pre=on_days(dp, ses), post=on_days(dq, ses), t=t,
                       cost_share=(cp + cq) / abs(gp + gq))
    b, b2 = R["D1_rev"], R["D1_rev_slip2x"]
    full = b["full"]
    yrs = full.groupby(full.index.year).sum().loc[2006:2024]
    print("net return on stock premium by year:", yrs.round(3).to_dict())
    side = b["t"].groupby(level="side").sum() / HALF
    by_side = b["t"].groupby([b["t"].index.get_level_values("expiry").year, b["t"].index.get_level_values("side")]).sum()
    print("P&L by leg (on premium, total):", side.round(2).to_dict())
    print("P&L by leg and year:\n", (by_side.unstack() / HALF).round(2).T.to_string())
    cyc = b["t"].groupby(level="expiry").sum() / HALF
    print("worst 6 cycles:", {str(k.date()): round(v, 3) for k, v in cyc.nsmallest(6).items()})
    sh, sh2, sh_pre, sh_post = (lib.sharpe(x) for x in (full, b2["full"], b["pre"], b["post"]))
    pos = int((yrs > 0).sum())
    print(f"D1_rev 2006-24: Sharpe {sh:.2f} (2x {sh2:.2f}), halves 2006-15 {sh_pre:.2f} / 2016-24 {sh_post:.2f}, years + "
          f"{pos}/{len(yrs)}, cost share {b['cost_share']:.2f}, max DD on premium {lib.summarize(full, 1.0)['max_dd']:.2f}")
    ok = sh >= 0.7 and pos >= 0.7 * len(yrs) and b["cost_share"] < 0.5 and sh2 >= 0.4 and min(sh_pre, sh_post) >= 0.3
    print("D1 registered bar:", "PASS" if ok else "FAIL")
