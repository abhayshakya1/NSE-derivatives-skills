"""S1 (registered it40): cross-section of NSE stock straddles sorted on s = log(HV/IV) (Goyal & Saretto 2009).
Monthly cycles: enter at the close of the first session after the previous monthly expiry, exit at the close of the
session before expiry (stock options settle physically). Long ATM straddles in the top quintile of s (IV cheap vs HV),
short in the bottom quintile (IV rich). Research period only (expiries < 2025-01-01)."""
import numpy as np, pandas as pd
import lib
from ml_m1 import log_trial

BOOK = 2e6    # gross premium deployed per cycle (half long, half short); returns are on premium deployed
SLIP = 0.015  # pre-registered stock-option slippage: 1.5% of premium per leg per side, tick/2 floor
TOP, MIN_NAMES = 50, 25
KEY = ["symbol", "expiry", "strike", "opt"]


def load(cut=lib.HOLDOUT, files=("fo_stock",)):
    """Stock futures (close > 0) and options. cut=None is for the live paper trader only; research stays pre-holdout.
    files: data/processed parquet names, concatenated (S2P adds the 2005-15 "fo_stock_pre")."""
    parts = [pd.read_parquet(lib.ROOT / f"data/processed/{f}.parquet") for f in files]
    d = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    # a holiday can move an expiry after listing (Jun 2023: 29th -> 28th), so one contract month carries two expiry
    # labels; relabel every row with the month's real expiry = the one that is also a trading session (months whose
    # expiry is still ahead keep their label)
    ses = set(d.date.unique())
    real = pd.Series(sorted(e for e in d.expiry.unique() if e in ses))
    canon = pd.to_datetime(d.expiry.dt.to_period("M").map(dict(zip(real.dt.to_period("M"), real))))
    d["expiry"] = canon.fillna(d.expiry)
    if cut is not None:
        d = d[(d.date < cut) & (d.expiry < cut)]
    return d[(d.inst == "FUT") & (d.close > 0)], d[d.inst == "OPT"]


def hv(fut):
    """Annualized std of the 252 prior daily same-contract front-futures log returns (>= 200 obs); rows = sessions."""
    return front_returns(fut).rolling(252, min_periods=200).std() * np.sqrt(252)


def front_returns(fut):
    """Daily same-contract front-futures log returns (date x symbol); |r| >= 25% dropped as corporate actions."""
    f = fut[["date", "symbol", "expiry", "close"]]
    front = f[f.expiry > f.date].sort_values("expiry").groupby(["symbol", "date"], as_index=False).first()
    ses = pd.DatetimeIndex(np.sort(f.date.unique()))
    front["nxt"] = front.date.map(pd.Series(ses[1:], index=ses[:-1]))
    m = front.merge(f.rename(columns={"date": "nxt", "close": "c1"}), on=["symbol", "expiry", "nxt"])
    m["r"] = np.log(m.c1 / m.close)
    return m[m.r.abs() < 0.25].pivot(index="nxt", columns="symbol", values="r")


def cycles(opt, exit_k=1):
    """(prev2, prev, E, entry t0, next session t1, exit = k-th session before expiry E)."""
    exps = pd.DatetimeIndex(np.sort(opt.expiry.unique()))
    ses = pd.DatetimeIndex(np.sort(opt.date.unique()))
    for prev2, prev, E in zip(exps[:-2], exps[1:-1], exps[2:]):
        inside = ses[(ses > prev) & (ses < E)]
        if len(inside) >= 4 + exit_k:
            yield prev2, prev, E, inside[0], inside[1], inside[-exit_k]


def atm(fut, opt, t0, E, syms=None):
    """ATM straddle of expiry E at t0 (strike nearest the same-expiry futures close, both legs traded), one row per
    symbol: strike, F, ce, pe and the mean Black-76 IV of the two legs. None if no option rows."""
    F = fut[(fut.date == t0) & (fut.expiry == E)].set_index("symbol").close
    o = opt[(opt.date == t0) & (opt.expiry == E) & opt.symbol.isin(F.index)]
    if syms is not None:
        o = o[o.symbol.isin(syms)]
    if o.empty:
        return None
    o = o.copy()
    o["F"] = o.symbol.map(F).to_numpy()
    k = o.loc[(o.strike - o.F).abs().groupby(o.symbol).idxmin(), ["symbol", "strike"]]
    w = o.merge(k, on=["symbol", "strike"]).pivot_table(index=["symbol", "strike", "F"], columns="opt",
                                                       values=["close", "contracts"]).dropna()
    w = w[(w["contracts"]["CE"] > 0) & (w["contracts"]["PE"] > 0)]
    c = pd.DataFrame({"ce": w["close"]["CE"], "pe": w["close"]["PE"]}).reset_index().set_index("symbol")
    T = float(lib.tau(t0, E)[0])
    c["iv"] = (lib.implied_vol(c.ce, c.F, c.strike, T, True) + lib.implied_vol(c.pe, c.F, c.strike, T, False)) / 2
    return c


def select(fut, opt, H, spec=(("long", (4,), 1), ("short", (0,), -1)), top=TOP, exit_k=1, sizing="premium",
           score=lambda c: np.log(c.hv / c.iv)):
    """Straddle legs per cycle: spec = (side, quintiles of s, sign) among the `top` liquid names whose ATM legs both
    traded at t0; each side deploys BOOK/2 of premium, split equally by premium (default) or by notional (S2b).
    s = score(c) with H.loc[t0] in column `hv`: log(HV/IV) by default; S4 passes its own per-t0 panel and score."""
    picks, info = [], []
    for prev2, prev, E, t0, t1, tx in cycles(opt, exit_k):
        if t0 not in H.index:
            continue
        liq = opt[(opt.date > prev2) & (opt.date <= prev)].groupby("symbol").contracts.sum().nlargest(top).index
        c = atm(fut, opt, t0, E, liq)
        if c is None:
            continue
        c["hv"] = H.loc[t0].reindex(c.index).to_numpy()
        c["s"] = score(c)
        c = c.dropna(subset=["s"])
        if len(c) < MIN_NAMES:
            continue
        c["q"] = pd.qcut(c.s, 5, labels=False)
        info.append(c.assign(cycle=E))
        for side, qs, sign in spec:
            g = c[c.q.isin(qs)]
            k = BOOK / 2 / ((g.ce + g.pe) / g.F).sum()  # notional sizing: qty = k / F, same total premium per side
            for sym, r in g.iterrows():
                qty = sign * (BOOK / 2 / len(g) / (r.ce + r.pe) if sizing == "premium" else k / r.F)
                picks += [dict(side=side, symbol=sym, expiry=E, strike=r.strike, opt=o_, qty=qty, F=r.F, t0=t0, t1=t1, tx=tx)
                          for o_ in ("CE", "PE")]
    P = pd.DataFrame(picks)
    assert (P.expiry < lib.HOLDOUT).all()
    return P, pd.concat(info)


def backtest(P, opt, slip_mult=1.0, lag=False):
    """Daily MTM P&L per leg on bhavcopy closes; untraded entry (lag or wing) / exit legs are marked at NSE settle if > 0.
    Legs with wing=True (R1 iron-fly wings) pay the wider far-OTM slippage; idx=True (D1 index legs) the calibrated
    index-option slippage."""
    ses = pd.DatetimeIndex(np.sort(opt.date.unique()))
    sub = opt[opt.symbol.isin(P.symbol.unique()) & opt.expiry.isin(P.expiry.unique())].set_index(KEY + ["date"]).sort_index()
    sub = sub[~sub.index.duplicated()]
    daily, trades, gross, costs, at_settle = [], [], 0.0, 0.0, 0
    for r in P.itertuples():
        start = r.t1 if lag else r.t0
        g = sub.loc[(r.symbol, r.expiry, r.strike, r.opt)].reindex(ses[(ses >= start) & (ses <= r.tx)]).ffill()
        mark = g.close.copy()
        wing = bool(getattr(r, "wing", False))
        sl = slip_wing if wing else lib.slippage if bool(getattr(r, "idx", False)) else slip  # D1: NIFTY legs
        for i in ([0, -1] if lag or wing else [-1]):
            if g.contracts.iloc[i] == 0 and g.settle.iloc[i] > 0:
                mark.iloc[i] = g.settle.iloc[i]; at_settle += 1
        pnl = r.qty * mark.diff().fillna(0.0)
        c0 = float(lib.fees(mark.iloc[0], r.qty) + sl(mark.iloc[0], slip_mult) * abs(r.qty))
        c1 = float(lib.fees(mark.iloc[-1], -r.qty) + sl(mark.iloc[-1], slip_mult) * abs(r.qty))
        gross += pnl.sum(); costs += c0 + c1
        pnl.iloc[0] -= c0; pnl.iloc[-1] -= c1
        daily.append(pnl); trades.append((r.expiry, r.symbol, r.side, pnl.sum()))
    t = pd.DataFrame(trades, columns=["expiry", "symbol", "side", "pnl"]).groupby(["expiry", "symbol", "side"]).pnl.sum()
    return pd.concat(daily).groupby(level=0).sum(), t, gross, costs, at_settle / len(P)


def slip(px, mult):
    return np.maximum(lib.TICK / 2, SLIP * mult * np.asarray(px, float))


def slip_wing(px, mult):  # R1: far-OTM stock options are wide -> max(₹0.10, 5% of premium) per side
    return mult * np.maximum(0.10, 0.05 * np.asarray(px, float))


if __name__ == "__main__":
    fut, opt = load()
    H = hv(fut)
    P, info = select(fut, opt, H)
    print(f"cycles {info.cycle.nunique()} ({info.cycle.min().date()} -> {info.cycle.max().date()}), eligible names/cycle "
          f"{info.groupby('cycle').size().mean():.1f}, straddles {len(P) // 2}")
    print(info.groupby("q")[["s", "iv", "hv"]].mean().round(3).to_string())
    rows = []
    for name, sel, mult, lag, book in (("S1_LS", P, 1, False, BOOK), ("S1_LS_slip2x", P, 2, False, BOOK),
                                       ("S1_LS_lag1", P, 1, True, BOOK), ("S1_long_Q5", P[P.side == "long"], 1, False, BOOK / 2),
                                       ("S1_short_Q1", P[P.side == "short"], 1, False, BOOK / 2)):
        d, t, gross, costs, st = backtest(sel, opt, mult, lag)
        res = log_trial(name, d / book, t, f"S1 stock straddles log(HV/IV) quintiles; slip {SLIP * mult:.3f}, lag {lag}")
        yrs = {y: v for y, v in res["by_year"].items() if 2017 <= y <= 2024}
        rows.append(dict(variant=name, sharpe=res["sharpe"], ann_on_premium=res["ann_ret"], max_dd=res["max_dd"],
                         yrs_pos=f"{sum(v > 0 for v in yrs.values())}/{len(yrs)}", straddles=len(t), hit=res["hit"],
                         gross=gross, costs=costs, cost_share=costs / abs(gross) if gross else np.nan, exit_at_settle=st,
                         dsr=res["dsr"], by_year=yrs))
    R = pd.DataFrame(rows).set_index("variant")
    print(R.drop(columns="by_year").round(3).to_string())
    for v in R.index:
        print(v, R.by_year[v])
    b = R.loc["S1_LS"]
    ok = (b.sharpe >= 0.7 and int(b.yrs_pos.split("/")[0]) >= 6 and b.cost_share < 0.5
          and R.sharpe["S1_LS_slip2x"] >= 0.4 and R.sharpe["S1_LS_lag1"] >= 0.4)
    print("S1 registered bar:", "PASS" if ok else "FAIL")
