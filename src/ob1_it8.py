"""OB1 iteration 8, Stage A (registered b260b2f, 2026-12-15 17:43, before any run): do stocks keep moving in the
direction of the results-day reaction for the next ten sessions, in excess of NIFTY? Daily underlying returns only,
0 trials, 2016-2024 (the loader cuts everything at the holdout date). Reads files; cannot place an order.
  python ob1_it8.py run     the registered measurement and the descriptive lines -> runs/ob1/it8_stageA.parquet
  python ob1_it8.py demo    offline self-check"""
import sys

import numpy as np
import pandas as pd

import lib
from ob1_it6 import cmean

ZMIN, H, HS, WIN, MINOBS, TOP = 1.0, 10, (1, 3, 5, 10, 20), 60, 40, 50
OUT = lib.ROOT / "runs/ob1/it8_stageA.parquet"


def panels():
    """Daily log returns, session x symbol: raw (same-contract front futures) and in excess of NIFTY; the option rows."""
    from strat_s1_xsvol import front_returns, load
    fut, opt = load()
    R = front_returns(fut)
    idx = pd.read_parquet(lib.ROOT / "data/processed/index_daily.parquet")
    c = idx[idx.symbol == "NIFTY"].set_index("date").close.sort_index()
    grid = pd.DatetimeIndex(np.sort(fut.date.unique()))  # every F&O session, so NIFTY's return spans the same closes
    n = np.log(c.reindex(grid)).diff().reindex(R.index)
    return R, R.sub(n, axis=0), opt, int(n.isna().sum())


def top_by_options(opt, top=TOP):
    """E1's universe rule -> member(symbol, t0): among the `top` symbols with the most option contracts traded in the
    last completed expiry cycle before t0 (dates in (previous expiry, that expiry])."""
    exps = pd.DatetimeIndex(np.sort(opt.expiry.unique()))
    cyc = exps.searchsorted(opt.date.to_numpy(), side="left")
    vol = opt.contracts.groupby([cyc, opt.symbol.to_numpy()]).sum()
    tops = {c: set(g.droplevel(0).nlargest(top).index) for c, g in vol.groupby(level=0)}

    def member(sym, t0):
        e = exps.searchsorted(t0) - 1  # the last expiry strictly before t0
        return e >= 1 and sym in tops.get(e, ())
    return member


def win(v, lo, n):
    """Sum of the n returns v[lo:lo+n]; nan if the window leaves the panel or holds a missing day."""
    if lo < 0 or lo + n > len(v):
        return np.nan
    w = v[lo:lo + n]
    return np.nan if np.isnan(w).any() else float(w.sum())


def events(cal, R, X, member=None):
    """One row per results meeting of a stock in the universe at t0. t0 = last session before D, tx = first session after
    D; z = excess return over (t0, tx] / (sigma * sqrt(k)), sigma from the 60 sessions ending at t0; d{h} = excess return
    over the h sessions after tx."""
    ses, col, Xv, Rv = R.index, {s: i for i, s in enumerate(R.columns)}, X.to_numpy(), R.to_numpy()
    rows = []
    for r in cal.itertuples():
        c = col.get(r.symbol)
        i0, j = ses.searchsorted(r.date) - 1, ses.searchsorted(r.date, side="right")
        if c is None or i0 < WIN - 1 or j >= len(ses) or (member is not None and not member(r.symbol, ses[i0])):
            continue
        x, k = Xv[:, c], j - i0
        past = x[i0 - WIN + 1:i0 + 1]
        past = past[~np.isnan(past)]
        react = win(x, i0 + 1, k)
        row = dict(symbol=r.symbol, D=r.date, tx=ses[j], k=k, z=np.nan)
        if len(past) >= MINOBS and np.isfinite(react):
            row.update(z=react / (past.std(ddof=1) * np.sqrt(k)), react=react, pre=win(x, i0 - 9, 10), pre_raw=win(Rv[:, c], i0 - 9, 10),
                       raw10=win(Rv[:, c], j + 1, H), lag10=win(x, j + 2, H), **{f"d{h}": win(x, j + 1, h) for h in HS})
        rows.append(row)
    return pd.DataFrame(rows)


def line(label, g, col="d10", signed=True):
    g = g[g[col].notna()]
    n, m, se, t = cmean(np.sign(g.z) * g[col] if signed else g[col], g.tx.dt.to_period("M").astype(str))
    return f"{label:46s} n {n:5d}  mean {m * 100:+.3f}%  se {se * 100:.3f}%  t {t:+.2f}"


def run():
    from strat_e1_earnings import calendar_events
    R, X, opt, nmiss = panels()
    cal = calendar_events()
    cal = cal[cal.date < lib.HOLDOUT]
    E, A = events(cal, R, X, top_by_options(opt)), events(cal, R, X)
    E.assign(universe="top50").to_parquet(OUT)
    Z = E[E.z.notna()]
    S = Z[(Z.z.abs() >= ZMIN) & Z.d10.notna()]
    y = np.sign(S.z) * S.d10
    print(f"sessions {len(R)} ({R.index.min().date()} .. {R.index.max().date()}), of which without a NIFTY return: {nmiss}; stocks with futures {R.shape[1]}")
    print(f"results events of top-50 names: {len(E):,} ({E.D.min().date()} .. {E.D.max().date()}, {E.symbol.nunique()} names); with sigma and a complete reaction: "
          f"{len(Z):,}; |z| >= 1: {(Z.z.abs() >= ZMIN).sum():,} ({(Z.z.abs() >= ZMIN).mean():.1%}; up {(Z.z >= ZMIN).sum()}, down {(Z.z <= -ZMIN).sum()}); "
          f"with all ten sessions after: {len(S):,}; reaction windows of one session: {(Z.k == 1).mean():.1%}; median |reaction| {Z.react.abs().median():.2%}")
    n, m, se, t = cmean(y, S.tx.dt.to_period("M").astype(str))
    naive = y.std() / np.sqrt(n)
    print(f"\nPRIMARY  y = sign(z) x 10-session excess return after tx, |z| >= 1, clustered by month ({S.tx.dt.to_period('M').nunique()} months)")
    print(line("y, all signals", S))
    print(f"  spread of y {y.std():.2%}; naive se {naive:.3%}; clustered se {se:.3%}; design effect {(se / naive) ** 2:.2f}")
    up, dn = S[S.z > 0], S[S.z < 0]
    print(line("  UP signals", up))
    print(line("  DOWN signals", dn))
    yrs = y.groupby(S.tx.dt.year).agg(["size", "mean"])
    for k, v in yrs.iterrows():
        print(f"  {k}: n {int(v['size']):4d}  mean {v['mean'] * 100:+.3f}%")
    mu, md = (np.sign(up.z) * up.d10).mean(), (np.sign(dn.z) * dn.d10).mean()
    ok = (m >= 0.007, t >= 3, mu > 0 and md > 0, (yrs["mean"] > 0).sum() >= 6)
    print(f"\nGATE mean >= 0.70%: {ok[0]};  t >= 3: {ok[1]};  UP and DOWN each > 0: {ok[2]};  years positive {(yrs['mean'] > 0).sum()} of {len(yrs)} (need 6): {ok[3]}"
          f"  ->  {'PASS: a Stage B may be registered' if all(ok) else 'FAIL: closed'}")
    print("\nDESCRIPTIVE")
    sig = Z[Z.z.abs() >= ZMIN]
    for h in HS:
        print(line(f"  horizon {h} sessions", sig, f"d{h}"))
    for lo, hi in ((0, 1), (1, 2), (2, np.inf)):
        print(line(f"  |z| in [{lo}, {hi})", Z[(Z.z.abs() >= lo) & (Z.z.abs() < hi)]))
    print(line("  raw (not excess) outcome", sig, "raw10"))
    print(line("    raw, UP signals", sig[sig.z > 0], "raw10"))
    print(line("    raw, DOWN signals", sig[sig.z < 0], "raw10"))
    print(line("  entry one session later", sig, "lag10"))
    ZA = A[A.z.notna()]
    print(line(f"  every stock with futures ({ZA.symbol.nunique()} names)", ZA[ZA.z.abs() >= ZMIN]))
    print(line("  ten sessions ending at t0, excess (all events)", Z, "pre", signed=False))
    print(line("  ten sessions ending at t0, raw (all events)", Z, "pre_raw", signed=False))


def demo():
    ses = pd.bdate_range("2020-01-01", periods=160)
    g = np.random.default_rng(0)
    X = pd.DataFrame(g.normal(0, 0.01, (160, 2)), index=ses, columns=["AAA", "BBB"])
    X.iloc[100, 0], X.iloc[101, 0] = 0.03, 0.02  # AAA's reaction to a meeting on session 100: +5% over two sessions
    X.iloc[102:112, 0] = 0.002                   # then ten sessions of +0.2%
    fri = next(i for i in range(110, 130) if ses[i].dayofweek == 4)
    cal = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "date": [ses[100], ses[fri] + pd.Timedelta(days=1), ses[100]]})
    e = events(cal, X + 0.001, X).set_index("symbol")
    a = e.loc["AAA"]
    assert list(e.index) == ["AAA", "BBB"] and a.k == 2 and e.loc["BBB", "k"] == 1 and a.tx == ses[101], e
    assert abs(a.z - 0.05 / (X.AAA.iloc[40:100].std(ddof=1) * np.sqrt(2))) < 1e-12 and abs(a.d10 - 0.02) < 1e-12 and abs(a.raw10 - 0.03) < 1e-12
    assert abs(a.lag10 - (0.018 + X.AAA.iloc[112])) < 1e-12 and abs(a.pre - X.AAA.iloc[90:100].sum()) < 1e-12
    X2 = X.copy()
    X2.iloc[112:, 0] = 9.0  # nothing after the tenth session may enter d10, and the reaction may not enter sigma
    X2.iloc[100, 0] = 0.04
    b = events(cal, X2 + 0.001, X2).set_index("symbol").loc["AAA"]
    assert b.d10 == a.d10 and abs(b.z / a.z - 0.06 / 0.05) < 1e-12 and b.d20 != a.d20
    X3 = X.copy()
    X3.iloc[108, 0] = np.nan  # a missing day inside the ten sessions: no 10-session outcome, shorter ones intact
    c = events(cal, X3 + 0.001, X3).set_index("symbol").loc["AAA"]
    assert np.isnan(c.d10) and abs(c.d5 - 0.01) < 1e-12 and np.isnan(win(X.AAA.to_numpy(), 155, 10)) and np.isnan(win(X.AAA.to_numpy(), -1, 3))
    exps = pd.to_datetime(["2020-01-30", "2020-02-27", "2020-03-26", "2020-04-30"])
    opt = pd.DataFrame({"date": pd.to_datetime(["2020-02-03", "2020-02-03", "2020-03-02", "2020-03-02", "2020-02-27", "2020-01-15"]),
                        "symbol": ["AAA", "BBB", "AAA", "BBB", "BBB", "AAA"], "contracts": [5, 3, 1, 9, 3, 99],
                        "expiry": [exps[1], exps[1], exps[2], exps[3], exps[1], exps[0]]})
    mem = top_by_options(opt, top=1)
    assert not mem("AAA", pd.Timestamp("2020-03-10")) and mem("BBB", pd.Timestamp("2020-03-10"))  # Feb cycle: BBB 6 > AAA 5
    assert mem("BBB", pd.Timestamp("2020-04-01")) and not mem("AAA", pd.Timestamp("2020-02-10"))  # Mar cycle: BBB 9; one expiry only: no
    S = pd.DataFrame({"z": [2.0, -2.0, 1.5, -1.5], "d10": [0.01, -0.01, 0.02, 0.03], "tx": pd.to_datetime(["2020-01-06", "2020-01-07", "2020-02-03", "2020-02-04"])})
    assert "mean +0.250%" in line("x", S) and "n     4" in line("x", S)  # (0.01 + 0.01 + 0.02 - 0.03) / 4
    print("demo ok")


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
