"""OB1 iteration 6, Stage A (registered a141a58, 2026-12-15 16:07, before any stock minute bar was downloaded): does the
first-hour rule (R3) continue in single stocks, and beyond what NIFTY does the same day? Underlying returns only,
0 trials, 2022-2024 (holdout from 2025 untouched). Reads public market data; cannot place an order.
  python ob1_it6.py pull     1-minute bars of every stock ever in a monthly top-50 by option volume (resumable)
  python ob1_it6.py stageA   the registered measurement -> runs/ob1/it6_stageA.parquet + report
  python ob1_it6.py demo     offline self-check"""
import sys
import time

import numpy as np
import pandas as pd

import lib

RAW, OUT = lib.ROOT / "data/raw/eq_minute", lib.ROOT / "runs/ob1/it6_stageA.parquet"
START, END = "2022-01-01", "2024-12-31"
TOP, BASE, WIN, MINOBS = 50, 0.004, 60, 40  # universe size; R3's threshold for NIFTY; sessions for sigma and the least valid ones
RENAME = {"AMARAJABAT": "ARE&M", "CADILAHC": "ZYDUSLIFE", "GMRINFRA": "GMRAIRPORT", "IBULHSGFIN": "SAMMAANCAP", "L&TFH": "LTF",
          "LTI": "LTM", "LTIM": "LTM", "MCDOWELL-N": "UNITDSPR", "MOTHERSUMI": "MOTHERSON", "PVR": "PVRINOX",
          "SRTRANSFIN": "SHRIRAMFIN", "TATAMOTORS": "TMPV", "ZOMATO": "ETERNAL"}  # fixed at registration


def liquid():
    """Point-in-time universe: month -> the 50 symbols with the most option contracts traded in the PREVIOUS calendar month."""
    fo = pd.read_parquet(lib.ROOT / "data/processed/fo_stock.parquet", columns=["date", "symbol", "opt", "contracts"])
    fo = fo[fo.opt.isin(["CE", "PE"]) & (fo.date >= "2021-12-01") & (fo.date <= END)]
    m = fo.groupby([fo.date.dt.to_period("M"), "symbol"]).contracts.sum()
    return {mon + 1: set(g.droplevel(0).nlargest(TOP).index) for mon, g in m.groupby(level=0)}


def names():
    return sorted(set().union(*[v for k, v in liquid().items() if START[:7] <= str(k) <= END[:7]]))


def pull():
    import requests
    import paper, upstox
    RAW.mkdir(parents=True, exist_ok=True)
    inst = paper.instruments("NSE")
    eq = inst[inst.segment == "NSE_EQ"].drop_duplicates("trading_symbol").set_index("trading_symbol").instrument_key
    for s in names():
        f = RAW / f"{s}.parquet"
        if f.exists():
            continue
        key = eq.get(RENAME.get(s, s))
        if key is None:
            print(s, "no key in today's instrument list", flush=True)
            continue
        parts = []
        for mon in pd.period_range(START, END, freq="M"):
            for attempt in range(30):
                try:
                    parts.append(upstox.candles(key, "minutes", 1, mon.end_time.date(), mon.start_time.date()))
                    break
                except requests.HTTPError as e:
                    code = e.response.status_code if e.response is not None else 0
                    if code != 429 and code < 500:  # a refusal for this month, not a rate limit: no bars, move on
                        print(s, mon, "HTTP", code, flush=True)
                        break
                    time.sleep(60)
                except (requests.ConnectionError, requests.Timeout):
                    time.sleep(60)
            else:
                raise RuntimeError(f"{s} {mon}: the rate limit or the network did not clear in 30 minutes")
            time.sleep(0.9)  # about one request a second
        df = pd.concat(parts)[["ts", "open", "high", "low", "close", "volume"]] if parts else pd.DataFrame()
        if len(df):
            df.to_parquet(f)
        print(s, RENAME.get(s, ""), len(df), df.ts.min() if len(df) else None, df.ts.max() if len(df) else None, flush=True)
    print("pull done", flush=True)


def day_table(bars):
    """Per session from 1-minute bars indexed by bar start: R3's quantities (ob1_it2.day_rows) and its validity rule."""
    t = bars.index
    day, mins = t.normalize(), (t.hour * 60 + t.minute).to_numpy()
    tp = (bars.high + bars.low + bars.close) / 3
    a, b = mins < 630, mins < 915  # bars before 10:30 and before 15:15
    g = bars.groupby(day)
    m = pd.Series(mins, index=t).groupby(day)
    out = pd.DataFrame({"o": g.open.first(), "c": g.close.last(), "s1030": bars.close[a].groupby(day[a]).last(),
                        "proxy": tp[a].groupby(day[a]).mean(), "s1515": bars.close[b].groupby(day[b]).last()})
    out["valid"] = (m.min() == 555) & (m.max() >= 915)  # first bar 09:15 and bars reach 15:15
    return out


def features(d, cal):
    """Signal inputs on the session calendar `cal`: first-hour move m, side of the proxy, and sigma from PREVIOUS sessions."""
    d = d.reindex(cal)
    ok = d.valid.fillna(False).astype(bool)
    roc = np.log(d.c / d.o).where(ok)
    return pd.DataFrame({"ok": ok, "m": (d.s1030 / d.o - 1).where(ok), "side": np.sign(d.s1030 - d.proxy).where(ok),
                         "fwd": (d.s1515 / d.s1030 - 1).where(ok), "sigma": roc.rolling(WIN, min_periods=MINOBS).std().shift(1)})


def cmean(v, day):
    """Mean of v with a standard error clustered by day -> (n, mean, se, t)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return len(v), np.nan, np.nan, np.nan
    m = v.mean()
    s = pd.Series(v - m).groupby(np.asarray(day)).sum()
    se = np.sqrt(len(s) / max(len(s) - 1, 1) * float((s ** 2).sum())) / len(v)
    return len(v), m, se, m / se if se > 0 else np.nan


def panel():
    nb = pd.read_parquet(lib.ROOT / "data/processed/minute_nifty.parquet").loc["2021-06-01":END + " 23:59"]
    N = day_table(nb)
    cal = N.index[N.index <= END]
    fN, uni, rows, missing = features(N, cal), liquid(), [], []
    for s in names():
        f = RAW / f"{s}.parquet"
        if not f.exists():
            missing.append(s)
            continue
        fs = features(day_table(pd.read_parquet(f).set_index("ts").sort_index()), cal)
        member = np.array([s in uni.get(p, ()) for p in cal.to_period("M")])
        e = fs[member & fs.ok & fN.ok & fs.sigma.notna() & fN.sigma.notna() & (cal >= START)].copy()
        if e.empty:
            missing.append(s)
            continue
        n = fN.loc[e.index]
        e["symbol"], e["theta"] = s, BASE * e.sigma / n.sigma
        e["signal"] = (e.m.abs() > e.theta) & (e.side == np.sign(e.m))
        e["y"] = np.sign(e.m) * e.fwd
        e["x"] = np.sign(e.m) * (e.fwd - n.fwd)
        nsig = (n.m.abs() > BASE) & (n.side == np.sign(n.m))
        e["nifty"] = np.where(~nsig, "none", np.where(np.sign(n.m) == np.sign(e.m), "same", "opposite"))
        rows.append(e.rename_axis("day").reset_index())
    P = pd.concat(rows, ignore_index=True)
    fN = fN[(cal >= START)].assign(signal=lambda z: (z.m.abs() > BASE) & (z.side == np.sign(z.m)), y=lambda z: np.sign(z.m) * z.fwd)
    return P, fN, missing


def line(label, g, col):
    n, m, se, t = cmean(g[col], g.day)
    return f"{label:34s} n {n:6d}  mean {m * 100:+.3f}%  se {se * 100:.3f}%  t {t:+.2f}"


def stage_a():
    P, fN, missing = panel()
    P.to_parquet(OUT)
    S = P[P.signal]
    per_day = S.groupby("day").size()
    print(f"eligible stock-days {len(P):,} in {P.day.nunique()} sessions ({P.day.min().date()} .. {P.day.max().date()}), {P.symbol.nunique()} names; "
          f"signals {len(S):,} ({len(S) / len(P):.1%}); sessions with a signal {len(per_day)}; signals per such session median {per_day.median():.0f}, mean {per_day.mean():.1f}")
    print("names of the universe without usable bars:", missing)
    print("\nPRIMARY (signal stock-days, standard error clustered by day)")
    print(line("y  raw continuation", S, "y"))
    print(line("x  excess over NIFTY", S, "x"))
    yr = S.day.dt.year
    for k, g in S.groupby(yr):
        print(line(f"  {k} y", g, "y"), "|", line("x", g, "x")[34:])
    ny, my, sy, ty = cmean(S.y, S.day)
    nx, mx, sx, tx = cmean(S.x, S.day)
    xs = S.groupby(yr).x.mean()
    a, b = my >= 0.0015 and ty >= 3, mx > 0 and tx >= 3 and bool((xs > 0).all()) and len(xs) == 3
    print(f"\nGATE (a) raw mean >= 0.15% with t >= 3: {'met' if a else 'NOT met'};  (b) excess > 0 with t >= 3 and positive every year: "
          f"{'met' if b else 'NOT met'}  ->  {'PASS: a Stage B may be registered' if a and b else 'FAIL: the stock branch of R3 is closed'}")
    print("\nDESCRIPTIVE")
    for k, g in S.groupby(np.where(S.m > 0, "up signals", "down signals")):
        print(line(f"  {k} y", g, "y"), "|", line("x", g, "x")[34:])
    for k, g in S.groupby("nifty"):
        print(line(f"  NIFTY's own R3 that day: {k} y", g, "y"), "|", line("x", g, "x")[34:])
    P["bin"] = pd.cut(P.m.abs() / P.theta, [0, 0.5, 1, 2, np.inf], right=False).astype(str)
    for k, g in P.groupby("bin"):
        print(line(f"  |m|/theta {k}: all, y", g, "y"), "|", line("same side of the proxy, y", g[g.side == np.sign(g.m)], "y")[34:])
    Ns = fN[fN.signal & fN.ok]
    print("  NIFTY's own R3 days (pipeline check against F82's yearly signs + - +):",
          {int(k): f"{v * 100:+.3f}% (n {c})" for (k, v), c in zip(Ns.groupby(Ns.index.year).y.mean().items(), Ns.groupby(Ns.index.year).size())})


def demo():
    ts = pd.date_range("2024-01-02 09:15", "2024-01-02 15:29", freq="1min")
    px = np.where(ts < pd.Timestamp("2024-01-02 10:30"), np.linspace(100, 101, len(ts)), 102.0)
    b = pd.DataFrame({"open": px, "high": px, "low": px, "close": px}, index=ts)
    b.iloc[0, 0] = 100.0
    d = day_table(b).iloc[0]
    k1030 = int((ts < pd.Timestamp("2024-01-02 10:30")).sum())
    assert d.valid and d.o == 100 and abs(d.s1030 - px[k1030 - 1]) < 1e-12 and d.s1515 == 102 and abs(d.proxy - px[:k1030].mean()) < 1e-12, d
    assert not day_table(b[b.index >= "2024-01-02 09:16"]).valid.iloc[0] and not day_table(b[b.index < "2024-01-02 15:00"]).valid.iloc[0]
    cal = pd.date_range("2024-01-01", periods=70, freq="D")
    dd = pd.DataFrame({"o": 100.0, "c": 100 * np.exp(np.tile([0.01, -0.01], 35)), "s1030": 100.5, "proxy": 100.2, "s1515": 101.0, "valid": True}, index=cal)
    f = features(dd, cal)
    assert f.sigma.iloc[:MINOBS].isna().all() and np.isfinite(f.sigma.iloc[MINOBS]) and abs(f.sigma.iloc[-1] - np.std(np.tile([0.01, -0.01], 30), ddof=1)) < 1e-12
    f2 = features(dd.assign(c=dd.c.where(np.arange(70) < 69, 1e9)), cal)
    assert f2.sigma.iloc[-1] == f.sigma.iloc[-1]  # the day's own close cannot enter its sigma
    n, m, se, t = cmean([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], [0, 0, 1, 1, 2, 2, 3, 3])
    iid = np.std([1.0, -1.0] * 4, ddof=1) / np.sqrt(8)
    assert n == 8 and m == 0 and se > 1.4 * iid, (se, iid)  # perfectly correlated within a day: far wider than the naive error
    print("demo ok")


if __name__ == "__main__":
    {"pull": pull, "stageA": stage_a, "demo": demo}[sys.argv[1]]()
