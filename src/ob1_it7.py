"""OB1 iteration 7, Stage A (registered 7fcf0b9, 2026-12-15 16:18, before any run): does the index's return up to 15:00
predict its 15:00 -> 15:25 return on strong days ("market intraday momentum")? Index minute bars only, 0 trials,
2016-2024 (holdout from 2025 untouched). Reads files; cannot place an order.
  python ob1_it7.py run     the registered measurement and the descriptive lines -> runs/ob1/it7_stageA.parquet
  python ob1_it7.py demo    offline self-check"""
import sys

import numpy as np
import pandas as pd

import lib

START, END = "2016-01-01", "2024-12-31"
Q, WIN, MINOBS = 2 / 3, 250, 125  # strong day = top third of |r| against the previous 250 sessions (at least 125)


def day_table(bars):
    """Per session from 1-minute bars indexed by bar start; 'price at hh:mm' = close of the last bar before hh:mm (as R3)."""
    t = bars.index
    day, mins = t.normalize(), (t.hour * 60 + t.minute).to_numpy()
    at = lambda hm: bars.close[mins < hm].groupby(day[mins < hm]).last()
    m = pd.Series(mins, index=t).groupby(day)
    d = pd.DataFrame({"c": bars.close.groupby(day).last(), "s0945": at(585), "s1500": at(900), "s1515": at(915), "s1525": at(925)})
    d["valid"] = (m.min() == 555) & (m.max() >= 925)  # first bar 09:15 and bars reach 15:25
    return d


def panel(d):
    """Sessions that are valid and follow a valid session: predictors, outcomes, and point-in-time thirds of |predictor|."""
    d = d.sort_index()
    d["pc"], prev_ok = d.c.shift(1), d.valid.shift(1, fill_value=False)
    e = d[d.valid & prev_ok].copy()
    e["r_rod"], e["r_first"] = e.s1500 / e.pc - 1, e.s0945 / e.pc - 1
    e["r_last"], e["r_a"], e["r_b"] = e.s1525 / e.s1500 - 1, e.s1515 / e.s1500 - 1, e.s1525 / e.s1515 - 1
    for col in ("r_rod", "r_first"):
        a = e[col].abs()
        roll = a.rolling(WIN, min_periods=MINOBS)
        lo, hi = roll.quantile(1 / 3).shift(1), roll.quantile(Q).shift(1)  # thresholds from PREVIOUS sessions only
        e[col + "_third"] = np.where(hi.isna(), None, np.where(a > hi, "top", np.where(a <= lo, "bottom", "middle")))
    return e


def tline(label, y):
    y = np.asarray(y, float)
    n, m = len(y), y.mean() if len(y) else np.nan
    se = y.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return f"{label:46s} n {n:5d}  mean {m * 100:+.4f}%  se {se * 100:.4f}%  t {m / se:+.2f}" if n > 1 else f"{label:46s} n {n}"


def slope(x, y):
    """OLS slope of y on x with a heteroskedasticity-robust (White) standard error -> (b, t)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    b = (xc * (y - y.mean())).sum() / (xc ** 2).sum()
    res = y - y.mean() - b * xc
    return b, b / (np.sqrt(((xc * res) ** 2).sum()) / (xc ** 2).sum())


def expiries(sym):
    fo = pd.read_parquet(lib.ROOT / "data/processed/fo_index.parquet", columns=["symbol", "opt", "expiry"])
    return set(pd.to_datetime(fo[(fo.symbol == sym) & fo.opt.isin(["CE", "PE"])].expiry.unique()).normalize())


def run():
    out = []
    for sym in ("NIFTY", "BANKNIFTY"):
        e = panel(day_table(pd.read_parquet(lib.ROOT / f"data/processed/minute_{sym.lower()}.parquet").loc["2015-01-01":END + " 23:59"]))
        e = e.loc[START:END].assign(symbol=sym)
        e["expiry_day"] = e.index.isin(expiries(sym))
        e["y"], e["y_first"] = np.sign(e.r_rod) * e.r_last, np.sign(e.r_first) * e.r_last
        out.append(e)
        S = e[e.r_rod_third == "top"]
        print(f"\n{sym}: {len(e)} valid sessions {e.index.min().date()} .. {e.index.max().date()}; strong days (top third of |previous close -> 15:00|) {len(S)}")
        print(tline("y = sign(r_rod) x (15:00 -> 15:25), strong days", S.y))
        yrs = S.groupby(S.index.year).y.agg(["size", "mean"])
        print("  by year:", "  ".join(f"{k}: {v['mean'] * 100:+.4f}% (n {int(v['size'])})" for k, v in yrs.iterrows()), f"| years positive {(yrs['mean'] > 0).sum()} of {len(yrs)}")
        if sym == "NIFTY":
            m, t = S.y.mean(), S.y.mean() / (S.y.std(ddof=1) / np.sqrt(len(S)))
            ok = m >= 0.0003 and t >= 3 and (yrs["mean"] > 0).sum() >= 7
            print(f"GATE (NIFTY): mean >= 0.03%: {m >= 0.0003}; t >= 3: {t >= 3}; positive in >= 7 of 9 years: {(yrs['mean'] > 0).sum() >= 7}"
                  f"  ->  {'PASS: a Stage B may be registered' if ok else 'FAIL: closed'}")
        b, tb = slope(e.r_rod, e.r_last)
        print(f"  all days: slope of r_last on r_rod {b:+.4f} (robust t {tb:+.2f}); SD of r_last {e.r_last.std() * 100:.3f}%; mean |r_rod| on strong days {S.r_rod.abs().mean() * 100:.2f}%")
        print(tline("  strong days, the index's expiry day", S[S.expiry_day].y))
        print(tline("  strong days, other days", S[~S.expiry_day].y))
        for k in ("middle", "bottom"):
            print(tline(f"  {k} third of |r_rod|", e[e.r_rod_third == k].y))
        print(tline("  strong days, 15:00 -> 15:15 only", np.sign(S.r_rod) * S.r_a))
        print(tline("  strong days, 15:15 -> 15:25 only", np.sign(S.r_rod) * S.r_b))
        print(tline("  up days (r_rod > 0), strong", S[S.r_rod > 0].y))
        print(tline("  down days (r_rod < 0), strong", S[S.r_rod < 0].y))
        print(tline("  first half hour as predictor, its top third", e[e.r_first_third == "top"].y_first))
    pd.concat(out).rename_axis("day").reset_index().to_parquet(lib.ROOT / "runs/ob1/it7_stageA.parquet")


def demo():
    days = pd.date_range("2024-01-01", periods=4, freq="D")
    parts = []
    for i, d0 in enumerate(days):
        ts = pd.date_range(d0 + pd.Timedelta("9h15m"), d0 + pd.Timedelta("15h29m"), freq="1min")
        px = 100.0 + i + np.where(ts >= d0 + pd.Timedelta("15h"), 1.0, 0.0) + np.where(ts >= d0 + pd.Timedelta("15h25m"), 5.0, 0.0)
        parts.append(pd.DataFrame({"close": px}, index=ts))
    b = pd.concat(parts)
    d = day_table(b)
    assert d.valid.all() and (d.s1500 == 100.0 + np.arange(4)).all() and (d.s1525 == 101.0 + np.arange(4)).all() and (d.c == 106.0 + np.arange(4)).all(), d
    short = day_table(b[~((b.index.normalize() == days[1]) & (b.index.hour == 15) & (b.index.minute >= 20))])
    e = panel(short)
    assert list(e.index) == [days[3]], e.index  # day 2 is cut short -> invalid, and day 3 follows an invalid session
    assert abs(e.r_rod.iloc[0] - (103.0 / 108.0 - 1)) < 1e-12 and abs(e.r_last.iloc[0] - (104.0 / 103.0 - 1)) < 1e-12, e
    g = np.random.default_rng(0)
    n = 400
    f = pd.DataFrame({"c": 100.0, "pc": 100.0, "valid": True, "s0945": 100.0, "s1515": 100.0, "s1525": 100.0,
                      "s1500": 100 * (1 + g.normal(0, 0.01, n))}, index=pd.date_range("2020-01-01", periods=n, freq="D"))
    p1 = panel(f.copy())
    f2 = f.copy()
    f2.iloc[-1, f2.columns.get_loc("s1500")] = 200.0  # a huge move on the last day ...
    p2 = panel(f2)
    assert p1.r_rod_third.iloc[:-1].equals(p2.r_rod_third.iloc[:-1]) and p2.r_rod_third.iloc[-1] == "top"  # ... changes no earlier label
    assert p1.r_rod_third.iloc[:MINOBS].isna().all() and abs((p1.r_rod_third == "top").iloc[MINOBS + 1:].mean() - 1 / 3) < 0.08
    x = g.normal(0, 1, 5000)
    bb, tt = slope(x, 0.5 * x + g.normal(0, 1, 5000))
    assert abs(bb - 0.5) < 0.05 and tt > 20, (bb, tt)
    print("demo ok")


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
