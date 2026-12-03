"""OB1 Iteration 2 (RESEARCH.md queue, registered 2026-12-03 ~13:00 before any run; ledger += 4 rules).
"Pick the day's side, not the minute's": R1 FII-tilt, R2 gap-follow, R3 first-hour trend, R4 trend+pullback.
NIFTY + BANKNIFTY, 2016-01-01..2024-12-31 (holdout >= 2025 untouched). One long ATM option per rule-day, exit 15:15.
Option model: Black-76 at the PRIOR day's ATM IV (nearest expiry), constant intraday; fills = model mid x (1 +/- half
spread), half spread = median measured on the real-quote stream days (runs/ob1/stageA_panel.parquet); lib.fees both legs.
Control: same days/times, random side, 10,000 shuffles.
  python ob1_it2.py run    -> runs/ob1/it2_trades.parquet + report
  python ob1_it2.py demo   -> self-check"""
import sys
import numpy as np
import pandas as pd
import lib

ROOT = lib.ROOT
SYMS = {"NIFTY": 50, "BANKNIFTY": 100}  # strike step
START, END = "2016-01-01", "2024-12-31"
RULES = ("R1_fii", "R2_gap", "R3_trend", "R4_pullback")
NSHUF = 10_000


def half_spread():
    p = pd.read_parquet(ROOT / "runs/ob1/stageA_panel.parquet")
    p = p[(p.ce_bid > 0) & (p.pe_bid > 0) & (p.spread_pct < 0.2)]
    return (p.groupby("sym").spread_pct.median() / 2).to_dict()


def trade(sym, ts_in, s_in, ts_out, s_out, expiry, iv, call, hs):
    """Net rupees for 1 lot long ATM option bought at ts_in, sold at ts_out (model prices +/- half spread)."""
    K = round(s_in / SYMS[sym]) * SYMS[sym]
    mid_in = float(lib.black76(s_in, K, lib.tau(ts_in, expiry)[0], iv, call))
    mid_out = float(lib.black76(s_out, K, lib.tau(ts_out, expiry)[0], iv, call))
    px_in, px_out = mid_in * (1 + hs), mid_out * (1 - hs)
    lot = lib.LOT[sym]
    return float((px_out - px_in) * lot - lib.fees(px_in, lot) - lib.fees(px_out, -lot)), float(px_in)


def fii_signal():
    p = pd.read_parquet(ROOT / "data/processed/participant_oi.parquet")
    f = p[p.who.str.strip() == "FII"].set_index("date").sort_index()
    r = f.future_index_long / (f.future_index_long + f.future_index_short)
    sig = (r > r.rolling(60, min_periods=40).median()).where(r.rolling(60, min_periods=40).median().notna())
    return sig  # indexed by the file date; a trade on day d uses the last file date < d


def day_rows(sym, d, bars, iv, expiry, hs, fii_up):
    t = bars.index
    def at(hhmm):  # price at hh:mm = close of the bar ending then
        x = bars.close[t < pd.Timestamp(f"{d} {hhmm}")]
        return x.iloc[-1] if len(x) else np.nan
    o = bars.open.iloc[0]
    if t[0].strftime("%H:%M") != "09:15" or t[-1] < pd.Timestamp(f"{d} 15:15"):
        return []
    s930, s1030, s1515 = at("09:30"), at("10:30"), at("15:15")
    ts930, ts1030, ts1515 = (pd.Timestamp(f"{d} {h}") for h in ("09:30", "10:30", "15:15"))
    tp = (bars.high + bars.low + bars.close) / 3
    vwap = tp.expanding().mean()  # index has no volume: equal-weight session proxy, as registered
    out = []
    def add(rule, call, ts_in, s_in):
        both = {c: trade(sym, ts_in, s_in, ts1515, s1515, expiry, iv, c, hs) for c in (True, False)}
        out.append({"sym": sym, "day": d, "rule": rule, "call": call, "pnl": both[call][0], "pnl_other": both[not call][0],
                    "prem": both[call][1], "ts_in": ts_in})
    if fii_up is not None:
        add("R1_fii", bool(fii_up), ts930, s930)
    g = s930 / o - 1
    if abs(g) > 0.003:
        add("R2_gap", g > 0, ts930, s930)
    m = s1030 / o - 1
    v1030 = vwap[t < ts1030].iloc[-1]
    if abs(m) > 0.004 and np.sign(s1030 - v1030) == np.sign(m):
        add("R3_trend", m > 0, ts1030, s1030)
        after = bars[(t >= ts1030) & (t < ts1515)]
        near = (after.close / vwap[after.index] - 1).abs() <= 0.001
        if near.any():
            k = near.idxmax()
            add("R4_pullback", m > 0, k + pd.Timedelta(minutes=1), after.close[k])
    return out


def run():
    hs = half_spread()
    print("half spread (frac of mid) from real-quote days:", {k: round(v, 4) for k, v in hs.items()})
    atm = pd.read_parquet(ROOT / "data/processed/atm.parquet")
    fii = fii_signal()
    rows = []
    for sym in SYMS:
        mb = pd.read_parquet(ROOT / f"data/processed/minute_{sym.lower()}.parquet").loc[START:END + " 23:59"]
        a = atm[atm.symbol == sym].sort_values(["date", "expiry"])
        near = a[a.tau > 0].groupby("date").first()  # nearest live expiry per day (its iv, as of that day's close)
        for d, bars in mb.groupby(mb.index.date):
            d = pd.Timestamp(d)
            prev = near.index[near.index < d]
            live = a[(a.date == prev[-1]) & (a.expiry >= d)] if len(prev) else a.iloc[:0]
            if live.empty:
                continue
            iv, expiry = live.iloc[0].atm_iv, live.iloc[0].expiry  # PRIOR day's ATM IV, nearest expiry still live today
            fp = fii.index[fii.index < d]
            fii_up = fii.loc[fp[-1]] if len(fp) and pd.notna(fii.loc[fp[-1]]) else None
            rows += day_rows(sym, d.strftime("%Y-%m-%d"), bars, iv, pd.Timestamp(expiry) + pd.Timedelta(hours=15.5),
                             hs[sym], fii_up)
        print(sym, "days done", flush=True)
    tr = pd.DataFrame(rows)
    tr.to_parquet(ROOT / "runs/ob1/it2_trades.parquet")
    report(tr)


def report(tr):
    rng = np.random.default_rng(7)
    tr["year"] = pd.to_datetime(tr.day).dt.year
    print(f"\n{'rule':12s} {'n':>5s} {'mean':>7s} {'win':>5s} {'yrs+':>5s} {'rand_mean':>9s} {'p_vs_rand':>9s}  "
          f"per-sym mean  | verdict (pass = mean>0, >=7/9 yrs, p<{0.05/4:.4f})")
    for r in RULES:
        g = tr[tr.rule == r]
        if g.empty:
            print(r, "no trades"); continue
        a, b = g.pnl.to_numpy(), g.pnl_other.to_numpy()
        flip = rng.random((NSHUF, len(a))) < 0.5
        null = np.where(flip, b, a).mean(axis=1)
        p = (null >= a.mean()).mean()
        yrs = g.groupby("year").pnl.mean()
        ok = a.mean() > 0 and (yrs > 0).sum() >= 7 and p < 0.05 / 4
        per = " ".join(f"{s}:{v:.0f}" for s, v in g.groupby("sym").pnl.mean().items())
        print(f"{r:12s} {len(g):5d} {a.mean():7.0f} {(a > 0).mean():5.0%} {(yrs > 0).sum():2d}/{len(yrs)} "
              f"{null.mean():9.0f} {p:9.4f}  {per}  | {'PASS' if ok else 'FAIL'}")
        print("             by year:", " ".join(f"{y}:{v:.0f}" for y, v in yrs.items()))


def demo():
    exp = pd.Timestamp("2024-01-25 15:30")
    t0, t1 = pd.Timestamp("2024-01-22 09:30"), pd.Timestamp("2024-01-22 15:15")
    up_c, _ = trade("NIFTY", t0, 21500, t1, 21700, exp, 0.13, True, 0.003)
    up_p, _ = trade("NIFTY", t0, 21500, t1, 21700, exp, 0.13, False, 0.003)
    flat, _ = trade("NIFTY", t0, 21500, t1, 21500, exp, 0.13, True, 0.003)
    assert up_c > 0 > up_p, (up_c, up_p)
    assert flat < 0, flat  # no move: theta + spread + fees
    print("demo ok", round(up_c), round(up_p), round(flat))


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
