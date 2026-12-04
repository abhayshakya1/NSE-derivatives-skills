"""OB1 Iteration 4 (RESEARCH.md queue, owner chose debit spreads 2026-12-04 ~10:45; registered 3305ee8 before any run).
R3 signal days unchanged (ob1_it2.day_rows); per day: naked ATM long (reproduces F82) + debit spreads S1 (w 0.5%), S2 (w 1%):
buy ATM K, sell K +/- n*step same side, n = max(1, round(w*S/step)). Model = it-2 Black-76, prior-day ATM IV both legs.
Short leg sold at mid-h, bought back at mid+h, h = max(frac*mid, 0.0058*(mid/2.5)^0.909, 0.025). lib.fees on every order.
2016-01-01..2024-12-31 only. Control: random side, 10,000 shuffles; pass = mean>0, >=7/9 yrs, p < 0.025.
  python ob1_it4.py run    -> runs/ob1/it4_trades.parquet + report
  python ob1_it4.py real   -> real-quote check on stream days 23-Oct..17-Nov (descriptive)
  python ob1_it4.py demo"""
import glob
import sys
import numpy as np
import pandas as pd
import lib
import ob1_it2 as o

ROOT = lib.ROOT
W = {"S1": 0.005, "S2": 0.010}
COLS = ["naked", *W]


def half(mid, frac):
    return max(frac * mid, 0.0058 * (mid / 2.5) ** 0.909, 0.025)


def legs(sym, ts_in, s_in, ts_out, s_out, expiry, iv, call, hs):
    """Net rupees for [naked, S1, S2] (1 lot) and the naked premium paid."""
    step, lot = o.SYMS[sym], lib.LOT[sym]
    K = round(s_in / step) * step
    t_in, t_out = lib.tau(ts_in, expiry)[0], lib.tau(ts_out, expiry)[0]
    px = lambda s, k, t: float(lib.black76(s, k, t, iv, call))
    a_in, a_out = px(s_in, K, t_in) * (1 + hs), px(s_out, K, t_out) * (1 - hs)
    naked = (a_out - a_in) * lot - lib.fees(a_in, lot) - lib.fees(a_out, -lot)
    out = [float(naked)]
    for w in W.values():
        k2 = K + (1 if call else -1) * max(1, round(w * s_in / step)) * step
        m_in, m_out = px(s_in, k2, t_in), px(s_out, k2, t_out)
        b_in, b_out = max(m_in - half(m_in, hs), 0.05), m_out + half(m_out, hs)  # sell at bid, buy back at ask
        short = (b_in - b_out) * lot - lib.fees(b_in, -lot) - lib.fees(b_out, lot)
        out.append(float(naked + short))
    return np.array(out), a_in


def run():
    o.trade = legs  # day_rows calls o.trade by name: same signal code, spread payoffs
    hs = o.half_spread()
    atm = pd.read_parquet(ROOT / "data/processed/atm.parquet")
    rows = []
    for sym in o.SYMS:  # same day/IV/expiry selection as ob1_it2.run (FII input unused by R3)
        mb = pd.read_parquet(ROOT / f"data/processed/minute_{sym.lower()}.parquet").loc[o.START:o.END + " 23:59"]
        a = atm[atm.symbol == sym].sort_values(["date", "expiry"])
        near = a[a.tau > 0].groupby("date").first()
        for d, bars in mb.groupby(mb.index.date):
            d = pd.Timestamp(d)
            prev = near.index[near.index < d]
            live = a[(a.date == prev[-1]) & (a.expiry >= d)] if len(prev) else a.iloc[:0]
            if live.empty:
                continue
            rows += [r for r in o.day_rows(sym, d.strftime("%Y-%m-%d"), bars, live.iloc[0].atm_iv,
                                           pd.Timestamp(live.iloc[0].expiry) + pd.Timedelta(hours=15.5), hs[sym], None)
                     if r["rule"] == "R3_trend"]
        print(sym, "days done", flush=True)
    tr = pd.DataFrame(rows)
    for i, c in enumerate(COLS):
        tr[c] = tr.pnl.map(lambda a: a[i])
        tr[c + "_other"] = tr.pnl_other.map(lambda a: a[i])
    tr = tr.drop(columns=["pnl", "pnl_other"])
    tr.to_parquet(ROOT / "runs/ob1/it4_trades.parquet")
    report(tr)


def report(tr):
    bad = tr[["naked", "naked_other"]].isna().any(axis=1)  # prior-day IV missing (F82 dropped these too)
    print("rows dropped, missing IV:", int(bad.sum()))
    tr = tr[~bad].reset_index(drop=True)
    rng = np.random.default_rng(7)
    tr["year"] = pd.to_datetime(tr.day).dt.year
    flip = rng.random((o.NSHUF, len(tr))) < 0.5
    print(f"R3 days n={len(tr)}  pass = mean>0, >=7/9 yrs, p<0.025 (spreads only; naked = F82 reproducibility check)")
    print(f"{'var':6s} {'mean':>6s} {'sd':>6s} {'m/sd':>6s} {'n80':>6s} {'win':>4s} {'yrs+':>5s} {'worstyr':>8s} "
          f"{'worst':>7s} {'rand':>6s} {'p':>7s}  verdict")
    for c in COLS:
        a, b = tr[c].to_numpy(), tr[c + "_other"].to_numpy()
        null = np.where(flip, b, a).mean(axis=1)
        p = (null >= a.mean()).mean()
        yrs = tr.groupby("year")[c].mean()
        sr = a.mean() / a.std()
        n80 = (2.8 / sr) ** 2 if sr > 0 else np.inf
        ok = a.mean() > 0 and (yrs > 0).sum() >= 7 and p < 0.025
        print(f"{c:6s} {a.mean():6.0f} {a.std():6.0f} {sr:6.3f} {n80:6.0f} {(a > 0).mean():4.0%} {(yrs > 0).sum():2d}/"
              f"{len(yrs)} {yrs.min():8.0f} {a.min():7.0f} {null.mean():6.0f} {p:7.4f}  "
              f"{'-' if c == 'naked' else ('PASS' if ok else 'FAIL')}")
        print("       by year:", " ".join(f"{y}:{v:.0f}" for y, v in yrs.items()),
              "| by sym:", " ".join(f"{s}:{v:.0f}" for s, v in tr.groupby("sym")[c].mean().items()))
    print("naked premium outlay/lot, median ₹:", round((tr.prem * tr.sym.map(lib.LOT)).median()))


def real():
    """Actual chain ask/bid both legs on R3 signal days, stream days 23-Oct..17-Nov; model vs actual."""
    import ob1_g2 as g
    import ob1_stageA as sa
    hs = o.half_spread()
    atm = pd.read_parquet(ROOT / "data/processed/atm.parquet")
    rows = []
    days = [d.split("/")[-1] for d in sorted(glob.glob(str(ROOT / "runs/stream/2026*")))]
    for day in [d for d in days if g.DAYS[0] <= d <= g.DAYS[1]]:
        chain = sa.load(day, "chain")
        if chain is None:
            continue
        D = pd.Timestamp(day)
        for sym in o.SYMS:
            mb = pd.read_parquet(ROOT / f"data/processed/minute_{sym.lower()}.parquet").loc[D.strftime("%Y-%m-%d")]
            a = atm[atm.symbol == sym]
            live = a[(a.date == a[a.date < D].date.max()) & (a.expiry >= D)].sort_values("expiry")
            if live.empty or mb.empty:
                continue
            exp = pd.Timestamp(live.iloc[0].expiry) + pd.Timedelta(hours=15.5)
            o.trade = legs
            for r in o.day_rows(sym, D.strftime("%Y-%m-%d"), mb, live.iloc[0].atm_iv, exp, hs[sym], None):
                if r["rule"] == "R3_trend":
                    rows.append({"day": day, "sym": sym, "call": r["call"],
                                 **{f"model_{c}": r["pnl"][i] for i, c in enumerate(COLS)},
                                 **actual(chain, sym, r["ts_in"], r["call"])})
    t = pd.DataFrame(rows)
    t.to_parquet(ROOT / "runs/ob1/it4_real.parquet")
    print(t.round(0).to_string(index=False))
    for c in COLS:
        ok = t.dropna(subset=[f"act_{c}"])
        print(f"{c}: n {len(ok)}  model {ok[f'model_{c}'].mean():.0f}  actual {ok[f'act_{c}'].mean():.0f}  "
              f"sign agree {(np.sign(ok[f'model_{c}']) == np.sign(ok[f'act_{c}'])).sum()}/{len(ok)}")


def actual(chain, sym, ts_in, call):
    c = chain[chain.symbol == sym]
    d = ts_in.strftime("%Y%m%d")
    exp = min(e for e in c.expiry.unique() if str(e)[:10].replace("-", "") >= d)
    c = c[c.expiry == exp].sort_values("ts").groupby(["m", "strike", "opt"]).last()
    m_in, opt, step, lot = ts_in.floor("min"), "CE" if call else "PE", o.SYMS[sym], lib.LOT[sym]
    res = {f"act_{k}": np.nan for k in COLS}
    if m_in not in c.index.get_level_values(0):
        return res
    snap = c.loc[m_in]
    ks = snap.index.get_level_values(0).unique().to_numpy()
    K = ks[np.abs(ks - snap.spot.iloc[0]).argmin()]
    out = next((c.loc[pd.Timestamp(f"{ts_in.date()} {mm}")] for mm in ("15:15", "15:14", "15:13")
                if pd.Timestamp(f"{ts_in.date()} {mm}") in c.index.get_level_values(0)), None)
    if out is None or (K, opt) not in snap.index or (K, opt) not in out.index or not out.loc[(K, opt)].bid > 0:
        return res
    ask, bid = snap.loc[(K, opt)].ask, out.loc[(K, opt)].bid
    naked = (bid - ask) * lot - lib.fees(ask, lot) - lib.fees(bid, -lot)
    res["act_naked"] = float(naked)
    for k, w in W.items():
        k2 = (K + (1 if call else -1) * max(1, round(w * snap.spot.iloc[0] / step)) * step, opt)
        if k2 in snap.index and k2 in out.index and snap.loc[k2].bid > 0 and out.loc[k2].ask > 0:
            sb, sa_ = snap.loc[k2].bid, out.loc[k2].ask
            res[f"act_{k}"] = float(naked + (sb - sa_) * lot - lib.fees(sb, -lot) - lib.fees(sa_, lot))
    return res


def demo():
    exp = pd.Timestamp("2024-01-25 15:30")
    t0, t1 = pd.Timestamp("2024-01-22 10:30"), pd.Timestamp("2024-01-22 15:15")
    big, _ = legs("NIFTY", t0, 21500, t1, 21900, exp, 0.13, True, 0.0011)
    flat, _ = legs("NIFTY", t0, 21500, t1, 21500, exp, 0.13, True, 0.0011)
    down, _ = legs("NIFTY", t0, 21500, t1, 21300, exp, 0.13, True, 0.0011)
    assert big[0] > big[1] > 0 and big[2] > big[1], big  # big move: naked > wide spread > narrow spread, all win
    assert flat[0] < 0 and abs(flat[1]) < abs(flat[0]), flat  # no move: spread bleeds less than naked
    assert down[1] > down[0], down  # adverse move: spread loses less
    assert big[1] < 3 * 50 * 65, big  # S1 capped at width x lot
    print("demo ok", big.round(), flat.round(), down.round())


if __name__ == "__main__":
    {"run": run, "real": real, "demo": demo,
     "report": lambda: report(pd.read_parquet(ROOT / "runs/ob1/it4_trades.parquet"))}[sys.argv[1]]()
