"""OB1 Iteration 5 (RESEARCH.md, owner chose 2026-12-14; registered eb806df before any run; ledger += 2).
Vol-regime conditioning of the UNCHANGED it-2 R3 trades (runs/ob1/it2_trades.parquet, 2016-2024, holdout untouched).
iv = prior-day nearest-expiry ATM IV exactly as ob1_it2 priced the trade; regime = iv vs median of the symbol's same
daily series over the previous 252 trading days (>= 126 obs). V_lo: iv < median; V_hi: iv >= median.
Pass each: mean > 0, >= 7/9 yrs+ (yrs with >= 10 trades), random-side p < 0.025, mean/SD > naked R3 on same rows.
  python ob1_it5.py run | demo"""
import sys
import numpy as np
import pandas as pd
import lib
import ob1_it2 as o

ROOT = lib.ROOT


def iv_series(sym):
    """iv used by ob1_it2 for each minute-bar day of sym (same lookup as ob1_it2.run)."""
    atm = pd.read_parquet(ROOT / "data/processed/atm.parquet")
    a = atm[atm.symbol == sym].sort_values(["date", "expiry"])
    near = a[a.tau > 0].groupby("date").first()
    days = pd.read_parquet(ROOT / f"data/processed/minute_{sym.lower()}.parquet").index.normalize().unique()
    out = {}
    for d in days[days <= pd.Timestamp(o.END)]:
        prev = near.index[near.index < d]
        live = a[(a.date == prev[-1]) & (a.expiry >= d)] if len(prev) else a.iloc[:0]
        if not live.empty:
            out[d] = live.iloc[0].atm_iv
    return pd.Series(out).sort_index()


def regime(iv):
    """True = high (iv >= median of the previous 252 values, >= 126 obs), NaN if not enough history."""
    med = iv.shift(1).rolling(252, min_periods=126).median()
    return (iv >= med).where(med.notna())


def evaluate(g, rng, base_sr, label):
    a, b = g.pnl.to_numpy(), g.pnl_other.to_numpy()
    null = np.where(rng.random((o.NSHUF, len(a))) < 0.5, b, a).mean(axis=1)
    p = (null >= a.mean()).mean()
    cnt, yrs = g.groupby("year").size(), g.groupby("year").pnl.mean()
    yrs = yrs[cnt >= 10]
    sr = a.mean() / a.std()
    ok = a.mean() > 0 and (yrs > 0).sum() >= 7 and p < 0.025 and sr > base_sr
    print(f"{label:6s} n {len(a):4d}  mean {a.mean():6.0f}  sd {a.std():6.0f}  m/sd {sr:.3f}  yrs+ {(yrs > 0).sum()}/"
          f"{len(yrs)}  rand {null.mean():5.0f}  p {p:.4f}  | {'-' if label == 'naked' else ('PASS' if ok else 'FAIL')}")
    print("       by year:", " ".join(f"{y}:{v:.0f}" for y, v in g.groupby('year').pnl.mean().items()),
          "| by sym:", " ".join(f"{s}:{v:.0f}" for s, v in g.groupby('sym').pnl.mean().items()))


def run():
    tr = pd.read_parquet(ROOT / "runs/ob1/it2_trades.parquet")
    tr = tr[tr.rule == "R3_trend"].copy()
    tr["d"] = pd.to_datetime(tr.day)
    tr["year"] = tr.d.dt.year
    hi = pd.concat({s: regime(iv_series(s)) for s in o.SYMS}).rename("hi")
    tr = tr.join(hi, on=["sym", "d"])
    bad = tr[["pnl", "pnl_other"]].isna().any(axis=1)  # prior-day IV missing: F82/it-4 drop these too
    print(f"R3 trades {len(tr)}, dropped: missing IV {bad.sum()}, no regime history {(tr.hi.isna() & ~bad).sum()}")
    tr = tr[tr.hi.notna() & ~bad]
    base_sr = tr.pnl.mean() / tr.pnl.std()
    rng = np.random.default_rng(7)
    evaluate(tr, rng, base_sr, "naked")
    evaluate(tr[tr.hi == False], rng, base_sr, "V_lo")  # noqa: E712
    evaluate(tr[tr.hi == True], rng, base_sr, "V_hi")  # noqa: E712
    tr.to_parquet(ROOT / "runs/ob1/it5_trades.parquet")


def demo():
    iv = pd.Series(np.r_[np.full(200, 0.10), np.full(100, 0.20)], index=pd.bdate_range("2020-01-01", periods=300))
    r = regime(iv)
    assert r.iloc[:126].isna().all() and r.iloc[150] == True and r.iloc[-1] == True  # noqa: E712
    iv2 = iv.copy(); iv2.iloc[-1] = 0.05
    assert regime(iv2).iloc[-1] == False  # noqa: E712
    print("demo ok")


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
