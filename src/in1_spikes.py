"""IN1 Stage A (registered it75): intraday spike catalog + feature audit for long-option scalps.
Diagnostic only, 0 trials. Spike = |30-min forward move| >= 0.35% (approx. ATM weekly long-option
round-trip breakeven). Trigger (real-time observable) = |past-10-min return| >= 0.20%; entry 1 min later;
remainder = next-30-min continuation in trigger direction. Gate to Stage B: some conditioning state with
median remainder >= 0.25% AND hit rate >= 55% on >= 300 events (research period only, < HOLDOUT)."""
import pathlib

import numpy as np
import pandas as pd

import lib
from events import impact_sessions

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"
SPIKE, TRIG, HORIZON, LOOKBACK = 0.0035, 0.0020, 30, 10


def load(sym):
    m = pd.read_parquet(DATA / f"minute_{sym}.parquet")
    m = m[m.index < lib.HOLDOUT].between_time("09:15", "15:29")
    return m.close


def session_frame(close):
    """Per-minute frame with session id, forward/backward returns masked within session."""
    d = pd.DataFrame({"close": close})
    d["ses"] = d.index.date
    g = d.groupby("ses", sort=False)["close"]
    d["fwd"] = g.shift(-HORIZON) / d.close - 1          # next 30 min
    d["r10"] = d.close / g.shift(LOOKBACK) - 1          # past 10 min
    d["r60"] = d.close / g.shift(60) - 1
    d["entry"] = g.shift(-1)                            # 1-min lag fill
    d["rem"] = g.shift(-1 - HORIZON) / d.entry - 1      # remainder after lagged entry
    return d


def spike_catalog(d):
    """Dedup spike starts (>=30 min apart per session) -> per-year counts + sessions/spike."""
    hit = d[d.fwd.abs() >= SPIKE]
    starts = []
    for _, grp in hit.groupby("ses", sort=False):
        last = None
        for t in grp.index:
            if last is None or (t - last) >= pd.Timedelta(minutes=HORIZON):
                starts.append(t)
                last = t
    s = pd.DatetimeIndex(starts)
    yrs = pd.Series(1, s).groupby(s.year).sum() if len(s) else pd.Series(dtype=int)
    n_ses = d.ses.nunique()
    return s, yrs, n_ses


def features(d, vix):
    """Conditioning states at trigger time (all strictly past data)."""
    f = pd.DataFrame(index=d.index)
    h = d.index.hour * 60 + d.index.minute
    f["tod"] = pd.cut(h, [554, 600, 690, 810, 885, 930],
                      labels=["open45", "morn", "lunch", "aft", "close45"])
    f["dow"] = d.index.dayofweek
    ses_last = d.groupby("ses")["close"].last()  # gap: today's open vs yesterday's close
    gap = (d.groupby("ses")["close"].first() / ses_last.shift() - 1)
    f["gap"] = pd.cut(pd.Series(d.ses.map(gap).to_numpy(), d.index), [-np.inf, -0.005, 0.005, np.inf],
                      labels=["gap_dn", "flat", "gap_up"])
    f["r60_agree"] = np.sign(d.r60) == np.sign(d.r10)
    v = vix.reindex(d.index, method="ffill")
    f["vix_hi"] = (v > v.rolling(375 * 20, min_periods=375).median()).map({True: "vix_hi", False: "vix_lo"})
    ev = set(impact_sessions(sorted(set(d.ses)))["session"].dt.date)
    f["event"] = pd.Series([s in ev for s in d.ses], d.index).map({True: "event", False: "normal"})
    return f


def audit(sym, vix):
    d = session_frame(load(sym))
    starts, yrs, n_ses = spike_catalog(d)
    print(f"\n== {sym}: {len(starts)} spikes >= {SPIKE:.2%}/30min over {n_ses} sessions "
          f"({n_ses / max(len(starts), 1):.1f} sessions/spike)")
    print("  per year:", dict(yrs))
    trig = d[(d.r10.abs() >= TRIG) & d.rem.notna()].copy()
    trig = trig.groupby("ses", sort=False).head(3)  # at most 3 triggers/session (first ones)
    trig["signed_rem"] = np.sign(trig.r10) * trig.rem
    base_med, base_hit = trig.signed_rem.median(), (trig.signed_rem > 0).mean()
    print(f"  triggers n={len(trig)}, base: median remainder {base_med:.4%}, hit {base_hit:.1%}")
    f = features(d, vix).loc[trig.index]
    rows = []
    for col in ("tod", "dow", "gap", "r60_agree", "vix_hi", "event"):
        for val, idx in f.groupby(col, observed=True).groups.items():
            r = trig.signed_rem.loc[idx]
            if len(r) >= 50:
                rows.append({"state": f"{col}={val}", "n": len(r),
                             "med_rem": r.median(), "hit": (r > 0).mean()})
    out = pd.DataFrame(rows).sort_values("med_rem", ascending=False)
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        print(out.to_string(index=False))
    gate = out[(out.med_rem >= 0.0025) & (out.hit >= 0.55) & (out.n >= 300)]
    return gate


def run():
    vix = load("vix")
    gates = pd.concat([audit(s, vix) for s in ("nifty", "banknifty", "sensex")])
    print("\nStage B gate:", "OPEN -> " + ", ".join(gates.state) if len(gates) else "CLOSED (no qualifying state)")


def demo():
    idx = pd.date_range("2024-01-02 09:15", periods=375, freq="1min")
    ramp = 100 * np.cumprod(1 + np.r_[np.zeros(100), np.full(40, 0.0004), np.zeros(235)])
    d = session_frame(pd.Series(ramp, idx))
    starts, _, _ = spike_catalog(d)
    assert len(starts) >= 1, "ramp must register a spike"
    assert d.rem.dropna().abs().max() > 0.001, "remainder computed"
    flat = session_frame(pd.Series(100.0, idx))
    s2, _, _ = spike_catalog(flat)
    assert len(s2) == 0, "flat day has no spikes"
    print("demo ok")


if __name__ == "__main__":
    demo()
    run()
