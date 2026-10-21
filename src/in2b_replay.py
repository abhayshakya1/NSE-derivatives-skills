"""IN2-b: replay logged IN2 entries against recorded quote paths with adaptive exit policies.
Pre-registered grid (RESEARCH.md it-in2b-1): fixed 30/120/600s; trail 10/20/30%; bracket 20/10, 30/15, 50/20.
  python in2b_replay.py run    # all days with both trades CSV and quotes parquet -> runs/in2b_replay.csv"""
import glob
import pathlib
import sys
import numpy as np, pandas as pd
import lib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAP = 600  # seconds, max hold for every adaptive policy

POLICIES = [("fixed30", None), ("fixed120", None), ("fixed600", None),
            ("trail10", 0.10), ("trail20", 0.20), ("trail30", 0.30),
            ("brk20_10", (0.20, 0.10)), ("brk30_15", (0.30, 0.15)), ("brk50_20", (0.50, 0.20))]


def exit_bid(path, t_in, entry_ask, name, par):
    """path: DataFrame ts/bid sorted, ts > t_in only. Returns (exit_bid, hold_s) or None if no quotes."""
    if not len(path):
        return None
    secs = (path.ts - t_in).dt.total_seconds().to_numpy()
    bids = path.bid.to_numpy(float)
    if name.startswith("fixed"):
        h = int(name[5:])
        k = np.searchsorted(secs, h)
        k = min(k, len(bids) - 1)
        return bids[k], secs[k]
    cut = secs <= CAP
    if not cut.any():
        return bids[0], secs[0]
    secs, bids = secs[cut], bids[cut]
    if name.startswith("trail"):
        runmax = np.maximum.accumulate(bids)
        hit = np.nonzero(bids <= runmax * (1 - par))[0]
    else:  # bracket
        tp, sl = par
        hit = np.nonzero((bids >= entry_ask * (1 + tp)) | (bids <= entry_ask * (1 - sl)))[0]
    k = hit[0] if len(hit) else len(bids) - 1
    return bids[k], secs[k]


def run():
    rows = []
    for tf in sorted(glob.glob(str(ROOT / "runs/in2/trades_202*.csv"))):
        if "_am" in tf:
            continue
        day = tf[-12:-4]
        qf = ROOT / f"runs/in2/quotes_{day}.parquet"
        if not qf.exists():
            continue
        t = pd.read_csv(tf)
        q = pd.read_parquet(qf)
        q["ts"] = pd.to_datetime(q.ts)
        sig = t.drop_duplicates(["t_in", "symbol", "opt", "strike", "arm"])
        print(day, len(sig), "signals,", len(q), "quotes", flush=True)
        for s in sig.itertuples():
            t_in = pd.Timestamp(s.t_in)
            path = q[(q.symbol == s.symbol) & (q.opt == s.opt) & (q.strike == s.strike)
                     & (q.ts > t_in)].sort_values("ts")[["ts", "bid"]]
            for name, par in POLICIES:
                r = exit_bid(path, t_in, s.entry_ask, name, par)
                if r is None:
                    continue
                xb, hold = r
                gross = (xb - s.entry_ask) * s.lot
                f = float(lib.fees(s.entry_ask, s.lot) + lib.fees(xb, -s.lot))
                rows.append({"day": day, "arm": s.arm, "policy": name, "hold_s": round(hold),
                             "pnl": round(gross - f, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "runs/in2b_replay.csv", index=False)
    pv = df[df.arm == "trig"].pivot_table(index="policy", columns="day", values="pnl", aggfunc="sum").round(0)
    pv["n_days_pos"] = (pv > 0).sum(axis=1)
    print("\ntrig-arm net per policy per day:\n", pv.to_string(), flush=True)
    rv = df[df.arm == "rand"].pivot_table(index="policy", columns="day", values="pnl", aggfunc="sum").round(0)
    print("\nrand-arm (control):\n", rv.to_string(), flush=True)


def demo():
    ts = pd.date_range("2026-01-01 10:00:05", periods=120, freq="5s")
    path = pd.DataFrame({"ts": ts, "bid": np.linspace(100, 160, 120)})  # rising bid
    t_in = pd.Timestamp("2026-01-01 10:00:00")
    xb, h = exit_bid(path, t_in, 101.0, "trail20", 0.20)
    assert h <= CAP and xb > 100, (xb, h)  # rising path: trail never fires, exits at cap
    xb2, _ = exit_bid(path, t_in, 101.0, "brk20_10", (0.20, 0.10))
    assert abs(xb2 - 101.0 * 1.2) < 3, xb2  # target hit near +20%
    xb3, h3 = exit_bid(path, t_in, 101.0, "fixed30", None)
    assert 25 <= h3 <= 40, h3
    print("demo ok")


if __name__ == "__main__":
    demo() if "demo" in sys.argv else run()
