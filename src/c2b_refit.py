"""C2b: refit stock-option half-spread as f(premium, DTE) — registered it-c2b-1, 2026-11-05 (see RESEARCH.md).
Train on October-cycle sessions (<= 2026-10-27), validate on November-series (>= 2026-10-28). Analysis only."""
import glob
import os
import numpy as np
import pandas as pd
import lib

IDX = {"NIFTY", "SENSEX", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "BANKEX"}
PREM = [0, 5, 15, 40, 100, np.inf]
DTE = [0, 3, 10, 20, 99]
SPLIT = pd.Timestamp("2026-10-27")


def load():
    rows = []
    for f in sorted(glob.glob(str(lib.ROOT / "runs/depth/202*.parquet"))):
        if f.endswith("_am.parquet"):  # F74: crash-restart backups double-count
            continue
        df = pd.read_parquet(f)
        df = df[~df.symbol.isin(IDX)]
        if df.empty:
            continue
        df = df.assign(date=pd.Timestamp(os.path.basename(f)[:8]))
        rows.append(df)
    d = pd.concat(rows, ignore_index=True)
    d = d[(d.bid > 0) & (d.ask > d.bid)]
    d["mid"] = (d.bid + d.ask) / 2
    d = d[d.mid >= 0.5]
    d["h"] = (d.ask - d.bid) / 2 / d.mid * 100
    d["dte"] = (pd.to_datetime(d.expiry) - d.date).dt.days.clip(lower=0)
    d["pb"] = pd.cut(d.mid, PREM, labels=False)
    d["db"] = pd.cut(d.dte, DTE, labels=False, include_lowest=True)
    return d


def main():
    d = load()
    print(f"pooled: {len(d)} stock quotes, {d.date.nunique()} sessions "
          f"({d.date.min().date()} -> {d.date.max().date()})")
    # per-session-bucket medians
    g = (d.groupby(["date", "pb", "db"])
           .agg(h=("h", "median"), prem=("mid", "median"), dte=("dte", "median"), n=("h", "size"))
           .reset_index())
    tr = g[g.date <= SPLIT]
    # registered form: h% = a + b*log(prem) + c*dte, weighted LS on session-bucket medians
    X = np.column_stack([np.ones(len(tr)), np.log(tr.prem), tr.dte])
    w = np.sqrt(tr.n.to_numpy())
    coef, *_ = np.linalg.lstsq(X * w[:, None], tr.h * w, rcond=None)
    a, b, c = coef
    print(f"fit (train, {tr.date.nunique()} sessions, {len(tr)} session-buckets): "
          f"h% = {a:.3f} {b:+.3f}*log(prem) {c:+.4f}*dte")

    # validation: bucket-level medians over Nov-series sessions
    val = d[d.date > SPLIT]
    vb = (val.groupby(["pb", "db"])
             .agg(h=("h", "median"), prem=("mid", "median"), dte=("dte", "median"), n=("h", "size"))
             .reset_index())
    vb["pred"] = a + b * np.log(vb.prem) + c * vb.dte
    vb["err"] = (vb.pred - vb.h).abs()
    # within-bucket across-session range on validation
    vs = (val.groupby(["date", "pb", "db"]).h.median().reset_index()
             .groupby(["pb", "db"]).h.agg(["min", "max", "count"]))
    vs["range"] = vs["max"] - vs["min"]
    vb = vb.merge(vs[["range"]], on=["pb", "db"], how="left")
    big = vb[vb.n >= 200].copy()
    print(f"\nvalidation ({val.date.nunique()} sessions, {len(val)} quotes); buckets with >=200 quotes:")
    print(f"{'prem_band':>9s} {'dte_band':>8s} {'n':>7s} {'obs_h%':>7s} {'pred':>6s} {'err_pp':>6s} {'range_pp':>8s}")
    pl = ["0-5", "5-15", "15-40", "40-100", ">100"]
    dl = ["0-3", "4-10", "11-20", ">20"]
    for _, r in big.sort_values(["pb", "db"]).iterrows():
        print(f"{pl[int(r.pb)]:>9s} {dl[int(r.db)]:>8s} {int(r.n):7d} {r.h:7.3f} {r.pred:6.3f} "
              f"{r.err:6.3f} {r['range']:8.3f}")
    p1 = (big.err <= 0.10).all()
    p2 = (big["range"] <= 0.20).all()
    print(f"\nPASS criteria: all err<=0.10pp: {p1} ({int((big.err > 0.10).sum())} fail); "
          f"all range<=0.20pp: {p2} ({int((big['range'] > 0.20).sum())} fail)")
    print("VERDICT:", "PASS" if p1 and p2 else "FAIL")
    # context: how wrong is the flat 1.5%/side (i.e. h=1.5) on the same buckets?
    print(f"flat-1.5% MAE on same buckets: {(1.5 - big.h).abs().mean():.3f}pp; "
          f"fitted-model MAE: {big.err.mean():.3f}pp")


if __name__ == "__main__":
    main()
