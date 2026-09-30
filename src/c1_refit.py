"""C1 refit: half-spread h(p) = a * (p/2.5)^b fit on live depth quotes (runs/depth), NIFTY (all expiries) pooled;
slippage = 1.5 * h(p), floored at half a tick (same functional form and safety factor as the Roll-based fit, F6).
Prints the fit, the old vs new model vs observed medians by price bucket, and the constants to put into lib.slippage."""
import numpy as np, pandas as pd
import lib

d = pd.concat(pd.read_parquet(f) for f in sorted((lib.ROOT / "runs/depth").glob("*.parquet")))
d = d[(d.bid > 0) & (d.ask > 0) & (d.ask >= d.bid)].copy()
d["mid"], d["half"] = (d.bid + d.ask) / 2, (d.ask - d.bid) / 2
d = d[d.mid >= 0.5]
print(f"{len(d)} quotes, {d.ts.nunique()} snapshots, {d.ts.min()} -> {d.ts.max()}, symbols {d.symbol.value_counts().to_dict()}")
fit = {}
for sym, g in d.groupby("symbol"):
    x, y = np.log(g.mid / 2.5), np.log(g.half.clip(lower=lib.TICK / 2))
    b, loga = np.polyfit(x, y, 1)
    fit[sym] = (np.exp(loga), b)
    print(f"{sym}: half-spread ≈ {np.exp(loga):.4f} * (p/2.5)^{b:.3f}  (n {len(g)})")
a, b = fit["NIFTY"]
d["old"] = lib.slippage(d.mid)
d["new"] = np.maximum(lib.TICK / 2, 1.5 * a * (d.mid / 2.5) ** b)
d["bucket"] = pd.cut(d.mid, [0.5, 5, 20, 50, 100, 200, 500, 1e9]).astype(str)
t = d.groupby(["symbol", "bucket"]).agg(n=("half", "size"), half_med=("half", "median"), old=("old", "median"), new=("new", "median"))
t["old_x"], t["new_x"] = t.old / t.half_med, t.new / t.half_med
print(t.round(3).to_string())
print(f"\nPROPOSED lib.slippage: mult * max(TICK/2, 1.5 * {a:.4f} * (p/2.5)**{b:.3f})   [was 1.5 * 0.0215 * (p/2.5)**0.63]")
