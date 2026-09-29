"""H5a: does the overnight gap predict the rest of the day? (design in RESEARCH.md, it3). Index points only, no costs."""
import numpy as np, pandas as pd
import bt, lib

for sym in ("NIFTY", "BANKNIFTY"):
    m = pd.read_parquet(lib.ROOT / f"data/processed/minute_{bt.SPOT_FILE[sym]}.parquet")
    m = m[m.index < lib.HOLDOUT]
    day = m.index.normalize()
    t = m.index.strftime("%H:%M")
    o915 = m.open[t == "09:15"].groupby(day[t == "09:15"]).first()
    c920 = m.close[t == "09:20"].groupby(day[t == "09:20"]).first()
    c1520 = m.close[t == "15:20"].groupby(day[t == "15:20"]).first()
    last = m.close.groupby(day).last()
    d = pd.DataFrame({"g": np.log(o915 / last.shift()), "m": np.log(c920 / o915), "r": np.log(c1520 / c920)}).dropna()
    n = len(d)
    c = d.g.corr(d.r); cm = d.m.corr(d.r); cgm = (d.g + d.m).corr(d.r)
    print(f"{sym}: {n} days {d.index.min().date()}..{d.index.max().date()} | corr(gap, r) {c:.3f} t={c * np.sqrt(n - 2):.2f} | "
          f"corr(open5, r) {cm:.3f} t={cm * np.sqrt(n - 2):.2f} | corr(gap+open5, r) {cgm:.3f} t={cgm * np.sqrt(n - 2):.2f}")
    d["q"] = pd.qcut(d.g, 5, labels=[f"Q{i}" for i in range(1, 6)])
    print(d.groupby("q", observed=True).agg(n=("r", "size"), gap_bp=("g", lambda x: 1e4 * x.mean()), r_bp=("r", lambda x: 1e4 * x.mean()),
                                            cont_hit=("r", "size")).assign(
        cont_hit=d.groupby("q", observed=True).apply(lambda x: (np.sign(x.g) == np.sign(x.r)).mean())).round(3).to_string())
    yr = d.groupby(d.index.year).apply(lambda x: x.g.corr(x.r)).round(3)
    print("   corr(gap, r) by year:", yr.to_dict())
