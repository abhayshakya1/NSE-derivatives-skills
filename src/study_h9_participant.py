"""H9: does FII index-futures positioning predict index returns? (design pre-registered in RESEARCH.md, it5).
Participant OI for day t is published the evening of t -> tradable from open(t+1)."""
import numpy as np, pandas as pd
import bt, lib

po = pd.read_parquet(lib.ROOT / "data/processed/participant_oi.parquet")
po = po[po.date < lib.HOLDOUT]
wide = po.pivot_table(index="date", columns="who", values=["future_index_long", "future_index_short",
                      "option_index_call_long", "option_index_call_short", "option_index_put_long", "option_index_put_short"])
fii_net = wide[("future_index_long", "FII")] - wide[("future_index_short", "FII")]
d = fii_net.diff()
z = d / d.rolling(250, min_periods=60).std()
ratio = wide[("future_index_long", "FII")] / (wide[("future_index_long", "FII")] + wide[("future_index_short", "FII")])
cli_call = wide[("option_index_call_long", "Client")] - wide[("option_index_call_short", "Client")]
cli_put = wide[("option_index_put_long", "Client")] - wide[("option_index_put_short", "Client")]
fii_call = wide[("option_index_call_long", "FII")] - wide[("option_index_call_short", "FII")]
fii_put = wide[("option_index_put_long", "FII")] - wide[("option_index_put_short", "FII")]
zc = lambda s: (s.diff() / s.diff().rolling(250, min_periods=60).std())

idx = pd.read_parquet(lib.ROOT / "data/processed/index_daily.parquet")


def targets(sym):
    x = idx[idx.symbol == sym].set_index("date").sort_index()
    x = x[x.index < lib.HOLDOUT]
    o, c = np.log(x.open), np.log(x.close)
    return pd.DataFrame({"oc1": c.shift(-1) - o.shift(-1), "oc5": c.shift(-5) - o.shift(-1), "cc1": c.shift(-1) - c,
                         "absoc1": (c.shift(-1) - o.shift(-1)).abs()})


def stat(sig, tgt):
    j = pd.concat([sig.rename("s"), tgt.rename("y")], axis=1).dropna()
    r = j.s.corr(j.y); n = len(j)
    yrs = j.groupby(j.index.year).apply(lambda g: g.s.corr(g.y))
    return {"n": n, "corr": r, "t": r * np.sqrt(n - 2), "yrs_same_sign": int((np.sign(yrs) == np.sign(r)).sum()), "yrs": len(yrs)}


rows = []
for sym in ("NIFTY", "BANKNIFTY"):
    T = targets(sym)
    for name, sig in [("FII dNetFut z (PRIMARY if NIFTY oc1)", z), ("FII long ratio level", ratio),
                      ("Client net idx call dz", zc(cli_call)), ("Client net idx put dz", zc(cli_put)),
                      ("FII net idx call dz", zc(fii_call)), ("FII net idx put dz", zc(fii_put))]:
        for tg in ("oc1", "oc5", "cc1", "absoc1"):
            if name.startswith("FII dNetFut") or tg in ("oc1", "absoc1"):
                rows.append({"symbol": sym, "signal": name, "target": tg, **stat(sig, T[tg])})
df = pd.DataFrame(rows)
print("participant data", po.date.min().date(), "->", po.date.max().date(), "| days", po.date.nunique())
print(df.round(4).to_string(index=False))
