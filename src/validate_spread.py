"""V2: effective bid-ask spread of index options from the real 1-min tape.
Roll (1984): s = 2*sqrt(-cov(dp_t, dp_t-1)) on 1-min closes (price units).
Abdi-Ranaldo (2017): s^2 = 4*E[(c_t - m_t)(c_t - m_t+1)], m = (h+l)/2 (log prices, so relative spread).
Per contract-day on bars with volume > 0, then medians by price bucket, moneyness and hour. Fill cost ~ half-spread."""
import glob
import numpy as np, pandas as pd
import lib

tape = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(lib.ROOT / "data/raw/opt_tape/*.parquet"))))
tape = tape[tape.symbol.isin(["NIFTY", "BANKNIFTY", "SENSEX"]) & (tape.volume > 0) & (tape.close > 0)].sort_values("ts")
tape["day"] = tape.ts.dt.normalize()
g = tape.groupby(["symbol", "expiry", "strike", "opt", "day"], sort=False)


def est(d):
    if len(d) < 30:
        return pd.Series({"roll": np.nan, "ar": np.nan, "px": d.close.median(), "n": len(d)})
    dp = d.close.diff()
    cov = (dp * dp.shift()).mean() - dp.mean() ** 2
    roll = 2 * np.sqrt(-cov) if cov < 0 else 0.0
    c, m = np.log(d.close), np.log((d.high + d.low) / 2)
    ar2 = 4 * ((c - m) * (c - m.shift(-1))).mean()
    return pd.Series({"roll": roll, "ar": np.sqrt(ar2) if ar2 > 0 else 0.0, "px": d.close.median(), "n": len(d)})


r = g.apply(est).dropna().reset_index()
r["roll_rel"] = r.roll / r.px
r["ar_pts"] = r.ar * r.px
r["px_bucket"] = pd.cut(r.px, [0, 5, 20, 50, 100, 200, 500, 1e9])
agg = dict(n=("roll", "size"), roll_pts=("roll", "median"), ar_pts=("ar_pts", "median"),
           roll_rel=("roll_rel", "median"), ar_rel=("ar", "median"))
print("contract-days", len(r), "| days", r.day.nunique(), r.day.min().date(), "->", r.day.max().date())
for key in ["symbol", "px_bucket"]:
    print(r.groupby(key, observed=True).agg(**agg).round(4).to_string(), "\n")
print("NIFTY by price bucket:\n", r[r.symbol == "NIFTY"].groupby("px_bucket", observed=True).agg(**agg).round(4).to_string())
r.assign(px_bucket=r.px_bucket.astype(str)).to_parquet(lib.ROOT / "runs/validate_spread.parquet")
