"""Study 1: variance risk premium on NIFTY. Is implied vol (India VIX) > subsequently realized vol?
If yes on average, naked option buyers pay a structural premium; sellers collect it (with tail risk)."""
import pathlib, numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
px = pd.read_parquet(ROOT / "data/processed/minute_nifty.parquet").close
vix = pd.read_parquet(ROOT / "data/processed/minute_vix.parquet").close

# Realized variance per day from 5-min returns + overnight gap (annualized with 252 days)
m5 = px.resample("5min").last().dropna()
r5 = np.log(m5).groupby(m5.index.date).diff()  # NaN at each day's first bar, so no overnight leak
intraday_var = (r5 ** 2).groupby(r5.index.date).sum()
close = px.groupby(px.index.date).last()
open_ = px.groupby(px.index.date).first()
overnight_var = (np.log(open_ / close.shift())) ** 2
rv_day = (intraday_var + overnight_var).dropna()
vix_close = vix.groupby(vix.index.date).last()

H = 21  # ~30 calendar days, matching VIX horizon
fwd_rv = np.sqrt(rv_day[::-1].rolling(H).sum()[::-1].shift(-1) * 252 / H) * 100
df = pd.DataFrame({"vix": vix_close, "fwd_rv": fwd_rv}).dropna()
df["vrp"] = df.vix - df.fwd_rv
df.index = pd.to_datetime(df.index)

print("days", len(df), df.index.min().date(), "->", df.index.max().date())
print(f"mean VIX {df.vix.mean():.2f}  mean fwd RV {df.fwd_rv.mean():.2f}  mean VRP {df.vrp.mean():.2f} vol pts")
print(f"VIX > fwd RV on {100 * (df.vrp > 0).mean():.1f}% of days")
print("\nBy year:\n", df.groupby(df.index.year).agg(vix=("vix", "mean"), fwd_rv=("fwd_rv", "mean"),
      vrp=("vrp", "mean"), pct_pos=("vrp", lambda s: 100 * (s > 0).mean())).round(2))
print("\nBy VIX regime:\n", df.groupby(pd.qcut(df.vix, 5)).agg(fwd_rv=("fwd_rv", "mean"), vrp=("vrp", "mean"),
      pct_pos=("vrp", lambda s: 100 * (s > 0).mean()), worst=("vrp", "min")).round(2))
df.to_parquet(ROOT / "data/processed/vrp_nifty.parquet")
