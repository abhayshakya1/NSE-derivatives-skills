"""1-min index bars -> data/processed/minute_<name>.parquet (IST naive, bar-start stamps, 09:15-15:29).
Kaggle (2015-01 -> 2026-05) before Upstox's first day, Upstox (2022-01 -> now) after. Prints overlap agreement."""
import pathlib, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAG = ROOT / "data/raw/intraday/kaggle_nifty_min"
UPX = ROOT / "data/raw/intraday/upstox"
NAMES = {"NIFTY 50": "nifty", "NIFTY BANK": "banknifty", "NIFTY FIN SERVICE": "finnifty",
         "NIFTY MID SELECT": "midcpnifty", "INDIA VIX": "vix"}


def session(df):
    t = df.index.time
    return df[(t >= pd.Timestamp("09:15").time()) & (t <= pd.Timestamp("15:29").time())]


for src, name in NAMES.items():
    k = pd.read_csv(KAG / f"{src}_minute.csv", parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()
    k = session(k[["open", "high", "low", "close"]])
    u = pd.read_parquet(UPX / f"{name}.parquet").set_index("ts").sort_index()
    u = session(u[["open", "high", "low", "close"]])
    both = k.close.to_frame("k").join(u.close.rename("u"), how="inner")
    rel = (both.k / both.u - 1).abs()
    print(f"{name}: overlap {len(both)} bars, median |diff| {rel.median():.2e}, p99 {rel.quantile(.99):.2e}, "
          f"bars >0.1% off: {(rel > 1e-3).sum()}")
    df = pd.concat([k[k.index < u.index.min().normalize()], u])
    df.to_parquet(ROOT / f"data/processed/minute_{name}.parquet")
    per_day = df.groupby(df.index.date).size()
    print(f"  -> {len(df)} bars {df.index.min()} .. {df.index.max()}, {len(per_day)} days, days<300 bars: {(per_day < 300).sum()}")
