"""Kaggle 1-min index CSVs -> data/processed/minute_<name>.parquet (IST naive timestamps, 09:15-15:29 only)."""
import pathlib, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/intraday/kaggle_nifty_min"
NAMES = {"NIFTY 50": "nifty", "NIFTY BANK": "banknifty", "NIFTY FIN SERVICE": "finnifty",
         "NIFTY MID SELECT": "midcpnifty", "INDIA VIX": "vix"}

for src, name in NAMES.items():
    df = pd.read_csv(SRC / f"{src}_minute.csv", parse_dates=["date"]).drop_duplicates("date").sort_values("date")
    t = df.date.dt.time
    df = df[(t >= pd.Timestamp("09:15").time()) & (t <= pd.Timestamp("15:29").time())]
    df = df.drop(columns="volume").set_index("date")
    df.to_parquet(ROOT / f"data/processed/minute_{name}.parquet")
    per_day = df.groupby(df.index.date).size()
    print(name, len(df), df.index.min(), df.index.max(), "days", len(per_day), "median bars/day", per_day.median(), "days<300 bars", (per_day < 300).sum())
