"""BSE index derivatives (SENSEX/BANKEX) -> the same schema as NSE's fo_index:
  data/processed/fo_bse.parquet          EOD index futures/options (UDiFF CSV 2024+, older bhavcopy zip 2023)
  data/processed/bse_index_daily.parquet daily SENSEX/BANKEX OHLC (Upstox public daily candles; close = settlement)
  data/processed/minute_sensex.parquet   1-min SENSEX (Upstox, 2022+)"""
import zipfile, datetime as dt
import numpy as np, pandas as pd
import upstox
from build_fo import ROOT, COLS

RAW = ROOT / "data/raw/bse_fo"


def load(path):
    date = pd.Timestamp(path.stem)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        df = df[df.FinInstrmTp.isin(["IDO", "IDF"])]
        out = pd.DataFrame({"symbol": df.TckrSymb, "inst": df.FinInstrmTp.map({"IDO": "OPT", "IDF": "FUT"}),
                            "expiry": pd.to_datetime(df.XpryDt), "strike": df.StrkPric, "opt": df.OptnTp,
                            "open": df.OpnPric, "high": df.HghPric, "low": df.LwPric, "close": df.ClsPric,
                            "settle": df.SttlmPric, "oi": df.OpnIntrst, "chg_oi": df.ChngInOpnIntrst,
                            "contracts": df.TtlTradgVol, "underlying": df.UndrlygPric})
    else:
        with zipfile.ZipFile(path) as z:
            df = pd.read_csv(z.open(z.namelist()[0]), encoding="utf-8-sig", encoding_errors="replace")  # one file has a BOM
        df.columns = df.columns.str.strip()
        df = df[df["Contract Type"].str.strip().isin(["IO", "IF"])]
        num = lambda c: pd.to_numeric(df[c], errors="coerce")
        out = pd.DataFrame({"symbol": df.Symbol.str.extract(r"^(SENSEX50|SENSEX|BANKEX)")[0],  # SENSEX50 is a different index
                            "inst": df["Contract Type"].str.strip().map({"IO": "OPT", "IF": "FUT"}),
                            "expiry": pd.to_datetime(df.Expiry.str.strip(), format="mixed", dayfirst=True), "strike": num("Strike"),
                            "opt": df["Option Type"].str.strip().map({"CALL": "CE", "PUT": "PE"}),
                            "open": num("Open"), "high": num("High"), "low": num("Low"), "close": num("Close"),
                            "settle": num("Close"), "oi": num("Open Interest"), "chg_oi": num("Change in OI"),
                            "contracts": num("Contracts Traded"), "underlying": np.nan})
    out = out[out.symbol.isin(["SENSEX", "BANKEX"])].assign(date=date)
    out.loc[out.inst == "FUT", ["strike", "opt"]] = [0.0, "FUT"]
    return out[COLS]


if __name__ == "__main__":
    files = sorted(RAW.glob("*.*"))
    fo = pd.concat(map(load, files), ignore_index=True)
    fo.to_parquet(ROOT / "data/processed/fo_bse.parquet")
    print("fo_bse", len(fo), fo.date.min().date(), "->", fo.date.max().date(), fo.date.nunique(), "days")
    print(fo.groupby(["symbol", "inst"]).size().to_string())
    parts = []
    for sym in ("SENSEX", "BANKEX"):
        for a, b in (("2016-01-01", "2020-12-31"), ("2021-01-01", str(dt.date.today()))):
            d = upstox.candles(f"BSE_INDEX|{sym}", "days", 1, b, a)
            parts.append(d.assign(symbol=sym, date=d.ts.dt.normalize())[["date", "symbol", "open", "high", "low", "close"]])
    idx = pd.concat(parts).drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    idx.to_parquet(ROOT / "data/processed/bse_index_daily.parquet")
    print(idx.groupby("symbol").date.agg(["min", "max", "count"]).to_string())
    m = pd.read_parquet(ROOT / "data/raw/intraday/upstox/sensex.parquet").set_index("ts").sort_index()
    t = m.index.time
    m = m[(t >= dt.time(9, 15)) & (t <= dt.time(15, 29))][["open", "high", "low", "close"]]
    m.to_parquet(ROOT / "data/processed/minute_sensex.parquet")
    print("minute_sensex", len(m), m.index.min(), m.index.max())
