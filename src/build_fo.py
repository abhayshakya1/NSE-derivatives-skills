"""NSE F&O bhavcopies (old + UDiFF formats) -> data/processed/fo_index.parquet (index futures & options), or with `stock`
-> fo_stock.parquet (stock futures + every listed option strike of the two nearest expiries, so big moves keep marks).
One row per (date, symbol, expiry, strike, type)."""
import pathlib, zipfile, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nse_fo"
COLS = ["date", "symbol", "inst", "expiry", "strike", "opt", "open", "high", "low", "close", "settle", "oi", "chg_oi", "contracts", "underlying"]


def load(path, stock=False):
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open(z.namelist()[0]))
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"OPTIONTYPE": "OPTION_TYP"})  # header name in early (2005-07) bhavcopies
    if "TckrSymb" in df:  # UDiFF, from 2024-07-08
        df = df[df.FinInstrmTp.isin(["STO", "STF"] if stock else ["IDO", "IDF"])]
        out = pd.DataFrame({"date": df.TradDt, "symbol": df.TckrSymb, "inst": df.FinInstrmTp.str[2].map({"O": "OPT", "F": "FUT"}),
                            "expiry": df.XpryDt, "strike": df.StrkPric, "opt": df.OptnTp, "open": df.OpnPric,
                            "high": df.HghPric, "low": df.LwPric, "close": df.ClsPric, "settle": df.SttlmPric,
                            "oi": df.OpnIntrst, "chg_oi": df.ChngInOpnIntrst, "contracts": df.TtlTradgVol, "underlying": df.UndrlygPric})
    else:
        df = df[df.INSTRUMENT.isin(["OPTSTK", "FUTSTK"] if stock else ["OPTIDX", "FUTIDX"])]
        out = pd.DataFrame({"date": df.TIMESTAMP, "symbol": df.SYMBOL, "inst": df.INSTRUMENT.str[:3],
                            "expiry": df.EXPIRY_DT, "strike": df.STRIKE_PR,
                            "opt": df.OPTION_TYP.replace({"CA": "CE", "PA": "PE"}),  # CA/PA: American, pre-2011
                            "open": df.OPEN, "high": df.HIGH, "low": df.LOW, "close": df.CLOSE, "settle": df.SETTLE_PR,
                            "oi": df.OPEN_INT, "chg_oi": df.CHG_IN_OI, "contracts": df.CONTRACTS, "underlying": float("nan")})
    out["date"] = pd.to_datetime(out.date, format="mixed", dayfirst=False)
    out["expiry"] = pd.to_datetime(out.expiry, format="mixed")
    out.loc[out.inst == "FUT", ["strike", "opt"]] = [0.0, "FUT"]
    return out[COLS]


def load_stock(path):
    d = load(path, stock=True)
    o = d[d.inst == "OPT"]
    return pd.concat([d[d.inst == "FUT"], o[o.groupby("symbol").expiry.rank(method="dense") <= 2]], ignore_index=True)


INDEX_SYMBOL = {"nifty 50": "NIFTY", "nifty bank": "BANKNIFTY", "nifty financial services": "FINNIFTY",
                "nifty midcap select": "MIDCPNIFTY", "nifty next 50": "NIFTYNXT50", "india vix": "VIX"}


def build_index_daily():
    """Official NSE index OHLC per day -> data/processed/index_daily.parquet (close = expiry settlement price)."""
    parts = []
    for f in sorted((ROOT / "data/raw/nse_idx").glob("*.csv")):
        d = pd.read_csv(f)
        d = d[d["Index Name"].str.strip().str.lower().isin(INDEX_SYMBOL)]
        parts.append(pd.DataFrame({"date": pd.Timestamp(f.stem), "symbol": d["Index Name"].str.strip().str.lower().map(INDEX_SYMBOL),
                                   "open": pd.to_numeric(d["Open Index Value"], errors="coerce"),
                                   "high": pd.to_numeric(d["High Index Value"], errors="coerce"),
                                   "low": pd.to_numeric(d["Low Index Value"], errors="coerce"),
                                   "close": pd.to_numeric(d["Closing Index Value"], errors="coerce")}))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(ROOT / "data/processed/index_daily.parquet")
    print(df.groupby("symbol").date.agg(["min", "max", "count"]))


def build_participant():
    """NSE participant-wise OI (contracts) -> data/processed/participant_oi.parquet: date, who, <columns as NSE names>."""
    parts = []
    for f in sorted((ROOT / "data/raw/nse_part").glob("*.csv")):
        d = pd.read_csv(f, skiprows=1)
        d.columns = d.columns.str.strip().str.lower().str.replace(" ", "_")
        d = d[d.client_type.isin(["Client", "DII", "FII", "Pro"])].rename(columns={"client_type": "who"})
        parts.append(d.assign(date=pd.Timestamp(f.stem)))
    df = pd.concat(parts, ignore_index=True)
    num = [c for c in df.columns if c not in ("who", "date")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df.to_parquet(ROOT / "data/processed/participant_oi.parquet")
    print(df.groupby("who").date.agg(["min", "max", "count"]), "\ncolumns:", num)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["idx"]:
        build_index_daily(); build_participant(); sys.exit()
    if sys.argv[1:2] == ["stock"]:  # optional: stock RAW_DIR OUT_NAME (S2P pre-sample: data/raw/nse_fo_pre fo_stock_pre)
        from multiprocessing import Pool
        raw, name = (ROOT / sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else (RAW, "fo_stock")
        with Pool(16) as pool:
            df = pd.concat(pool.map(load_stock, sorted(raw.glob("*.csv.zip"))), ignore_index=True)
        df.to_parquet(ROOT / f"data/processed/{name}.parquet")
        print(len(df), "rows", df.date.min().date(), "->", df.date.max().date(), df.symbol.nunique(), "symbols")
        print(df.groupby("inst").size().to_dict(), "| traded share of option rows:", round(float((df[df.inst == "OPT"].contracts > 0).mean()), 3))
        sys.exit()
    # optional: index RAW_DIR OUT_NAME (D1 pre-sample: data/raw/nse_fo_pre fo_index_pre); default = the daily fo_index
    raw, name = (ROOT / sys.argv[2], sys.argv[3]) if sys.argv[1:2] == ["index"] and len(sys.argv) > 3 else (RAW, "fo_index")
    files = sorted(raw.glob("*.csv.zip"))
    df = pd.concat(map(load, files), ignore_index=True)
    stem_dates = pd.to_datetime([f.name[:8] for f in files])
    assert set(df.date.dt.normalize().unique()) <= set(stem_dates), "date column disagrees with filename"
    df.to_parquet(ROOT / f"data/processed/{name}.parquet")
    print(len(df), "rows", df.date.min().date(), "->", df.date.max().date(), df.date.nunique(), "days")
    print(df.groupby(["symbol", "inst"]).size())
