"""Upstox public-data collectors (no token needed).
  python collect.py index            # backfill/extend 1-min index candles (2022-01 -> yesterday)
  python collect.py options          # today's 1-min candles for near-money index options (run after 15:35 IST)
  python collect.py options-backfill # full history of currently listed near-money contracts
"""
import sys, gzip, json, time, datetime as dt, pathlib
import pandas as pd, requests
import upstox

ROOT = pathlib.Path(__file__).resolve().parents[1]
IDX = {"nifty": "NSE_INDEX|Nifty 50", "banknifty": "NSE_INDEX|Nifty Bank", "finnifty": "NSE_INDEX|Nifty Fin Service",
       "midcpnifty": "NSE_INDEX|NIFTY MID SELECT", "vix": "NSE_INDEX|India VIX", "sensex": "BSE_INDEX|SENSEX"}
UNDERLYING = {"NIFTY": "nifty", "BANKNIFTY": "banknifty", "FINNIFTY": "finnifty", "MIDCPNIFTY": "midcpnifty", "SENSEX": "sensex"}
BAND, MAX_DAYS = 0.08, 35  # strikes within +-8% of spot, expiries within 35 days


def index_backfill():
    out = ROOT / "data/raw/intraday/upstox"; out.mkdir(parents=True, exist_ok=True)
    yday = dt.date.today() - dt.timedelta(1)
    for name, key in IDX.items():
        f = out / f"{name}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        start = (old.ts.max().date() + dt.timedelta(1)) if old is not None else dt.date(2022, 1, 1)
        parts = [old] if old is not None else []
        while start <= yday:
            end = min(yday, (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date())
            parts.append(upstox.candles(key, "minutes", 1, end, start)); time.sleep(0.2)
            start = end + dt.timedelta(1)
        df = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
        df.to_parquet(f); print(name, len(df), df.ts.min(), df.ts.max(), flush=True)


def listed_contracts():
    rows = []
    for exch in ("NSE", "BSE"):
        r = requests.get(f"https://assets.upstox.com/market-quote/instruments/exchange/{exch}.json.gz", timeout=60)
        rows += [i for i in json.loads(gzip.decompress(r.content)) if i.get("instrument_type") in ("CE", "PE")
                 and i.get("underlying_symbol") in UNDERLYING and i.get("segment") in ("NSE_FO", "BSE_FO")]
    df = pd.DataFrame(rows)
    df["expiry"] = pd.to_datetime(df.expiry, unit="ms").dt.normalize()
    return df[["instrument_key", "trading_symbol", "underlying_symbol", "expiry", "strike_price", "instrument_type", "lot_size"]]


def near_money(df):
    spot = {s: upstox.candles(IDX[n], "days", 1, dt.date.today(), dt.date.today() - dt.timedelta(10)).close.iloc[-1]
            for s, n in UNDERLYING.items()}
    s = df.underlying_symbol.map(spot)
    keep = ((df.strike_price / s - 1).abs() <= BAND) & (df.expiry <= pd.Timestamp.today().normalize() + pd.Timedelta(days=MAX_DAYS))
    return df[keep]


def fetch(contracts, fn):
    parts = []
    for i, c in enumerate(contracts.itertuples()):
        try:
            d = fn(c.instrument_key)
        except requests.HTTPError as e:
            print("skip", c.trading_symbol, e, flush=True); continue
        if len(d):
            parts.append(d.assign(symbol=c.underlying_symbol, expiry=c.expiry, strike=c.strike_price, opt=c.instrument_type))
        time.sleep(0.1)
        if i % 200 == 0:
            print(i, "/", len(contracts), flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def save_by_day(df, overwrite):
    out = ROOT / "data/raw/opt_tape"; out.mkdir(parents=True, exist_ok=True)
    t = df.ts.dt.time
    df = df[(t >= dt.time(9, 15)) & (t <= dt.time(15, 29))]
    for day, g in df.groupby(df.ts.dt.date):
        f = out / f"{day:%Y%m%d}.parquet"
        if f.exists() and not overwrite:
            g = pd.concat([pd.read_parquet(f), g]).drop_duplicates(["ts", "symbol", "expiry", "strike", "opt"])
        g.to_parquet(f); print("saved", f.name, len(g), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "index":
        index_backfill()
    elif cmd == "options":
        save_by_day(fetch(near_money(listed_contracts()), upstox.intraday), overwrite=True)
    elif cmd == "options-backfill":  # 1-min requests are capped at ~30 days, so walk back in 30-day windows
        y = dt.date.today() - dt.timedelta(1)
        windows = [(y - dt.timedelta(30 * i), y - dt.timedelta(30 * i + 29)) for i in range(3)]
        save_by_day(fetch(near_money(listed_contracts()),
                          lambda k: pd.concat([upstox.candles(k, "minutes", 1, a, b) for a, b in windows])), overwrite=False)
