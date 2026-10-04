"""Upstox public-data collectors (no token needed).
  python collect.py index            # backfill/extend 1-min index candles (2022-01 -> yesterday)
  python collect.py options          # today's 1-min candles for near-money index options (run after 15:35 IST)
  python collect.py options-backfill # full history of currently listed near-money contracts
"""
import sys, gzip, json, time, datetime as dt, pathlib, urllib.parse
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
    if df.empty:  # holiday / no bars at all: fetch() returns a frame without columns
        print("no bars to save", flush=True); return
    out = ROOT / "data/raw/opt_tape"; out.mkdir(parents=True, exist_ok=True)
    t = df.ts.dt.time
    df = df[(t >= dt.time(9, 15)) & (t <= dt.time(15, 29))]
    for day, g in df.groupby(df.ts.dt.date):
        f = out / f"{day:%Y%m%d}.parquet"
        if f.exists() and not overwrite:
            g = pd.concat([pd.read_parquet(f), g]).drop_duplicates(["ts", "symbol", "expiry", "strike", "opt"])
        g.to_parquet(f); print("saved", f.name, len(g), flush=True)


def _patient(path, tries=30):
    """Authenticated GET that waits out Upstox's 2000-requests/30-min limit (429) instead of giving up."""
    for _ in range(tries):
        try:
            return upstox.get(path, auth=True)
        except requests.HTTPError as e:
            if e.response.status_code != 429:
                raise
            print("429, sleeping 60s", flush=True); time.sleep(60)
    raise RuntimeError("rate limit did not clear")


def expired_backfill(sym, band, days, pause=1.0):
    """Real 1-min candles of EXPIRED options (Upstox, token needed), most recent expiry first, strikes within +-band of
    spot `days` before expiry, candles over the last `days` calendar days of life. One file per expiry (resumable).
    Returns False if the token died (401) so the caller stops."""
    out = ROOT / "data/raw/opt_tape_expired"; out.mkdir(parents=True, exist_ok=True)
    key = IDX[UNDERLYING[sym]]
    try:
        exps = sorted(upstox.get("/v2/expired-instruments/expiries", auth=True, instrument_key=key), reverse=True)
    except requests.HTTPError as e:
        print("expiries failed", sym, e.response.status_code, flush=True); return e.response.status_code != 401
    for e in exps:
        f = out / f"{sym}_{e}.parquet"
        if f.exists():
            continue
        E = dt.date.fromisoformat(e)
        try:
            spot = upstox.candles(key, "days", 1, E - dt.timedelta(days), E - dt.timedelta(days + 10)).close.iloc[-1]
            cons = upstox.get("/v2/expired-instruments/option/contract", auth=True, instrument_key=key, expiry_date=e)
            cons = [c for c in cons if abs(c["strike_price"] / spot - 1) <= band]
            parts = []
            for c in cons:
                k = urllib.parse.quote(c["instrument_key"], safe="")
                cs = _patient(f"/v2/expired-instruments/historical-candle/{k}/1minute/{E}/{E - dt.timedelta(days)}")["candles"]
                if cs:
                    d = pd.DataFrame(cs, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
                    parts.append(d.assign(symbol=sym, expiry=pd.Timestamp(E), strike=float(c["strike_price"]),
                                          opt=c["instrument_type"]))
                time.sleep(pause)
        except requests.HTTPError as err:
            print("stop at", sym, e, err.response.status_code, err.response.text[:120], flush=True)
            return err.response.status_code != 401
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
            df.to_parquet(f)
        print("saved", f.name, len(cons), "contracts", sum(map(len, parts)), "bars", flush=True)
    return True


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
    elif cmd == "expired":  # python collect.py expired NIFTY 0.02 7 [BANKNIFTY 0.02 30 ...]  (needs token)
        for sym, band, days in zip(sys.argv[2::3], sys.argv[3::3], sys.argv[4::3]):
            if not expired_backfill(sym, float(band), int(days)):
                break
