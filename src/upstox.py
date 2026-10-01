"""READ-ONLY Upstox market-data client.

Hard rule from the account owner: never place/modify/cancel orders, never touch holdings, positions, funds or margin.
Enforced here: only HTTP GET, and only to market-data path prefixes in ALLOWED. There is no POST/PUT/DELETE code path.
"""
import os, time, pathlib, urllib.parse, requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "https://api.upstox.com"
ALLOWED = ("/v2/historical-candle/", "/v3/historical-candle/", "/v2/market-quote/", "/v3/market-quote/",
           "/v2/option/chain", "/v2/option/contract", "/v2/expired-instruments/", "/v2/market/holidays",
           "/v2/market/timings", "/v2/market/status")
_s = requests.Session()
_s.headers.update({"Accept": "application/json"})


def _token():
    """First `<anything with 'token'> = value` line in .env (tolerates spaces/typos in the key name)."""
    for f in (ROOT / ".env", ROOT.parent / ".env"):
        if f.exists():
            for line in f.read_text().splitlines():
                k, sep, v = line.partition("=")
                if sep and "token" in k.lower():
                    return v.strip().strip("'\"")
    return os.environ.get("UPSTOX_ACCESS_TOKEN")


def get(path, auth=False, **params):
    if not path.startswith(ALLOWED) or ".." in path:
        raise PermissionError(f"blocked non-market-data endpoint: {path}")
    headers = {}
    if auth:
        tok = _token()
        if not tok:
            raise RuntimeError("no UPSTOX_ACCESS_TOKEN in .env")
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(5):
        try:
            r = _s.get(BASE + path, params=params, headers=headers, timeout=30)
        except (requests.ConnectionError, requests.Timeout):  # incl. transient SSL errors (seen 2026-10-01)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt); continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt); continue
        r.raise_for_status()
        return r.json()["data"]
    r.raise_for_status()


def candles(key, unit, n, to_date, from_date, auth=False):
    """v3 candles as a DataFrame [ts, open, high, low, close, volume, oi]. unit: minutes|hours|days."""
    import pandas as pd
    k = urllib.parse.quote(key, safe="")
    c = get(f"/v3/historical-candle/{k}/{unit}/{n}/{to_date}/{from_date}", auth=auth)["candles"]
    df = pd.DataFrame(c, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
    return df.sort_values("ts").reset_index(drop=True)


def intraday(key, unit="minutes", n=1):
    import pandas as pd
    k = urllib.parse.quote(key, safe="")
    c = get(f"/v3/historical-candle/intraday/{k}/{unit}/{n}")["candles"]
    df = pd.DataFrame(c, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
    return df.sort_values("ts").reset_index(drop=True)


if __name__ == "__main__":
    for bad in ("/v2/order/place", "/v3/order/place", "/v2/portfolio/long-term-holdings", "/v2/user/get-funds-and-margin",
                "/v2/portfolio/short-term-positions", "/v2/order/cancel", "/v2/historical-candle/../order/place"):
        try:
            get(bad); raise AssertionError(f"not blocked: {bad}")
        except PermissionError:
            pass
    df = candles("NSE_INDEX|Nifty 50", "days", 1, "2026-09-28", "2026-09-21")
    print("guard ok; Nifty daily sample:\n", df.tail(3).to_string(index=False))
