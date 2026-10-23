"""D1 market-data stream (READ-ONLY quotes) -> training data for later models. One part file per flush:
  runs/stream/YYYYMMDD/chain_HHMMSS.parquet  full option chains (bid/ask/OI/vol/IV/greeks), every 60 s
  runs/stream/YYYYMMDD/tick_HHMMSS.parquet   5-level depth + volume/OI for index futures, indices, NIFTY heavyweights, every 5 s
  python stream.py run    # 09:15-15:30 IST
  python stream.py demo   # offline self-check"""
import datetime as dt
import sys
import time

import pandas as pd

import lib
import paper
import upstox

OUT = lib.ROOT / "runs/stream"
CHAIN_EVERY, TICK_EVERY, FLUSH_EVERY = 60, 5, 300
END = dt.time(15, 30)
UNDER = {"NIFTY": "NSE_INDEX|Nifty 50", "BANKNIFTY": "NSE_INDEX|Nifty Bank", "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
         "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT", "SENSEX": "BSE_INDEX|SENSEX", "BANKEX": "BSE_INDEX|BANKEX"}
INDICES = ["NSE_INDEX|India VIX", "NSE_INDEX|Nifty IT", "NSE_INDEX|Nifty Auto", "NSE_INDEX|Nifty Pharma",
           "NSE_INDEX|Nifty Metal", "NSE_INDEX|Nifty FMCG", "NSE_INDEX|Nifty Energy", "NSE_INDEX|Nifty Realty",
           "NSE_INDEX|Nifty PSU Bank", "NSE_INDEX|Nifty Next 50"]
# ponytail: hand-picked NIFTY heavyweights (~60% of index weight); refresh at the semi-annual index rebalance
HEAVY = ["HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "BHARTIARTL", "LT", "ITC", "TCS", "SBIN", "AXISBANK",
         "KOTAKBANK", "M&M", "BAJFINANCE", "HINDUNILVR", "SUNPHARMA", "MARUTI", "HCLTECH", "NTPC", "TMPV", "ULTRACEMCO"]
MCX = ["CRUDEOIL", "GOLD", "SILVER", "NATURALGAS"]  # global risk / commodity cues, near-month futures


def tick_universe():
    keys = dict(UNDER) | {k.split("|")[1]: k for k in INDICES}
    for exch, seg, names in (("NSE", "NSE_FO", UNDER), ("BSE", "BSE_FO", UNDER), ("MCX", "MCX_FO", MCX)):
        f = paper.instruments(exch)
        fut = f[(f.segment == seg) & (f.instrument_type == "FUT") & f.underlying_symbol.isin(names)].copy()
        fut = fut[fut.expiry == fut.groupby("underlying_symbol").expiry.transform("min")]
        keys |= {f"{s}_FUT": k for s, k in zip(fut.underlying_symbol, fut.instrument_key)}
        if seg == "NSE_FO":
            eq = f[(f.segment == "NSE_EQ") & (f.instrument_type == "EQ") & f.trading_symbol.isin(HEAVY)]
            keys |= dict(zip(eq.trading_symbol, eq.instrument_key))
    return keys  # name -> instrument_key


def flat_quote(name, v, now):
    r = {"ts": now, "name": name, "ltp": v.get("last_price"), "volume": v.get("volume"), "oi": v.get("oi"),
         "avg_px": v.get("average_price"), "tbq": v.get("total_buy_quantity"), "tsq": v.get("total_sell_quantity"),
         "ltt": v.get("last_trade_time")}
    d = v.get("depth") or {}
    for side, p in (("buy", "b"), ("sell", "a")):
        for i, lvl in enumerate((d.get(side) or [])[:5], 1):
            r[f"{p}{i}"], r[f"{p}{i}q"], r[f"{p}{i}n"] = lvl.get("price"), lvl.get("quantity"), lvl.get("orders")
    return r


def ticks(keys, now):
    q = upstox.get("/v2/market-quote/quotes", auth=True, instrument_key=",".join(keys.values()))
    by = {v.get("instrument_token"): v for v in q.values()}
    return [flat_quote(n, by[k], now) for n, k in keys.items() if k in by]


def flat_chain(rows, sym, now):
    out = []
    for s in rows:
        for opt, leg in (("CE", s.get("call_options")), ("PE", s.get("put_options"))):
            if not leg:
                continue
            m, g = leg.get("market_data") or {}, leg.get("option_greeks") or {}
            out.append({"ts": now, "symbol": sym, "expiry": s["expiry"], "strike": s["strike_price"], "opt": opt,
                        "spot": s.get("underlying_spot_price"), "bid": m.get("bid_price"), "bid_qty": m.get("bid_qty"),
                        "ask": m.get("ask_price"), "ask_qty": m.get("ask_qty"), "ltp": m.get("ltp"),
                        "volume": m.get("volume"), "oi": m.get("oi"), "prev_oi": m.get("prev_oi"),
                        "iv": g.get("iv"), "delta": g.get("delta"), "gamma": g.get("gamma"),
                        "theta": g.get("theta"), "vega": g.get("vega")})
    return out


def expiries():
    ex = {}
    for sym, k in UNDER.items():
        c = upstox.get("/v2/option/contract", auth=True, instrument_key=k)
        ex[sym] = sorted({x["expiry"] for x in c if x["expiry"] >= f"{dt.date.today()}"})[:2]
    return ex


def chains(exps, now):
    out = []
    for sym, es in exps.items():
        for e in es:
            out += flat_chain(upstox.get("/v2/option/chain", auth=True, instrument_key=UNDER[sym], expiry_date=e), sym, now)
    return out


def run():
    today = dt.date.today()
    if paper.next_session(today - dt.timedelta(1)) != today:
        print(today, "is not a trading session"); return
    d = OUT / f"{today:%Y%m%d}"
    d.mkdir(parents=True, exist_ok=True)
    parts = sorted(d.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if parts and time.time() - parts[-1].stat().st_mtime < 900:
        print(d.name, "already streaming"); return  # live instance flushes every 300 s
    keys, exps = tick_universe(), expiries()
    print("ticks", len(keys), "| chains", exps, flush=True)
    buf = {"tick": [], "chain": []}
    last = {"chain": 0.0, "flush": time.time()}
    while dt.datetime.now().time() <= END:
        t0 = time.time()
        now = dt.datetime.now().replace(microsecond=0)
        try:
            buf["tick"] += ticks(keys, now)
            if t0 - last["chain"] >= CHAIN_EVERY:
                buf["chain"] += chains(exps, now); last["chain"] = t0
        except Exception as e:  # keep streaming through transient API errors
            print(now.strftime("%H:%M:%S"), "ERR", repr(e)[:200], flush=True); time.sleep(10)
        if time.time() - last["flush"] >= FLUSH_EVERY or dt.datetime.now().time() > END:
            flush(d, buf, now); last["flush"] = time.time()
        time.sleep(max(0.5, TICK_EVERY - (time.time() - t0)))
    flush(d, buf, dt.datetime.now())


def flush(d, buf, now):
    for kind, rows in buf.items():
        if rows:
            pd.DataFrame(rows).to_parquet(d / f"{kind}_{now:%H%M%S}.parquet")
    print(now.strftime("%H:%M:%S"), {k: len(v) for k, v in buf.items()}, flush=True)
    buf["tick"], buf["chain"] = [], []


def demo():
    now = dt.datetime(2026, 1, 5, 10)
    q = {"last_price": 100.0, "volume": 5, "depth": {"buy": [{"price": 99.9, "quantity": 10, "orders": 2}] * 5,
                                                    "sell": [{"price": 100.1, "quantity": 7, "orders": 1}] * 5}}
    r = flat_quote("X", q, now)
    assert r["b5"] == 99.9 and r["a1q"] == 7 and r["a5n"] == 1, r
    ch = [{"expiry": "2026-01-08", "strike_price": 23000.0, "underlying_spot_price": 23010.0,
           "call_options": {"market_data": {"bid_price": 50, "ask_price": 51, "oi": 9}, "option_greeks": {"iv": 14.2}},
           "put_options": None}]
    rows = flat_chain(ch, "NIFTY", now)
    assert len(rows) == 1 and rows[0]["opt"] == "CE" and rows[0]["iv"] == 14.2 and rows[0]["oi"] == 9, rows
    print("demo ok")


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
