"""OB1 forward paper learning track (owner yes 2026-12-04 ~08:15): UNCHANGED R3 first-hour trend rule, live quotes.
PAPER ONLY, read-only market data (upstox.get GET allowlist). No orders, ever.
Rule (= ob1_it2.day_rows R3): o = 09:15 bar open; s = close of last bar before 10:30; vwap = expanding mean of
(H+L+C)/3 over bars before 10:30. Signal if |s/o-1| > 0.4% and sign(s - vwap) == sign(move); side = CE if up else PE.
Fill: ATM K = round(s/step)*step, nearest expiry >= today; buy live ASK ~10:30, sell same contract at live BID 15:15;
lib.fees both legs; 1 lot; <=1 trade/symbol/day. NIFTY+BANKNIFTY primary, SENSEX reported separately.
Shadow: same contract/time, random side (seeded by day+symbol). Both CE and PE are quoted every day for the record.
  python ob1_fwd.py run   -> runs/ob1/fwd_trades.csv (one row per symbol per day, signal or not)
  python ob1_fwd.py demo  -> self-check of the signal"""
import datetime as dt
import sys
import time
import urllib.parse
import zlib
import numpy as np
import pandas as pd
import lib
import upstox
from stream import UNDER, flat_chain

SYMS = {"NIFTY": 50, "BANKNIFTY": 100, "SENSEX": 100}
OUT = lib.ROOT / "runs/ob1/fwd_trades.csv"


def signal(bars, d):
    """bars: 1-min index bars (ts = bar start). Returns (move, s1030, vwap1030, side) with side None if no trade."""
    b = bars[bars.ts < pd.Timestamp(f"{d} 10:30")]
    if b.empty or b.ts.iloc[0].strftime("%H:%M") != "09:15":
        return np.nan, np.nan, np.nan, None
    o, s = b.open.iloc[0], b.close.iloc[-1]
    v = ((b.high + b.low + b.close) / 3).mean()
    m = s / o - 1
    side = ("CE" if m > 0 else "PE") if abs(m) > 0.004 and np.sign(s - v) == np.sign(m) else None
    return m, s, v, side


def bars(sym):
    k = urllib.parse.quote(UNDER[sym], safe="")
    c = upstox.get(f"/v3/historical-candle/intraday/{k}/minutes/1", auth=True)["candles"]
    df = pd.DataFrame(c, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    df["ts"] = pd.to_datetime(df.ts).dt.tz_localize(None)
    return df.sort_values("ts").reset_index(drop=True)


def quotes(sym, expiry, K):
    rows = flat_chain(upstox.get("/v2/option/chain", auth=True, instrument_key=UNDER[sym], expiry_date=expiry), sym, None)
    q = {r["opt"]: r for r in rows if r["strike"] == K}
    return {o: (q.get(o, {}).get("bid"), q.get(o, {}).get("ask")) for o in ("CE", "PE")}


def wait_until(hhmm_ss):
    t = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(hhmm_ss))
    while (s := (t - dt.datetime.now()).total_seconds()) > 0:
        time.sleep(min(s, 30))


def pnl(ask, bid, lot):
    if not ask or not bid or ask <= 0 or bid <= 0:
        return np.nan
    return float((bid - ask) * lot - lib.fees(ask, lot) - lib.fees(bid, -lot))


def run():
    d = dt.date.today()
    wait_until("10:30:20")
    rows = []
    for sym, step in SYMS.items():
        r = {"day": str(d), "sym": sym, "primary": sym != "SENSEX"}
        try:
            m, s, v, side = signal(bars(sym), d)
            exp = sorted({x["expiry"] for x in upstox.get("/v2/option/contract", auth=True, instrument_key=UNDER[sym])
                          if x["expiry"] >= str(d)})[0]
            K = round(s / step) * step
            q = quotes(sym, exp, K)
            shadow = "CE" if np.random.default_rng(zlib.crc32(f"{d}{sym}".encode())).random() < 0.5 else "PE"
            r |= {"move": m, "s1030": s, "vwap1030": v, "side": side, "shadow": shadow, "expiry": exp, "K": K,
                  "ts_in": dt.datetime.now().strftime("%H:%M:%S"), "ce_ask": q["CE"][1], "pe_ask": q["PE"][1]}
        except Exception as e:  # keep going; a failed symbol is logged, not skipped silently
            r["err_in"] = str(e)[:120]
        rows.append(r)
        print(r, flush=True)
    wait_until("15:15:00")
    for r in rows:
        if "K" not in r:
            continue
        try:
            q = quotes(r["sym"], r["expiry"], r["K"])
            r |= {"ts_out": dt.datetime.now().strftime("%H:%M:%S"), "ce_bid": q["CE"][0], "pe_bid": q["PE"][0]}
            lot = lib.LOT[r["sym"]]
            r["pnl_ce"], r["pnl_pe"] = pnl(r["ce_ask"], r["ce_bid"], lot), pnl(r["pe_ask"], r["pe_bid"], lot)
            r["pnl"] = r[f"pnl_{r['side'].lower()}"] if r["side"] else np.nan
            r["pnl_shadow"] = r[f"pnl_{r['shadow'].lower()}"] if r["side"] else np.nan
        except Exception as e:
            r["err_out"] = str(e)[:120]
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(df.to_string(index=False))


def demo():
    d = "2026-01-05"
    ts = pd.date_range(f"{d} 09:15", f"{d} 15:29", freq="min")
    up = np.linspace(100, 105, len(ts))  # ~+1% by 10:30, above its own average -> CE
    b = pd.DataFrame({"ts": ts, "open": up, "high": up, "low": up, "close": up})
    assert signal(b, d)[3] == "CE"
    b2 = b.assign(**{c: 200 - b[c] for c in ("open", "high", "low", "close")})
    assert signal(b2, d)[3] == "PE"
    flat = b.assign(open=100.0, high=100.1, low=99.9, close=100.0)
    assert signal(flat, d)[3] is None
    assert signal(b[b.ts >= f"{d} 09:20"], d)[3] is None  # missing 09:15 bar -> no trade
    assert np.isnan(pnl(0, 10, 65)) and pnl(100, 110, 65) < 650
    print("demo ok")


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
