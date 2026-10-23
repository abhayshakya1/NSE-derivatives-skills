"""NSE/BSE market clock, quotes and price alerts (READ-ONLY; India port of trader-alerts). Alerts never trade.
  python nse_alerts.py clock                      # NSE/NFO/BSE/BFO status, today's hours, next holidays
  python nse_alerts.py quote NIFTY SENSEX RELIANCE
  python nse_alerts.py add --symbol NIFTY --above 23000 | --below 22000 | --pct 1.5
  python nse_alerts.py check | list | reset ID
  python nse_alerts.py demo"""
import argparse
import datetime as dt
import json
import sys

import lib
import upstox

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
INDEX = {"NIFTY": "NSE_INDEX|Nifty 50", "BANKNIFTY": "NSE_INDEX|Nifty Bank", "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
         "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT", "VIX": "NSE_INDEX|India VIX", "SENSEX": "BSE_INDEX|SENSEX",
         "BANKEX": "BSE_INDEX|BANKEX"}
DIR = lib.ROOT / "runs/alerts"
RULES, STATE = DIR / "rules.json", DIR / "state.json"


def load(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def save(p, obj):
    DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str))


def key_for(sym):
    sym = sym.upper()
    if "|" in sym:
        return sym
    if sym in INDEX:
        return INDEX[sym]
    import paper
    eq = paper.instruments("NSE")
    hit = eq[(eq.segment == "NSE_EQ") & (eq.trading_symbol == sym)]
    if hit.empty:
        sys.exit(f"unknown symbol {sym}")
    return hit.instrument_key.iloc[0]


def quotes(syms):
    keys = {s.upper(): key_for(s) for s in syms}
    q = upstox.get("/v3/market-quote/ltp", auth=True, instrument_key=",".join(keys.values()))
    by = {v.get("instrument_token"): v for v in q.values()}
    return {s: by.get(k, {}) for s, k in keys.items()}


def clock():
    now = dt.datetime.now(IST)
    for ex in ("NSE", "NFO", "BSE", "BFO"):
        s = upstox.get(f"/v2/market/status/{ex}", auth=True)
        print(f"{ex:4} {s.get('status')}")
    t = upstox.get(f"/v2/market/timings/{now:%Y-%m-%d}", auth=True)
    for r in t:
        if r["exchange"] in ("NSE", "NFO", "BSE", "BFO"):
            a, b = (dt.datetime.fromtimestamp(r[k] / 1000, IST).strftime("%H:%M") for k in ("start_time", "end_time"))
            print(f"{r['exchange']:4} today {a}-{b} IST")
    if not t:
        print(f"{now:%a %d %b}: no session today (weekend or holiday)")
    hol = [h for h in upstox.get("/v2/market/holidays", auth=True)
           if h.get("holiday_type") == "TRADING_HOLIDAY" and h["date"] >= f"{now:%Y-%m-%d}"]
    for h in hol[:3]:
        print("holiday", h["date"], h.get("description"), "closed:", ",".join(h.get("closed_exchanges") or []))


def fires(rule, ltp, prev_close):
    if rule.get("above") is not None:
        return ltp >= rule["above"]
    if rule.get("below") is not None:
        return ltp <= rule["below"]
    if rule.get("pct") is not None and prev_close:
        return abs(ltp / prev_close - 1) * 100 >= rule["pct"]
    return False


def check():
    rules, state = load(RULES, []), load(STATE, {})
    live = [r for r in rules if r["id"] not in state]
    if not live:
        print("no armed alerts"); return 1
    q = quotes({r["symbol"] for r in live})
    rang = 0
    for r in live:
        v = q.get(r["symbol"], {})
        ltp, cp = v.get("last_price"), v.get("cp")
        if ltp is not None and fires(r, ltp, cp):
            state[r["id"]] = f"{dt.datetime.now(IST):%Y-%m-%d %H:%M} at {ltp}"
            print(f"RANG {r['id']}: {r['symbol']} {ltp}" + (f"  ({r['note']})" if r.get("note") else ""))
            rang += 1
    save(STATE, state)
    if not rang:
        print("nothing hit")
    return 0 if rang else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clock", "quote", "add", "check", "list", "reset", "demo"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--symbol"); ap.add_argument("--above", type=float); ap.add_argument("--below", type=float)
    ap.add_argument("--pct", type=float); ap.add_argument("--note")
    a = ap.parse_args()
    if a.cmd == "clock":
        clock()
    elif a.cmd == "quote":
        for s, v in quotes(a.args).items():
            print(f"{s:12} {v.get('last_price')}  prev close {v.get('cp')}")
    elif a.cmd == "add":
        kind = next(k for k in ("above", "below", "pct") if getattr(a, k) is not None)
        rid = f"{a.symbol.lower()}-{kind}-{getattr(a, kind):g}"
        rules = [r for r in load(RULES, []) if r["id"] != rid]
        rules.append({"id": rid, "symbol": a.symbol.upper(), kind: getattr(a, kind), "note": a.note})
        save(RULES, rules); print("added", rid)
    elif a.cmd == "check":
        sys.exit(check())
    elif a.cmd == "list":
        st = load(STATE, {})
        for r in load(RULES, []):
            print(r["id"], "RANG " + st[r["id"]] if r["id"] in st else "armed")
    elif a.cmd == "reset":
        st = load(STATE, {}); st.pop(a.args[0], None); save(STATE, st); print("re-armed", a.args[0])
    else:
        demo()


def demo():
    assert fires({"above": 100}, 100.0, None) and not fires({"above": 100}, 99.9, None)
    assert fires({"below": 50}, 49, None) and not fires({"below": 50}, 51, None)
    assert fires({"pct": 1}, 101.2, 100) and fires({"pct": 1}, 98.9, 100) and not fires({"pct": 1}, 100.5, 100)
    assert key_for("nifty") == "NSE_INDEX|Nifty 50"
    print("demo ok")


if __name__ == "__main__":
    main()
