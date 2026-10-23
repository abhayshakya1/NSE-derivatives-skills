"""Pre-trade risk gate for PROPOSED PAPER F&O orders (India port of trader-risk). Never places anything.
Orders JSON: [{"symbol": "NIFTY", "opt": "CE|PE|FUT", "strike": 23000, "expiry": "2026-10-27", "side": "buy|sell",
               "lots": 1, "price": 120.5, "group": "spread-1"}]   ("group" ties legs of one spread together)
  python fo_risk.py check orders.json [--config cfg.json] [--no-write]
  python fo_risk.py demo"""
import argparse
import datetime as dt
import json
import sys

import pandas as pd

import lib

DEFAULTS = {"max_lots": 2, "max_premium_per_order": 50000, "max_orders_per_day": 40, "allow_naked_short": False,
            "allow_futures": True, "blocked": []}
OUT = lib.ROOT / "runs/risk"


def contracts(symbols):
    import paper
    parts = []
    for exch, seg in (("NSE", "NSE_FO"), ("BSE", "BSE_FO")):
        i = paper.instruments(exch)
        parts.append(i[(i.segment == seg) & i.underlying_symbol.isin(symbols)])
    c = pd.concat(parts)
    c["expiry"] = pd.to_datetime(c.expiry, unit="ms").dt.strftime("%Y-%m-%d")
    return c


def find(c, o):
    g = c[(c.underlying_symbol == o["symbol"]) & (c.instrument_type == o["opt"]) & (c.expiry == o["expiry"])]
    if o["opt"] != "FUT":
        g = g[g.strike_price == float(o["strike"])]
    return None if g.empty else g.iloc[0]


def check(orders, cfg, c, today, placed_today=0):
    cfg = {**DEFAULTS, **cfg}
    out = []
    for n, o in enumerate(orders, 1):
        why = []
        if o.get("live"):
            why.append("live order: this project is PAPER ONLY (owner rule) — never placed on the Upstox account")
        side, opt = o.get("side"), o.get("opt")
        if side not in ("buy", "sell") or opt not in ("CE", "PE", "FUT"):
            why.append("side must be buy/sell and opt CE/PE/FUT")
        lots = o.get("lots")
        if not isinstance(lots, int) or lots < 1:
            why.append("lots must be a whole number >= 1")
        if o.get("symbol") in cfg["blocked"]:
            why.append("symbol is on the blocked list")
        if opt == "FUT" and not cfg["allow_futures"]:
            why.append("futures not allowed by config")
        if o.get("expiry", "") < f"{today}":
            why.append("expiry is in the past")
        k = find(c, o) if not why else None
        if k is None and not why:
            why.append("no such listed contract (symbol/expiry/strike/type)")
        qty = premium = fee = None
        if k is not None:
            qty = lots * int(k.lot_size)
            if lots > cfg["max_lots"]:
                why.append(f"{lots} lots > max_lots {cfg['max_lots']}")
            if k.freeze_quantity and qty > k.freeze_quantity:
                why.append(f"qty {qty} > exchange freeze quantity {int(k.freeze_quantity)}: split the order")
            tick = k.tick_size / 100
            px = float(o.get("price") or 0)
            if px <= 0 or abs(round(px / tick) * tick - px) > 1e-6:
                why.append(f"price {px} must be > 0 and a multiple of tick {tick}")
            premium = px * qty
            if side == "buy" and premium > cfg["max_premium_per_order"]:
                why.append(f"premium {premium:,.0f} > max_premium_per_order {cfg['max_premium_per_order']:,}")
            if side == "sell" and opt != "FUT" and not cfg["allow_naked_short"]:
                hedged = any(p is not o and p.get("group") and p.get("group") == o.get("group") and p.get("side") == "buy"
                             and p.get("opt") == opt and p.get("symbol") == o.get("symbol")
                             and p.get("expiry") == o.get("expiry") and p.get("lots", 0) >= lots for p in orders)
                if not hedged:
                    why.append("naked short option: needs a same-group long leg (same symbol/expiry/type, >= lots) "
                               "or allow_naked_short")
            fee = float(lib.fees(px, qty if side == "buy" else -qty, inst="FUT" if opt == "FUT" else "OPT"))
        if placed_today + sum(r["verdict"] == "PASS" for r in out) >= cfg["max_orders_per_day"]:
            why.append(f"daily limit {cfg['max_orders_per_day']} reached")
        out.append({"n": n, "order": o, "verdict": "BLOCK" if why else "PASS", "why": why,
                    "qty": qty, "premium": premium, "fees": round(fee, 2) if fee is not None else None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "demo"])
    ap.add_argument("orders", nargs="?")
    ap.add_argument("--config")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    if a.cmd == "demo":
        return demo()
    orders = json.loads(open(a.orders).read())
    cfg = json.loads(open(a.config).read()) if a.config else {}
    today = dt.date.today()
    res = check(orders, cfg, contracts({o["symbol"] for o in orders}), today)
    for r in res:
        o = r["order"]
        leg = f"{o['side']} {o['lots']} lot {o['symbol']} {o.get('strike', '')} {o['opt']} {o['expiry']} @ {o.get('price')}"
        extra = f"  qty {r['qty']}, premium {r['premium']:,.0f}, fees ~{r['fees']}" if r["qty"] else ""
        print(f"{r['verdict']:5} #{r['n']} {leg}{extra}")
        for w in r["why"]:
            print("       -", w)
    npass = sum(r["verdict"] == "PASS" for r in res)
    print(f"{npass} passed, {len(res) - npass} blocked. PAPER ONLY: a PASS means it may be paper-traded, nothing is sent anywhere.")
    if not a.no_write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"verdicts_{today:%Y%m%d}.json").write_text(json.dumps(res, indent=1, default=str))
    sys.exit(0 if npass == len(res) else 1)


def demo():
    c = pd.DataFrame([{"underlying_symbol": "NIFTY", "instrument_type": t, "expiry": "2026-10-27", "strike_price": k,
                       "lot_size": 65, "freeze_quantity": 1800, "tick_size": 5.0}
                      for t in ("CE", "PE") for k in (23000.0, 23200.0)])
    base = {"symbol": "NIFTY", "expiry": "2026-10-27", "lots": 1}
    today = dt.date(2026, 10, 23)
    ok = check([{**base, "opt": "CE", "strike": 23000, "side": "buy", "price": 120.05}], {}, c, today)
    assert ok[0]["verdict"] == "PASS" and ok[0]["qty"] == 65, ok
    bad = check([{**base, "opt": "CE", "strike": 23000, "side": "buy", "price": 120.03}], {}, c, today)
    assert "tick" in bad[0]["why"][0], bad
    naked = check([{**base, "opt": "PE", "strike": 23000, "side": "sell", "price": 100}], {}, c, today)
    assert any("naked" in w for w in naked[0]["why"]), naked
    spread = [{**base, "opt": "PE", "strike": 23200, "side": "sell", "price": 150, "group": "g"},
              {**base, "opt": "PE", "strike": 23000, "side": "buy", "price": 100, "group": "g"}]
    assert [r["verdict"] for r in check(spread, {}, c, today)] == ["PASS", "PASS"]
    live = check([{**base, "opt": "CE", "strike": 23000, "side": "buy", "price": 120, "live": True}], {}, c, today)
    assert live[0]["verdict"] == "BLOCK" and "PAPER ONLY" in live[0]["why"][0], live
    big = check([{**base, "opt": "CE", "strike": 23000, "side": "buy", "price": 120, "lots": 30}], {"max_lots": 50}, c, today)
    assert any("freeze" in w for w in big[0]["why"]), big
    gone = check([{**base, "opt": "CE", "strike": 23100, "side": "buy", "price": 120}], {}, c, today)
    assert "no such listed contract" in gone[0]["why"][0], gone
    print("demo ok")


if __name__ == "__main__":
    main()
