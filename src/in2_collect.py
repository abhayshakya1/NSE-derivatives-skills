"""IN2 (registered it77): intraday quote stream + virtual long-option scalp logger. READ-ONLY quotes; all
"orders" are virtual rows priced at the observed bid/ask. Data collection, not a strategy (see RESEARCH.md).
  python in2_collect.py run   # 09:16-15:25 IST loop -> runs/in2/quotes_YYYYMMDD.parquet + trades_YYYYMMDD.csv"""
import datetime as dt
import sys
import time

import numpy as np
import pandas as pd

import depth
import lib
import paper
import upstox

OUT = lib.ROOT / "runs/in2"
POLL = 5          # seconds
TRIG = 0.0010     # 60s spot move
HOLDS = (30, 120, 600)
COOLDOWN = 60
MAX_TRIG = 40
N_RAND = 20
SPOTS = {"NIFTY": "NSE_INDEX|Nifty 50", "SENSEX": "BSE_INDEX|SENSEX", "VIX": "NSE_INDEX|India VIX"}
END = dt.time(15, 25)


def universe():
    """Nearest-weekly ATM+-3 CE/PE for NIFTY and SENSEX (reuses depth.PLAN plumbing)."""
    keys = []
    for sym, exch, seg, ikey, _ in depth.PLAN:
        inst = paper.instruments(exch)
        o = inst[(inst.segment == seg) & (inst.underlying_symbol == sym) & inst.instrument_type.isin(["CE", "PE"])].copy()
        o["expiry"] = pd.to_datetime(o.expiry, unit="ms").dt.date
        spot = list(upstox.get("/v3/market-quote/ltp", auth=True, instrument_key=ikey).values())[0]["last_price"]
        exp0 = sorted(e for e in o.expiry.unique() if e >= dt.date.today())[0]
        g = o[o.expiry == exp0]
        ks = sorted(g.strike_price.unique(), key=lambda k: abs(k - spot))[:7]
        keys.append(g[g.strike_price.isin(ks)].assign(symbol=sym, spot=spot))
    return pd.concat(keys, ignore_index=True)


class Scalper:
    """Virtual fills only: entry at ask, exit at bid, lib.fees on premium, 1 lot."""

    def __init__(self, rng=None):
        self.open, self.done, self.last_trig, self.n_trig = [], [], {}, 0
        self.rng = rng or np.random.default_rng()
        self.rand_p = N_RAND / (6.1 * 3600 / POLL)  # ~N_RAND uniform entries per session

    def atm(self, snap, sym, side):
        g = snap[(snap.symbol == sym) & (snap.opt == side) & snap.ask.gt(0) & snap.bid.gt(0)]
        if g.empty:
            return None
        return g.iloc[(g.strike - g.spot_now).abs().argsort().iloc[0]]

    def enter(self, now, snap, sym, side, arm, r60, vix):
        row = self.atm(snap, sym, side)
        if row is None:
            return
        lot = lib.LOT.get(sym, 20)
        for h in HOLDS:
            self.open.append({"arm": arm, "symbol": sym, "opt": side, "strike": row.strike, "expiry": row.expiry,
                              "t_in": now, "hold": h, "entry_ask": row.ask, "entry_bid": row.bid, "lot": lot,
                              "spot_in": row.spot_now, "r60": r60, "vix": vix, "vol_in": row.volume})

    def mark(self, now, snap, force=False):
        still = []
        for p in self.open:
            due = force or (now - p["t_in"]).total_seconds() >= p["hold"]
            if not due:
                still.append(p)
                continue
            g = snap[(snap.symbol == p["symbol"]) & (snap.opt == p["opt"]) & (snap.strike == p["strike"])]
            if g.empty or not g.iloc[0].bid > 0:
                still.append(p) if not force else None
                continue
            r = g.iloc[0]
            gross = (r.bid - p["entry_ask"]) * p["lot"]
            fees = lib.fees(p["entry_ask"], p["lot"], inst="OPT") + lib.fees(r.bid, -p["lot"], inst="OPT")
            p.update(t_out=now, exit_bid=r.bid, exit_ask=r.ask, spot_out=r.spot_now, vol_out=r.volume,
                     gross=round(gross, 1), fees=round(fees, 1), pnl=round(gross - fees, 1))
            self.done.append(p)
        self.open = still

    def step(self, now, snap, spot_hist):
        self.mark(now, snap)
        vix = spot_hist.get("VIX", pd.Series(dtype=float)).iloc[-1] if len(spot_hist.get("VIX", [])) else np.nan
        for sym in ("NIFTY", "SENSEX"):
            s = spot_hist.get(sym, pd.Series(dtype=float))
            if len(s) < 2:
                continue
            past = s[s.index <= now - dt.timedelta(seconds=60)]
            r60 = s.iloc[-1] / past.iloc[-1] - 1 if len(past) else 0.0
            cool = (now - self.last_trig.get(sym, now - dt.timedelta(hours=1))).total_seconds() >= COOLDOWN
            if abs(r60) >= TRIG and cool and self.n_trig < MAX_TRIG:
                self.last_trig[sym], self.n_trig = now, self.n_trig + 1
                self.enter(now, snap, sym, "CE" if r60 > 0 else "PE", "trig", r60, vix)
            if self.rng.random() < self.rand_p:
                self.enter(now, snap, sym, self.rng.choice(["CE", "PE"]), "rand", r60, vix)


def run():
    today = dt.date.today()
    if paper.next_session(today - dt.timedelta(1)) != today:
        print(today, "is not a trading session"); return
    OUT.mkdir(parents=True, exist_ok=True)
    qf, tf = OUT / f"quotes_{today:%Y%m%d}.parquet", OUT / f"trades_{today:%Y%m%d}.csv"
    if qf.exists() and time.time() - qf.stat().st_mtime < 900:
        print(qf.name, "already collecting"); return  # live instance flushes every 300s; stale file = crashed, restart and append
    u = universe()
    print("universe", len(u), "contracts", flush=True)
    sc, buf, hist = Scalper(), [], {k: pd.Series(dtype=float) for k in SPOTS}
    if tf.exists():
        sc.done = pd.read_csv(tf).to_dict("records")  # crash restart: keep earlier trades, CSV rewrite includes them
        print("restart: reloaded", len(sc.done), "earlier trades", flush=True)
    last_flush = time.time()
    while dt.datetime.now().time() <= END:
        t0 = time.time()
        try:
            now = dt.datetime.now().replace(microsecond=0)
            q = upstox.get("/v3/market-quote/ltp", auth=True, instrument_key=",".join(SPOTS.values()))
            px = {v.get("instrument_token"): v.get("last_price") for v in q.values()}
            for k, ik in SPOTS.items():
                if px.get(ik) is not None:
                    hist[k] = pd.concat([hist[k].iloc[-720:], pd.Series([px[ik]], [now])])
            snap = depth.snapshot(u)
            snap["spot_now"] = snap.symbol.map({k: (hist[k].iloc[-1] if len(hist[k]) else np.nan) for k in SPOTS})
            snap["vix"] = hist["VIX"].iloc[-1] if len(hist["VIX"]) else np.nan
            buf.append(snap)
            sc.step(now, snap, hist)
            if time.time() - last_flush > 300:
                old = pd.read_parquet(qf) if qf.exists() else pd.DataFrame()
                pd.concat([old] + buf, ignore_index=True).to_parquet(qf)
                if sc.done:
                    pd.DataFrame(sc.done).to_csv(tf, index=False)
                import json
                (OUT / f"open_{today:%Y%m%d}.json").write_text(json.dumps(sc.open, default=str))  # live dashboard
                buf, last_flush = [], time.time()
                print(now.strftime("%H:%M:%S"), "quotes", len(old) + sum(len(b) for b in buf),
                      "open", len(sc.open), "closed", len(sc.done), flush=True)
        except Exception as e:  # keep sampling through transient API hiccups
            print(dt.datetime.now().strftime("%H:%M:%S"), "ERR", repr(e), flush=True)
            time.sleep(10)
        time.sleep(max(0.5, POLL - (time.time() - t0)))
    snap = buf[-1] if buf else pd.DataFrame()
    if len(snap):
        sc.mark(dt.datetime.now().replace(microsecond=0), snap, force=True)
    old = pd.read_parquet(qf) if qf.exists() else pd.DataFrame()
    pd.concat([old] + buf, ignore_index=True).to_parquet(qf)
    if sc.done:
        pd.DataFrame(sc.done).to_csv(tf, index=False)
    print("done: quotes", len(old) + sum(len(b) for b in buf), "trades", len(sc.done))


def demo():
    base = dt.datetime(2026, 1, 5, 10, 0, 0)
    mk = lambda ask, bid, spot, vol: pd.DataFrame(
        [{"symbol": "NIFTY", "opt": o, "strike": 23000.0, "expiry": dt.date(2026, 1, 8), "ask": ask, "bid": bid,
          "ltp": (ask + bid) / 2, "volume": vol, "oi": 0, "spot_now": spot, "vix": 13.0} for o in ("CE", "PE")])
    sc = Scalper(rng=np.random.default_rng(1))
    sc.rand_p = 0.0
    hist = {"NIFTY": pd.Series(dtype=float), "SENSEX": pd.Series(dtype=float), "VIX": pd.Series(dtype=float)}
    for i in range(0, 200, POLL):
        now = base + dt.timedelta(seconds=i)
        spot = 23000 * (1 + (0.002 if i >= 120 else 0.0))  # +0.20% jump at t=120s
        hist["NIFTY"] = pd.concat([hist["NIFTY"], pd.Series([spot], [now])])
        hist["VIX"] = pd.concat([hist["VIX"], pd.Series([13.0], [now])])
        sc.step(now, mk(101.0, 100.0, spot, 10 + i), hist)
    assert sc.n_trig == 1, f"expected 1 trigger, got {sc.n_trig}"
    assert len(sc.done) >= 1 and all(t["arm"] == "trig" and t["opt"] == "CE" for t in sc.done), sc.done
    t = sc.done[0]
    assert t["pnl"] < 0 and t["gross"] == round((100.0 - 101.0) * t["lot"], 1), t  # flat quotes: lose spread+fees
    print("demo ok:", len(sc.done), "closed, pnl", t["pnl"])


if __name__ == "__main__":
    demo()
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run()
