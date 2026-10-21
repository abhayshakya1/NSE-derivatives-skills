"""V2b: sample live 5-level market depth for near-money index options every 5 minutes (READ-ONLY market quotes).
  python depth.py run      # loop until 15:25 IST today -> runs/depth/YYYYMMDD.parquet
  python depth.py analyze  # half-spreads vs lib.slippage"""
import sys, time, datetime as dt
import numpy as np, pandas as pd
import upstox, lib, paper

OUT = lib.ROOT / "runs/depth"
PLAN = [("NIFTY", "NSE", "NSE_FO", "NSE_INDEX|Nifty 50", [(0, 15), (1, 5)]),
        ("SENSEX", "BSE", "BSE_FO", "BSE_INDEX|SENSEX", [(0, 15)])]


def universe():
    keys = []
    for sym, exch, seg, ikey, spec in PLAN:
        inst = paper.instruments(exch)
        o = inst[(inst.segment == seg) & (inst.underlying_symbol == sym) & inst.instrument_type.isin(["CE", "PE"])].copy()
        o["expiry"] = pd.to_datetime(o.expiry, unit="ms").dt.date
        spot = list(upstox.get("/v3/market-quote/ltp", auth=True, instrument_key=ikey).values())[0]["last_price"]
        exps = sorted(e for e in o.expiry.unique() if e >= dt.date.today())
        for k_exp, n in spec:
            g = o[o.expiry == exps[k_exp]]
            ks = sorted(g.strike_price.unique(), key=lambda k: abs(k - spot))[: 2 * n + 1]
            keys.append(g[g.strike_price.isin(ks)].assign(symbol=sym, spot=spot))
    return pd.concat(keys + [stock_universe()], ignore_index=True)


def stock_universe(n=1):
    """Near-month ATM +-n strikes of the P1f universe (top-50 liquid stocks of the last cycle): calibrates the
    registered 1.5%-of-premium stock-option slippage."""
    import strat_s1_xsvol as s1
    fut, opt = s1.load(cut=None)
    exps = sorted(opt.expiry.unique())
    E0 = max(e for e in exps if e <= opt.date.max())
    prev = max(e for e in exps if e < E0)
    liq = opt[(opt.date > prev) & (opt.date <= E0)].groupby("symbol").contracts.sum().nlargest(s1.TOP).index
    inst = paper.instruments("NSE")
    o = inst[(inst.segment == "NSE_FO") & inst.underlying_symbol.isin(liq)].copy()
    o["expiry"] = pd.to_datetime(o.expiry, unit="ms").dt.date
    o = o[o.expiry == min(e for e in o.expiry.unique() if e >= dt.date.today())]
    fk = o[o.instrument_type == "FUT"]
    q = upstox.get("/v3/market-quote/ltp", auth=True, instrument_key=",".join(fk.instrument_key))
    px = {v.get("instrument_token"): v.get("last_price") for v in q.values()}
    spot = fk.set_index("underlying_symbol").instrument_key.map(px).dropna()
    keys = []
    for sym, g in o[o.instrument_type.isin(["CE", "PE"]) & o.underlying_symbol.isin(spot.index)].groupby("underlying_symbol"):
        ks = sorted(g.strike_price.unique(), key=lambda k: abs(k - spot[sym]))[: 2 * n + 1]
        keys.append(g[g.strike_price.isin(ks)].assign(symbol=sym, spot=spot[sym]))
    return pd.concat(keys, ignore_index=True)


def snapshot(u):
    rows, now = [], dt.datetime.now().replace(microsecond=0)
    for i in range(0, len(u), 400):
        chunk = u.iloc[i:i + 400]
        q = upstox.get("/v2/market-quote/quotes", auth=True, instrument_key=",".join(chunk.instrument_key))
        by_token = {v.get("instrument_token"): v for v in q.values()}
        for r in chunk.itertuples():
            v = by_token.get(r.instrument_key)
            if not v:
                continue
            b, a = v.get("depth", {}).get("buy", [{}])[0], v.get("depth", {}).get("sell", [{}])[0]
            rows.append({"ts": now, "symbol": r.symbol, "expiry": r.expiry, "strike": r.strike_price, "opt": r.instrument_type,
                         "bid": b.get("price"), "bid_qty": b.get("quantity"), "ask": a.get("price"), "ask_qty": a.get("quantity"),
                         "ltp": v.get("last_price"), "volume": v.get("volume"), "oi": v.get("oi")})
    return pd.DataFrame(rows)


def run():
    today = dt.date.today()
    if paper.next_session(today - dt.timedelta(1)) != today:  # exchange holiday: quotes would be stale
        print(today, "is not a trading session"); return
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{dt.date.today():%Y%m%d}.parquet"
    if f.exists() and time.time() - f.stat().st_mtime < 900:  # live instance writes every 300s; stale file = crashed, restart and append
        print(f.name, "already being sampled"); return
    u = universe()
    print("universe", len(u), u.groupby(["symbol", "expiry"]).size().to_dict(), flush=True)
    while dt.datetime.now().time() <= dt.time(15, 25):
        snap = snapshot(u)
        old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        pd.concat([old, snap], ignore_index=True).to_parquet(f)
        print(dt.datetime.now().strftime("%H:%M:%S"), "rows", len(snap), flush=True)
        time.sleep(300 - dt.datetime.now().second % 60)


def analyze():
    d = pd.concat(pd.read_parquet(f) for f in sorted(OUT.glob("*.parquet")))
    d = d[(d.bid > 0) & (d.ask > 0) & (d.ask >= d.bid)].copy()
    d["mid"] = (d.bid + d.ask) / 2
    d["half"] = (d.ask - d.bid) / 2
    d["model"] = lib.slippage(d.mid)
    d["dte"] = [np.busday_count(t.date(), e) for t, e in zip(d.ts, d.expiry)]
    d["px"] = pd.cut(d.mid, [0, 5, 20, 50, 100, 200, 500, 1e9]).astype(str)
    d["hour"] = d.ts.dt.strftime("%H")
    cell = d.groupby(["symbol", "dte", "px"]).agg(n=("half", "size"), half_med=("half", "median"), model=("model", "median")).reset_index()
    cell = cell[cell.n >= 20]
    cell["ratio"] = cell.model / cell.half_med
    print(f"{len(d)} quotes, {d.ts.nunique()} snapshots, {d.ts.min()} -> {d.ts.max()}")
    print(cell.round(3).to_string(index=False))
    print(f"\nmodel >= median half-spread in {np.mean(cell.ratio >= 1):.0%} of cells; <= 3x in {np.mean(cell.ratio <= 3):.0%}")
    print("half-spread by hour (NIFTY):", d[d.symbol == "NIFTY"].groupby("hour").half.median().round(3).to_dict())


def stocks():
    """Stock-option half-spreads (% of mid) vs the registered P1f/S2 slippage of 1.5% of premium per side."""
    d = pd.concat(pd.read_parquet(f) for f in sorted(OUT.glob("*.parquet")) if "_" not in f.stem)  # skip crash-restart backups (merged into the day file)
    d = d[~d.symbol.isin([p[0] for p in PLAN]) & (d.bid > 0) & (d.ask >= d.bid)].copy()
    d["half_pct"] = (d.ask - d.bid) / (d.ask + d.bid) * 100
    mid = d.groupby("symbol").strike.transform(lambda s: np.sort(s.unique())[s.nunique() // 2])  # sampled ATM±1 -> middle = ATM
    d["mny"] = np.where(d.strike == mid, "ATM", np.where((d.opt == "CE") == (d.strike > mid), "OTM", "ITM"))
    d["hour"] = d.ts.dt.strftime("%H")
    q = lambda s: pd.Series({"n": len(s), "median": s.median(), "p75": s.quantile(.75), "p90": s.quantile(.9), "<=1.5%": (s <= 1.5).mean()})
    print(f"{len(d)} stock quotes, {d.symbol.nunique()} names, {d.ts.nunique()} snapshots, {d.ts.min()} -> {d.ts.max()}")
    print("all:", q(d.half_pct).round(3).to_dict())
    print("by moneyness:\n", d.groupby("mny").half_pct.apply(q).unstack().round(3).to_string())
    print("by hour (median):", d.groupby("hour").half_pct.median().round(2).to_dict())
    late = d[d.hour == "15"]
    print("by session (median all / 15h):", {str(k): (round(v, 3), round(late[late.ts.dt.date == k].half_pct.median(), 3))
                                              for k, v in d.groupby(d.ts.dt.date).half_pct.median().items()})
    by = d.groupby("symbol").half_pct.median().sort_values()
    print("widest names (median):", by.tail(8).round(2).to_dict())
    print("names with median > 1.5%:", int((by > 1.5).sum()), "of", len(by))


if __name__ == "__main__":
    {"run": run, "analyze": analyze, "stocks": stocks}[sys.argv[1]]()
