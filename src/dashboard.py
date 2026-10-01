"""Paper-desk status for the dashboard page -> runs/dashboard.json: job health, book value per variant (nav.csv),
open positions marked at the last session's 15:28, forward scoreboard with F49 consistency bands, the next ten days'
schedule, live stock-option spreads, and research status. Read-only: market data via the read-only upstox client."""
import glob, json, datetime as dt
import numpy as np, pandas as pd
import lib, paper

R = lib.ROOT / "runs"
JOBS = {"eod": "07:30 data + settle", "tape": "15:45/17:30 option tape", "depth": "09:20 order-book sampling",
        "paper-enter": "15:30 paper entries + valuation"}


def health():
    out = []
    for j, what in JOBS.items():
        fs = sorted(glob.glob(str(R / f"cron_{j}_*.log")))
        if not fs:
            out.append({"job": j, "what": what, "date": None, "exit": None, "note": "no run yet"})
            continue
        lines = [l for l in open(fs[-1], errors="replace").read().splitlines() if l.strip() and "warn" not in l.lower()]
        ex = next((l for l in reversed(lines) if l.startswith("exit=")), None)
        note = next((l for l in reversed(lines) if not l.startswith("exit=")), "")
        out.append({"job": j, "what": what, "date": fs[-1][-12:-4], "exit": int(ex.split()[0][5:]) if ex else None,
                    "finished": " ".join(ex.split()[1:]) if ex else "still running or crashed", "note": note.strip()[:160]})
    return out


def margin(o):
    """25% of short notional, one count per stock (P1f legs carry the futures mark F); None for index legs."""
    if not len(o) or "F" not in o or o.F.isna().all():
        return None
    st = o.dropna(subset=["F"]).drop_duplicates("symbol")
    return float(0.25 * (st.qty.abs() * st.F).sum())


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def mark_day():
    today = dt.date.today()
    is_session = paper.next_session(today - dt.timedelta(1)) == today
    return today if is_session and dt.datetime.now().time() >= dt.time(15, 29) else paper.next_session(today, -1)


def positions(L, day, allo):
    op = L[L.status == "open"].copy()
    if op.empty:
        return op
    px = []
    for r in op.itertuples():
        o = allo[(allo.underlying_symbol == r.symbol) & (allo.expiry.astype(str) == str(r.expiry)[:10])
                 & (allo.strike_price == r.strike) & (allo.instrument_type == r.opt)]
        px.append(paper.mark(o.instrument_key.iloc[0], day) if len(o) else np.nan)
    op["mark"] = px
    op["unrealized"] = op.qty * (op.mark - op.entry_mark) - op.fees - op.slip
    return op


def scoreboard(L):
    if "pnl" not in L or not (L.status == "closed").any():
        return []
    c = L[L.status == "closed"]
    tr = c.groupby(["variant", "symbol", "expiry"]).pnl.sum().reset_index()
    if "vix_calm" in c:
        calm = c[c.vix_calm.astype(str) == "True"].groupby(["variant", "symbol", "expiry"]).pnl.sum().reset_index()
        calm = calm[calm.variant.isin(["strangle1sd", "sensex_n3_strangle"])]
        tr = pd.concat([tr, calm.assign(variant="calmVIX_" + calm.variant)], ignore_index=True)
    ref_f = R / "paper/backtest_ref.json"
    ref = json.loads(ref_f.read_text()) if ref_f.exists() else {}
    rng, rows, groups = np.random.default_rng(0), [], []
    for (v, s), g in tr[tr.variant != "stock_short_rich"].groupby(["variant", "symbol"]):
        groups.append((v, s, g.pnl.to_numpy(), f"{v}|{s}", "rs", float(g.pnl.sum())))
    st = c[c.variant == "stock_short_rich"]
    if len(st):  # P1f is judged per cycle as net return on premium sold (one row for the whole book)
        cyc = st.assign(prem=st.entry_mark * st.qty.abs()).groupby("expiry")[["pnl", "prem"]].sum()
        groups.append(("stock_short_rich", "book", (cyc.pnl / cyc.prem).to_numpy(), "stock_short_rich|cycle", "pct", float(st.pnl.sum())))
    for v, s, x, key, unit, total in groups:
        n, m = len(x), float(x.mean())
        sd = float(x.std(ddof=1)) if n > 1 else np.nan
        row = {"variant": v, "symbol": s, "n": n, "mean": m, "unit": unit, "total": total,
               "t": m / sd * np.sqrt(n) if n > 1 and sd > 0 else None, "hit": float(np.mean(x > 0))}
        if key in ref:
            lo, hi = np.percentile(rng.choice(np.asarray(ref[key]), (4000, n)).mean(1), [5, 95])
            row.update(band=[float(lo), float(hi)], status="below" if m < lo else ("above" if m > hi else "within"))
        rows.append(row)
    return rows


def schedule(L, inst):
    today, horizon, ev = dt.date.today(), dt.date.today() + dt.timedelta(10), []
    for sym, (seg, key) in {"NIFTY": ("NSE_FO", "NSE"), "SENSEX": ("BSE_FO", "BSE")}.items():
        o = inst[key]
        e = sorted(set(pd.to_datetime(o[(o.segment == seg) & (o.underlying_symbol == sym)].expiry, unit="ms").dt.date))
        for E in [x for x in e if x >= today][:2]:
            e1 = paper.next_session(E, -1)
            ev.append((e1, f"P1/P1d entry: {sym} expiry-eve strangle + rich straddle (expiry {E:%d %b})"))
            ev.append((E, f"{sym} weekly expiry; P1 legs settle on the official close (booked next morning)"))
            if sym == "SENSEX":
                ev.append((paper.next_session(paper.next_session(e1, -1), -1), f"P1e entry: SENSEX 1σ strangle, 3 sessions out (expiry {E:%d %b})"))
                ev.append((E, "P1b entry: buy the next weekly SENSEX ATM straddle"))
    op = L[L.status == "open"]
    if "exit_date" in op:
        for (v, d), g in op.dropna(subset=["exit_date"]).groupby(["variant", "exit_date"]):
            ev.append((dt.date.fromisoformat(str(d)[:10]), f"{v}: close {len(g)} legs at 15:28"))
    stk = inst["NSE"]
    se = sorted(set(pd.to_datetime(stk[(stk.segment == "NSE_FO") & (stk.underlying_symbol == "RELIANCE")].expiry, unit="ms").dt.date))
    nxt = next((x for x in se if x >= today), None)
    if nxt:
        ev.append((paper.next_session(nxt), f"P1f entry: new stock cycle after the {nxt:%d %b} monthly expiry"))
    return [{"date": str(d), "event": t} for d, t in sorted(set(ev)) if today <= d <= horizon]


def spreads():
    fs = sorted(glob.glob(str(R / "depth/*.parquet")))
    if not fs:
        return None
    d = pd.read_parquet(fs[-1])
    d = d[~d.symbol.isin(["NIFTY", "SENSEX"]) & (d.bid > 0) & (d.ask >= d.bid)]
    if d.empty:
        return None
    h = (d.ask - d.bid) / (d.ask + d.bid) * 100
    by = h.groupby(d.symbol).median().sort_values()
    return {"day": fs[-1][-16:-8], "quotes": int(len(d)), "snapshots": int(d.ts.nunique()), "median": float(h.median()),
            "p75": float(h.quantile(.75)), "p90": float(h.quantile(.9)), "within_1_5": float((h <= 1.5).mean()),
            "by_hour": {k: float(v) for k, v in h.groupby(d.ts.dt.strftime("%H")).median().items()},
            "widest": {k: float(v) for k, v in by.tail(5).items()}}


def research():
    md = (lib.ROOT / "RESEARCH.md").read_text() if (lib.ROOT / "RESEARCH.md").exists() else ""
    fl = [l[4:] for l in md.splitlines() if l.startswith("### F")]
    q = [l.strip()[6:] for l in md.splitlines() if l.strip().startswith("- [ ]")]
    log = [l[2:] for l in md.splitlines() if l.startswith("- 2026")]
    trials = len(pd.read_csv(R / "trials.csv")) if (R / "trials.csv").exists() else None
    return {"findings": len(fl), "latest": fl[-6:][::-1], "open_items": q[:8], "trials": trials, "last_log": log[-1] if log else ""}


if __name__ == "__main__":
    inst = {e: paper.instruments(e) for e in ("NSE", "BSE")}
    allo = pd.concat([i[i.segment.isin(["NSE_FO", "BSE_FO"]) & i.instrument_type.isin(["CE", "PE"])] for i in inst.values()])
    allo["expiry"] = pd.to_datetime(allo.expiry, unit="ms").dt.date
    L = pd.read_csv(paper.LEDGER) if paper.LEDGER.exists() else pd.DataFrame(columns=["variant", "status"])
    day = mark_day()
    op = positions(L, day, allo)
    navf = R / "paper/nav.csv"
    nav = pd.read_csv(navf) if navf.exists() else pd.DataFrame()
    book = []
    for v, g in L.groupby("variant"):
        o = op[op.variant == v] if len(op) else op
        book.append({"variant": v, "open_legs": int(len(o)),
                     "premium": float((o.entry_mark * o.qty).sum()) if len(o) else 0.0,  # >0 paid (long), <0 received
                     "unrealized": float(o.unrealized.sum()) if len(o) else 0.0,
                     "realized": float(g[g.status == "closed"].pnl.sum()) if "pnl" in g else 0.0,
                     "margin_est": margin(o)})
    pos = [] if op.empty else op[["variant", "symbol", "expiry", "strike", "opt", "qty", "entry_mark", "mark", "unrealized", "entry_date", "exit_date"]] \
        .assign(expiry=lambda x: x.expiry.astype(str), entry_date=lambda x: x.entry_date.astype(str), exit_date=lambda x: x.exit_date.astype(str)) \
        .replace({np.nan: None}).to_dict("records")
    out = {"generated": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "mark_day": str(day), "health": health(), "book": book,
           "positions": pos, "nav": nav.replace({np.nan: None}).to_dict("records"), "scoreboard": scoreboard(L),
           "schedule": schedule(L, inst), "spreads": spreads(), "research": research()}
    (R / "dashboard.json").write_text(json.dumps(clean(out)))
    print("dashboard.json:", {k: (len(v) if isinstance(v, list) else ("ok" if v else None)) for k, v in out.items()})
