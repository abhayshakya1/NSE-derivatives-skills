"""Paper-desk status for the dashboard page -> runs/dashboard.json: job health, book value per variant (nav.csv),
open positions marked at the last session's 15:28, forward scoreboard with F49 consistency bands, the next ten days'
schedule, live stock-option spreads, and research status. Read-only: market data via the read-only upstox client."""
import glob, json, sys, datetime as dt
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
    return bool(o) if isinstance(o, np.bool_) else o


def mark_day():
    today = dt.date.today()
    is_session = paper.next_session(today - dt.timedelta(1)) == today
    return today if is_session and dt.datetime.now().time() >= dt.time(15, 29) else paper.next_session(today, -1)


MOVES = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10)  # every underlying moves by the same % (stress convention: crash correlations → 1)
VOLS = (-0.03, 0.0, 0.05, 0.10)  # every implied vol moves by the same number of points


def stress(op, day, inst):
    """Instant P&L of the open book under MOVES × VOLS: each leg repriced with Black-76 at the implied vol of its 15:28
    mark (forward = the underlying's 15:28 mark: index spot, or the same-expiry stock future). Legs settling on `day`
    carry no further risk and are left out. `unpriced` counts every other leg the grid leaves out: no price at all, or
    no implied vol at its mark."""
    live = op[pd.to_datetime(op.expiry).dt.date > day] if len(op) else op
    o = live.dropna(subset=["mark"]).copy() if len(live) else live
    if o.empty:
        return None
    fut = inst["NSE"][(inst["NSE"].segment == "NSE_FO") & (inst["NSE"].instrument_type == "FUT")]
    fexp = pd.to_datetime(fut.expiry, unit="ms").dt.date.astype(str)
    E = o.expiry.astype(str).str[:10]
    F = {}
    for sym, e in set(zip(o.symbol, E)):
        key = paper.UNDER[sym][0] if sym in paper.UNDER else next(iter(fut[(fut.underlying_symbol == sym) & (fexp == e)].instrument_key), None)
        F[(sym, e)] = paper.mark(key, day) if key else np.nan
    f = np.array([F[k] for k in zip(o.symbol, E)])
    T = np.array([lib.tau(pd.Timestamp(day), pd.Timestamp(e))[0] for e in E])
    K, call, q, mk = o.strike.to_numpy(float), (o.opt == "CE").to_numpy(), o.qty.to_numpy(float), o.mark.to_numpy(float)
    iv = lib.implied_vol(mk, f, K, T, call)
    intr = np.exp(-lib.R * T) * np.where(call, np.maximum(f - K, 0), np.maximum(K - f, 0))
    deep = ~np.isfinite(iv) & np.isfinite(f) & (T > 0) & (mk <= intr + 1e-9)  # marked at or below intrinsic value: no implied vol exists
    iv = np.where(deep, 0.01, iv)  # reprice such a leg as intrinsic value (1% vol) instead of leaving its delta out of the grid
    base = lib.black76(f, K, T, iv, call)
    pnl = lambda m, v: q * (lib.black76(f * (1 + m), K, T, np.maximum(iv + v, 0.01), call) - base)
    grid = [[float(np.nansum(pnl(m, v))) for v in VOLS] for m in MOVES]
    i, j = np.unravel_index(np.argmin(grid), (len(MOVES), len(VOLS)))
    by = pd.Series(pnl(MOVES[i], VOLS[j])).groupby(o.variant.to_numpy()).sum()
    ok = np.isfinite(iv)
    left = pd.concat([live[live.mark.isna()], o[~ok]])
    return {"moves": MOVES, "vols": VOLS, "pnl": grid, "legs": int(ok.sum()), "unpriced": int(len(live) - ok.sum()),
            "at_intrinsic": int(deep.sum()), "unpriced_legs": [f"{r.symbol} {r.strike:g} {r.opt}" for r in left.itertuples()],
            "reprice_err": float(np.nanmax(np.abs(base - mk)[ok & ~deep])) if (ok & ~deep).any() else None,
            "worst": {"move": MOVES[i], "vol": VOLS[j], "pnl": grid[i][j], "by_variant": {k: float(v) for k, v in by.items()}}}


def scoreboard(L):
    if "pnl" not in L or not (L.status == "closed").any():
        return []
    c = paper.done(L)  # a cycle with an exit leg still open is not counted yet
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
    done = dt.datetime.now().time() >= dt.time(15, 31)  # today's events are past after the 15:30 run
    return [{"date": str(d), "event": t} for d, t in sorted(set(ev)) if (today < d or (d == today and not done)) and d <= horizon]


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
    """Journal fields come from whatever RESEARCH.md stands next to this checkout; the laptop render replaces them
    with the current journal's (render_desk.py), so only `trials` is the server's own."""
    from render_desk import journal_panel
    md = (lib.ROOT / "RESEARCH.md").read_text() if (lib.ROOT / "RESEARCH.md").exists() else ""
    trials = len(pd.read_csv(R / "trials.csv")) if (R / "trials.csv").exists() else None
    return {**journal_panel(md), "trials": trials}


STRATS = [
    {"key": "stock_short_rich", "name": "P1f · IV-rich stock straddles", "side": "short", "since": "2026-09-30", "cadence": "monthly",
     "rule": "On the first session after each monthly stock expiry, rank the 50 most liquid F&O stocks by log(1-year realized vol / ATM implied vol). Sell a 1-lot ATM straddle on each stock in the richest fifth; close at 15:28 on the session before the next expiry.",
     "evidence": "2016–24 backtest Sharpe 1.31, positive 8 of 8 years; survives 2× costs, next-day entry, earlier exit and notional sizing (F43, F47). Deflated Sharpe 0.84.",
     "risk": "Crash months: Jun-2020 −109% of premium; sector clustering (pharma)."},
    {"key": "strangle1sd", "name": "P1 · expiry-eve 1σ strangle", "side": "short", "since": "2026-10-05", "cadence": "weekly (NIFTY Tue, SENSEX Thu)",
     "rule": "At 15:28 on the session before each weekly expiry, sell the call and put one expected-move (1σ) away from the forward; hold to the official settlement.",
     "evidence": "NIFTY 2016–24 Sharpe 0.56; positive every year since 2021 (F18, F32).",
     "risk": "Gap days through a strike; a forward test this short is low-power (F49)."},
    {"key": "calmVIX_strangle1sd", "name": "P1d · same strangle, only when VIX is calm", "side": "short", "since": "2026-10-05", "cadence": "weekly",
     "rule": "The P1 strangle trades whose entry had India VIX at or below the 80th percentile of its prior 250 closes.",
     "evidence": "NIFTY Sharpe 1.11, 7 of 9 years, max drawdown −5.8%; a plateau across nearby settings (F38, F41).",
     "risk": "Best candidate for a conclusive forward result, but needs about 120 trades (F49)."},
    {"key": "straddle_rich", "name": "P1 · expiry-eve rich straddle", "side": "short", "since": "2026-10-05", "cadence": "weekly, when rich",
     "rule": "On the session before expiry, sell the ATM straddle only when the frozen HAR volatility forecast says options are priced rich (s1 < 0).",
     "evidence": "Pooled with the strangle in the registered P1 test.", "risk": "Unhedged gamma on expiry day."},
    {"key": "sensex_n3_strangle", "name": "P1e · SENSEX 3-session strangle", "side": "short", "since": "2026-10-05", "cadence": "weekly (Mon for Thu expiry)",
     "rule": "Three sessions before the SENSEX weekly expiry, sell a 1σ strangle and hold to settlement; the VIX state is logged so all and calm entries are judged separately.",
     "evidence": "SENSEX 2023-05 → 2024-12: Sharpe 0.84 for all entries, 0.03 for calm ones (F40).", "risk": "Short history; very low forward power (F49)."},
    {"key": "weekend_long", "name": "P1b · SENSEX weekend straddle", "side": "long", "since": "2026-10-01", "cadence": "weekly (SENSEX expiry day)",
     "rule": "On SENSEX expiry day, buy the next weekly ATM straddle; sell it at 15:28 two sessions later, holding across the weekend.",
     "evidence": "The NIFTY/BANKNIFTY version scored Sharpe 0.92/0.95 (F26), but the SENSEX version lost ₹1,349 a trade in-sample (F50).",
     "risk": "Low prior: expected to lose; kept as registered."},
]
NAMES = {s["key"]: s["name"] for s in STRATS}


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def checklist(v, sym, E, ctx, legs):
    k = sorted(legs.strike.unique())
    vix, q80, calm = _f(ctx.get("vix")), _f(ctx.get("vix_q80")), str(ctx.get("vix_calm")) == "True"
    F, w, iv = _f(ctx.get("F")), _f(ctx.get("w")), _f(ctx.get("atm_iv"))
    vix_line = (f"India VIX {vix:.2f} vs its 80th percentile {q80:.2f} → {'calm: also counts in P1d' if calm else 'not calm: P1 only'}"
                if vix is not None and q80 is not None else None)
    if v == "stock_short_rich":
        r = legs.iloc[0]
        return [f"First session of the new monthly cycle (expiry {E})",
                f"Implied vol {_f(r.get('iv')) or 0:.1%} vs 1-year realized {_f(r.get('hv')) or 0:.1%} → s = {_f(r.get('s')) or 0:+.3f}",
                "In the richest fifth of the 50 most liquid stocks → sell the ATM straddle",
                f"ATM strike {k[0]:,.0f} = listed strike nearest the futures price {_f(r.get('F')) or 0:,.2f}"]
    if v in ("strangle1sd", "sensex_n3_strangle"):
        out = [f"{'Session before' if v == 'strangle1sd' else 'Three sessions before'} the {sym} expiry of {E}",
               f"Forward {F:,.1f}, one expected move ±{w:,.1f} (ATM IV {iv:.1%}) → call {k[-1]:,.0f}, put {k[0]:,.0f}" if F and w and iv else None,
               vix_line, "Hold to the official settlement"]
        return [x for x in out if x]
    if v == "straddle_rich":
        s1 = _f(ctx.get("s1"))
        return [f"Session before the {sym} expiry of {E}",
                f"Richness s1 = {s1:+.3f} < 0 → options priced above the HAR forecast" if s1 is not None else "Richness check passed",
                f"Sell the ATM straddle at {k[0]:,.0f}", "Hold to the official settlement"]
    if v == "weekend_long":
        return [f"{sym} expiry day → buy the next weekly ATM straddle (expiry {E})",
                f"ATM strike {k[0]:,.0f} nearest the forward {F:,.1f}; ATM IV {iv:.1%}" if F and iv else f"ATM strike {k[0]:,.0f}",
                "Exit at 15:28 two sessions later", "Caution: the SENSEX version lost money in-sample (F50)"]
    return []


def trades(L, op):
    if L.empty or "variant" not in L:
        return []
    D = pd.read_csv(R / "paper/decisions.csv") if (R / "paper/decisions.csv").exists() else pd.DataFrame()
    marks = op.set_index(["variant", "symbol", "expiry", "strike", "opt"])[["mark", "carried"]] if len(op) else None
    out = []
    for (v, sym, E, d0), g in L.groupby(["variant", "symbol", "expiry", "entry_date"]):
        E, d0 = str(E)[:10], str(d0)[:10]
        dsym = "STOCKS" if v == "stock_short_rich" else sym
        ctx = {}
        if len(D):
            m = D[(D.date.astype(str) == d0) & (D.symbol == dsym) & (D.expiry.astype(str).str[:10] == E)
                  & D.action.astype(str).str.startswith(v)]
            ctx = m.iloc[-1].to_dict() if len(m) else {}
        legs, closed = [], (g.status == "closed").all()
        for r in g.itertuples():
            mk, old = None, False  # old: no trade on the mark day, valued at its last trade (paper.carried)
            if marks is not None and r.status == "open":
                try:
                    m = marks.loc[(v, sym, r.expiry, r.strike, r.opt)]
                    mk, old = _f(m["mark"]), bool(m["carried"])
                except KeyError:
                    pass
            legs.append({"opt": r.opt, "strike": float(r.strike), "qty": float(r.qty), "entry": float(r.entry_mark),
                         "mark": mk, "carried": old, "exit": _f(getattr(r, "exit_mark", None)) or _f(getattr(r, "intrinsic", None))})
        exit_date = str(g.exit_date.iloc[0])[:10] if "exit_date" in g and pd.notna(g.exit_date.iloc[0]) else None
        pnl = float(g.pnl.sum()) if closed and "pnl" in g else (
            float(op[(op.variant == v) & (op.symbol == sym) & (op.expiry.astype(str).str[:10] == E)].unrealized.sum()) if len(op) else None)
        out.append({"variant": v, "name": NAMES.get(v, v), "symbol": sym, "expiry": E, "entry_date": d0, "entry_time": "15:28",
                    "exit_plan": f"{exit_date} 15:28 (square-off)" if exit_date else f"{E} close (settlement)",
                    "exit_date": exit_date or E, "status": "closed" if closed else "open", "legs": legs,
                    "premium": float((g.entry_mark * g.qty).sum()), "costs_in": float((g.fees + g.slip).sum()), "pnl": pnl,
                    "checklist": checklist(v, sym, E, ctx, g), "eligible": _f(ctx.get("eligible")),
                    "signals": {k: _f(g.iloc[0].get(k)) for k in ("iv", "hv", "s", "F")} if v == "stock_short_rich" else
                               {k: (_f(ctx.get(k)) if k != "vix_calm" else str(ctx.get(k)) == "True")
                                for k in ("spot", "F", "w", "atm_iv", "tau_sessions", "s1", "vix", "vix_q80", "vix_calm") if k in ctx}})
    return sorted(out, key=lambda t: (t["entry_date"], t["variant"], t["symbol"]), reverse=True)


def daily_pnl(nav):
    if nav.empty:
        return []
    real = nav.realized.fillna(0) if "realized" in nav else 0.0  # the column appears with the first closed trade
    t = nav.assign(eq=nav.unrealized.fillna(0) + real).pivot_table(index="date", columns="variant", values="eq", aggfunc="sum").fillna(0)
    tot = t.sum(axis=1)
    return [{"date": d, "equity": float(tot[d]), "day": float(tot[d] - (tot.iloc[i - 1] if i else 0)),
             "by_variant": {k: float(v) for k, v in t.loc[d].items()}} for i, d in enumerate(tot.index)]


def counts(tr):
    if not tr:
        return {}
    df = pd.DataFrame(tr)
    e = pd.to_datetime(df.entry_date)
    x = pd.to_datetime(df[df.status == "closed"].exit_date)
    f = lambda s, fmt: {k: int(v) for k, v in s.dt.strftime(fmt).value_counts().sort_index().items()}
    return {"entries_by_day": f(e, "%Y-%m-%d"), "entries_by_week": f(e, "%G-W%V"), "entries_by_month": f(e, "%Y-%m"),
            "exits_by_day": f(x, "%Y-%m-%d") if len(x) else {}}


def tournament():
    """LAB1 paper tournament (recorded quotes, virtual fills): totals, the random-entry controls, the rules carried
    into the forward test and the top of the board. None until a session has been replayed."""
    import lab1
    days, fwd = lab1.sessions("all"), lab1.sessions("forward")
    if not days:
        return None
    a = lab1.stats(days)
    v, f = a[a.family.isin(list("ABCDEF"))], lab1.stats(fwd).set_index("variant") if fwd else None
    cf = lab1.OUT / "carry.json"
    carry = list(json.loads(cf.read_text()).values()) if cf.exists() else []
    rows = lambda s: [{"rule": r.variant, "sessions": int(r.sessions), "trades": int(r.trades), "m": r.m, "t": r.t, "per_trade": r.per_trade,
                       "fwd_trades": int(f.trades[r.variant]) if f is not None and r.variant in f.index else 0,
                       "fwd_m": f.m[r.variant] if f is not None and r.variant in f.index else None} for r in s.itertuples()]
    return {"sessions": len(days), "first": days[0], "last": days[-1], "forward": len(fwd), "trades": int(a.trades.sum()), "variants": len(v),
            "positive": int((v.m > 0).sum()), "controls": rows(a[a.family == "ctl"].sort_values("h_min")),
            "carried": rows(a[a.variant.isin(carry)]), "top": rows(v.sort_values("m", ascending=False).head(8))}


def demo():
    """Offline self-check of the stress panel: a leg with no price is counted as unpriced, not dropped in silence."""
    day, E = dt.date(2026, 12, 14), "2026-12-29"
    paper.mark = lambda key, d: 100.0  # the forward of the stand-in index legs
    T = lib.tau(pd.Timestamp(day), pd.Timestamp(E))[0]
    mk = lib.black76(100.0, np.array([100.0, 95.0]), T, np.array([0.2, 0.25]), np.array([True, False]))
    op = pd.DataFrame({"variant": "v", "symbol": "NIFTY", "expiry": E, "strike": [100.0, 95.0, 110.0], "opt": ["CE", "PE", "CE"],
                       "qty": -50.0, "mark": [mk[0], mk[1], np.nan]})
    none = pd.DataFrame(columns=["segment", "instrument_type", "expiry", "underlying_symbol", "instrument_key"])
    s = stress(op, day, {"NSE": none})
    assert (s["legs"], s["unpriced"]) == (2, 1) and abs(s["pnl"][MOVES.index(0.0)][VOLS.index(0.0)]) < 1e-6 and s["reprice_err"] < 1e-6, s
    assert s["unpriced_legs"] == ["NIFTY 110 CE"] and s["at_intrinsic"] == 0, s
    deep = pd.DataFrame({"variant": "v", "symbol": "NIFTY", "expiry": E, "strike": [80.0], "opt": ["CE"], "qty": -50.0, "mark": [19.0]})  # below its intrinsic 20
    s2, up = stress(pd.concat([op, deep], ignore_index=True), day, {"NSE": none}), next(m for m in MOVES if m > 0)
    extra = s2["pnl"][MOVES.index(up)][VOLS.index(0.0)] - s["pnl"][MOVES.index(up)][VOLS.index(0.0)]
    assert (s2["legs"], s2["at_intrinsic"], s2["unpriced"]) == (3, 1, 1) and abs(extra - (-50.0 * 100.0 * up)) < 0.02 * 50 * 100 * up, (s2, extra)
    assert s["worst"]["pnl"] < 0 and stress(op.assign(expiry=str(day)), day, {"NSE": none}) is None
    print("demo ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        sys.exit(demo())
    inst = {e: paper.instruments(e) for e in ("NSE", "BSE")}
    allo = pd.concat([i[i.segment.isin(["NSE_FO", "BSE_FO"]) & i.instrument_type.isin(["CE", "PE"])] for i in inst.values()])
    allo["expiry"] = pd.to_datetime(allo.expiry, unit="ms").dt.date
    L = pd.read_csv(paper.LEDGER) if paper.LEDGER.exists() else pd.DataFrame(columns=["variant", "status"])
    day = mark_day()
    op = paper.valued(L, day, allo)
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
    pos = [] if op.empty else op[["variant", "symbol", "expiry", "strike", "opt", "qty", "entry_mark", "mark", "carried", "unrealized", "entry_date", "exit_date"]] \
        .assign(expiry=lambda x: x.expiry.astype(str), entry_date=lambda x: x.entry_date.astype(str), exit_date=lambda x: x.exit_date.astype(str)) \
        .replace({np.nan: None}).to_dict("records")
    tr = trades(L, op)
    try:
        st = stress(op, day, inst)
    except Exception as e:  # a market-data hiccup in the stress panel must not cost the whole page
        st = {"error": str(e)[:160]}
    out = {"stress": st,"generated": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "mark_day": str(day), "health": health(), "book": book,
           "positions": pos, "nav": nav.replace({np.nan: None}).to_dict("records"), "scoreboard": scoreboard(L),
           "schedule": schedule(L, inst), "spreads": spreads(), "research": research(), "strategies": STRATS,
           "trades": tr, "daily": daily_pnl(nav), "counts": counts(tr)}
    try:
        out["tournament"] = tournament()
    except Exception as e:  # the tournament panel must not cost the whole page either
        out["tournament"] = {"error": str(e)[:160]}
    (R / "dashboard.json").write_text(json.dumps(clean(out)))
    print("dashboard.json:", {k: (len(v) if isinstance(v, list) else ("ok" if v else None)) for k, v in out.items()})
