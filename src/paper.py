"""P1 forward PAPER test (pre-registered it11): expiry-session shorts on NIFTY (Tue expiry) and SENSEX (Thu expiry).
  python paper.py enter    # 15:30 IST: if the next session is the weekly expiry, open paper positions at 15:28 marks
  python paper.py settle   # after closes are published: settle expired paper positions on the official close
  python paper.py report   # scoreboard -> runs/paper/report.md
Variants: strangle1sd = short CE/PE at F +- 1.0 session-sigma; straddle_rich = short ATM straddle iff s1 < 0 (frozen HAR)
(P1, from 2026-10-05); weekend_long = on each SENSEX expiry day buy the next weekly ATM straddle, sell 2 sessions later
at the 15:28 mark (P1b, from 2026-10-01); sensex_n3_strangle = short 1-sigma strangle on the SENSEX session 3 before
expiry, held to settlement, VIX state logged (P1e, from 2026-10-05); stock_short_rich = on the first session after
each NSE monthly stock expiry, short 1-lot ATM straddles on the IV-rich quintile of log(HV/IV) among the top-50 liquid
stocks, closed at 15:28 on the session before the next expiry (P1f, from the 30-Sep-2026 cycle).
PAPER ONLY: market data via the read-only upstox client; nothing here can place an order."""
import sys, gzip, json, time, pathlib, datetime as dt
import numpy as np, pandas as pd, requests
import upstox, lib, har

PAPER = lib.ROOT / "runs/paper"
LEDGER, DECISIONS = PAPER / "ledger.csv", PAPER / "decisions.csv"
UNDER = {"NIFTY": ("NSE_INDEX|Nifty 50", "NSE", "NSE_FO"), "SENSEX": ("BSE_INDEX|SENSEX", "BSE", "BSE_FO")}
VIX_KEY, MARK = "NSE_INDEX|India VIX", dt.time(15, 28)
CAPITAL = 5e5
START = pd.Timestamp("2026-10-05")  # first E-1 of the pre-registered P1 test
P1B_START = pd.Timestamp("2026-10-01")  # first SENSEX expiry day of the P1b weekend-long test
P1E_START = pd.Timestamp("2026-10-05")  # first SENSEX n=3 Monday of the P1e test (expiry 2026-10-08)
P1F_START = pd.Timestamp("2026-09-30")  # first P1f cycle (owner, 1-Oct): entered at 30-Sep 15:28 marks before the open
STOCK_SLIP = 0.015  # P1f slippage: 1.5% of premium per leg per side (registered S1/S2 base)


def instruments(exch):
    for attempt in range(4):  # a transient SSL/network error must not cost a day's entries
        try:
            r = requests.get(f"https://assets.upstox.com/market-quote/instruments/exchange/{exch}.json.gz", timeout=60)
            r.raise_for_status()
            return pd.DataFrame(json.loads(gzip.decompress(r.content)))
        except (requests.RequestException, OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))


def next_session(day, step=1):
    hol = {h["date"] for h in upstox.get("/v2/market/holidays") if h.get("holiday_type") == "TRADING_HOLIDAY"}
    d = day + dt.timedelta(step)
    while d.weekday() >= 5 or str(d) in hol:
        d += dt.timedelta(step)
    return d


def mark(key, day):
    """Last 1-min close at or before 15:28 of `day` (intraday feed today; historical candles for a past day)."""
    c = upstox.intraday(key) if day >= dt.date.today() else upstox.candles(key, "minutes", 1, day, day)
    c = c[(c.ts.dt.date == day) & (c.ts.dt.time <= MARK)]
    return float(c.close.iloc[-1]) if len(c) else np.nan


def carried(key, day, back=30):
    """Valuation mark of an open leg -> (price, carried). The 15:28 mark of `day`; a contract with no trade that day is
    valued at its last trade in the `back` calendar days before (the registered S2 convention for daily marks: untraded
    days carry the last trade; 30 days is the most 1-minute history one request returns). Entries and exits never use
    this: they need a trade on the day itself (mark)."""
    px = mark(key, day)
    if np.isfinite(px):
        return px, False
    c = upstox.candles(key, "minutes", 1, day - dt.timedelta(1), day - dt.timedelta(back))
    return (float(c.close.iloc[-1]), True) if len(c) else (np.nan, False)


def valued(L, day, allo):
    """Open legs of ledger L with `mark` and `carried` (see carried) and `unrealized` (entry costs paid, exit costs not
    yet). allo = listed NSE/BSE options. Shared by the daily valuation (mtm) and the desk page (dashboard.py)."""
    op = L[L.status == "open"].copy()
    px = []
    for r in op.itertuples():
        o = allo[(allo.underlying_symbol == r.symbol) & (allo.expiry.astype(str) == str(r.expiry)[:10])
                 & (allo.strike_price == r.strike) & (allo.instrument_type == r.opt)]
        px.append(carried(o.instrument_key.iloc[0], day) if len(o) else (np.nan, False))
    m = pd.DataFrame(px, columns=["mark", "carried"], index=op.index)
    op["mark"], op["carried"] = m.mark.astype(float), m.carried.astype(bool)
    op["unrealized"] = op.qty * (op.mark - op.entry_mark) - op.fees - op.slip
    return op


def live_s1(sym, day, iv_var):
    """s1 = log(frozen HAR h=1 forecast / implied session variance), with today's RV from live 1-min bars."""
    beta, v = har.fit(sym, 1)
    rv = har.realized(sym)
    rv = rv[rv.index < pd.Timestamp(day)]
    bars = upstox.intraday(UNDER[sym][0])
    bars = bars[(bars.ts.dt.date == day) & (bars.ts.dt.time <= MARK)].set_index("ts").close
    m5 = bars.resample("5min").last().dropna()
    prev_close = float(upstox.candles(UNDER[sym][0], "days", 1, day - dt.timedelta(1), day - dt.timedelta(10)).close.iloc[-1])
    today = float((np.log(m5).diff() ** 2).sum() + np.log(bars.iloc[0] / prev_close) ** 2)
    rv = pd.concat([rv, pd.Series([today], index=[pd.Timestamp(day)])])
    vix = mark(VIX_KEY, day)
    x = np.array([1, np.log(rv.iloc[-1]), np.log(rv.iloc[-5:].mean()), np.log(rv.iloc[-22:].mean()), np.log((vix / 100) ** 2 / 252)])
    return float(np.log(np.exp(x @ beta + v / 2) / iv_var))


def chain(o, E, spot, day):
    """15:28 marks for expiry E near spot -> (pivot CE/PE by strike, T, parity forward F, ATM strike K, ATM IV)."""
    near = o[(o.expiry == E) & ((o.strike_price / spot - 1).abs() <= 0.06)]  # 1-sigma at n=3 passes 3% once IV > ~25%
    near = near.assign(mark=[mark(k, day) for k in near.instrument_key]).dropna(subset=["mark"])
    piv = near.pivot_table(index="strike_price", columns="instrument_type", values="mark").dropna()
    T = float(lib.tau(pd.Timestamp.combine(day, MARK), pd.Timestamp(E))[0])
    piv["fk"] = piv.index + (piv.CE - piv.PE) * np.exp(lib.R * T)
    F = float(piv.loc[(piv.CE - piv.PE).abs().nsmallest(3).index, "fk"].median())
    K = float(min(piv.index, key=lambda k: abs(k - F)))
    iv = float(np.nanmean([lib.implied_vol(piv.loc[K, "CE"], F, K, T, True), lib.implied_vol(piv.loc[K, "PE"], F, K, T, False)]))
    return piv, T, F, K, iv


def slip(px, rate=None):
    """Per-unit slippage: the index model, or max(tick/2, rate * premium) for legs carrying a slip_rate (P1f)."""
    return float(lib.slippage(px)) if rate is None or not np.isfinite(rate) else max(lib.TICK / 2, rate * px)


def leg(variant, sym, day, E, k, opt, qty, px, exit_date=None, slip_rate=None):
    return {"variant": variant, "symbol": sym, "entry_date": day, "expiry": E, "strike": k, "opt": opt, "qty": qty,
            "entry_mark": px, "slip": slip(px, slip_rate) * abs(qty), "fees": float(lib.fees(px, qty)), "status": "open",
            "exit_date": exit_date, "slip_rate": slip_rate}


def close_early(day, allo):
    """Close paper positions whose exit_date is today at the 15:28 mark (P1b, P1f). allo = listed NSE/BSE options."""
    if not LEDGER.exists():
        return
    L = pd.read_csv(LEDGER)
    if "exit_date" not in L:
        return
    due = L[(L.status == "open") & (L.exit_date.astype(str) == str(day))]
    for i, r in due.iterrows():
        o = allo[allo.underlying_symbol == r.symbol]
        key = o[(o.expiry.astype(str) == str(r.expiry)[:10]) & (o.strike_price == r.strike) & (o.instrument_type == r.opt)].instrument_key
        px = mark(key.iloc[0], day) if len(key) else np.nan
        if not np.isfinite(px):
            continue  # no mark: stays open, flagged in the report
        cost = float(lib.fees(px, -r.qty)) + slip(px, r.get("slip_rate", np.nan)) * abs(r.qty)
        L.loc[i, ["status", "exit_mark"]] = ["closed", px]
        L.loc[i, "pnl"] = r.qty * (px - r.entry_mark) - r.fees - r.slip - cost
    L.to_csv(LEDGER, index=False)


def vix_calm(day):
    """P1d flag: live India VIX (15:28) <= 80th percentile of the prior 250 official closes (H4k, F38)."""
    closes = upstox.candles(VIX_KEY, "days", 1, day - dt.timedelta(1), day - dt.timedelta(400)).close
    q80 = float(closes.tail(250).quantile(0.8))
    v = mark(VIX_KEY, day)
    return bool(v <= q80), v, q80


def listed_today(sym, day, o):
    """Is today an expiry of sym? The listing may drop contracts on their last day, so also accept a past decision row
    that recorded today as the upcoming expiry."""
    if day in set(o.expiry):
        return True
    prev = pd.read_csv(DECISIONS) if DECISIONS.exists() else pd.DataFrame(columns=["symbol", "expiry"])
    return bool(((prev.symbol == sym) & (prev.expiry.astype(str) == str(day))).any())


def enter(day):
    if next_session(day - dt.timedelta(1)) != day:  # exchange holiday (cron runs Mon-Fri): no marks, no entries
        print(day, "is not a trading session"); return
    rows, notes = [], []
    inst = {exch: instruments(exch) for exch in ("NSE", "BSE")}
    allo = pd.concat([i[i.segment.isin(["NSE_FO", "BSE_FO"]) & i.instrument_type.isin(["CE", "PE"])] for i in inst.values()],
                     ignore_index=True)
    allo["expiry"] = pd.to_datetime(allo.expiry, unit="ms").dt.date
    for sym, (ikey, exch, seg) in UNDER.items():
        o = allo[(allo.segment == seg) & (allo.underlying_symbol == sym)]
        E = min(e for e in o.expiry.unique() if e > day)
        want_p1 = pd.Timestamp(day) >= START and next_session(day) == E
        want_p1b = sym == "SENSEX" and pd.Timestamp(day) >= P1B_START and listed_today(sym, day, o)
        want_p1e = sym == "SENSEX" and pd.Timestamp(day) >= P1E_START and next_session(next_session(next_session(day))) == E
        if not (want_p1 or want_p1b or want_p1e):
            notes.append({"date": day, "symbol": sym, "expiry": E, "action": "no action today"}); continue
        spot = mark(ikey, day)
        piv, T, F, K, iv = chain(o, E, spot, day)
        lot = lib.LOT[sym]
        ctx = {"date": day, "symbol": sym, "expiry": E, "spot": spot, "F": F, "atm_iv": iv, "tau_sessions": T * 252}
        if want_p1:
            w = 1.0 * iv * np.sqrt(T) * F
            s1 = live_s1(sym, day, iv ** 2 * T)
            calm, v, q80 = vix_calm(day)
            ctx.update(w=w, s1=s1, vix=v, vix_q80=q80, vix_calm=calm)
            calls, puts = piv.index[(piv.index >= F + w)], piv.index[(piv.index <= F - w)]
            legs = {"strangle1sd": [("CE", calls.min()), ("PE", puts.max())] if len(calls) and len(puts) else [],
                    "straddle_rich": [("CE", K), ("PE", K)] if s1 < 0 else []}
            for variant, lg in legs.items():
                if not lg:
                    notes.append({**ctx, "action": f"{variant}: skipped ({'not rich' if variant == 'straddle_rich' else 'no strikes'})"}); continue
                rows += [{**leg(variant, sym, day, E, k, opt, -lot, float(piv.loc[k, opt])), "vix_calm": calm} for opt, k in lg]
                notes.append({**ctx, "action": f"{variant}: entered {lg}"})
        if want_p1e:  # SENSEX n=3 (Mon for Thu expiry): short 1-sigma strangle to settlement; VIX state recorded (F39/it34)
            w3 = 1.0 * iv * np.sqrt(T) * F
            calm3, v3, q3 = vix_calm(day)
            calls, puts = piv.index[(piv.index >= F + w3)], piv.index[(piv.index <= F - w3)]
            if len(calls) and len(puts):
                lg = [("CE", calls.min()), ("PE", puts.max())]
                rows += [{**leg("sensex_n3_strangle", sym, day, E, k, opt, -lot, float(piv.loc[k, opt])), "vix_calm": calm3} for opt, k in lg]
                notes.append({**ctx, "vix": v3, "vix_q80": q3, "vix_calm": calm3, "action": f"sensex_n3_strangle: entered {lg}"})
            else:
                notes.append({**ctx, "action": "sensex_n3_strangle: skipped (no strikes)"})
        if want_p1b:  # today is the SENSEX expiry: buy next weekly ATM straddle, exit 2 sessions later (n=5 -> n=3)
            exit_d = next_session(next_session(day))
            rows += [leg("weekend_long", sym, day, E, K, opt, lot, float(piv.loc[K, opt]), exit_d) for opt in ("CE", "PE")]
            notes.append({**ctx, "action": f"weekend_long: entered K={K}, exit {exit_d}"})
    try:  # a P1f failure must never cost the index variants their entries
        f_rows, f_notes = enter_p1f(day, inst["NSE"])
    except Exception as e:
        f_rows, f_notes = [], [{"date": day, "symbol": "STOCKS", "action": f"stock_short_rich: ERROR {type(e).__name__}: {e}"[:300]}]
    rows += f_rows; notes += f_notes
    PAPER.mkdir(parents=True, exist_ok=True)
    close_early(day, allo)
    append(rows, notes)
    try:  # daily book mark-to-market; must never cost an entry
        print(mtm(day, allo).round(0).to_string())
    except Exception as e:
        print("mtm failed:", type(e).__name__, e)
    return allo


def mtm(day, allo, write=True):
    """Per variant: unrealized P&L of open legs at `day`'s 15:28 marks (entry costs paid, exit costs not yet) and realized
    P&L to date -> runs/paper/nav.csv (one row per variant per day, rewritten if the day is re-run). `unmarked` counts
    the legs with no trade by 15:28 that day: valued at their last trade (see carried), or left out if they have none.
    Until 15-Dec-2026 such legs were always left out of `unrealized`."""
    if not LEDGER.exists():
        return pd.DataFrame()
    L = pd.read_csv(LEDGER)
    op = valued(L, day, allo)
    op["unmarked"] = op.carried | op.mark.isna()
    g = op.groupby("variant")
    nav = pd.DataFrame({"open_legs": g.size(), "unmarked": g.unmarked.sum().astype(int), "unrealized": g.unrealized.sum()})
    if "pnl" in L:
        nav = nav.join(L[L.status == "closed"].groupby("variant").pnl.sum().rename("realized"), how="outer")
    nav = nav.fillna(0).reset_index(names="variant").assign(date=str(day))
    if write:
        f = PAPER / "nav.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=nav.columns)
        pd.concat([old[old.date.astype(str) != str(day)], nav], ignore_index=True).to_csv(f, index=False)
    return nav


def append(rows, notes):
    if rows:
        old = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(LEDGER, index=False)
    old = pd.read_csv(DECISIONS) if DECISIONS.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(notes)], ignore_index=True).to_csv(DECISIONS, index=False)
    print(pd.DataFrame(notes).to_string())


def enter_p1f_late(day):
    """One-off delayed P1f entry for a past session (cycle 1 = 30 Sep, approved by the owner): exits 1 (retry) until
    Upstox publishes that day's 1-min history; refuses from 09:00 IST (pre-open) of the following session."""
    now = dt.datetime.now()
    if now.date() > next_session(day) or (now.date() == next_session(day) and now.time() >= dt.time(9, 0)):
        print("too late: the next session's pre-open has started"); sys.exit(0)
    if np.isnan(mark(UNDER["NIFTY"][0], day)):
        print(now, "1-min history for", day, "not published yet"); sys.exit(1)
    PAPER.mkdir(parents=True, exist_ok=True)
    append(*enter_p1f(day, instruments("NSE")))


def enter_p1f(day, nse):
    """P1f (registered it42): on the first session after an NSE monthly stock expiry, short 1-lot ATM straddles on the
    IV-rich quintile of s = log(HV/IV) among the top-50 liquid stocks (S2); exit at 15:28 on the session before E1."""
    import strat_s1_xsvol as s1
    f = pd.read_parquet(lib.ROOT / "data/processed/fo_stock.parquet", columns=["date", "expiry"], filters=[("inst", "==", "FUT")])
    E0 = f.date[f.date < pd.Timestamp(day)].max()  # last bhavcopy session before the entry day (cheap test first)
    if pd.Timestamp(day) < P1F_START or E0 not in set(f.expiry) or next_session(E0.date()) != day:
        return [], []
    L = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=["variant", "entry_date"])
    if ((L.variant == "stock_short_rich") & (L.entry_date.astype(str) == str(day))).any():
        return [], []  # already entered (a retry)
    fut, opt = s1.load(cut=None)
    fut, opt = fut[fut.date < pd.Timestamp(day)], opt[opt.date < pd.Timestamp(day)]  # only what was known at entry
    exps = sorted(opt.expiry.unique())
    prev = max(e for e in exps if e < E0)
    liq = opt[(opt.date > prev) & (opt.date <= E0)].groupby("symbol").contracts.sum().nlargest(s1.TOP).index
    o = nse[(nse.segment == "NSE_FO") & nse.underlying_symbol.isin(liq)].copy()
    o["expiry"] = pd.to_datetime(o.expiry, unit="ms").dt.date
    E1 = min(e for e in o.expiry.unique() if e > day)
    o = o[o.expiry == E1]
    got = []
    for sym, g in o.groupby("underlying_symbol"):
        fk, op = g[g.instrument_type == "FUT"], g[g.instrument_type.isin(["CE", "PE"])]
        F = mark(fk.instrument_key.iloc[0], day) if len(fk) else np.nan
        if not np.isfinite(F) or op.empty:
            continue
        K = min(op.strike_price.unique(), key=lambda k: abs(k - F))
        atm = op[op.strike_price == K].set_index("instrument_type")
        if not {"CE", "PE"} <= set(atm.index):
            continue
        got.append(dict(symbol=sym, F=F, K=K, lot=float(atm.lot_size["CE"]),
                        ce=mark(atm.instrument_key["CE"], day), pe=mark(atm.instrument_key["PE"], day)))
    c = pd.DataFrame(got).dropna().set_index("symbol")
    T = float(lib.tau(pd.Timestamp.combine(day, MARK), pd.Timestamp(E1))[0])
    c["iv"] = (lib.implied_vol(c.ce, c.F, c.K, T, True) + lib.implied_vol(c.pe, c.F, c.K, T, False)) / 2
    today = pd.DataFrame({"date": pd.Timestamp(day), "symbol": c.index, "expiry": pd.Timestamp(E1), "close": c.F.to_numpy()})
    H = s1.hv(pd.concat([fut[["date", "symbol", "expiry", "close"]], today], ignore_index=True))
    c["hv"] = H.loc[pd.Timestamp(day)].reindex(c.index).to_numpy()
    c["s"] = np.log(c.hv / c.iv)
    c = c.dropna(subset=["s"])
    ctx = {"date": day, "symbol": "STOCKS", "expiry": E1, "eligible": len(c)}
    if len(c) < s1.MIN_NAMES:
        return [], [{**ctx, "action": "stock_short_rich: skipped (too few eligible names)"}]
    pick = c[pd.qcut(c.s, 5, labels=False) == 0]
    exit_d = next_session(E1, -1)
    rows = [{**leg("stock_short_rich", sym, day, E1, r.K, o_, -r.lot, float(px), exit_d, STOCK_SLIP),
             "s": r.s, "iv": r.iv, "hv": r.hv, "F": r.F}
            for sym, r in pick.iterrows() for o_, px in (("CE", r.ce), ("PE", r.pe))]
    prem, margin = float((pick.lot * (pick.ce + pick.pe)).sum()), 0.25 * float((pick.lot * pick.F).sum())
    return rows, [{**ctx, "action": f"stock_short_rich: short {len(pick)} straddles {sorted(pick.index)}, exit {exit_d}, "
                                    f"premium ₹{prem:,.0f}, margin est ₹{margin:,.0f}"}]


def check(day):
    """Shakedown of the early-exit round trips on `day`'s marks in runs/paper_check (never counted): P1b always (entered
    via the decisions fallback), P1f too when `day` starts a stock cycle. Report with nothing closed, then close every
    early-exit leg at the same marks -> P&L must be exactly minus round-trip costs."""
    global PAPER, LEDGER, DECISIONS, P1B_START
    PAPER = lib.ROOT / "runs/paper_check"; LEDGER, DECISIONS = PAPER / "ledger.csv", PAPER / "decisions.csv"
    P1B_START = pd.Timestamp("2000-01-01")
    PAPER.mkdir(parents=True, exist_ok=True); LEDGER.unlink(missing_ok=True)
    pd.DataFrame([{"symbol": "SENSEX", "expiry": str(day)}]).to_csv(DECISIONS, index=False)
    allo = enter(day)
    report()
    L = pd.read_csv(LEDGER)
    wl = L.variant == "weekend_long"
    assert wl.sum() == 2 and (L[wl].exit_date == str(next_session(next_session(day)))).all(), L
    early = L.exit_date.notna()
    L.loc[early, "exit_date"] = str(day); L.to_csv(LEDGER, index=False)
    close_early(day, allo)
    L = pd.read_csv(LEDGER)[lambda d: d.exit_date.notna()]
    rt = L.fees + L.slip + [float(lib.fees(p, -q)) + slip(p, r) * abs(q) for p, q, r in zip(L.exit_mark, L.qty, L.slip_rate)]
    assert (L.status == "closed").all() and np.allclose(L.exit_mark, L.entry_mark) and np.allclose(L.pnl, -rt), L
    report()
    print("round trips OK:", L.groupby("variant").pnl.agg(["size", "sum"]).round(0).to_dict("index"))


def settle(day):
    if not LEDGER.exists():
        return
    L = pd.read_csv(LEDGER, parse_dates=["entry_date", "expiry"])
    held = L.exit_date.isna() if "exit_date" in L else pd.Series(True, index=L.index)  # early-exit positions close in enter()
    for i, r in L[(L.status == "open") & held & (L.expiry.dt.date <= day)].iterrows():
        d = upstox.candles(UNDER[r.symbol][0], "days", 1, r.expiry.date(), r.expiry.date())
        if d.empty:
            continue  # official close not published yet
        S = float(d.close.iloc[-1])
        intr = max(S - r.strike, 0) if r.opt == "CE" else max(r.strike - S, 0)
        L.loc[i, ["status", "settle_S", "intrinsic"]] = ["closed", S, intr]
        L.loc[i, "pnl"] = r.qty * (intr - r.entry_mark) - r.fees - r.slip - float(lib.exercise_stt(intr, r.qty))
    xd = pd.to_datetime(L.exit_date) if "exit_date" in L else pd.Series(pd.NaT, index=L.index)
    for i, r in L[(L.status == "open") & (xd < pd.Timestamp(day))].iterrows():  # P1f-x: no 15:28 mark on the exit day
        fo = pd.concat([pd.read_parquet(lib.ROOT / f"data/processed/{n}.parquet", columns=["date", "expiry", "close", "settle", "contracts"],
                                        filters=[("symbol", "==", r.symbol), ("strike", "==", float(r.strike)), ("opt", "==", r.opt)])
                        for n in ("fo_stock", "fo_bse")])  # NSE stock options, SENSEX options: same schema
        got = late_exit(fo[fo.expiry == r.expiry], xd[i])
        if got is None:
            print(f"exit leg still open, no bhavcopy row for {xd[i]:%Y-%m-%d} yet:", r.variant, r.symbol, r.strike, r.opt)
            continue
        px, src = got
        cost = float(lib.fees(px, -r.qty)) + slip(px, r.get("slip_rate", np.nan)) * abs(r.qty)
        if "exit_src" not in L:
            L["exit_src"] = None
        L.loc[i, ["status", "exit_mark", "exit_src"]] = ["closed", px, src]
        L.loc[i, "pnl"] = r.qty * (px - r.entry_mark) - r.fees - r.slip - cost
        print(f"P1f-x exit at the exchange {src} price {px}:", r.variant, r.symbol, r.strike, r.opt)
    L.to_csv(LEDGER, index=False)


def late_exit(fo, day):
    """P1f-x (registered 15-Dec-2026): exit price of a leg that had no 15:28 mark on its exit day -> (price, source):
    the exchange's settlement price of that day if > 0 ("settle"), else the contract's last traded close on or before
    it ("last"); None while the exit day's bhavcopy is not in. fo = the contract's bhavcopy rows (date, close, settle,
    contracts)."""
    fo = fo[fo.date <= day].sort_values("date")
    x = fo[fo.date == day]
    if x.empty:
        return None
    if x.settle.iloc[0] > 0:
        return float(x.settle.iloc[0]), "settle"
    t = fo[fo.contracts > 0]
    return (float(t.close.iloc[-1]), "last") if len(t) else None


def done(L):
    """Closed legs that count in the scoreboard: a trade (for stock_short_rich the whole monthly cycle) with a leg still
    open — an exit leg waiting for its settlement price, P1f-x — is left out until that leg closes."""
    unit = L.variant + "|" + L.symbol.where(L.variant != "stock_short_rich", "") + "|" + L.expiry.astype(str)
    return L[(L.status == "closed") & ~unit.isin(unit[L.status == "open"])]


def report():
    if not LEDGER.exists():
        return
    L = pd.read_csv(LEDGER, parse_dates=["entry_date", "expiry"])
    if "pnl" not in L:
        L["pnl"] = np.nan  # nothing closed yet
    c = done(L)
    trades = c.groupby(["variant", "symbol", "expiry"]).pnl.sum().reset_index()
    lines = [f"# Forward paper test (P1) — updated {dt.datetime.now():%Y-%m-%d %H:%M}",
             "Pre-registered: evaluate after 26 weeks; pass if pooled mean net P&L > 0 with t > 1.5. Paper only.", ""]
    if "vix_calm" in c:  # calm-VIX subsets (P1d for strangle1sd; P1e-calm for sensex_n3_strangle), pre-registered
        calm = c[c.vix_calm.astype(str) == "True"].groupby(["variant", "symbol", "expiry"]).pnl.sum().reset_index()
        calm = calm[calm.variant.isin(["strangle1sd", "sensex_n3_strangle"])]
        trades = pd.concat([trades, calm.assign(variant="calmVIX_" + calm.variant)], ignore_index=True)
    for key, g in list(trades.groupby("variant")) + [("POOLED (P1 variants)", trades[trades.variant.isin(["strangle1sd", "straddle_rich"])])]:
        n, m, sd = len(g), g.pnl.mean(), g.pnl.std()
        t = m / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan
        lines.append(f"- **{key}**: {n} trades, total ₹{g.pnl.sum():,.0f}, mean ₹{m:,.0f}, t {t:.2f}, hit {np.mean(g.pnl > 0):.0%}")
    if (L.status == "closed").sum() > len(c):
        lines.append(f"- not counted yet: {int((L.status == 'closed').sum()) - len(c)} closed legs of trades with a leg still open (P1f-x)")
    if "exit_src" in c and c.exit_src.notna().any():
        lines.append(f"- exit legs without a 15:28 trade, closed at the exchange settlement price or last trade (P1f-x): {int(c.exit_src.notna().sum())}")
    lines += consistency(c, trades)
    lines += ["", "Open positions:", L[L.status == "open"][["variant", "symbol", "expiry", "strike", "opt", "qty", "entry_mark"]].to_string(index=False),
              "", "Last 10 settled trades:", trades.tail(10).to_string(index=False)]
    (PAPER / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def consistency(c, trades):
    """F49 amendment: forward mean vs the 5–95% band of the backtest mean for the same trade count
    (runs/paper/backtest_ref.json, written by power_p1.py export). P1f is compared per cycle, as return on premium."""
    f = lib.ROOT / "runs/paper/backtest_ref.json"
    if not f.exists() or trades.empty:
        return []
    ref, rng = json.loads(f.read_text()), np.random.default_rng(0)
    obs = {f"{v}|{s}": g.pnl.to_numpy() for (v, s), g in trades[trades.variant != "stock_short_rich"].groupby(["variant", "symbol"])}
    st = c[c.variant == "stock_short_rich"]
    if len(st):
        cyc = st.assign(prem=st.entry_mark * st.qty.abs()).groupby("expiry")[["pnl", "prem"]].sum()
        obs["stock_short_rich|cycle"] = (cyc.pnl / cyc.prem).to_numpy()
    out = ["", "Consistency vs backtest (forward mean vs the backtest's 5–95% band for the same n; F49):"]
    for k, x in obs.items():
        if k not in ref or not len(x):
            continue
        lo, hi = np.percentile(rng.choice(np.asarray(ref[k]), (4000, len(x))).mean(1), [5, 95])
        fmt = (lambda v: f"{v:+.1%}") if k.endswith("|cycle") else (lambda v: f"₹{v:,.0f}")
        flag = "BELOW band: check for bugs or a regime change" if x.mean() < lo else ("above band" if x.mean() > hi else "within band")
        out.append(f"- {k}: n={len(x)}, mean {fmt(x.mean())} vs [{fmt(lo)}, {fmt(hi)}] → {flag}")
    return out


def demo():
    """Offline self-check of the daily valuation (no network, no ledger touched): a leg with no trade on the day carries
    its last trade and is counted in `unmarked`; a leg with no trade at all is left out and counted too."""
    global mark, LEDGER
    import tempfile
    day, E = dt.date(2026, 12, 14), dt.date(2026, 12, 29)
    mark = lambda key, d: {"A": 3.0}.get(key, np.nan)
    upstox.candles = lambda key, *a, **k: pd.DataFrame({"close": [150.0, 136.0] if key == "B" else []})
    allo = pd.DataFrame({"underlying_symbol": "X", "expiry": E, "strike_price": [1480.0, 1480.0, 1500.0],
                         "instrument_type": ["PE", "CE", "CE"], "instrument_key": ["A", "B", "C"]})
    L = pd.DataFrame({"variant": "v", "symbol": "X", "expiry": str(E), "strike": [1480.0, 1480.0, 1500.0], "opt": ["PE", "CE", "CE"],
                      "qty": -350.0, "entry_mark": [87.0, 96.6, 50.0], "fees": 10.0, "slip": 20.0, "status": "open"})
    op = valued(L, day, allo)
    assert op.mark.tolist()[:2] == [3.0, 136.0] and np.isnan(op.mark[2]) and op.carried.tolist() == [False, True, False], op
    assert np.allclose(op.unrealized[:2], [29370.0, -13820.0]) and valued(L[:0], day, allo).empty, op
    with tempfile.TemporaryDirectory() as d:
        LEDGER = pathlib.Path(d) / "ledger.csv"
        L.to_csv(LEDGER, index=False)
        nav = mtm(day, allo, write=False).iloc[0]
    assert (nav.open_legs, nav.unmarked, round(nav.unrealized, 6)) == (3, 2, 15550.0), nav
    d = pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28"])  # P1f-x: the exit day is the last row
    fo = lambda settle: pd.DataFrame({"date": d, "close": [150.0, 136.0, 136.0], "settle": [150.0, 136.0, settle], "contracts": [5.0, 1.0, 0.0]})
    assert late_exit(fo(140.88), d[2]) == (140.88, "settle") and late_exit(fo(0.0), d[2]) == (136.0, "last")
    assert late_exit(fo(140.88)[:2], d[2]) is None and late_exit(fo(0.0).assign(contracts=0.0), d[2]) is None
    S = pd.DataFrame({"variant": ["stock_short_rich"] * 4 + ["weekend_long"] * 2, "symbol": ["A", "A", "B", "B", "SENSEX", "SENSEX"],
                      "expiry": ["2026-12-29"] * 4 + ["2026-12-17"] * 2, "status": ["closed", "open", "closed", "closed", "closed", "closed"]})
    assert done(S).index.tolist() == [4, 5] and done(S.assign(status="closed")).index.tolist() == [0, 1, 2, 3, 4, 5]
    print("demo ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        sys.exit(demo())
    args = [a for a in sys.argv[1:] if a != "--dry"]
    if "--dry" in sys.argv:  # shakedown runs: separate ledger, ignore START, never counted in the test
        PAPER = lib.ROOT / "runs/paper_dry"
        LEDGER, DECISIONS = PAPER / "ledger.csv", PAPER / "decisions.csv"
        START = P1B_START = P1E_START = P1F_START = pd.Timestamp("2000-01-01")
    cmd = args[0]
    day = dt.date.fromisoformat(args[1]) if len(args) > 1 else dt.date.today()
    import fcntl
    PAPER.mkdir(parents=True, exist_ok=True)
    with open(PAPER / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one paper.py per ledger at a time: cron jobs can overlap (eod settle vs entries)
        {"enter": lambda: enter(day), "check": lambda: check(day), "enter-p1f-late": lambda: enter_p1f_late(day),
         "settle": lambda: settle(day), "report": report}[cmd]()
