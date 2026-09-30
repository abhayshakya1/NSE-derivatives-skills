"""P1 forward PAPER test (pre-registered it11): expiry-session shorts on NIFTY (Tue expiry) and SENSEX (Thu expiry).
  python paper.py enter    # 15:30 IST: if the next session is the weekly expiry, open paper positions at 15:28 marks
  python paper.py settle   # after closes are published: settle expired paper positions on the official close
  python paper.py report   # scoreboard -> runs/paper/report.md
Variants: strangle1sd = short CE/PE at F +- 1.0 session-sigma; straddle_rich = short ATM straddle iff s1 < 0 (frozen HAR)
(P1, from 2026-10-05); weekend_long = on each SENSEX expiry day buy the next weekly ATM straddle, sell 2 sessions later
at the 15:28 mark (P1b, from 2026-10-01); sensex_n3_strangle = short 1-sigma strangle on the SENSEX session 3 before
expiry, held to settlement, VIX state logged (P1e, from 2026-10-05).
PAPER ONLY: market data via the read-only upstox client; nothing here can place an order."""
import sys, gzip, json, datetime as dt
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


def instruments(exch):
    r = requests.get(f"https://assets.upstox.com/market-quote/instruments/exchange/{exch}.json.gz", timeout=60)
    return pd.DataFrame(json.loads(gzip.decompress(r.content)))


def next_session(day):
    hol = {h["date"] for h in upstox.get("/v2/market/holidays") if h.get("holiday_type") == "TRADING_HOLIDAY"}
    d = day + dt.timedelta(1)
    while d.weekday() >= 5 or str(d) in hol:
        d += dt.timedelta(1)
    return d


def mark(key, day):
    c = upstox.intraday(key)
    c = c[(c.ts.dt.date == day) & (c.ts.dt.time <= MARK)]
    return float(c.close.iloc[-1]) if len(c) else np.nan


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


def leg(variant, sym, day, E, k, opt, qty, px, exit_date=None):
    return {"variant": variant, "symbol": sym, "entry_date": day, "expiry": E, "strike": k, "opt": opt, "qty": qty,
            "entry_mark": px, "slip": float(lib.slippage(px)) * abs(qty), "fees": float(lib.fees(px, qty)), "status": "open",
            "exit_date": exit_date}


def close_early(day, opts):
    """Close paper positions whose exit_date is today at the 15:28 mark (P1b)."""
    if not LEDGER.exists():
        return
    L = pd.read_csv(LEDGER)
    if "exit_date" not in L:
        return
    due = L[(L.status == "open") & (L.exit_date.astype(str) == str(day))]
    for i, r in due.iterrows():
        o = opts[r.symbol]
        key = o[(o.expiry.astype(str) == str(r.expiry)[:10]) & (o.strike_price == r.strike) & (o.instrument_type == r.opt)].instrument_key
        px = mark(key.iloc[0], day) if len(key) else np.nan
        if not np.isfinite(px):
            continue  # no mark: stays open, flagged in the report
        cost = float(lib.fees(px, -r.qty)) + float(lib.slippage(px)) * abs(r.qty)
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
    rows, notes, opts = [], [], {}
    for sym, (ikey, exch, seg) in UNDER.items():
        inst = instruments(exch)
        o = inst[(inst.segment == seg) & (inst.underlying_symbol == sym) & inst.instrument_type.isin(["CE", "PE"])].copy()
        o["expiry"] = pd.to_datetime(o.expiry, unit="ms").dt.date
        opts[sym] = o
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
    PAPER.mkdir(parents=True, exist_ok=True)
    close_early(day, opts)
    if rows:
        old = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(LEDGER, index=False)
    old = pd.read_csv(DECISIONS) if DECISIONS.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(notes)], ignore_index=True).to_csv(DECISIONS, index=False)
    print(pd.DataFrame(notes).to_string())
    return opts


def check(day):
    """Shakedown of the P1b round trip on today's live marks in runs/paper_check (never counted): enter via the decisions
    fallback, report with nothing closed, close early at the same mark -> P&L must be exactly minus round-trip costs."""
    global PAPER, LEDGER, DECISIONS, P1B_START
    PAPER = lib.ROOT / "runs/paper_check"; LEDGER, DECISIONS = PAPER / "ledger.csv", PAPER / "decisions.csv"
    P1B_START = pd.Timestamp("2000-01-01")
    PAPER.mkdir(parents=True, exist_ok=True); LEDGER.unlink(missing_ok=True)
    pd.DataFrame([{"symbol": "SENSEX", "expiry": str(day)}]).to_csv(DECISIONS, index=False)
    opts = enter(day)
    report()
    L = pd.read_csv(LEDGER)
    wl = L.variant == "weekend_long"
    assert wl.sum() == 2 and (L[wl].exit_date == str(next_session(next_session(day)))).all(), L
    L.loc[wl, "exit_date"] = str(day); L.to_csv(LEDGER, index=False)
    close_early(day, opts)
    L = pd.read_csv(LEDGER)[lambda d: d.variant == "weekend_long"]
    rt = L.fees + L.slip + [float(lib.fees(p, -q)) + float(lib.slippage(p)) * abs(q) for p, q in zip(L.exit_mark, L.qty)]
    assert (L.status == "closed").all() and np.allclose(L.exit_mark, L.entry_mark) and np.allclose(L.pnl, -rt), L
    report()
    print("P1b round trip OK:", L[["expiry", "strike", "opt", "entry_mark", "exit_mark", "pnl"]].round(2).to_dict("records"))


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
    L.to_csv(LEDGER, index=False)


def report():
    if not LEDGER.exists():
        return
    L = pd.read_csv(LEDGER, parse_dates=["entry_date", "expiry"])
    if "pnl" not in L:
        L["pnl"] = np.nan  # nothing closed yet
    c = L[L.status == "closed"]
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
    lines += ["", "Open positions:", L[L.status == "open"][["variant", "symbol", "expiry", "strike", "opt", "qty", "entry_mark"]].to_string(index=False),
              "", "Last 10 settled trades:", trades.tail(10).to_string(index=False)]
    (PAPER / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--dry"]
    if "--dry" in sys.argv:  # shakedown runs: separate ledger, ignore START, never counted in the test
        PAPER = lib.ROOT / "runs/paper_dry"
        LEDGER, DECISIONS = PAPER / "ledger.csv", PAPER / "decisions.csv"
        START = P1B_START = P1E_START = pd.Timestamp("2000-01-01")
    cmd = args[0]
    day = dt.date.fromisoformat(args[1]) if len(args) > 1 else dt.date.today()
    {"enter": lambda: enter(day), "check": lambda: check(day),
     "settle": lambda: settle(day), "report": report}[cmd]()
