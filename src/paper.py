"""P1 forward PAPER test (pre-registered it11): expiry-session shorts on NIFTY (Tue expiry) and SENSEX (Thu expiry).
  python paper.py enter    # 15:30 IST: if the next session is the weekly expiry, open paper positions at 15:28 marks
  python paper.py settle   # after closes are published: settle expired paper positions on the official close
  python paper.py report   # scoreboard -> runs/paper/report.md
Variants: strangle1sd = short CE/PE at F +- 1.0 session-sigma; straddle_rich = short ATM straddle iff s1 < 0 (frozen HAR).
PAPER ONLY: market data via the read-only upstox client; nothing here can place an order."""
import sys, gzip, json, datetime as dt
import numpy as np, pandas as pd, requests
import upstox, lib, har

PAPER = lib.ROOT / "runs/paper"
LEDGER, DECISIONS = PAPER / "ledger.csv", PAPER / "decisions.csv"
UNDER = {"NIFTY": ("NSE_INDEX|Nifty 50", "NSE", "NSE_FO"), "SENSEX": ("BSE_INDEX|SENSEX", "BSE", "BSE_FO")}
VIX_KEY, MARK = "NSE_INDEX|India VIX", dt.time(15, 28)
CAPITAL = 5e5
START = pd.Timestamp("2026-10-05")  # first E-1 of the pre-registered test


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


def enter(day):
    rows, notes = [], []
    for sym, (ikey, exch, seg) in UNDER.items():
        inst = instruments(exch)
        o = inst[(inst.segment == seg) & (inst.underlying_symbol == sym) & inst.instrument_type.isin(["CE", "PE"])].copy()
        o["expiry"] = pd.to_datetime(o.expiry, unit="ms").dt.date
        E = min(e for e in o.expiry.unique() if e > day)
        if next_session(day) != E:
            notes.append({"date": day, "symbol": sym, "expiry": E, "action": "no expiry tomorrow"}); continue
        spot = mark(ikey, day)
        near = o[(o.expiry == E) & ((o.strike_price / spot - 1).abs() <= 0.03)]
        near = near.assign(mark=[mark(k, day) for k in near.instrument_key]).dropna(subset=["mark"])
        piv = near.pivot_table(index="strike_price", columns="instrument_type", values="mark").dropna()
        T = float(lib.tau(pd.Timestamp.combine(day, MARK), pd.Timestamp(E))[0])
        piv["fk"] = piv.index + (piv.CE - piv.PE) * np.exp(lib.R * T)
        F = float(piv.loc[(piv.CE - piv.PE).abs().nsmallest(3).index, "fk"].median())
        K = float(min(piv.index, key=lambda k: abs(k - F)))
        iv = float(np.nanmean([lib.implied_vol(piv.loc[K, "CE"], F, K, T, True), lib.implied_vol(piv.loc[K, "PE"], F, K, T, False)]))
        w = 1.0 * iv * np.sqrt(T) * F
        s1 = live_s1(sym, day, iv ** 2 * T)
        ctx = {"date": day, "symbol": sym, "expiry": E, "spot": spot, "F": F, "atm_iv": iv, "tau_sessions": T * 252, "w": w, "s1": s1}
        lot = lib.LOT[sym]
        calls, puts = piv.index[(piv.index >= F + w)], piv.index[(piv.index <= F - w)]
        legs = {"strangle1sd": [("CE", calls.min()), ("PE", puts.max())] if len(calls) and len(puts) else [],
                "straddle_rich": [("CE", K), ("PE", K)] if s1 < 0 else []}
        for variant, lg in legs.items():
            if not lg:
                notes.append({**ctx, "action": f"{variant}: skipped ({'not rich' if variant == 'straddle_rich' else 'no strikes'})"}); continue
            for opt, k in lg:
                px = float(piv.loc[k, opt])
                rows.append({"variant": variant, "symbol": sym, "entry_date": day, "expiry": E, "strike": k, "opt": opt,
                             "qty": -lot, "entry_mark": px, "slip": float(lib.slippage(px)) * lot,
                             "fees": float(lib.fees(px, -lot)), "status": "open"})
            notes.append({**ctx, "action": f"{variant}: entered {lg}"})
    PAPER.mkdir(parents=True, exist_ok=True)
    if rows:
        old = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(LEDGER, index=False)
    old = pd.read_csv(DECISIONS) if DECISIONS.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(notes)], ignore_index=True).to_csv(DECISIONS, index=False)
    print(pd.DataFrame(notes).to_string())


def settle(day):
    if not LEDGER.exists():
        return
    L = pd.read_csv(LEDGER, parse_dates=["entry_date", "expiry"])
    for i, r in L[(L.status == "open") & (L.expiry.dt.date <= day)].iterrows():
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
    c = L[L.status == "closed"]
    trades = c.groupby(["variant", "symbol", "expiry"]).pnl.sum().reset_index()
    lines = [f"# Forward paper test (P1) — updated {dt.datetime.now():%Y-%m-%d %H:%M}",
             "Pre-registered: evaluate after 26 weeks; pass if pooled mean net P&L > 0 with t > 1.5. Paper only.", ""]
    for key, g in list(trades.groupby("variant")) + [("POOLED", trades)]:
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
        LEDGER, DECISIONS, START = PAPER / "ledger.csv", PAPER / "decisions.csv", pd.Timestamp("2000-01-01")
    cmd = args[0]
    day = dt.date.fromisoformat(args[1]) if len(args) > 1 else dt.date.today()
    {"enter": lambda: enter(day) if pd.Timestamp(day) >= START else print("before START"),
     "settle": lambda: settle(day), "report": report}[cmd]()
