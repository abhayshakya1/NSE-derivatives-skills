"""CH1: the owner's ₹1 lakh option-buying paper challenge, 16-Dec-2026 12:41:15 -> 15-Jan-2027 close (RESEARCH.md queue,
registered 64965ad before any challenge trade). PAPER ONLY: it reads the forward logger's rows and never talks to the
broker. Book: ₹1,00,000; the R3 primary rows of runs/ob1/fwd_trades.csv from 17-Dec, bought at the 10:30 ask and sold
at the 15:15 bid with lib.fees on both orders (the logger's own pnl). Limits: premium <= ₹30,000 a trade, <= ₹60,000
open at once, <= 3 entries a day; the book stops after a session that closes below ₹75,000.
  python ch1.py        -> runs/ch1/ledger.csv and nav.csv; prints the book
  python ch1.py demo   -> self-check"""
import sys

import numpy as np
import pandas as pd

import lib

CAPITAL, START, END = 100_000.0, "2026-12-17", "2027-01-15"
MAX_PREM, MAX_OPEN, MAX_N, FLOOR = 30_000.0, 60_000.0, 3, 75_000.0
SRC, OUT = lib.ROOT / "runs/ob1/fwd_trades.csv", lib.ROOT / "runs/ch1"


def book(fwd):
    """The logger's rows -> (ledger, nav after every session in the window). Entries in the logger's order."""
    f = fwd[(fwd.day >= START) & (fwd.day <= END) & fwd.primary.astype(str).eq("True")]
    led, nav, cash = [], [], CAPITAL
    for day, g in f.groupby("day", sort=True):
        if nav and nav[-1]["nav"] < FLOOR:
            break  # the book stopped after the previous session
        used, n = 0.0, 0
        for _, r in g[g.side.isin(["CE", "PE"])].iterrows():
            o = r.side.lower()
            ask, bid = r[f"{o}_ask"], r.get(f"{o}_bid", np.nan)
            prem = ask * lib.LOT[r.sym]
            why = ("premium>30k" if prem > MAX_PREM else "open>60k" if used + prem > MAX_OPEN else
                   "cap3" if n >= MAX_N else "no exit quote" if not np.isfinite(r.get("pnl", np.nan)) else "taken")
            if why == "taken":
                used, n, cash = used + prem, n + 1, cash + r.pnl
            led.append(dict(day=day, sym=r.sym, side=r.side, K=r.K, expiry=r.expiry, ts_in=r.ts_in, ask=ask,
                            ts_out=r.get("ts_out"), bid=bid, premium=prem, pnl=r.pnl if why == "taken" else 0.0,
                            charges=float(lib.fees(ask, lib.LOT[r.sym]) + lib.fees(bid, -lib.LOT[r.sym])) if why == "taken" else 0.0,
                            status=why))
        nav.append(dict(day=day, nav=cash, trades=n))
    cols = ["day", "sym", "side", "K", "expiry", "ts_in", "ask", "ts_out", "bid", "premium", "pnl", "charges", "status"]
    return pd.DataFrame(led, columns=cols), pd.DataFrame(nav)  # columns even when no signal has come yet


def main():
    led, nav = book(pd.read_csv(SRC))
    OUT.mkdir(parents=True, exist_ok=True)
    led.to_csv(OUT / "ledger.csv", index=False)
    nav.to_csv(OUT / "nav.csv", index=False)
    if nav.empty:
        return print(f"CH1: no session in the window yet; NAV ₹{CAPITAL:,.0f}")
    t = led[led.status == "taken"]
    print(led.to_string(index=False) if len(led) else "no signals yet")
    print(nav.to_string(index=False))
    print(f"CH1 NAV ₹{nav.nav.iloc[-1]:,.0f} after {len(nav)} sessions: {len(t)} trades, {(t.pnl > 0).sum()} wins, "
          f"P&L ₹{t.pnl.sum():+,.0f}, charges paid ₹{t.charges.sum():,.0f}; flagged rows: {(led.status == 'no exit quote').sum()}")


def demo():
    row = lambda day, sym, side, ask, bid, pnl: dict(day=day, sym=sym, primary=True, side=side, K=1, expiry="x", ts_in="10:30:20",
                                                      ce_ask=ask, pe_ask=ask, ce_bid=bid, pe_bid=bid, ts_out="15:15:00", pnl=pnl)
    f = pd.DataFrame([row("2026-12-16", "NIFTY", "PE", 174.0, 228.0, 3000.0),      # before the challenge: excluded
                      row("2026-12-17", "NIFTY", "CE", 200.0, 150.0, -3400.0),
                      row("2026-12-17", "BANKNIFTY", "PE", 1100.0, 1200.0, 2900.0),  # 33,000 premium > 30k: not taken
                      row("2026-12-18", "NIFTY", None, np.nan, np.nan, np.nan),     # no signal: a NAV row, no trade
                      row("2026-12-21", "NIFTY", "CE", 150.0, np.nan, np.nan)])     # no exit quote: flagged
    led, nav = book(f)
    assert list(nav.day) == ["2026-12-17", "2026-12-18", "2026-12-21"] and nav.nav.tolist() == [96600.0, 96600.0, 96600.0], nav
    assert led.status.tolist() == ["taken", "premium>30k", "no exit quote"], led
    g = pd.DataFrame([row("2026-12-17", "NIFTY", "CE", 200.0, 0.1, -26000.0), row("2026-12-18", "NIFTY", "CE", 200.0, 300, 6000.0)])
    assert book(g)[1].day.tolist() == ["2026-12-17"]  # NAV 74,000 < 75,000: the book stops after that session
    led, nav = book(pd.DataFrame([row("2026-12-17", "NIFTY", None, 176.9, 215.8, np.nan)]))  # day 1 had no signal
    assert led.empty and "status" in led and nav.nav.tolist() == [100000.0], (led, nav)
    print("demo ok")


if __name__ == "__main__":
    demo() if sys.argv[1:] == ["demo"] else main()
