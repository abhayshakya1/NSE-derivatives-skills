"""Risk report for NSE/BSE indices and NSE stocks from daily candles (read-only Upstox client): last close, 1-year
return, max drawdown, realised volatility over a year and a month, and, when the day's Upstox token is in .env,
the at-the-money implied volatility of the nearest expiry and its gap to the last month's realised volatility.
  python nse_report.py NIFTY BANKNIFTY RELIANCE [--years 1]
  python nse_report.py demo        # offline self-check"""
import argparse
import datetime as dt
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))
try:
    import numpy as np
    import nse_alerts
    import upstox
except ImportError as e:
    sys.exit(f"{e}: install the requirements first: pip install -r requirements.txt (repository root)")


def stats(close):
    """Daily closes -> return, max drawdown, annualised realised volatility (year and last 21 sessions)."""
    c = np.asarray(close, float)
    lr = np.diff(np.log(c))
    return {"last": c[-1], "ret": c[-1] / c[0] - 1, "max_dd": float((c / np.maximum.accumulate(c)).min() - 1),
            "vol": float(lr.std(ddof=1) * math.sqrt(252)), "vol1m": float(lr[-21:].std(ddof=1) * math.sqrt(252)),
            "days": len(c), "jump": float(np.abs(lr).max())}


def keys_for(symbols):
    """Indices from nse_alerts.INDEX; NSE stocks from one download of the instrument master."""
    out, stocks = {}, []
    for s in (x.upper() for x in symbols):
        out[s] = nse_alerts.INDEX.get(s) or (s if "|" in s else None)
        if out[s] is None:
            stocks.append(s)
    if stocks:
        import paper
        eq = paper.instruments("NSE")
        eq = eq[eq.segment == "NSE_EQ"].set_index("trading_symbol").instrument_key
        for s in stocks:
            if s not in eq.index:
                sys.exit(f"unknown symbol {s} (NSE trading symbol, or an index: {', '.join(nse_alerts.INDEX)})")
            out[s] = eq[s]
    return out


def atm_iv(key):
    """(ATM implied vol as a fraction, expiry) for the nearest expiry, or None (no token, no options, API error)."""
    if not upstox._token():
        return None
    try:
        today = str(dt.date.today())
        exps = sorted({x["expiry"] for x in upstox.get("/v2/option/contract", auth=True, instrument_key=key)
                       if x.get("expiry", "") > today})  # same-day expiries price only hours: noisy IV
        if not exps:
            return None
        rows = upstox.get("/v2/option/chain", auth=True, instrument_key=key, expiry_date=exps[0])
        spot = rows[0]["underlying_spot_price"]
        s = min(rows, key=lambda r: abs(r["strike_price"] - spot))
        ivs = [((s.get(leg) or {}).get("option_greeks") or {}).get("iv") for leg in ("call_options", "put_options")]
        ivs = [v for v in ivs if v]
        if not ivs:
            return None
        iv = sum(ivs) / len(ivs)
        return (iv / 100 if iv > 3 else iv), exps[0]
    except Exception:
        return None


def report(symbols, years=1):
    to = dt.date.today()
    fr = to - dt.timedelta(days=int(365 * years) + 7)
    rows, last_day = [], None
    for sym, key in keys_for(symbols).items():
        df = upstox.candles(key, "days", 1, str(to), str(fr))
        if len(df) < 30:
            print(f"{sym}: only {len(df)} daily candles, skipped")
            continue
        last_day = max(last_day or df.ts.max(), df.ts.max())
        rows.append((sym, stats(df.close), atm_iv(key)))
    if not rows:
        return
    any_iv = any(r[2] for r in rows)
    print(f"nse report · daily closes to {last_day:%d-%b-%Y} · {years:g} year{'s' if years != 1 else ''}\n")
    head = f"{'TICKER':<12}{'LAST':>12}{'RETURN':>9}{'MAX DD':>9}{'VOL':>8}{'VOL 1M':>8}"
    print(head + (f"{'ATM IV':>8}{'IV-RV':>8}" if any_iv else ""))
    for sym, s, iv in rows:
        line = f"{sym:<12}{s['last']:>12,.2f}{s['ret']:>+9.1%}{s['max_dd']:>9.1%}{s['vol']:>8.1%}{s['vol1m']:>8.1%}"
        if any_iv:
            line += f"{iv[0]:>8.1%}{(iv[0] - s['vol1m']) * 100:>+8.1f}" if iv else f"{'—':>8}{'—':>8}"
        print(line)
    for sym, s, _ in rows:
        if s["jump"] > 0.3:
            print(f"\nnote: {sym} has a one-day move of {math.expm1(s['jump']):.0%}; if that is a split or bonus, "
                  "the candles are not adjusted and its numbers are distorted")
    print("\nVOL = annualised standard deviation of daily log returns; MAX DD = worst fall from a previous high.")
    if any_iv:
        print("ATM IV = nearest expiry after today, strike closest to spot, average of call and put; IV-RV in "
              "volatility points against VOL 1M.")
    else:
        print("Add the day's Upstox access token to .env for the implied-volatility columns.")
    print("Past data only. Not a forecast and not investment advice.")


def demo():
    s = stats([100, 110, 120, 90, 99, 110])
    assert abs(s["ret"] - 0.10) < 1e-12 and abs(s["max_dd"] + 0.25) < 1e-12, s  # 120 -> 90 is -25%
    flat = stats(100 * np.exp(0.001 * np.arange(60)))  # constant daily return: no volatility
    assert flat["vol"] < 1e-9 and flat["vol1m"] < 1e-9 and flat["days"] == 60
    rng = np.random.default_rng(3)
    noisy = stats(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(500))))
    assert 0.13 < noisy["vol"] < 0.19, noisy  # 1% a day is about 16% a year
    assert keys_for(["nifty", "SENSEX"]) == {"NIFTY": "NSE_INDEX|Nifty 50", "SENSEX": "BSE_INDEX|SENSEX"}
    print("demo ok")


def main():
    if sys.argv[1:] == ["demo"]:
        return demo()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("symbols", nargs="+", help="indices (NIFTY, BANKNIFTY, SENSEX, VIX, ...) or NSE trading symbols")
    p.add_argument("--years", type=float, default=1.0)
    o = p.parse_args()
    report(o.symbols, o.years)


if __name__ == "__main__":
    main()
