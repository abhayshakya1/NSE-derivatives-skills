"""Round-trip cost of an NSE/BSE F&O trade with the repository's cost model (src/lib.py).
  python roundtrip.py NIFTY 150 165              # one lot: symbol, buy price, sell price
  python roundtrip.py BANKNIFTY 400 380 2        # two lots
  python roundtrip.py NIFTY 25000 25100 1 fut    # futures
  python roundtrip.py --buy 150 --sell 165 --qty 65 [--lots 2] [--fut]   # any contract, units given
  python roundtrip.py demo                       # self-check"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))
try:
    import lib  # noqa: E402
except ImportError as e:  # numpy/pandas/scipy missing
    sys.exit(f"{e}: install the requirements first: pip install -r requirements.txt (repository root)")

PARTS = [("brokerage", "brokerage"), ("exchange", "exchange charges"), ("sebi", "SEBI fee"), ("stt", "STT"),
         ("stamp", "stamp duty"), ("gst", "GST")]


def roundtrip(buy, sell, qty, fut=False):
    """Buy qty units at `buy`, sell them at `sell`. Rupees; slippage only for options (quoted spread model)."""
    inst = "FUT" if fut else "OPT"
    pb, ps = lib.fee_parts(buy, qty, inst), lib.fee_parts(sell, -qty, inst)
    fb, fs = float(sum(pb.values())), float(sum(ps.values()))
    slip = 0.0 if fut else float((lib.slippage(buy) + lib.slippage(sell)) * qty)
    gross = (sell - buy) * qty
    return {"gross": gross, "charges_buy": fb, "charges_sell": fs, "slippage": slip, "net": gross - fb - fs - slip,
            "breakeven_per_unit": (fb + fs + slip) / qty,
            "parts": {k: (float(pb[k]), float(ps[k])) for k, _ in PARTS}}


def show(sym, buy, sell, qty, lots, fut):
    r = roundtrip(buy, sell, qty * lots, fut)
    kind = "futures" if fut else "option"
    print(f"{sym} {kind} · {lots} lot{'s' if lots > 1 else ''} × {qty} units · buy ₹{buy:,.2f} → sell ₹{sell:,.2f}\n")
    print(f"{'':<18}{'buy order':>12}{'sell order':>12}{'total':>12}")
    for k, label in PARTS:
        b, s = r["parts"][k]
        print(f"{label:<18}{b:>12,.2f}{s:>12,.2f}{b + s:>12,.2f}")
    print(f"{'charges':<18}{r['charges_buy']:>12,.2f}{r['charges_sell']:>12,.2f}{r['charges_buy'] + r['charges_sell']:>12,.2f}")
    if not fut:
        print(f"{'slippage (est.)':<42}{r['slippage']:>12,.2f}")
    print(f"{'gross P&L':<42}{r['gross']:>12,.2f}")
    print(f"{'net P&L':<42}{r['net']:>12,.2f}")
    be = r["breakeven_per_unit"]
    print(f"\nbreak-even move: ₹{be:,.2f} per unit, {be / buy:.2%} of the buy price")


def demo():
    r = roundtrip(100, 110, 65)
    assert round(r["charges_buy"] + r["charges_sell"], 2) == 63.86, r  # lib.py's own self-check figure
    assert r["net"] < r["gross"] and r["breakeven_per_unit"] > 1.0, r
    assert abs(sum(b + s for b, s in r["parts"].values()) - (r["charges_buy"] + r["charges_sell"])) < 1e-9
    assert r["parts"]["stt"][0] == 0 and r["parts"]["stt"][1] > 0 and r["parts"]["stamp"][1] == 0  # STT on sells only
    f = roundtrip(25000, 25100, 65, fut=True)
    assert f["slippage"] == 0 and 0 < f["charges_buy"] + f["charges_sell"] < 1000, f
    assert parse(["NIFTY", "150", "165"])[1:] == (150.0, 165.0, lib.LOT["NIFTY"], 1, False)
    assert parse(["banknifty", "400", "380", "2", "fut"])[1:] == (400.0, 380.0, lib.LOT["BANKNIFTY"], 2, True)
    print("demo ok")


def parse(argv):
    """SYMBOL BUY SELL [LOTS] [fut]  ->  (symbol, buy, sell, units per lot, lots, futures?)"""
    fut = any(a.lower() in ("fut", "--fut", "futures") for a in argv)
    a = [x for x in argv if x.lower() not in ("fut", "--fut", "futures")]
    sym = a[0].upper()
    if sym not in lib.LOT:
        sys.exit(f"no lot size known for {sym}: pass units, e.g. --buy 150 --sell 165 --qty 500 (indices: {', '.join(lib.LOT)})")
    lots = int(a[3]) if len(a) > 3 else 1
    return sym, float(a[1]), float(a[2]), lib.LOT[sym], lots, fut


def main():
    argv = sys.argv[1:]
    if argv == ["demo"]:
        return demo()
    if argv and not argv[0].startswith("-"):
        return show(*parse(argv))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--buy", type=float, required=True, help="buy price per unit")
    p.add_argument("--sell", type=float, required=True, help="sell price per unit")
    p.add_argument("--qty", type=int, required=True, help="units per lot (NIFTY 65, BANKNIFTY 30, ...)")
    p.add_argument("--lots", type=int, default=1)
    p.add_argument("--fut", action="store_true", help="futures instead of options")
    o = p.parse_args(argv)
    show("contract", o.buy, o.sell, o.qty, o.lots, o.fut)


if __name__ == "__main__":
    main()
