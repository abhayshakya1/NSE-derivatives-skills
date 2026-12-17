"""Round-trip cost of an NSE/BSE F&O trade with the repository's cost model (src/lib.py).
  python roundtrip.py --buy 150 --sell 165 --qty 65 [--lots 2] [--fut]
  python roundtrip.py demo        # self-check"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))
import lib  # noqa: E402


def roundtrip(buy, sell, qty, fut=False):
    """Buy qty units at `buy`, sell them at `sell`. Rupees; slippage only for options (quoted spread model)."""
    inst = "FUT" if fut else "OPT"
    fb, fs = float(lib.fees(buy, qty, inst)), float(lib.fees(sell, -qty, inst))
    slip = 0.0 if fut else float((lib.slippage(buy) + lib.slippage(sell)) * qty)
    gross = (sell - buy) * qty
    return {"gross": gross, "charges_buy": fb, "charges_sell": fs, "slippage": slip,
            "net": gross - fb - fs - slip, "breakeven_per_unit": (fb + fs + slip) / qty}


def demo():
    r = roundtrip(100, 110, 65)
    assert round(r["charges_buy"] + r["charges_sell"], 2) == 63.86, r  # lib.py's own self-check figure
    assert r["net"] < r["gross"] and r["breakeven_per_unit"] > 1.0, r
    f = roundtrip(25000, 25100, 65, fut=True)
    assert f["slippage"] == 0 and 0 < f["charges_buy"] + f["charges_sell"] < 1000, f
    print("demo ok")


def main():
    if sys.argv[1:] == ["demo"]:
        return demo()
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--buy", type=float, required=True, help="buy price per unit")
    a.add_argument("--sell", type=float, required=True, help="sell price per unit")
    a.add_argument("--qty", type=int, required=True, help="units per lot (NIFTY 65, BANKNIFTY 30, ...)")
    a.add_argument("--lots", type=int, default=1)
    a.add_argument("--fut", action="store_true", help="futures instead of options")
    o = a.parse_args()
    r = roundtrip(o.buy, o.sell, o.qty * o.lots, o.fut)
    for k, v in r.items():
        print(f"{k:>20}  ₹{v:,.2f}")


if __name__ == "__main__":
    main()
