"""Engine sanity baselines (must reproduce the VRP fact F1: long vol loses, short vol wins gross, with fat tails).
  B0: front-expiry ATM straddle, close -> next session close (long and short)
  B1: ATM straddle opened the session after each expiry, held to the next expiry (long and short)
1 lot, current lot size, capital Rs 5 lakh, 2016-01-01 .. 2024-12-31 (holdout untouched)."""
import sys
import pandas as pd
import bt, lib

CAPITAL, START, END = 5e5, "2016-01-01", "2024-12-31"


def atm_straddles(symbol):
    """Per session: front expiry (> today) and the traded strike nearest the parity forward."""
    fo = bt.fo()
    f = fo[(fo.symbol == symbol) & (fo.inst == "OPT") & (fo.date >= START) & (fo.date <= END) & (fo.expiry > fo.date)]
    f = f[f.expiry == f.groupby("date").expiry.transform("min")]
    both = f[f.contracts > 0].pivot_table(index=["date", "expiry", "strike"], columns="opt", values="close").dropna().reset_index()
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @symbol")[["date", "expiry", "F"]]
    both = both.merge(atm, on=["date", "expiry"])
    return both.loc[(both.strike - both.F).abs().groupby(both.date).idxmin(), ["date", "expiry", "strike"]].reset_index(drop=True)


def legs_for(s, exits, side, lot, symbol):
    s = s.assign(tid=range(len(s)), exit=exits, symbol=symbol)
    return pd.concat([s.assign(opt=o) for o in ("CE", "PE")]).assign(qty=side * lot).rename(columns={"date": "entry"})


if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "NIFTY"
    lot = lib.LOT[symbol]
    s = atm_straddles(symbol)
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    b0 = s[s.date.isin(nxt.index)]
    b1 = s[s.expiry != s.expiry.shift()]  # first session of each new front expiry
    for name, sub, exits in [("B0", b0, b0.date.map(nxt)), ("B1", b1, b1.expiry)]:
        keep = (exits < lib.HOLDOUT).values
        sub, exits = sub[keep], exits[keep]
        gross = {}
        for side, tag in ((1, "long"), (-1, "short")):
            res, daily, trades = bt.run(legs_for(sub, exits.values, side, lot, symbol), f"{name}_{tag}_straddle_{symbol}", CAPITAL,
                                        notes=f"1 lot {symbol} front ATM straddle {tag}")
            bt.show(res); gross[tag] = res["gross_pnl"]
        assert abs(gross["long"] + gross["short"]) < 1e-6 * max(1, abs(gross["long"])), gross  # mirror symmetry
