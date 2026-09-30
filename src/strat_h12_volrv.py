"""H12: BANKNIFTY/NIFTY implied-vol ratio mean reversion, vega-matched straddle pair (registered it27)."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4c_ironfly import CAPITAL

HOLD, MIN_LEFT, ZIN = 5, 7, 1.0


def straddle_pick(sym, dates):
    """For each date: expiry = nearest with >= MIN_LEFT sessions left; ATM strike nearest the parity forward (both legs traded)."""
    ses = bt.sessions()
    fo = bt.fo()
    f = fo[(fo.symbol == sym) & (fo.inst == "OPT") & fo.date.isin(dates) & (fo.contracts > 0)]
    both = f.pivot_table(index=["date", "expiry", "strike"], columns="opt", values="close").dropna().reset_index()
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @sym")[["date", "expiry", "F", "atm_iv", "tau"]]
    both = both.merge(atm, on=["date", "expiry"])
    both["left"] = [int(((ses > d) & (ses <= e)).sum()) for d, e in zip(both.date, both.expiry)]
    both = both[both.left >= MIN_LEFT]
    both = both[both.expiry == both.groupby("date").expiry.transform("min")]
    pick = both.loc[(both.strike - both.F).abs().groupby(both.date).idxmin()].set_index("date")
    pick["vega"] = 2 * lib.greeks(pick.F, pick.strike, pick.tau, pick.atm_iv, True)[2] / 100  # ₹ per vol point per unit
    return pick


def run_h12(zin=ZIN, hold=HOLD, name="H12_volratio_rv_pair", log=True, lag=0):
    """Returns (res, daily, trades, E) where E has one row per trade with its side (+1 = short BANKNIFTY)."""
    ses = bt.sessions()
    ivd = pd.read_parquet(lib.ROOT / "data/processed/iv_daily.parquet").pivot_table(index="date", columns="symbol", values="iv_1w")
    r = np.log(ivd.BANKNIFTY / ivd.NIFTY).dropna()
    z = (r - r.rolling(60, min_periods=40).mean()) / r.rolling(60, min_periods=40).std()
    z = z.shift(lag)  # lag=1: decide at close t using the surface of t-1 (what a live trader has before the EOD build)
    z = z[(z.index >= "2016-06-01") & (z.index < lib.HOLDOUT)].dropna()
    exit_of = pd.Series(ses[hold:], index=ses[:-hold])
    entries, busy_until = [], pd.Timestamp("1900-01-01")
    for d, zz in z.items():
        if d > busy_until and abs(zz) > zin and d in exit_of.index and exit_of[d] < lib.HOLDOUT:
            entries.append((d, np.sign(zz))); busy_until = exit_of[d]
    E = pd.DataFrame(entries, columns=["date", "side"])
    pb, pn = straddle_pick("BANKNIFTY", E.date), straddle_pick("NIFTY", E.date)
    E = E[E.date.isin(pb.index) & E.date.isin(pn.index)].reset_index(drop=True)
    legs = []
    for i, row in E.iterrows():
        b, n = pb.loc[row.date], pn.loc[row.date]
        qb = -row.side * lib.LOT["BANKNIFTY"]                      # z>0: BANKNIFTY vol rich -> short BANKNIFTY
        qn = row.side * lib.LOT["BANKNIFTY"] * b.vega / n.vega     # vega-matched NIFTY leg (fractional units)
        for sym, x, q in (("BANKNIFTY", b, qb), ("NIFTY", n, qn)):
            legs += [{"tid": i, "symbol": sym, "expiry": x.expiry, "strike": x.strike, "opt": opt, "qty": q,
                      "entry": row.date, "exit": exit_of[row.date]} for opt in ("CE", "PE")]
    res, daily, trades = bt.run(pd.DataFrame(legs), name, CAPITAL, log=log,
                                notes=f"BN/N IV-ratio |z|>{zin} mean reversion, vega matched, hold {hold}")
    return res, daily, trades, E


if __name__ == "__main__":
    res, daily, trades, E = run_h12()
    yrs = res["by_year"]
    print(f"H12 pair: {len(E)} trades | Sharpe {res['sharpe']:.2f} | ann {res['ann_ret']:.1%} | yrs+ {sum(v > 0 for v in yrs.values())}/{len(yrs)}")
