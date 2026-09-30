"""H13: 25-delta risk-reversal (skew) mean reversion, delta-hedged at entry with futures (registered it30)."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4c_ironfly import CAPITAL

HOLD, MIN_LEFT, ZIN = 5, 7, 1.5


def run(sym, log=True):
    ses = bt.sessions()
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @sym")
    atm = atm[(atm.date >= "2016-01-01") & (atm.date < lib.HOLDOUT)].copy()
    atm["left"] = [int(((ses > d) & (ses <= e)).sum()) for d, e in zip(atm.date, atm.expiry)]
    a = atm[atm.left >= MIN_LEFT]
    a = a[a.expiry == a.groupby("date").expiry.transform("min")].set_index("date").sort_index()
    rr = a.rr25.dropna()
    z = ((rr - rr.rolling(60, min_periods=40).mean()) / rr.rolling(60, min_periods=40).std()).shift(1)  # lagged
    exit_of = pd.Series(ses[HOLD:], index=ses[:-HOLD])
    surf = bt.surface().query("symbol == @sym").set_index(["date", "expiry"]).sort_index()
    fo = bt.fo()
    traded = set(map(tuple, fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.contracts > 0)][["date", "expiry", "strike", "opt"]]
                     .astype({"strike": float}).itertuples(index=False)))
    futs = np.sort(fo[(fo.symbol == sym) & (fo.inst == "FUT")].expiry.unique())
    lot, legs, busy, n = lib.LOT[sym], [], pd.Timestamp("1900-01-01"), 0
    for d, zz in z.dropna().items():
        if d <= busy or abs(zz) <= ZIN or d not in exit_of.index or exit_of[d] >= lib.HOLDOUT:
            continue
        E = a.loc[d, "expiry"]
        if (d, E) not in surf.index:
            continue
        sm = surf.loc[(d, E)]
        c = sm.iloc[(sm.call_delta - 0.25).abs().argsort()]
        p = sm.iloc[(sm.call_delta - 0.75).abs().argsort()]
        cands_c = [(r.strike, r.call_delta) for r in c.reset_index().itertuples() if (d, E, float(r.strike), "CE") in traded][:1]
        cands_p = [(r.strike, r.call_delta) for r in p.reset_index().itertuples() if (d, E, float(r.strike), "PE") in traded][:1]
        if not cands_c or not cands_p:
            continue
        (kc, dc), (kp, dcp) = cands_c[0], cands_p[0]
        side = 1 if zz < 0 else -1          # z<0: puts rich -> long RR (buy call, sell put); z>0: short RR
        delta = side * (dc - (dcp - 1.0))   # per unit of the RR position
        fe = futs[futs > np.datetime64(exit_of[d])][0]
        x = exit_of[d]
        legs += [{"tid": n, "symbol": sym, "expiry": E, "strike": float(kc), "opt": "CE", "qty": side * lot, "entry": d, "exit": x},
                 {"tid": n, "symbol": sym, "expiry": E, "strike": float(kp), "opt": "PE", "qty": -side * lot, "entry": d, "exit": x},
                 {"tid": n, "symbol": sym, "expiry": pd.Timestamp(fe), "strike": 0.0, "opt": "FUT", "qty": -delta * lot, "entry": d, "exit": x}]
        busy, n = x, n + 1
    return bt.run(pd.DataFrame(legs), f"H13_skew_mr_{sym}", CAPITAL, log=log, notes="25d RR |z|>1.5 (lagged) mean reversion, delta-hedged at entry, 5d"), n


if __name__ == "__main__":
    for sym in ("NIFTY", "BANKNIFTY"):
        (res, daily, trades), n = run(sym)
        yrs = res["by_year"]
        print(f"{sym}: {n} trades | Sharpe {res['sharpe']:.2f} | ann {res['ann_ret']:.1%} | maxDD {res['max_dd']:.1%} | worst day {res['worst_day']:.1%}"
              f" | yrs+ {sum(v > 0 for v in yrs.values())}/{len(yrs)} | cost share {res['cost_share']:.2f} | DSR {res['dsr']:.2f}\n   {yrs}")
