"""H14: term-structure (next vs front expiry ATM IV) mean reversion via vega-matched straddle calendars (registered it30)."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4c_ironfly import CAPITAL

ZIN, MAXHOLD = 1.5, 3


def run(sym, log=True):
    ses = bt.sessions()
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @sym")
    atm = atm[(atm.date >= "2016-01-01") & (atm.date < lib.HOLDOUT) & (atm.expiry > atm.date)].dropna(subset=["atm_iv"])
    atm = atm.sort_values(["date", "expiry"])
    atm["rank"] = atm.groupby("date").cumcount()
    fr, bk = atm[atm["rank"] == 0].set_index("date"), atm[atm["rank"] == 1].set_index("date")
    slope = (bk.atm_iv - fr.atm_iv).dropna()
    z = ((slope - slope.rolling(60, min_periods=40).mean()) / slope.rolling(60, min_periods=40).std()).shift(1)
    fo = bt.fo()
    f = fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.contracts > 0)]
    both = f.pivot_table(index=["date", "expiry", "strike"], columns="opt", values="close").dropna().reset_index()
    lot, legs, busy, n = lib.LOT[sym], [], pd.Timestamp("1900-01-01"), 0
    for d, zz in z.dropna().items():
        if d <= busy or abs(zz) <= ZIN or d not in fr.index or d not in bk.index:
            continue
        Ef, Eb = fr.loc[d, "expiry"], bk.loc[d, "expiry"]
        left_f = int(((ses > d) & (ses <= Ef)).sum())
        hold = min(MAXHOLD, left_f - 1)
        if hold < 1:
            continue
        x = ses[ses.searchsorted(d) + hold]
        if x >= lib.HOLDOUT:
            continue
        pick = {}
        for E, row in ((Ef, fr.loc[d]), (Eb, bk.loc[d])):
            c = both[(both.date == d) & (both.expiry == E)]
            if c.empty:
                break
            k = float(c.loc[(c.strike - row.F).abs().idxmin(), "strike"])
            vega = 2 * float(lib.greeks(row.F, k, row.tau, row.atm_iv, True)[2])
            pick[E] = (k, vega)
        if len(pick) < 2:
            continue
        side = -1 if zz > 0 else 1        # z>0: back expiry rich -> short back, long front
        qb = side * lot
        qf = -side * lot * pick[Eb][1] / pick[Ef][1]
        for E, q in ((Eb, qb), (Ef, qf)):
            legs += [{"tid": n, "symbol": sym, "expiry": E, "strike": pick[E][0], "opt": o, "qty": q, "entry": d, "exit": x} for o in ("CE", "PE")]
        busy, n = x, n + 1
    return bt.run(pd.DataFrame(legs), f"H14_calendar_mr_{sym}", CAPITAL, log=log, notes="next-front ATM IV slope |z|>1.5 lagged, vega-matched, <=3d"), n


if __name__ == "__main__":
    for sym in ("NIFTY", "BANKNIFTY"):
        (res, daily, trades), n = run(sym)
        yrs = res["by_year"]
        print(f"{sym}: {n} trades | Sharpe {res['sharpe']:.2f} | ann {res['ann_ret']:.1%} | maxDD {res['max_dd']:.1%} | worst day {res['worst_day']:.1%}"
              f" | yrs+ {sum(v > 0 for v in yrs.values())}/{len(yrs)} | cost share {res['cost_share']:.2f} | DSR {res['dsr']:.2f}\n   {yrs}")
