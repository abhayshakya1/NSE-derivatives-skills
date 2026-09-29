"""H4c: expiry-session premium with defined risk + regime test (design registered in RESEARCH.md, it8/it9).
Iron fly at the close of the session before expiry: short ATM CE+PE, long CE/PE wings at +-1.5 session-sigma,
settled at expiry. Also the naked short straddle (H4) for the regime comparison."""
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
import bt, lib, strat_baselines as sb

CAPITAL, WING = 5e5, 1.5
FAMILY = ("B0_", "B1_", "H1_", "S1b_", "H4_", "H4c_")


def last_sessions(symbol):
    s = sb.atm_straddles(symbol)
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    s = s[(s.date.map(nxt) == s.expiry) & (s.expiry < lib.HOLDOUT)]
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @symbol")[["date", "expiry", "atm_iv", "F"]]
    return s.merge(atm, on=["date", "expiry"]).reset_index(drop=True)


def ironfly_legs(s, symbol):
    fo = bt.fo()
    ch = fo[(fo.symbol == symbol) & (fo.inst == "OPT") & (fo.contracts > 0)][["date", "expiry", "strike", "opt"]]
    rows = []
    for i, r in s.iterrows():
        w = WING * r.atm_iv / np.sqrt(252) * r.F
        c = ch[(ch.date == r.date) & (ch.expiry == r.expiry)]
        calls, puts = c[(c.opt == "CE") & (c.strike >= r.strike + w)].strike, c[(c.opt == "PE") & (c.strike <= r.strike - w)].strike
        if calls.empty or puts.empty:
            continue
        for opt, k, q in (("CE", r.strike, -1), ("PE", r.strike, -1), ("CE", calls.min(), 1), ("PE", puts.max(), 1)):
            rows.append({"tid": i, "symbol": symbol, "expiry": r.expiry, "strike": k, "opt": opt,
                         "qty": q * lib.LOT[symbol], "entry": r.date, "exit": r.expiry})
    return pd.DataFrame(rows)


def report(tag, res, daily, trades, entry_year):
    early, late = trades[entry_year < 2021], trades[entry_year >= 2021]
    t = ttest_ind(late, early, equal_var=False).statistic
    d21 = daily[daily.index >= "2021-01-01"] / CAPITAL
    tr = pd.read_csv(lib.ROOT / "runs/trials.csv")
    n_fam = int(tr[(tr.holdout == False) & tr.name.str.startswith(FAMILY)].shape[0])
    sh21 = lib.sharpe(d21)
    roll = {y: round(lib.sharpe(daily[(daily.index.year >= y - 1) & (daily.index.year <= y)] / CAPITAL), 2) for y in range(2017, 2025)}
    print(f"{tag}: full Sharpe {res['sharpe']:.2f} ann {res['ann_ret']:.1%} maxDD {res['max_dd']:.1%} worst day {res['worst_day']:.1%}"
          f" | 2021-24 Sharpe {sh21:.2f} | per-trade mean 2016-20 {early.mean():,.0f} vs 2021-24 {late.mean():,.0f} (Welch t {t:.2f})"
          f" | family DSR (n={n_fam}) on 2021-24: {lib.deflated_sharpe(d21, n_fam):.2f}")
    print(f"   rolling 2y Sharpe by end-year: {roll}")


if __name__ == "__main__":
    for symbol in ("NIFTY", "BANKNIFTY"):
        s = last_sessions(symbol)
        legs = ironfly_legs(s, symbol)
        res, daily, trades = bt.run(legs, f"H4c_ironfly_{symbol}", CAPITAL, notes=f"iron fly wings {WING} session-sigma, E-1 close -> expiry")
        ey = pd.Series(s.date.dt.year.values, index=s.index).reindex(trades.index)
        report(f"{symbol} iron fly ({trades.size} trades)", res, daily, trades, ey)
        st = sb.legs_for(s[["date", "expiry", "strike"]], s.expiry.values, -1, lib.LOT[symbol], symbol)
        res2, daily2, trades2 = bt.run(st, f"H4c_shortstraddle_ref_{symbol}", CAPITAL, log=False)
        ey2 = pd.Series(s.date.dt.year.values, index=range(len(s))).reindex(trades2.index)
        report(f"{symbol} naked short straddle (reference, not logged)", res2, daily2, trades2, ey2)
