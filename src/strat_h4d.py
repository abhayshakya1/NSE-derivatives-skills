"""H4d (registered it9): strengthen the expiry-session short in-sample.
(a) E-1 short ATM straddle only when s1 = log(HAR h=1 forecast / (ATM IV^2 * tau)) < 0 (implied rich vs forecast);
(b) naked short strangle at +-1.0 and +-1.5 session-sigma. Close E-1 -> expiry settlement, 1 lot, 2016-2024."""
import numpy as np, pandas as pd
import bt, lib, har, strat_baselines as sb
from strat_h4c_ironfly import last_sessions, report, CAPITAL

if __name__ == "__main__":
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet")
    fo = bt.fo()
    for symbol in ("NIFTY", "BANKNIFTY"):
        s = last_sessions(symbol)
        s = s.merge(atm.loc[atm.symbol == symbol, ["date", "expiry", "tau"]], on=["date", "expiry"])
        f1 = har.forecast(symbol, 1).fcst
        s["s1"] = np.log(f1.reindex(s.date).to_numpy() / (s.atm_iv ** 2 * s.tau))
        rich = s[s.s1 < 0].reset_index(drop=True)
        print(f"{symbol}: {len(s)} expiry sessions, {len(rich)} rich (s1<0), median s1 {s.s1.median():.2f}")
        legs = sb.legs_for(rich[["date", "expiry", "strike"]], rich.expiry.values, -1, lib.LOT[symbol], symbol)
        res, daily, trades = bt.run(legs, f"H4d_rich_shortstraddle_{symbol}", CAPITAL, notes="E-1 short ATM straddle iff s1<0")
        ey = pd.Series(rich.date.dt.year.values, index=range(len(rich))).reindex(trades.index)
        report(f"{symbol} rich-only short straddle ({len(trades)} tr)", res, daily, trades, ey)
        ch = fo[(fo.symbol == symbol) & (fo.inst == "OPT") & (fo.contracts > 0)][["date", "expiry", "strike", "opt"]]
        for m in (1.0, 1.5):
            rows = []
            for i, r in s.iterrows():
                w = m * r.atm_iv * np.sqrt(r.tau) * r.F
                c = ch[(ch.date == r.date) & (ch.expiry == r.expiry)]
                kc, kp = c[(c.opt == "CE") & (c.strike >= r.F + w)].strike, c[(c.opt == "PE") & (c.strike <= r.F - w)].strike
                if kc.empty or kp.empty:
                    continue
                for opt, k in (("CE", kc.min()), ("PE", kp.max())):
                    rows.append({"tid": i, "symbol": symbol, "expiry": r.expiry, "strike": k, "opt": opt,
                                 "qty": -lib.LOT[symbol], "entry": r.date, "exit": r.expiry})
            res, daily, trades = bt.run(pd.DataFrame(rows), f"H4d_strangle_{m}sd_{symbol}", CAPITAL,
                                        notes=f"E-1 naked short strangle at +-{m} session-sigma")
            ey = pd.Series(s.date.dt.year.values, index=s.index).reindex(trades.index)
            report(f"{symbol} short strangle {m}sd ({len(trades)} tr)", res, daily, trades, ey)
