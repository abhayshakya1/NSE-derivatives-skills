"""D1: replicate the expiry-session short (F16-F18) on SENSEX weeklies 2023-05-15 .. 2024-12-31 (registered it11)."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb
from strat_h4c_ironfly import last_sessions, report, CAPITAL

SYM = "SENSEX"
if __name__ == "__main__":
    s = last_sessions(SYM)
    s = s[s.date >= "2023-05-15"].reset_index(drop=True)
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @SYM")[["date", "expiry", "tau"]]
    s = s.merge(atm, on=["date", "expiry"])
    print(f"{SYM}: {len(s)} expiry sessions {s.date.min().date()} .. {s.expiry.max().date()}; expiry weekdays",
          s.expiry.dt.day_name().value_counts().to_dict())
    legs = sb.legs_for(s[["date", "expiry", "strike"]], s.expiry.values, -1, lib.LOT[SYM], SYM)
    res, daily, trades = bt.run(legs, "D1_shortstraddle_SENSEX", CAPITAL, notes="E-1 short ATM straddle, SENSEX replication")
    ey = pd.Series(s.date.dt.year.values, index=range(len(s))).reindex(trades.index)
    report(f"{SYM} short straddle ({len(trades)} tr, mean/trade {trades.mean():,.0f})", res, daily, trades, ey)
    fo = bt.fo()
    ch = fo[(fo.symbol == SYM) & (fo.inst == "OPT") & (fo.contracts > 0)][["date", "expiry", "strike", "opt"]]
    rows = []
    for i, r in s.iterrows():
        w = 1.0 * r.atm_iv * np.sqrt(r.tau) * r.F
        c = ch[(ch.date == r.date) & (ch.expiry == r.expiry)]
        kc, kp = c[(c.opt == "CE") & (c.strike >= r.F + w)].strike, c[(c.opt == "PE") & (c.strike <= r.F - w)].strike
        if kc.empty or kp.empty:
            continue
        for opt, k in (("CE", kc.min()), ("PE", kp.max())):
            rows.append({"tid": i, "symbol": SYM, "expiry": r.expiry, "strike": k, "opt": opt, "qty": -lib.LOT[SYM],
                         "entry": r.date, "exit": r.expiry})
    res, daily, trades = bt.run(pd.DataFrame(rows), "D1_strangle_1sd_SENSEX", CAPITAL, notes="E-1 short strangle 1 sigma, SENSEX replication")
    ey = pd.Series(s.date.dt.year.values, index=s.index).reindex(trades.index)
    report(f"{SYM} short strangle 1sd ({len(trades)} tr, mean/trade {trades.mean():,.0f})", res, daily, trades, ey)
