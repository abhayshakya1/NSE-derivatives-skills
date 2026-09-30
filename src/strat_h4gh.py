"""H4g late-cycle short (n=3 -> expiry) and H4h early-cycle long (n=5 -> n=3), registered it22 from F25."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb
from strat_h4c_ironfly import CAPITAL

ses = bt.sessions()


def with_n(sym):
    s = sb.atm_straddles(sym)
    s["n"] = [int(((ses > d) & (ses <= e)).sum()) for d, e in zip(s.date, s.expiry)]
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @sym")[["date", "expiry", "atm_iv", "F", "tau"]]
    return s.merge(atm, on=["date", "expiry"], how="left")


def report(res, label):
    yrs = res["by_year"]
    print(f"   {label:32s} trades {res.get('n_trades', 0):4d} | Sharpe {res['sharpe']:5.2f} | ann {res['ann_ret']:6.1%} | maxDD {res['max_dd']:6.1%}"
          f" | worst day {res['worst_day']:6.1%} | yrs+ {sum(v > 0 for v in yrs.values())}/{len(yrs)} | DSR {res['dsr']:.2f}")


if __name__ == "__main__":
    fo = bt.fo()
    for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
        s = with_n(sym)
        print(f"\n{sym}")
        g = s[(s.n == 3) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        res, _, _ = bt.run(sb.legs_for(g[["date", "expiry", "strike"]], g.expiry.values, -1, lib.LOT[sym], sym),
                           f"H4g_short_straddle_n3_{sym}", CAPITAL, notes="short ATM straddle 3 sessions before expiry -> settlement")
        report(res, "H4g short straddle n=3 -> expiry")
        ch = fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.contracts > 0)][["date", "expiry", "strike", "opt"]]
        rows = []
        for i, r in g.dropna(subset=["atm_iv"]).iterrows():
            w = r.atm_iv * np.sqrt(r.tau) * r.F
            c = ch[(ch.date == r.date) & (ch.expiry == r.expiry)]
            kc, kp = c[(c.opt == "CE") & (c.strike >= r.F + w)].strike, c[(c.opt == "PE") & (c.strike <= r.F - w)].strike
            if len(kc) and len(kp):
                rows += [{"tid": i, "symbol": sym, "expiry": r.expiry, "strike": k, "opt": o, "qty": -lib.LOT[sym],
                          "entry": r.date, "exit": r.expiry} for o, k in (("CE", kc.min()), ("PE", kp.max()))]
        res, _, _ = bt.run(pd.DataFrame(rows), f"H4g_short_strangle1sd_n3_{sym}", CAPITAL, notes="short 1-sigma strangle n=3 -> settlement")
        report(res, "H4g short 1σ strangle n=3 -> expiry")
        if sym in ("NIFTY", "BANKNIFTY"):
            h = s[(s.n == 5)].copy()
            nxt2 = pd.Series(ses[2:], index=ses[:-2])
            h["exit"] = h.date.map(nxt2)
            h = h[(h.exit < lib.HOLDOUT) & (h.exit < h.expiry)].reset_index(drop=True)
            res, _, _ = bt.run(sb.legs_for(h[["date", "expiry", "strike"]], h.exit.values, 1, lib.LOT[sym], sym),
                               f"H4h_long_straddle_n5to3_{sym}", CAPITAL, notes="long ATM straddle first two sessions of the cycle")
            report(res, "H4h long straddle n=5 -> n=3")
