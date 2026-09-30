"""C1: rerun the registered near-miss catalog with the depth-recalibrated slippage (run ONLY after lib.slippage is refit
from runs/depth data). Each rerun is a logged trial with suffix _C1; prints before (original trial) vs after."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb
from strat_h4c_ironfly import last_sessions, CAPITAL
from strat_h4gh import with_n, ses

nxt1 = pd.Series(ses[1:], index=ses[:-1])
nxt2 = pd.Series(ses[2:], index=ses[:-2])


def strangle_legs(g, sym, mult=1.0):
    fo = bt.fo()
    ch = fo[(fo.symbol == sym) & (fo.inst == "OPT") & (fo.contracts > 0)][["date", "expiry", "strike", "opt"]]
    rows = []
    for i, r in g.dropna(subset=["atm_iv"]).iterrows():
        w = mult * r.atm_iv * np.sqrt(r.tau) * r.F
        c = ch[(ch.date == r.date) & (ch.expiry == r.expiry)]
        kc, kp = c[(c.opt == "CE") & (c.strike >= r.F + w)].strike, c[(c.opt == "PE") & (c.strike <= r.F - w)].strike
        if len(kc) and len(kp):
            rows += [{"tid": i, "symbol": sym, "expiry": r.expiry, "strike": k, "opt": o, "qty": -lib.LOT[sym], "entry": r.date,
                      "exit": r.expiry} for o, k in (("CE", kc.min()), ("PE", kp.max()))]
    return pd.DataFrame(rows)


def catalog(sym):
    s = with_n(sym)
    b0 = s[s.date.isin(nxt1.index)].copy(); b0["exit"] = b0.date.map(nxt1); b0 = b0[b0.exit < lib.HOLDOUT].reset_index(drop=True)
    wk = b0[(b0.exit - b0.date).dt.days == 1].reset_index(drop=True)
    last = s[(s.n == 1) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
    n3 = s[(s.n == 3) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
    h = s[s.n == 5].copy(); h["exit"] = h.date.map(nxt2); h = h[(h.exit < lib.HOLDOUT) & (h.exit < h.expiry)].reset_index(drop=True)
    L = lambda d, side, ex: sb.legs_for(d[["date", "expiry", "strike"]], ex, side, lib.LOT[sym], sym)
    return {f"B0_short_straddle_{sym}": L(b0, -1, b0.exit.values),
            f"H4_short_laststraddle_{sym}": L(last, -1, last.expiry.values),
            f"H4d_strangle_1.0sd_{sym}": strangle_legs(last, sym),
            f"H4g_short_strangle1sd_n3_{sym}": strangle_legs(n3, sym),
            f"H4h_long_straddle_n5to3_{sym}": L(h, 1, h.exit.values),
            f"H4j_weekday_night_short_{sym}": L(wk, -1, wk.exit.values)}


if __name__ == "__main__":
    tr = pd.read_csv(lib.ROOT / "runs/trials.csv")
    before = tr[tr.holdout == False].drop_duplicates("name", keep="last").set_index("name").sharpe
    rows = []
    for sym in ("NIFTY", "BANKNIFTY"):
        for name, legs in catalog(sym).items():
            res, _, _ = bt.run(legs, name + "_C1", CAPITAL, notes="C1 rerun with depth-recalibrated slippage")
            rows.append({"strategy": name, "sharpe_before": before.get(name, np.nan), "sharpe_C1": res["sharpe"],
                         "ann_C1": res["ann_ret"], "yrs_pos": sum(v > 0 for v in res["by_year"].values()) / len(res["by_year"]),
                         "cost_share": res["cost_share"], "dsr": res["dsr"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
