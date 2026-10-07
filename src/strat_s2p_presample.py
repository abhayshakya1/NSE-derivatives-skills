"""S2P (registered it64): S2's frozen spec on the pre-development sample. One run on fo_stock_pre (2005-15 bhavcopies) +
fo_stock (2016-24) concatenated, so the HV warm-up crosses the 2016 seam. Judged on the cycles expiring 2006-2015 (never
used in S2's development), then the promotion gates (rule 7) on the full 2006-2024 series. 2 trials (1x, 2x slippage)."""
import numpy as np, pandas as pd
import bt, lib
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, backtest, hv, load, select

HALF = BOOK / 2                    # premium deployed per cycle by the short side
START, SEAM = pd.Timestamp("2006-01-01"), pd.Timestamp("2016-01-01")  # cycles expiring in [START, SEAM): unseen by S2
EURO = pd.Timestamp("2011-01-01")  # NSE stock options were American-style (CA/PA) before the 2011 series


def on_days(d, ses):
    return (d / HALF).reindex(ses[(ses >= d.index.min()) & (ses <= d.index.max())], fill_value=0.0)


if __name__ == "__main__":
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    ses = pd.DatetimeIndex(np.sort(opt.date.unique()))
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    P, info = P[P.expiry >= START], info[info.cycle >= START]  # 2005 = HV warm-up year
    n = info.groupby("cycle").size()
    print(f"cycles {n.size} ({n.index.min().date()} -> {n.index.max().date()}); eligible names/cycle by year:",
          n.groupby(n.index.year).mean().round(1).to_dict())
    pre, post = P[P.expiry < SEAM], P[P.expiry >= SEAM]
    R = {}
    for name, mult in (("S2P", 1), ("S2P_slip2x", 2)):
        (dp, tp, gp, cp, _), (dq, tq, gq, cq, _) = backtest(pre, opt, mult), backtest(post, opt, mult)
        d, t = dp.add(dq, fill_value=0.0), pd.concat([tp, tq])
        log_trial(name, d / HALF, t, f"S2 frozen spec on 2005-2024 (pre-sample replication); slip x{mult}", sessions=ses)
        R[name] = dict(full=on_days(d, ses), pre=on_days(dp, ses), post=on_days(dq, ses), t=t, tp=tp,
                       cost_share=(cp + cq) / abs(gp + gq), cost_share_pre=cp / abs(gp))
    nt = bt._n_trials()
    b, s2 = R["S2P"], R["S2P_slip2x"]
    pre_r, full_r = b["pre"], b["full"]
    yrs_pre = pre_r.groupby(pre_r.index.year).sum()
    yrs_pre = yrs_pre[(yrs_pre.index >= 2006) & (yrs_pre.index <= 2015)]
    yrs_full = full_r.groupby(full_r.index.year).sum().loc[2006:2024]
    print("net return on premium by year:", yrs_full.round(3).to_dict())
    cyc = b["t"].groupby(level="expiry").sum() / HALF
    print("worst 6 cycles (net, on premium):", {str(k.date()): round(v, 3) for k, v in cyc.nsmallest(6).items()})
    print("2008 cycles:", {str(k.date()): round(v, 3) for k, v in cyc[cyc.index.year == 2008].items()})
    am, eu = pre_r[pre_r.index < EURO], pre_r[pre_r.index >= EURO]
    print(f"pre-sample Sharpe: American era (<2011) {lib.sharpe(am):.2f}, European 2011-15 {lib.sharpe(eu):.2f}; "
          f"2017-24 slice {lib.sharpe(b['post'][b['post'].index.year >= 2017]):.2f} (registered S2 base 1.31)")
    sh_pre, sh_pre2 = lib.sharpe(pre_r), lib.sharpe(s2["pre"])
    pos_pre = int((yrs_pre > 0).sum())
    print(f"PRE 2006-15: Sharpe {sh_pre:.2f} (2x {sh_pre2:.2f}), years + {pos_pre}/{len(yrs_pre)}, "
          f"cost share {b['cost_share_pre']:.2f}, straddles {len(b['tp'])}")
    ok_pre = sh_pre >= 0.5 and pos_pre >= 0.7 * len(yrs_pre) and sh_pre2 > 0
    print("S2P registered bar (pre-sample):", "PASS" if ok_pre else "FAIL")
    dsr = lib.deflated_sharpe(full_r, nt)
    gates = dict(dsr=dsr >= 0.95, years=(yrs_full > 0).mean() >= 0.7, cost=b["cost_share"] < 0.5,
                 trades=len(b["t"]) >= 100, slip2x=lib.sharpe(s2["full"]) > 0)
    print(f"FULL 2006-24: Sharpe {lib.sharpe(full_r):.2f} (2x {lib.sharpe(s2['full']):.2f}), DSR {dsr:.3f} at {nt} trials, "
          f"years + {int((yrs_full > 0).sum())}/{len(yrs_full)}, cost share {b['cost_share']:.2f}, straddles {len(b['t'])}")
    print("promotion gates (rule 7):", gates, "->", "ALL PASS" if all(gates.values()) else "not all")
