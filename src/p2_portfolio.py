"""P2 (registered it31): inverse-vol (prior 250 sessions, monthly rebalance) book of forward-implementable components,
2017-2024. Diagnostic only. Registered set: NIFTY H4d, NIFTY H4g, H12. Post-registration variant: H4d -> H4d+VIX (F38)."""
import numpy as np, pandas as pd
import bt, lib, c1_rerun
from strat_h12_volrv import run_h12
from strat_h4k import with_n, strangle_legs, calm

CAP = 5e5


def daily(legs):
    return bt.run(legs, "diag", CAP, log=False)[1] / CAP


def book(R):
    vol = R.rolling(250, min_periods=120).std().shift(1)
    w = (1 / vol).div((1 / vol).sum(axis=1), axis=0)
    w = w.groupby(w.index.to_period("M")).transform("first")      # monthly rebalance, weights from prior data
    r = (w * R).sum(axis=1)[w.notna().all(axis=1)]
    r = r[(r.index >= "2017-01-01") & (r.index < lib.HOLDOUT)]
    eq = 1 + r.cumsum()
    yrs = r.groupby(r.index.year).sum()
    return {"sharpe": lib.sharpe(r), "ann": r.mean() * 252, "max_dd": float((eq / eq.cummax() - 1).min()),
            "yrs_pos": f"{int((yrs > 0).sum())}/{len(yrs)}", "by_year": yrs.round(3).to_dict()}


if __name__ == "__main__":
    cat = c1_rerun.catalog("NIFTY")
    s = with_n("NIFTY")
    e1 = s[(s.n == 1) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
    comp = {"NIFTY_H4d": daily(cat["H4d_strangle_1.0sd_NIFTY"]), "NIFTY_H4g": daily(cat["H4g_short_strangle1sd_n3_NIFTY"]),
            "H12": run_h12(1.0, 5, log=False)[1] / CAP,
            "NIFTY_H4d_VIX": daily(strangle_legs(e1[e1.date.map(calm).fillna(True).astype(bool)], "NIFTY"))}
    days = bt.sessions()[(bt.sessions() >= "2016-01-01") & (bt.sessions() < lib.HOLDOUT)]
    R = pd.DataFrame({k: v.reindex(days, fill_value=0.0) for k, v in comp.items()})
    active = R[(R != 0).any(axis=1)]
    print("correlation of daily returns (days any component trades):\n", active.corr().round(3).to_string())
    for label, cols in (("REGISTERED: H4d + H4g + H12", ["NIFTY_H4d", "NIFTY_H4g", "H12"]),
                        ("variant: H4d+VIX + H4g + H12", ["NIFTY_H4d_VIX", "NIFTY_H4g", "H12"])):
        b = book(R[cols])
        print(f"\n{label}: Sharpe {b['sharpe']:.2f} | ann {b['ann']:.1%} | maxDD {b['max_dd']:.1%} | yrs+ {b['yrs_pos']}\n   {b['by_year']}")
    for c in R.columns:
        r = R[c][(R.index >= "2017-01-01")]
        print(f"   component {c}: Sharpe {lib.sharpe(r):.2f}")
