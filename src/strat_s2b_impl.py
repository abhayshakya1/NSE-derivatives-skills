"""S2b (registered it47): implementation sensitivity of S2 — exit 3 sessions before expiry, equal-notional sizing,
liquidity universe of 30 / 80 names. Same signal, costs and pre-holdout sample as S2 (S1_short_Q1)."""
import pandas as pd
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, backtest, hv, load, select

if __name__ == "__main__":
    fut, opt = load()
    H = hv(fut)
    rows = []
    for name, kw in (("S2b_e3", dict(exit_k=3)), ("S2b_notional", dict(sizing="notional")),
                     ("S2b_top30", dict(top=30)), ("S2b_top80", dict(top=80))):
        P, info = select(fut, opt, H, spec=(("short", (0,), -1),), **kw)
        d, t, gross, costs, _ = backtest(P, opt)
        res = log_trial(name, d / (BOOK / 2), t, f"S2b implementation sensitivity {kw}")
        yrs = {y: v for y, v in res["by_year"].items() if 2017 <= y <= 2024}
        rows.append(dict(variant=name, cycles=P.expiry.nunique(), straddles=len(t), sharpe=res["sharpe"],
                         yrs_pos=f"{sum(v > 0 for v in yrs.values())}/{len(yrs)}", cost_share=costs / abs(gross),
                         ann_on_premium=res["ann_ret"], dsr=res["dsr"]))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows).set_index("variant")
    print(R.round(3).to_string())
    for v, r in R.iterrows():
        print(v, "PASS" if r.sharpe >= 0.9 and int(r.yrs_pos.split("/")[0]) >= 6 else "FAIL")
    print("reference S2 (S1_short_Q1): Sharpe 1.31, 8/8, cost share 0.22")
