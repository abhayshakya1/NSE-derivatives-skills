"""H12b: robustness of the BN/N vol-ratio RV pair (registered it28): 3x3 grid, direction split, correlation with sellers."""
import numpy as np, pandas as pd
import bt, lib, c1_rerun
from strat_h12_volrv import run_h12

if __name__ == "__main__":
    rows = []
    for zin in (1.0, 1.5, 2.0):
        for hold in (3, 5, 10):
            name = "H12_volratio_rv_pair" if (zin, hold) == (1.0, 5) else f"H12b_z{zin}_h{hold}"
            res, daily, trades, E = run_h12(zin, hold, name, log=(zin, hold) != (1.0, 5))  # base cell already logged in it28
            rows.append({"zin": zin, "hold": hold, "trades": len(E), "sharpe": res["sharpe"], "ann": res["ann_ret"],
                         "yrs_pos": sum(v > 0 for v in res["by_year"].values()), "max_dd": res["max_dd"]})
            if (zin, hold) == (1.0, 5):
                base_daily, base_trades, base_E = daily, trades, E
    G = pd.DataFrame(rows)
    print(G.pivot(index="zin", columns="hold", values="sharpe").round(2).to_string())
    print(G.round(3).to_string(index=False))
    side = base_E.side.reindex(base_trades.index)
    for sgn, lab in ((1, "short-BN (BN vol rich)"), (-1, "long-BN (BN vol cheap)")):
        t = base_trades[side == sgn]
        print(f"direction {lab}: {len(t)} trades, mean ₹{t.mean():,.0f}, t {t.mean() / t.std() * np.sqrt(len(t)):.2f}")
    for name, legs in c1_rerun.catalog("BANKNIFTY").items():
        if name.startswith(("H4j", "H4g")):
            _, d2, _ = bt.run(legs, "diag", 5e5, log=False)
            j = pd.concat([base_daily.rename("h12"), d2.rename("seller")], axis=1).fillna(0)
            j = j[(j.h12 != 0) | (j.seller != 0)]
            print(f"corr(H12 daily P&L, {name}) = {j.h12.corr(j.seller):.3f}")
