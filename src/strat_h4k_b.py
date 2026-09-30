"""H4k-b: neighborhood robustness of the F38 VIX-filtered E-1 strangle (registered it36)."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4k import with_n, vix
from c1_rerun import strangle_legs
from strat_h4c_ironfly import CAPITAL

if __name__ == "__main__":
    rows = []
    for sym in ("NIFTY", "BANKNIFTY"):
        s = with_n(sym)
        e1 = s[(s.n == 1) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        for q, width in ((0.8, 0.75), (0.8, 1.25), (0.8, 1.5), (0.7, 1.0), (0.9, 1.0)):
            thr = vix.shift(1).rolling(250, min_periods=120).quantile(q)
            ok = e1[e1.date.map((vix <= thr) | thr.isna()).fillna(True).astype(bool)]
            res, _, _ = bt.run(strangle_legs(ok, sym, mult=width), f"H4kb_{sym}_q{int(q * 100)}_w{width}", CAPITAL,
                               notes="F38 neighborhood robustness")
            rows.append({"symbol": sym, "vix_pct": int(q * 100), "width_sigma": width, "trades": res.get("n_trades"),
                         "sharpe": res["sharpe"], "ann": res["ann_ret"], "max_dd": res["max_dd"],
                         "yrs_pos": f"{sum(v > 0 for v in res['by_year'].values())}/{len(res['by_year'])}"})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("reference F38 (80th pct, 1.0σ): NIFTY 1.11, BANKNIFTY 0.89")
