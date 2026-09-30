"""H4k promotion-gate check: passing overlay variants under 2x slippage; also cost share."""
import pandas as pd
import bt, lib
from strat_h4k import with_n, strangle_legs, apply_stop, calm, CAPITAL

if __name__ == "__main__":
    for sym in ("NIFTY", "BANKNIFTY"):
        s = with_n(sym)
        e1 = s[(s.n == 1) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        n3 = s[(s.n == 3) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        ok = lambda d: d[d.date.map(calm).fillna(True).astype(bool)]
        for name, legs in ((f"H4k_H4d_vix_{sym}_slip2x", strangle_legs(ok(e1), sym)),
                           (f"H4k_H4g_vix_stop_{sym}_slip2x", apply_stop(strangle_legs(ok(n3), sym), sym))):
            res, _, _ = bt.run(legs, name, CAPITAL, slip_mult=2.0, notes="2x slippage stress")
            print(f"{name:34s} Sharpe {res['sharpe']:.2f} | ann {res['ann_ret']:.1%} | cost share {res['cost_share']:.2f} | "
                  f"yrs+ {sum(v > 0 for v in res['by_year'].values())}/{len(res['by_year'])} | DSR {res['dsr']:.2f}")
