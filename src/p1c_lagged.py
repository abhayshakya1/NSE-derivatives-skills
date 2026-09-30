"""P1c: H12 with a 1-session signal lag (registered it29): z 1.0/1.5 x hold 3/5, 2016-2024, logged trials."""
import numpy as np
from strat_h12_volrv import run_h12

if __name__ == "__main__":
    for zin in (1.0, 1.5):
        for hold in (3, 5):
            res, daily, trades, E = run_h12(zin, hold, f"P1c_lag1_z{zin}_h{hold}", log=True, lag=1)
            yrs = res["by_year"]
            print(f"lag1 z{zin} h{hold}: {len(E)} trades | Sharpe {res['sharpe']:.2f} | ann {res['ann_ret']:.1%} | maxDD {res['max_dd']:.1%}"
                  f" | yrs+ {sum(v > 0 for v in yrs.values())}/{len(yrs)} | DSR {res['dsr']:.2f}")
