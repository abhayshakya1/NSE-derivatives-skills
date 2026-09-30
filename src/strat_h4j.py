"""H4j: short front ATM straddle close->next close on weekday nights only (flat over weekends/holidays), registered it23."""
import numpy as np, pandas as pd
import bt, lib, strat_baselines as sb
from strat_h4c_ironfly import CAPITAL

if __name__ == "__main__":
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    for sym in ("NIFTY", "BANKNIFTY", "FINNIFTY"):
        s = sb.atm_straddles(sym)
        s = s[s.date.isin(nxt.index)].copy()
        s["exit"] = s.date.map(nxt)
        s = s[(s.exit < lib.HOLDOUT) & ((s.exit - s.date).dt.days == 1)].reset_index(drop=True)
        res, daily, trades = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.exit.values, -1, lib.LOT[sym], sym),
                                    f"H4j_weekday_night_short_{sym}", CAPITAL, notes="short ATM straddle Mon-Thu nights, flat weekends")
        yrs = res["by_year"]
        print(f"{sym:10s} trades {res['n_trades']} | Sharpe {res['sharpe']:.2f} | ann {res['ann_ret']:.1%} | maxDD {res['max_dd']:.1%}"
              f" | worst day {res['worst_day']:.1%} | cost share {res['cost_share']:.2f} | yrs+ {sum(v > 0 for v in yrs.values())}/{len(yrs)}"
              f" | DSR {res['dsr']:.2f}\n           by year {yrs}")
