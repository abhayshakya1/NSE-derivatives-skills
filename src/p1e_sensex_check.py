"""P1e candidate check (it34): SENSEX 1σ strangles with the F38 VIX overlay, in-sample 2023-05 -> 2024-12 (report only)."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4k import with_n, strangle_legs, calm, CAPITAL

if __name__ == "__main__":
    s = with_n("SENSEX")
    s = s[s.date >= "2023-05-15"]
    ok = lambda d: d[d.date.map(calm).fillna(True).astype(bool)]
    for n, lab in ((3, "n=3 -> expiry"), (1, "E-1 -> expiry")):
        g = s[(s.n == n) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        for tag, sub in (("all", g), ("VIX-calm", ok(g).reset_index(drop=True))):
            legs = strangle_legs(sub, "SENSEX")
            res, daily, trades = bt.run(legs, f"P1e_check_SENSEX_n{n}_{tag}", CAPITAL, notes="SENSEX 1-sigma strangle in-sample check")
            wd = sub.date.dt.day_name().str[:3].value_counts().to_dict()
            print(f"SENSEX {lab:14s} {tag:9s}: {len(trades)} trades | mean ₹{trades.mean():,.0f} | Sharpe {res['sharpe']:.2f} | maxDD {res['max_dd']:.1%}"
                  f" | worst day {res['worst_day']:.1%} | hit {res.get('hit', np.nan):.0%} | entry weekdays {wd}")
