"""H4 (EOD reframe): front ATM straddle over the last session before expiry (close E-1 -> settlement at E)."""
import numpy as np, pandas as pd
import bt, lib, har, strat_baselines as sb

for symbol in ("NIFTY", "BANKNIFTY"):
    s = sb.atm_straddles(symbol)
    ses = bt.sessions()
    nxt = pd.Series(ses[1:], index=ses[:-1])
    last = s[s.date.map(nxt) == s.expiry]           # the next session is the expiry session
    last = last[last.expiry < lib.HOLDOUT]
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @symbol")
    iv = last.merge(atm[["date", "expiry", "atm_iv"]], on=["date", "expiry"]).set_index("expiry").atm_iv
    rv = har.realized(symbol).reindex(iv.index)
    ratio = (1.1 * rv / (iv ** 2 / 252)).dropna()
    print(f"{symbol}: {len(last)} last sessions | implied var for the session vs realized x1.1: median ratio {ratio.median():.2f},"
          f" mean {ratio.mean():.2f}, share realized>implied {np.mean(ratio > 1):.0%}")
    for side, tag in ((1, "long"), (-1, "short")):
        res, daily, trades = bt.run(sb.legs_for(last, last.expiry.values, side, lib.LOT[symbol], symbol),
                                    f"H4_{tag}_laststraddle_{symbol}", 5e5, notes="ATM straddle close E-1 -> expiry")
        bt.show(res)
        print(f"   years positive {np.mean([v > 0 for v in res['by_year'].values()]):.0%}")
