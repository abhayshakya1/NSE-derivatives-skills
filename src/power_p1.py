"""Power of the registered 26-week forward rules (P1 family, F48 follow-up): bootstrap each variant's backtest per-trade
net P&L (weekly-expiry era, pre-holdout) and ask how often 'mean > 0 and t > 1.5' passes. Analysis only: no trials."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4k import with_n, vix
from c1_rerun import strangle_legs
from strat_h4c_ironfly import CAPITAL

rng = np.random.default_rng(7)


def trades(sym, n, calm=False, since="2019-02-01"):
    s = with_n(sym)
    e = s[(s.n == n) & (s.expiry < lib.HOLDOUT) & (s.date >= since)].reset_index(drop=True)
    if calm:  # the F38/P1d overlay
        thr = vix.shift(1).rolling(250, min_periods=120).quantile(0.8)
        e = e[e.date.map((vix <= thr) | thr.isna()).fillna(True).astype(bool)].reset_index(drop=True)
    return bt.run(strangle_legs(e, sym), f"power_{sym}_n{n}_{calm}", CAPITAL, log=False)[2].to_numpy()


def power(x, N, sims=20000):
    s = rng.choice(x, (sims, N))
    m, sd = s.mean(1), s.std(1, ddof=1)
    return float(np.mean((m > 0) & (m / sd * np.sqrt(N) > 1.5)))


def rich_trades(sym, since="2019-02-01"):
    """P1 straddle_rich reference: E-1 short ATM straddle iff s1 = log(HAR h=1 forecast / implied variance) < 0 (H4d;
    walk-forward HAR is the honest in-sample analog of the frozen forward model)."""
    import har, strat_baselines as sb
    from strat_h4c_ironfly import last_sessions
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet")
    s = last_sessions(sym).merge(atm.loc[atm.symbol == sym, ["date", "expiry", "tau"]], on=["date", "expiry"])
    s = s[(s.date >= since) & (s.expiry < lib.HOLDOUT)]
    s["s1"] = np.log(har.forecast(sym, 1).fcst.reindex(s.date).to_numpy() / (s.atm_iv ** 2 * s.tau))
    rich = s[s.s1 < 0].reset_index(drop=True)
    legs = sb.legs_for(rich[["date", "expiry", "strike"]], rich.expiry.values, -1, lib.LOT[sym], sym)
    return bt.run(legs, f"ref_rich_{sym}", CAPITAL, log=False)[2].to_numpy()


def export(path=lib.ROOT / "runs/paper/backtest_ref.json"):
    """Reference per-trade backtest P&L for paper.consistency(); P1f per cycle as net return on premium (S2, F43)."""
    import json
    ref = {"strangle1sd|NIFTY": trades("NIFTY", 1), "strangle1sd|SENSEX": trades("SENSEX", 1),
           "calmVIX_strangle1sd|NIFTY": trades("NIFTY", 1, True), "calmVIX_strangle1sd|SENSEX": trades("SENSEX", 1, True),
           "sensex_n3_strangle|SENSEX": trades("SENSEX", 3), "calmVIX_sensex_n3_strangle|SENSEX": trades("SENSEX", 3, True)}
    for sym in ("NIFTY", "SENSEX"):
        try:
            x = ref[f"straddle_rich|{sym}"] = rich_trades(sym)
            print(f"straddle_rich {sym}: {len(x)} trades, mean ₹{x.mean():,.0f}, sd ₹{x.std():,.0f}, "
                  f"26-week power {power(x, 13):.0%} (≈13 rich weeks), no-edge pass {power(x - x.mean(), 13):.0%}")
        except Exception as e:
            print("straddle_rich", sym, "reference failed:", type(e).__name__, e)
    from c1_rerun import catalog  # P1b weekend_long = the H4h n=5 -> +2 sessions long straddle on SENSEX
    ref["weekend_long|SENSEX"] = bt.run(catalog("SENSEX")["H4h_long_straddle_n5to3_SENSEX"], "ref_weekend_long", CAPITAL,
                                        log=False)[2].to_numpy()
    w = ref["weekend_long|SENSEX"]
    print(f"P1b ref: {len(w)} trades, mean ₹{w.mean():,.0f}, sd ₹{w.std():,.0f}; 26-trade power {power(w, 26):.0%}, "
          f"half edge {power(w - w.mean() / 2, 26):.0%}, no edge {power(w - w.mean(), 26):.0%}")
    cyc = json.loads((lib.ROOT / "runs/s2_report.json").read_text())["cycles"]
    ref["stock_short_rich|cycle"] = [c["short_q1"] for c in cyc if c["short_q1"] is not None]
    path.write_text(json.dumps({k: [float(v) for v in x] for k, x in ref.items()}))
    print({k: len(v) for k, v in ref.items()})


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["export"]:
        export(); sys.exit()
    rows = []
    for label, sym, n, calm, N in (("P1 strangle1sd NIFTY", "NIFTY", 1, False, 26), ("P1d calm subset NIFTY", "NIFTY", 1, True, 21),
                                   ("P1 strangle1sd SENSEX", "SENSEX", 1, False, 26), ("P1e SENSEX n=3 all", "SENSEX", 3, False, 26),
                                   ("P1e SENSEX n=3 calm", "SENSEX", 3, True, 21)):
        x = trades(sym, n, calm)
        rows.append({"variant": label, "bt_trades": len(x), "mean_rs": x.mean(), "sd_rs": x.std(), "trade_sharpe": x.mean() / x.std(),
                     "N_26wk": N, "power": power(x, N), "power_half_edge": power(x - x.mean() / 2, N),
                     "false_pass": power(x - x.mean(), N),
                     "trades_for_80pct": next((k for k in range(10, 1000, 10) if power(x, k, 4000) >= 0.8), ">1000")})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
