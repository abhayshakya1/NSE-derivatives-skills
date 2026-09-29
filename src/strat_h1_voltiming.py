"""H1 + S1b: time ATM straddles with a walk-forward HAR forecast (design in RESEARCH.md, it2).
Cycles = B1 entries (first session of each new front expiry), held to expiry, real EOD prices, 2016-2024.
s = log(forecast per-session variance) - log(ATM IV^2/252). H1: long iff s > 0. S1b: short iff s < 0."""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import bt, lib, har, strat_baselines as sb

CAPITAL = 5e5


def cycles(symbol):
    s = sb.atm_straddles(symbol)
    c = s[(s.expiry != s.expiry.shift()) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
    ses = bt.sessions()
    c["n"] = [int(((ses > d) & (ses <= e)).sum()) for d, e in zip(c.date, c.expiry)]
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @symbol")[["date", "expiry", "atm_iv"]]
    c = c.merge(atm, on=["date", "expiry"], how="left")
    px = bt.fo().query("symbol == @symbol and inst == 'OPT'").set_index(["date", "expiry", "strike", "opt"]).close
    px = px[~px.index.duplicated()]
    for o in ("CE", "PE"):
        c[o] = px.reindex(pd.MultiIndex.from_arrays([c.date, c.expiry, c.strike, [o] * len(c)])).to_numpy()
    S = bt.official_close().reindex(pd.MultiIndex.from_arrays([[symbol] * len(c), c.expiry])).to_numpy()
    prem = c.CE + c.PE
    c["ret"] = (np.abs(S - c.strike) - prem) / prem  # long straddle gross return on premium
    rv = har.realized(symbol)
    c["rv_real"] = [rv[(rv.index > d) & (rv.index <= e)].mean() for d, e in zip(c.date, c.expiry)]
    f5, f21 = har.forecast(symbol, 5), har.forecast(symbol, 21)
    c["fcst"] = np.where(c.n <= 10, f5.fcst.reindex(c.date).to_numpy(), f21.fcst.reindex(c.date).to_numpy())
    iv_var = c.atm_iv ** 2 / 252
    c["s"], c["s_real"] = np.log(c.fcst / iv_var), np.log(c.rv_real / iv_var)
    return c.dropna(subset=["s", "ret", "s_real"]).reset_index(drop=True)


def run_rule(c, symbol, side, name):
    legs = sb.legs_for(c[["date", "expiry", "strike"]], c.expiry.values, side, lib.LOT[symbol], symbol)
    res, daily, trades = bt.run(legs, name, CAPITAL, notes="B1 cycles filtered by HAR signal s vs 0")
    res["yrs_pos"] = np.mean([v > 0 for v in res["by_year"].values()])
    bt.show(res)
    print(f"   positive years {res['yrs_pos']:.0%}")
    return res


if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "NIFTY"
    c = cycles(symbol)
    n = len(c)
    rho_f, _ = spearmanr(c.s, c.s_real)
    rho, _ = spearmanr(c.s, c.ret)
    print(f"{symbol}: {n} cycles {c.date.min().date()}..{c.date.max().date()} | mean s {c.s.mean():.3f}, "
          f"mean realized s {c.s_real.mean():.3f}, share s>0 {np.mean(c.s > 0):.0%}")
    print(f"  forecast skill: spearman(s, realized log-VRP) = {rho_f:.3f} (t={rho_f * np.sqrt(n - 1):.2f})")
    print(f"  spearman(s, long straddle return) = {rho:.3f} (t={rho * np.sqrt(n - 1):.2f})")
    q = pd.qcut(c.s, 5, labels=[f"Q{i}" for i in range(1, 6)])
    print(c.groupby(q, observed=True).agg(n=("ret", "size"), s=("s", "mean"), ret_long=("ret", "mean"),
                                           hit_long=("ret", lambda r: (r > 0).mean())).round(3).to_string())
    run_rule(c[c.s > 0], symbol, 1, f"H1_long_straddle_s_gt0_{symbol}")
    run_rule(c[c.s < 0], symbol, -1, f"S1b_short_straddle_s_lt0_{symbol}")
