"""Daily implied-vol surface from NSE bhavcopy (Black-76 on trading time).
  data/processed/surface.parquet   one row per (date, symbol, expiry, strike): F, tau, iv (OTM side), k=ln(K/F), call_delta
  data/processed/atm.parquet       one row per (date, symbol, expiry): F, tau, atm_iv, iv_c25, iv_p25, rr25
  data/processed/iv_daily.parquet  one row per (date, symbol): iv_1w, iv_1m (constant maturity), front expiry stats
Forward = median of K + (C-P)e^{rT} over the 3 traded strikes with the smallest |C-P|."""
import numpy as np, pandas as pd
from lib import ROOT, R, TICK, implied_vol, greeks, tau

SYMS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"]
K3 = ["date", "symbol", "expiry"]

cols = K3 + ["inst", "strike", "opt", "close", "contracts"]
fo = pd.concat([pd.read_parquet(ROOT / f"data/processed/{n}.parquet", columns=cols) for n in ("fo_index", "fo_bse")
                if (ROOT / f"data/processed/{n}.parquet").exists()], ignore_index=True)
fo = fo[(fo.inst == "OPT") & fo.symbol.isin(SYMS) & (fo.date < fo.expiry) & (fo.contracts > 0) & (fo.close >= 3 * TICK)]
ex = fo[K3].drop_duplicates()
ex["tau"] = tau(ex.date, ex.expiry)
fo = fo.merge(ex, on=K3)

cp = fo.pivot_table(index=K3 + ["strike"], columns="opt", values="close").dropna().reset_index().merge(ex, on=K3)
cp["fk"] = cp.strike + (cp.CE - cp.PE) * np.exp(R * cp.tau)
cp["gap"] = (cp.CE - cp.PE).abs()
fwd = cp.sort_values("gap").groupby(K3).head(3).groupby(K3).fk.median().rename("F").reset_index()

fo = fo.merge(fwd, on=K3)
otm = fo[((fo.opt == "CE") & (fo.strike >= fo.F)) | ((fo.opt == "PE") & (fo.strike <= fo.F))].copy()
otm["iv"] = implied_vol(otm.close, otm.F, otm.strike, otm.tau, otm.opt == "CE")
surf = (otm.dropna(subset=["iv"]).groupby(K3 + ["strike"])
        .agg(F=("F", "first"), tau=("tau", "first"), iv=("iv", "mean"), contracts=("contracts", "sum")).reset_index())
surf = surf[surf.iv.between(0.01, 3)]
surf["k"] = np.log(surf.strike / surf.F)
surf["call_delta"] = greeks(surf.F, surf.strike, surf.tau, surf.iv, True)[0]
surf.to_parquet(ROOT / "data/processed/surface.parquet")


def smile_stats(g):
    k, iv, d = g.k.to_numpy(), g.iv.to_numpy(), g.call_delta.to_numpy()
    o = np.argsort(d)
    atm = np.interp(0.0, k, iv) if k[0] <= 0 <= k[-1] else np.nan
    c25 = np.interp(0.25, d[o], iv[o]) if d.min() <= 0.25 <= d.max() else np.nan
    p25 = np.interp(0.75, d[o], iv[o]) if d.min() <= 0.75 <= d.max() else np.nan  # put delta -0.25 ~ call delta 0.75
    return pd.Series({"F": g.F.iloc[0], "tau": g.tau.iloc[0], "atm_iv": atm, "iv_c25": c25, "iv_p25": p25, "n_strikes": len(g)})


atm = surf.sort_values(K3 + ["strike"]).groupby(K3).apply(smile_stats).reset_index()
atm["rr25"] = atm.iv_c25 - atm.iv_p25
atm.to_parquet(ROOT / "data/processed/atm.parquet")


def const_maturity(g, sessions):
    g = g.dropna(subset=["atm_iv"]).sort_values("tau")
    if g.empty:
        return np.nan
    t, w, target = g.tau.to_numpy(), (g.atm_iv ** 2 * g.tau).to_numpy(), sessions / 252
    if target <= t[0]:
        return g.atm_iv.iloc[0]
    return np.sqrt(np.interp(target, t, w) / target) if target <= t[-1] else np.nan


def daily(g):
    front = g.dropna(subset=["atm_iv"]).sort_values("tau").head(1)
    f = front.iloc[0] if len(front) else pd.Series(dtype=float)
    return pd.Series({"iv_1w": const_maturity(g, 5), "iv_1m": const_maturity(g, 21), "front_expiry": f.get("expiry"),
                      "front_tau": f.get("tau"), "front_atm": f.get("atm_iv"), "front_rr25": f.get("rr25"), "front_F": f.get("F")})


ivd = atm.groupby(["date", "symbol"]).apply(daily).reset_index()
ivd.to_parquet(ROOT / "data/processed/iv_daily.parquet")
print("surface rows", len(surf), "| expiry-days", len(atm), "| days", ivd.date.nunique())
print(ivd.groupby([ivd.symbol, ivd.date.dt.year])[["iv_1w", "iv_1m", "front_rr25"]].mean().unstack(0).round(3).tail(12))
