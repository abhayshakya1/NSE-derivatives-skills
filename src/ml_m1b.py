"""M1b(iii): can a pooled-panel GBM pick WHICH expiry sessions to sell? (design registered in RESEARCH.md, it17)."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import bt, lib, har, features, strat_baselines as sb
from strat_h4c_ironfly import last_sessions
from ml_m1 import log_trial

SYMS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"]
PARAMS = dict(objective="binary", num_leaves=8, min_data_in_leaf=60, learning_rate=0.03, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7, num_threads=8)
ROUNDS, YEARS = 200, range(2018, 2025)


def panel():
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet")
    rows = []
    for code, sym in enumerate(SYMS):
        s = last_sessions(sym).merge(atm.loc[atm.symbol == sym, ["date", "expiry", "tau"]], on=["date", "expiry"])
        if s.empty:
            continue
        _, _, tr = bt.run(sb.legs_for(s[["date", "expiry", "strike"]], s.expiry.values, -1, lib.LOT[sym], sym), "diag", 5e5, log=False)
        s["pnl"] = tr.reindex(range(len(s))).values
        f1 = har.forecast(sym, 1).fcst
        s["s1"] = np.log(f1.reindex(s.date).to_numpy() / (s.atm_iv ** 2 * s.tau))
        F = features.build(sym)
        s = s.join(F[features.FEATS], on="date")
        rows.append(s.assign(symbol=sym, sym_code=code))
    return pd.concat(rows, ignore_index=True).dropna(subset=["pnl"])


if __name__ == "__main__":
    P = panel()
    P["y"] = (P.pnl > 0).astype(float)
    feats = features.FEATS + ["s1", "atm_iv", "sym_code"]
    P["p"] = np.nan
    for Y in YEARS:
        cut, nxt = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        tr = P[P.expiry < cut - pd.Timedelta(days=7)]
        te = P[(P.date >= cut) & (P.date < nxt)]
        m = lgb.train(PARAMS, lgb.Dataset(tr[feats], tr.y), ROUNDS)
        P.loc[te.index, "p"] = m.predict(te[feats])
    T = P.dropna(subset=["p"])
    print(f"panel rows {len(P)} (by symbol {P.symbol.value_counts().to_dict()}); OOS rows {len(T)}; OOS AUC {roc_auc_score(T.y, T.p):.3f}")
    for sym in SYMS:
        g = T[T.symbol == sym]
        if len(g) < 30:
            continue
        days = bt.sessions()[(bt.sessions() >= "2018-01-01") & (bt.sessions() < lib.HOLDOUT)]
        d_all = g.groupby("expiry").pnl.sum().reindex(days, fill_value=0.0) / 5e5
        sel = g[g.p > 0.5]
        d_ml = sel.groupby("expiry").pnl.sum().reindex(days, fill_value=0.0) / 5e5
        r = log_trial(f"M1b_expiry_short_filter_{sym}", d_ml, sel.pnl, "pooled GBM picks expiry sessions to sell (p>0.5)")
        print(f"{sym:10s} n={len(g):3d} AUC {roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan:.3f} | always-short Sharpe "
              f"{lib.sharpe(d_all):.2f} (mean ₹{g.pnl.mean():,.0f}) | ML-filtered: {len(sel)} trades, Sharpe {r['sharpe']:.2f},"
              f" mean ₹{sel.pnl.mean():,.0f}, yrs+ {sum(v > 0 for v in r['by_year'].values())}/7")
