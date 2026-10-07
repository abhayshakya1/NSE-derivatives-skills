"""M1a: LightGBM on the daily feature matrix, purged walk-forward (train < Jan 1 of Y minus 5 sessions, test Y),
Y = 2018..2024. Three targets, each evaluated as a strategy and logged as a trial (design in RESEARCH.md, it15)."""
import datetime as dt
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import bt, lib, features, strat_baselines as sb

PARAMS = dict(num_leaves=15, min_data_in_leaf=50, learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7, num_threads=8)  # small data: more threads = slower
ROUNDS, YEARS, FUT_COST = 300, range(2018, 2025), 0.0008  # ~8 bp futures round trip (F14)


def walk(df, target, objective, feats=features.FEATS):
    preds, imp = [], pd.Series(0.0, index=feats)
    for Y in YEARS:
        cut, nxt = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        tr = df[df.index < cut].iloc[:-5].dropna(subset=[target])
        te = df[(df.index >= cut) & (df.index < nxt)].dropna(subset=[target])
        m = lgb.train({**PARAMS, "objective": objective}, lgb.Dataset(tr[feats], tr[target]), ROUNDS)
        preds.append(pd.Series(m.predict(te[feats]), index=te.index))
        imp += pd.Series(m.feature_importance("gain"), index=feats)
    return pd.concat(preds), imp / imp.sum()


def linear_walk(df, target, cols):
    out = []
    for Y in YEARS:
        cut, nxt = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        tr = df[df.index < cut].iloc[:-5].dropna(subset=[target] + cols)
        te = df[(df.index >= cut) & (df.index < nxt)].dropna(subset=[target] + cols)
        b = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr[cols]], tr[target], rcond=None)[0]
        out.append(pd.Series(np.c_[np.ones(len(te)), te[cols]] @ b, index=te.index))
    return pd.concat(out)


def log_trial(name, daily_ret, trades, notes, sessions=None):
    """sessions: trading calendar to fill flat days (default bt.sessions(), which starts 2016; S2P passes its own)."""
    ses = bt.sessions() if sessions is None else sessions
    days = ses[(ses >= daily_ret.index.min()) & (ses <= daily_ret.index.max())]
    d = daily_ret.reindex(days, fill_value=0.0)
    res = lib.summarize(d, 1.0, trades)
    res.update(name=name, notes=notes, holdout=False, n_trials=bt._n_trials() + 1)
    res["dsr"] = lib.deflated_sharpe(d, res["n_trials"])
    res["by_year"] = {int(y): round(float(v), 4) for y, v in d.groupby(d.index.year).sum().items()}
    bt._log(res)
    return res


if __name__ == "__main__":
    for symbol in ("NIFTY", "BANKNIFTY"):
        df = features.build(symbol)
        print(f"\n=== {symbol}: {len(df)} rows {df.index.min().date()}..{df.index.max().date()}, {len(features.FEATS)} features")
        # (a) direction of next-day open->close, traded with futures
        p, imp = walk(df, "y_dir", "binary")
        y = df.loc[p.index]
        pos = np.sign(p - 0.5)
        ret = pos * y.y_oc - FUT_COST * (pos != 0)
        r = log_trial(f"M1a_dir_{symbol}", ret, ret, "LightGBM next-day open->close sign, futures, 8bp")
        print(f"(a) AUC {roc_auc_score(y.y_dir, p):.3f} | net Sharpe {r['sharpe']:.2f} | gross mean {1e4 * (pos * y.y_oc).mean():.1f} bp/day"
              f" | yrs+ {sum(v > 0 for v in r['by_year'].values())}/7 | top feats {imp.nlargest(5).round(3).to_dict()}")
        # (b) next-day |open->close| (vol) vs HAR+VIX linear on the same folds
        pv, impv = walk(df, "y_vol", "regression")
        lin = linear_walk(df.assign(lvix=np.log((df.vix / 100) ** 2 / 252)), "y_vol", ["rv_d", "rv_w", "rv_m", "lvix"])
        yv = df.y_vol.reindex(pv.index)
        r2 = lambda pr: 1 - ((yv - pr.reindex(yv.index)) ** 2).mean() / ((yv - yv.mean()) ** 2).mean()
        print(f"(b) OOS R2 LightGBM {r2(pv):.3f} vs HAR+VIX linear {r2(lin):.3f} (gain {r2(pv) - r2(lin):+.3f}) | top {impv.nlargest(5).round(3).to_dict()}")
        # (c) next-day B0 straddle: long iff p(profit) > 0.5, else short
        s = sb.atm_straddles(symbol)
        ses = bt.sessions()
        nx = pd.Series(ses[1:], index=ses[:-1])
        s = s[s.date.isin(nx.index)].reset_index(drop=True)
        s = s[s.date.map(nx) < lib.HOLDOUT].reset_index(drop=True)
        legs_l = sb.legs_for(s[["date", "expiry", "strike"]], s.date.map(nx).values, 1, lib.LOT[symbol], symbol)
        legs_s = sb.legs_for(s[["date", "expiry", "strike"]], s.date.map(nx).values, -1, lib.LOT[symbol], symbol)
        _, _, tl = bt.run(legs_l, "diag", 5e5, log=False)
        _, _, ts = bt.run(legs_s, "diag", 5e5, log=False)
        st = pd.DataFrame({"long": tl.reindex(range(len(s))).values, "short": ts.reindex(range(len(s))).values}, index=s.date)
        df2 = df.join(st, how="left")
        df2["y_str"] = (df2.long > 0).astype(float).where(df2.long.notna())
        ps, imps = walk(df2, "y_str", "binary")
        chosen = np.where(ps > 0.5, df2.long.reindex(ps.index), df2.short.reindex(ps.index))
        daily = pd.Series(chosen / 5e5, index=ps.index).dropna()
        r = log_trial(f"M1a_straddle_{symbol}", daily, pd.Series(chosen).dropna(), "LightGBM B0 straddle side")
        print(f"(c) AUC {roc_auc_score(df2.y_str.reindex(ps.index).dropna(), ps.reindex(df2.y_str.reindex(ps.index).dropna().index)):.3f}"
              f" | long share {np.mean(ps > 0.5):.0%} | net Sharpe {r['sharpe']:.2f}, ann {r['ann_ret']:.1%}"
              f" | yrs+ {sum(v > 0 for v in r['by_year'].values())}/7 | top {imps.nlargest(5).round(3).to_dict()}")
