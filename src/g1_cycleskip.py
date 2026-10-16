"""G1 (registered it76): walk-forward cycle-skip model for S2. Features at entry (strictly prior), label =
cycle return > 0, expanding fit with 60-cycle burn-in, skip iff P(positive) < 0.5 (fixed). 3 trials:
G1_tabpfn (CUDA) / G1_gbm / G1_logit. Pass per model: filtered cycle-Sharpe > base AND worst-6 kept >= base
AND skip rate <= 30% AND years+ >= base-1. Runs in env_ml (torch+cuda, tabpfn, lightgbm)."""
import numpy as np
import pandas as pd

import events
import lib
from ml_m1 import log_trial
from strat_a1_fractal import front_futures
from strat_s1_xsvol import BOOK, backtest, cycles, hv, load, select

HALF = BOOK / 2
BURN = 60
CYC_PER_YR = 12.7  # ~monthly expiries

EVENTS = pd.DatetimeIndex(sorted(events.RBI + events.FOMC + events.BUDGET + events.ELECTION))


def cyc_sharpe(r):
    return float(r.mean() / r.std() * np.sqrt(CYC_PER_YR)) if len(r) > 1 and r.std() > 0 else 0.0


def build_panel():
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    d, t, *_ = backtest(P, opt, 1)
    ret = (t.groupby(level="expiry").sum() / HALF).sort_index()  # cycle returns (label + prior-ret features)

    cyc_t0 = pd.Series({E: t0 for _, _, E, t0, _, _ in cycles(opt)})
    entry = cyc_t0.reindex(ret.index).dropna()
    close, _, _ = front_futures("NIFTY")
    lr = np.log(close).diff()
    sig22 = (lr.rolling(22).std() * np.sqrt(252)).shift(1)
    r22 = (close.pct_change(22)).shift(1)
    sel = info[info.q == 0]
    rich = sel.groupby("cycle").apply(lambda g: float((g.iv / g.hv).mean()))
    X = pd.DataFrame({
        "sig22": pd.Series(sig22.reindex(entry.to_numpy(), method="ffill").to_numpy(), entry.index),
        "r22": pd.Series(r22.reindex(entry.to_numpy(), method="ffill").to_numpy(), entry.index),
        "rich": rich.reindex(entry.index),
        "iv": sel.groupby("cycle").iv.mean().reindex(entry.index),
        "prev1": ret.shift(1).reindex(entry.index),
        "prev3": ret.shift(1).rolling(3).mean().reindex(entry.index),
        "n_names": sel.groupby("cycle").size().reindex(entry.index).astype(float),
        "event": [float(((EVENTS >= t0) & (EVENTS <= E)).any()) for E, t0 in entry.items()],
    })
    X["dte"] = (pd.DatetimeIndex(X.index) - pd.DatetimeIndex(entry.to_numpy())).days.astype(float)
    y = (ret.reindex(X.index) > 0).astype(int)
    keep = X.drop(columns="event").notna().all(axis=1)
    return X[keep], y[keep], ret.reindex(X.index[keep])


def walk_forward(X, y, fit_predict):
    p = pd.Series(np.nan, X.index)
    for i in range(BURN, len(X)):
        p.iloc[i] = fit_predict(X.iloc[:i].to_numpy(), y.iloc[:i].to_numpy(), X.iloc[i : i + 1].to_numpy())
    return p.dropna()


def models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def logit(Xtr, ytr, Xte):
        s = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=1000).fit(s.transform(Xtr), ytr)
        return float(m.predict_proba(s.transform(Xte))[0, 1])

    def gbm(Xtr, ytr, Xte):
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, verbose=-1)
        m.fit(Xtr, ytr)
        return float(m.predict_proba(Xte)[0, 1])

    def tabpfn(Xtr, ytr, Xte):
        from tabpfn import TabPFNClassifier
        m = tabpfn.cache if hasattr(tabpfn, "cache") else TabPFNClassifier(device="cuda")
        tabpfn.cache = m
        m.fit(Xtr, ytr)
        return float(m.predict_proba(Xte)[0, 1])

    return {"G1_logit": logit, "G1_gbm": gbm, "G1_tabpfn": tabpfn}


def evaluate(name, ret_oos, p):
    kept = ret_oos[p >= 0.5]
    base_sh, filt_sh = cyc_sharpe(ret_oos), cyc_sharpe(kept)
    w_base = ret_oos.nsmallest(6).sum()
    w_filt = kept.nsmallest(6).sum()
    skip = 1 - len(kept) / len(ret_oos)
    yb = ret_oos.groupby(ret_oos.index.year).sum()
    yf = ret_oos.where(p >= 0.5, 0.0).groupby(ret_oos.index.year).sum()
    ok = filt_sh > base_sh and w_filt >= w_base and skip <= 0.30 and (yf > 0).sum() >= (yb > 0).sum() - 1
    print(f"{name}: base Sh {base_sh:.2f} -> filt {filt_sh:.2f}, worst6 {w_base:.3f} -> {w_filt:.3f}, "
          f"skip {skip:.0%}, years+ {int((yb > 0).sum())} -> {int((yf > 0).sum())}, "
          f"AUC-ish hit {(p.ge(0.5) == ret_oos.gt(0)).mean():.2f} :: {'PASS' if ok else 'FAIL'}")
    log_trial(name, ret_oos.where(p >= 0.5, 0.0), kept,
              "S2 cycle-skip walk-forward, skip iff P(pos)<0.5, burn-in 60", sessions=ret_oos.index)
    return ok


def demo():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame(rng.normal(size=(n, 3)), index=pd.date_range("2010-01-01", periods=n, freq="ME"))
    y = (X.iloc[:, 0] > 0).astype(int)  # separable
    p = walk_forward(X, y, models()["G1_logit"])
    acc = float((p.ge(0.5) == y.reindex(p.index).astype(bool)).mean())
    assert acc > 0.9, f"demo walk-forward logit acc {acc}"
    print("demo ok", round(acc, 3))


def run():
    X, y, ret = build_panel()
    print(f"panel: {len(X)} cycles {X.index.min().date()} -> {X.index.max().date()}, "
          f"base full-panel cycle Sharpe {cyc_sharpe(ret):.2f}, pos rate {y.mean():.2f}")
    results = {}
    for name, fp in models().items():
        p = walk_forward(X, y, fp)
        results[name] = evaluate(name, ret.reindex(p.index), p)
    print("G1 verdict:", "PASS" if any(results.values()) else "FAIL (no model beats the bar)")


if __name__ == "__main__":
    demo()
    run()
