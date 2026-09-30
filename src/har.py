"""Per-session realized variance and walk-forward log-HAR forecasts (Corsi 2009) augmented with India VIX.
  realized(symbol)    per-session variance = sum of 5-min log-return^2 + overnight log-return^2
  forecast(symbol, h) per date: fcst = E[mean per-session variance over the next h sessions] (bias-corrected),
                      fcst_vix = VIX-only benchmark, logy = realized log target (evaluation only).
Refit every January on rows whose target window ends before that January (purged). Stops at the holdout."""
import numpy as np, pandas as pd
import bt, lib

COLS = ["d", "w", "m", "iv"]


def realized(symbol):
    m = bt.minute(bt.SPOT_FILE[symbol])
    m5 = m.resample("5min").last().dropna()
    r = np.log(m5).groupby(m5.index.normalize()).diff()  # NaN at each day's first bar: no overnight leak
    intraday = (r ** 2).groupby(r.index.normalize()).sum()
    day = m.groupby(m.index.normalize())
    overnight = np.log(day.first() / day.last().shift()) ** 2
    return (intraday + overnight).dropna()


def features(symbol):
    rv = realized(symbol)
    vix = bt.minute("vix")
    vix = vix.groupby(vix.index.normalize()).last().reindex(rv.index)
    X = pd.DataFrame({"d": np.log(rv), "w": np.log(rv.rolling(5).mean()), "m": np.log(rv.rolling(22).mean()),
                      "iv": np.log((vix / 100) ** 2 / 252)}).replace([np.inf, -np.inf], np.nan).dropna()
    return X, rv


def _ols(A, y):
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta, np.var(y - A @ beta)


def fit(symbol, h, end=lib.HOLDOUT):
    """Frozen log-HAR+VIX coefficients on data before `end` (for live use): returns (beta[5], residual variance)."""
    X, rv = features(symbol)
    y = np.log(rv[::-1].rolling(h).mean()[::-1].shift(-1)).reindex(X.index)
    tr = X[X.index < end].iloc[:-h].assign(y=y).dropna()
    return _ols(np.c_[np.ones(len(tr)), tr[COLS]], tr.y)


def forecast(symbol, h):
    X, rv = features(symbol)
    y = np.log(rv[::-1].rolling(h).mean()[::-1].shift(-1)).reindex(X.index)  # log mean RV over t+1..t+h
    out = []
    for year in range(2016, lib.HOLDOUT.year):
        cut, nxt = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        tr_idx = X.index[X.index < cut][:-h]  # purge: last h rows' targets reach past the cut
        tr = X.loc[tr_idx].assign(y=y).dropna()
        te = X[(X.index >= cut) & (X.index < nxt)]
        if len(tr) < 200 or te.empty:
            continue
        b, v = _ols(np.c_[np.ones(len(tr)), tr[COLS]], tr.y)
        b1, v1 = _ols(np.c_[np.ones(len(tr)), tr[["iv"]]], tr.y)
        f = np.c_[np.ones(len(te)), te[COLS]] @ b
        f1 = np.c_[np.ones(len(te)), te[["iv"]]] @ b1
        out.append(pd.DataFrame({"logf": f, "logf_vix": f1, "fcst": np.exp(f + v / 2), "fcst_vix": np.exp(f1 + v1 / 2)},
                                index=te.index))
    res = pd.concat(out)
    res["logy"] = y.reindex(res.index)
    return res


if __name__ == "__main__":
    for sym in ("NIFTY", "BANKNIFTY"):
        for h in (5, 21):
            f = forecast(sym, h).dropna()
            rm = lambda c: np.sqrt(((f[c] - f.logy) ** 2).mean())
            print(f"{sym} h={h}: OOS {f.index.min().date()}..{f.index.max().date()} n={len(f)} "
                  f"log-RMSE HAR+VIX {rm('logf'):.3f} vs VIX-only {rm('logf_vix'):.3f}; "
                  f"corr {np.corrcoef(f.logf, f.logy)[0, 1]:.3f} vs {np.corrcoef(f.logf_vix, f.logy)[0, 1]:.3f}")
