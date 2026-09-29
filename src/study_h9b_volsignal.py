"""H9b (exploratory follow-up of H9): does the FII index-futures long ratio predict next-day |open->close| beyond
VIX and recent realized moves? OLS with Newey-West (5 lags) t-stats, 2016-2024."""
import warnings
import numpy as np, pandas as pd
import lib

warnings.filterwarnings("ignore")
po = pd.read_parquet(lib.ROOT / "data/processed/participant_oi.parquet")
f = po[(po.who == "FII") & (po.date < lib.HOLDOUT)].set_index("date").sort_index()
ratio = f.future_index_long / (f.future_index_long + f.future_index_short)
idx = pd.read_parquet(lib.ROOT / "data/processed/index_daily.parquet")
vix = idx[idx.symbol == "VIX"].set_index("date").close


def nw_ols(y, X, lags=5):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += (1 - L / (lags + 1)) * (G + G.T)
    return b, b / np.sqrt(np.diag(inv @ S @ inv)), 1 - np.var(e) / np.var(y)


for sym in ("NIFTY", "BANKNIFTY"):
    x = idx[idx.symbol == sym].set_index("date").sort_index()
    x = x[x.index < lib.HOLDOUT]
    oc = (np.log(x.close) - np.log(x.open)).abs()
    d = pd.DataFrame({"y": oc.shift(-1), "oc0": oc, "oc5": oc.rolling(5).mean(), "oc22": oc.rolling(22).mean(),
                      "vix": vix / 100 / np.sqrt(252), "ratio": ratio}).dropna()
    for cols in (["ratio"], ["vix"], ["oc0", "oc5", "oc22", "vix"], ["oc0", "oc5", "oc22", "vix", "ratio"]):
        b, t, r2 = nw_ols(d.y.values, d[cols].values)
        print(f"{sym:9s} |oc(t+1)| ~ {' + '.join(cols):32s} R2={r2:.3f}  NW t: " +
              ", ".join(f"{c}={v:.2f}" for c, v in zip(cols, t[1:])))
    print(f"{sym} corr(ratio, vix) = {d.ratio.corr(d.vix):.3f}\n")
