"""Is a backtest's Sharpe ratio real, or luck? Probabilistic and deflated Sharpe ratio (Bailey and Lopez de Prado)
for a CSV of daily returns, with the repository's lib.deflated_sharpe.
  python backtest_check.py returns.csv 200                  # 200 = how many variants you tried in all
  python backtest_check.py pnl.csv 50 --capital 500000      # a column of daily rupee P&L
  python backtest_check.py returns.csv 200 --col strategy   # choose the column
  python backtest_check.py demo                             # self-check"""
import argparse
import io
import math
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))
try:
    import numpy as np
    import pandas as pd
    from scipy.stats import kurtosis, skew
    import lib
except ImportError as e:
    sys.exit(f"{e}: install the requirements first: pip install -r requirements.txt (repository root)")


def load(src, col=None, capital=None):
    """CSV -> (daily returns Series, dates or None, column name). Rupee P&L needs `capital`."""
    df = pd.read_csv(src)
    dates = None
    for c in df.columns:
        if re.search(r"date|time|day", str(c), re.I) and not pd.api.types.is_numeric_dtype(df[c]):
            dates = pd.to_datetime(df[c], errors="coerce")
            break
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if col is None:
        named = [c for c in num if re.match(r"(ret|return|returns|daily|pnl|net|strategy)", str(c), re.I)]
        if not num:
            sys.exit("no numeric column in the file")
        col = (named or num)[-1]
    x = df[col].astype(float)
    if capital:
        x = x / capital
    elif x.abs().median() > 0.5 or re.search("pnl", str(col), re.I):
        sys.exit(f"column '{col}' looks like rupee P&L, not returns: pass --capital (the capital it was earned on)")
    keep = x.notna()
    return x[keep].reset_index(drop=True), (dates[keep].reset_index(drop=True) if dates is not None else None), col


def check(r, n_trials, dates=None):
    r = pd.Series(np.asarray(r, float))
    eq = (1 + r).cumprod()
    q = r.quantile(0.05)
    down = math.sqrt((r.clip(upper=0) ** 2).mean())
    out = {"days": len(r), "years": len(r) / 252, "sharpe": lib.sharpe(r),
           "sortino": r.mean() / down * math.sqrt(252) if down > 0 else float("nan"),
           "ann_ret": r.mean() * 252, "ann_vol": r.std() * math.sqrt(252), "max_dd": float((eq / eq.cummax() - 1).min()),
           "skew": float(skew(r)), "kurt": float(kurtosis(r, fisher=False)), "var95": -q, "cvar95": -r[r <= q].mean(),
           "psr": lib.deflated_sharpe(r, 1), "dsr": lib.deflated_sharpe(r, n_trials), "n_trials": n_trials}
    if dates is not None and dates.notna().all():
        yr = r.groupby(dates.dt.year.values).sum()
        out["years_pos"] = (int((yr > 0).sum()), len(yr))
    d = out["dsr"]
    out["verdict"] = ("NOT ENOUGH DATA (fewer than 30 days)" if math.isnan(d) else
                      f"LIKELY REAL: the Sharpe survives picking the best of {n_trials}" if d >= 0.95 else
                      f"UNCLEAR: positive, but not clearly beyond what the best of {n_trials} tries gives by chance" if d >= 0.5 else
                      f"LIKELY LUCK: the best of {n_trials} random strategies would often look this good")
    return out


def show(o, name, col):
    print(f"backtest check · {name} · column '{col}' · {o['days']:,} days ({o['years']:.1f} years) · {o['n_trials']} trials\n")
    rows = [("Sharpe (annual)", f"{o['sharpe']:.2f}"), ("Sortino (annual)", f"{o['sortino']:.2f}"),
            ("annual return", f"{o['ann_ret']:.1%}"), ("annual volatility", f"{o['ann_vol']:.1%}"),
            ("max drawdown", f"{o['max_dd']:.1%}"), ("skew / kurtosis", f"{o['skew']:.2f} / {o['kurt']:.1f}"),
            ("daily VaR 95%", f"{o['var95']:.2%}"), ("daily CVaR 95%", f"{o['cvar95']:.2%}")]
    if "years_pos" in o:
        rows.append(("years positive", f"{o['years_pos'][0]} of {o['years_pos'][1]}"))
    rows += [("PSR (vs 0)", f"{o['psr']:.1%}   P(true Sharpe > 0) for this one strategy"),
             (f"DSR ({o['n_trials']} trials)", f"{o['dsr']:.1%}   the same after picking the best of {o['n_trials']}")]
    for k, v in rows:
        print(f"{k:<20}{v}")
    print(f"\nverdict: {o['verdict']}.")
    print("Assumes the other trials' Sharpe ratios differ only by sampling noise; a wider spread lowers the DSR.")


def demo():
    rng = np.random.default_rng(7)
    strong = 0.0015 + 0.01 * rng.standard_normal(2000)
    noise = 0.01 * rng.standard_normal(2000)
    a, b = check(strong, 100), check(noise, 1000)
    assert a["psr"] > a["dsr"] > 0.95 and a["verdict"].startswith("LIKELY REAL"), a
    assert b["dsr"] < 0.5 and b["verdict"].startswith("LIKELY LUCK"), b
    assert check(noise[:10], 5)["verdict"].startswith("NOT ENOUGH")
    m = check(np.array([0.1, -0.5] + [0.0] * 40), 1)["max_dd"]
    assert abs(m + 0.5) < 1e-12, m  # 1.10 -> 0.55 is a 50% drawdown
    csv = "date,pnl\n" + "\n".join(f"2024-01-{d:02d},{v}" for d, v in zip(range(1, 31), [1500, -800] * 15))
    r, dates, col = load(io.StringIO(csv), capital=500000)
    assert col == "pnl" and abs(r.iloc[0] - 0.003) < 1e-12 and dates is not None
    print("demo ok")


def main():
    if sys.argv[1:] == ["demo"]:
        return demo()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("trials", type=int, nargs="?", default=1, help="how many variants were tried in all (default 1)")
    p.add_argument("--col", help="column to use (default: a returns/pnl column, else the last numeric one)")
    p.add_argument("--capital", type=float, help="capital in rupees, when the column is daily rupee P&L")
    o = p.parse_args()
    r, dates, col = load(o.csv, o.col, o.capital)
    show(check(r, o.trials, dates), pathlib.Path(o.csv).name, col)


if __name__ == "__main__":
    main()
