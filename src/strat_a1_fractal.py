"""A1 (it73): Williams-fractal breakout trend-following on NIFTY/BANKNIFTY near-month futures, 2005-2024.

Registered in RESEARCH.md before running. Concept test of the "fractal breakout" class (ALPHA20 vendor page
publishes no rules). Near-month futures closes from fo_index_pre + fo_index, diff-adjusted at expiry rolls
(both roll legs costed). Up/down fractal = close with 2 lower/higher closes on each side (bhavcopy has no
reliable futures H/L pre-2016, so fractals are on closes); a fractal centered at bar i is known at i+2.
Signal at close t (cross above last up-fractal -> long, below last down-fractal -> short or flat), executed
at close t+1. 1 current lot, lib.fees FUT + 1bp/side slippage. Pass criteria in RESEARCH.md.

Usage (server): env/bin/python src/strat_a1_fractal.py
"""
import json
import pathlib

import numpy as np
import pandas as pd

import bt
import lib

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"
SLIP = 0.0001  # 1bp/side futures slippage (toolkit note, F6)


def front_futures(symbol):
    """Near-month futures: per date the contract with the nearest expiry >= date. Returns date-indexed
    close (traded price), diff-adjusted continuous close, and a roll flag (first day on a new contract)."""
    frames = []
    for f in ("fo_index_pre.parquet", "fo_index.parquet"):
        d = pd.read_parquet(DATA / f)
        d = d[(d.symbol == symbol) & ~d.opt.isin(["CE", "PE"])]  # futures rows (opt = FUT/XX/NaN by era)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["date"], d["expiry"] = pd.to_datetime(d.date), pd.to_datetime(d.expiry)
    d = d[(d.close > 0) & (d.expiry >= d.date)].sort_values(["date", "expiry"])
    front = d.groupby("date").first().reset_index()  # nearest expiry that day
    front = front[front.date <= lib.HOLDOUT - pd.Timedelta(days=1)].set_index("date").sort_index()
    roll = front.expiry.ne(front.expiry.shift()) & front.expiry.shift().notna()
    # diff-adjust: at each roll the overnight gap old->new contract is not PnL; remove it from the diffs
    gap = front.close.diff().where(roll, 0.0)  # includes contract basis jump on roll days
    # true roll execution: exit old at its close on roll-eve (= last day it was front), enter new at new close
    # same day is impossible with EOD data -> convention: roll AT the roll-day close; held PnL on roll day is
    # the OLD contract's move, approximated by removing the basis gap from the naive diff
    prev_old_close = front.close.shift()  # old contract close on roll eve
    adj_diff = front.close.diff() - gap
    # recover old contract's roll-day move where possible (old contract still quoted on roll day)
    d_idx = d.set_index(["date", "expiry"]).close
    for t in front.index[roll]:
        old_exp = front.expiry.shift().loc[t]
        key = (t, old_exp)
        if key in d_idx.index:
            adj_diff.loc[t] = float(d_idx.loc[key]) - float(prev_old_close.loc[t])
    return front.close, adj_diff.fillna(0.0), roll


def fractal_levels(close):
    """Last confirmed up/down fractal level known as of each bar (confirmation lag = 2 bars)."""
    c = close.to_numpy()
    up = (c[2:-2] > c[1:-3]) & (c[2:-2] > c[:-4]) & (c[2:-2] > c[3:-1]) & (c[2:-2] > c[4:])
    dn = (c[2:-2] < c[1:-3]) & (c[2:-2] < c[:-4]) & (c[2:-2] < c[3:-1]) & (c[2:-2] < c[4:])
    lastup = pd.Series(np.nan, close.index)
    lastdn = pd.Series(np.nan, close.index)
    lastup.iloc[4:] = pd.Series(np.where(up, c[2:-2], np.nan), close.index[4:]).ffill().to_numpy()
    lastdn.iloc[4:] = pd.Series(np.where(dn, c[2:-2], np.nan), close.index[4:]).ffill().to_numpy()
    return lastup, lastdn


def run(symbol, long_only, log=True):
    close, adj_diff, roll = front_futures(symbol)
    lastup, lastdn = fractal_levels(close)
    desired = pd.Series(np.nan, close.index)
    desired[close > lastup] = 1.0
    desired[close < lastdn] = -1.0 if not long_only else 0.0
    desired = desired.ffill().fillna(0.0)
    executed = desired.shift(1).fillna(0.0)  # trade at the close AFTER the signal
    lot = lib.LOT[symbol]

    turnover = executed.diff().fillna(executed)  # lots traded at each close
    qty = turnover * lot
    costs = pd.Series(lib.fees(close, qty, inst="FUT"), close.index) + SLIP * close * qty.abs()
    # rolls while in position: exit old + enter new at the roll-day close
    roll_qty = (executed.abs() * lot).where(roll & (executed != 0) & (turnover == 0), 0.0)
    costs += (pd.Series(lib.fees(close, roll_qty, inst="FUT"), close.index)   # one buy leg
              + pd.Series(lib.fees(close, -roll_qty, inst="FUT"), close.index)  # one sell leg
              + 2 * SLIP * close * roll_qty)

    pnl = executed.shift(1).fillna(0.0) * adj_diff * lot - costs
    tid = executed.ne(executed.shift()).cumsum()
    trades = pnl.groupby(tid).sum()[executed.groupby(tid).first() != 0]

    name = f"a1_fractal_{symbol.lower()}_{'lo' if long_only else 'ls'}"
    res = lib.summarize(pnl, capital := 1_500_000, trades)
    gross = pnl + costs
    res.update(name=name, holdout=False, cost_share=float(costs.sum() / gross[gross > 0].sum()),
               dsr=lib.deflated_sharpe(pnl / capital, bt._n_trials() + 1),
               stale_fill_frac=0.0, dropped_trades=0,
               by_year={str(y): float(p.sum()) for y, p in pnl.groupby(pnl.index.year)})
    if log:
        bt._log(res)
    bt.show(res)
    bh = lib.sharpe(adj_diff * lot / capital)  # long-only buy-and-hold near-month futures, gross
    print(f"  buy&hold gross sharpe {bh:.3f} | net sharpe {res['sharpe']:.3f} | years+ "
          f"{sum(v > 0 for v in res['by_year'].values())}/{len(res['by_year'])}")
    return res


def demo():
    # synthetic uptrend with pullbacks: long/short system must end long and profitable gross of costs
    idx = pd.bdate_range("2020-01-01", periods=300)
    c = pd.Series(100 + np.arange(300) * 0.5 + 3 * np.sin(np.arange(300) / 5), idx)
    lu, ld = fractal_levels(c)
    assert lu.notna().sum() > 20 and ld.notna().sum() > 20
    des = pd.Series(np.nan, idx)
    des[c > lu] = 1.0
    des[c < ld] = -1.0
    des = des.ffill().fillna(0)
    assert (des.shift(1).fillna(0) * c.diff()).sum() > 0 and des.iloc[-1] == 1.0
    print("demo ok")


if __name__ == "__main__":
    demo()
    for sym in ("NIFTY", "BANKNIFTY"):
        for lo in (False, True):
            run(sym, lo)
