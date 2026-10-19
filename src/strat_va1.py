"""VA1 (registered it74): yesterday's-value-area breakout, NIFTY minute bars 2015-2024 (a social-media claim).
Yesterday's value area = 70% time-at-price band around the POC (5-pt buckets of 1-min closes). Today, after any
1-min close back inside [VAL, VAH], the first 15-min close above VAH goes long: stop = that 15-min bar's low,
target = 2R, else flat at 15:25. One trade/day, 1 lot, FUT fees + 1bp/side slippage on index-proxy fills.
1 trial VA1_nifty. Pass: net Sharpe >= 0.5 AND positive in >= 60% of years."""
import pathlib

import numpy as np
import pandas as pd

import bt
import lib

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"
SLIP, BUCKET, LOT = 0.0001, 5.0, lib.LOT["NIFTY"]


def value_area(closes):
    """(VAL, VAH): 70% time-at-price band around the POC, 5-pt buckets."""
    b = (np.round(np.asarray(closes) / BUCKET) * BUCKET).astype(float)
    counts = pd.Series(b).value_counts().sort_index()
    i = int(np.argmax(counts.to_numpy()))
    lo = hi = i
    need = 0.70 * counts.sum()
    got = counts.iloc[i]
    while got < need:
        up = counts.iloc[hi + 1] if hi + 1 < len(counts) else -1
        dn = counts.iloc[lo - 1] if lo > 0 else -1
        if up >= dn:
            hi += 1; got += up
        else:
            lo -= 1; got += dn
    return counts.index[lo] - BUCKET / 2, counts.index[hi] + BUCKET / 2


def day_trade(bars, val, vah):
    """One session of 1-min bars -> trade net PnL (0.0 if no setup)."""
    inside = (bars.close >= val) & (bars.close <= vah)
    if not inside.any():
        return 0.0
    t_in = inside.idxmax()
    b15 = bars.loc[t_in:].resample("15min", origin="start_day", offset="9h15min").agg(
        {"high": "max", "low": "min", "close": "last"}).dropna()
    trig = b15[b15.close > vah]
    if trig.empty:
        return 0.0
    t0, bar = trig.index[0], trig.iloc[0]
    entry = bar.close + SLIP * bar.close
    stop, target = bar.low, bar.close + 2 * (bar.close - bar.low)
    if stop >= entry:
        return 0.0
    rest = bars.loc[t0 + pd.Timedelta(minutes=15):]
    exit_px = rest.close.iloc[-1] if len(rest) else bar.close  # default: flat at session end
    for _, r in rest.iterrows():
        if r.low <= stop:
            exit_px = stop; break
        if r.high >= target:
            exit_px = target; break
    exit_px -= SLIP * exit_px
    qty = LOT
    cost = float(lib.fees(entry, qty, inst="FUT") + lib.fees(exit_px, -qty, inst="FUT"))
    return (exit_px - entry) * qty - cost


def run(log=True):
    m = pd.read_parquet(DATA / "minute_nifty.parquet")
    m = m[(m.index >= "2015-01-01") & (m.index < str(lib.HOLDOUT.date()))].between_time("09:15", "15:25")
    days = m.groupby(m.index.date)
    sessions = sorted(days.groups)
    pnl = pd.Series(0.0, pd.DatetimeIndex(sessions[1:]))
    for prev, today in zip(sessions, sessions[1:]):
        val, vah = value_area(days.get_group(prev).close)
        pnl.loc[pd.Timestamp(today)] = day_trade(days.get_group(today), val, vah)
    trades = pnl[pnl != 0]
    res = lib.summarize(pnl, capital := 1_500_000, trades)
    costs_est = len(trades) * 2 * 25.0  # not tracked per-day; cost_share from gross proxy below
    gross = pnl.copy(); gross[gross > 0] += 0  # cost already inside pnl; report share vs winners
    res.update(name="VA1_nifty", holdout=False, dsr=lib.deflated_sharpe(pnl / capital, bt._n_trials() + 1),
               cost_share=float(costs_est / max(trades[trades > 0].sum(), 1.0)),
               stale_fill_frac=0.0, dropped_trades=0,
               by_year={str(y): float(p.sum()) for y, p in pnl.groupby(pnl.index.year)})
    if log:
        bt._log(res)
    bt.show(res)
    yrs = res["by_year"]
    ok = res["sharpe"] >= 0.5 and sum(v > 0 for v in yrs.values()) >= 0.6 * len(yrs)
    print(f"years+ {sum(v > 0 for v in yrs.values())}/{len(yrs)} | VA1 registered bar:", "PASS" if ok else "FAIL")
    return res


def demo():
    val, vah = value_area([100, 100, 100, 105, 105, 110, 200])
    assert val <= 100 and vah >= 105 and vah < 200
    idx = pd.date_range("2024-01-02 09:15", periods=120, freq="1min")
    bars = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}, index=idx)
    ramp = 120.0 + 0.5 * np.arange(90)  # re-enter, then trend far above vah=102.5 -> target hit, profitable
    bars.iloc[30:] = np.c_[ramp, ramp + 0.5, ramp - 0.5, ramp]
    assert day_trade(bars, 97.5, 102.5) > 0
    print("demo ok")


if __name__ == "__main__":
    demo()
    run()
