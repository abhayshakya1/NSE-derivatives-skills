"""Backtest engine.

A strategy emits LEGS; the engine prices them, charges fees + slippage, marks to market at every session close,
settles expiring contracts on the official index close, and logs every run to runs/trials.csv.

legs columns: tid, symbol, expiry, strike, opt ('CE'|'PE'|'FUT'; FUT has strike 0), qty (signed units), entry, exit.
entry/exit are Timestamps. A bare date or 15:30 means "at that session's close". Intraday stamps mean "at the close of
the 1-min bar stamped ts", so a signal computed from bar t may only trade at ts >= t + 1 min (no lookahead).
Exit is clipped to expiry; a leg alive at expiry close is cash-settled at intrinsic (no fees except exercise STT).

Price sources: eod_source (NSE bhavcopy close, real prices) and model_source (Black-76 on minute spot, previous
session's smile, scaled by India VIX; an APPROXIMATION, validate against the real option tape before trusting it).

Holdout guard: anything touching dates >= lib.HOLDOUT needs holdout=True, which is allowed once per strategy name.
"""
import datetime as dt, json
import numpy as np, pandas as pd
import lib
from lib import ROOT

KEYS = ["symbol", "expiry", "strike", "opt"]
CLOSE = pd.Timedelta(hours=15, minutes=30)
RUNS = ROOT / "runs"
_cache = {}


def _load(name, fn):
    if name not in _cache:
        _cache[name] = fn()
    return _cache[name]


def sessions():
    return _load("sessions", lambda: pd.DatetimeIndex(np.sort(pd.read_parquet(
        ROOT / "data/processed/fo_index.parquet", columns=["date"]).date.unique())))


def official_close():
    """Official NSE close per (symbol, date); last 1-min close where NSE's file is missing."""
    def build():
        s = pd.read_parquet(ROOT / "data/processed/index_daily.parquet").set_index(["symbol", "date"]).close
        if (ROOT / "data/processed/bse_index_daily.parquet").exists():
            s = pd.concat([s, pd.read_parquet(ROOT / "data/processed/bse_index_daily.parquet").set_index(["symbol", "date"]).close])
        extra = []
        for sym, name in SPOT_FILE.items():
            m = minute(name)
            last = m.groupby(m.index.normalize()).last()
            extra.append(pd.Series(last.values, index=pd.MultiIndex.from_product([[sym], last.index])))
        return s[~s.index.duplicated()].combine_first(pd.concat(extra)).sort_index()
    return _load("idx", build)


def fo():
    """NSE index F&O plus BSE (SENSEX/BANKEX) when built."""
    def build():
        parts = [pd.read_parquet(ROOT / "data/processed/fo_index.parquet")]
        if (ROOT / "data/processed/fo_bse.parquet").exists():
            parts.append(pd.read_parquet(ROOT / "data/processed/fo_bse.parquet"))
        return pd.concat(parts, ignore_index=True)
    return _load("fo", build)


def surface():
    return _load("surf", lambda: pd.read_parquet(ROOT / "data/processed/surface.parquet"))


def minute(name):
    return _load("min_" + name, lambda: pd.read_parquet(ROOT / f"data/processed/minute_{name}.parquet").close)


SPOT_FILE = {"NIFTY": "nifty", "BANKNIFTY": "banknifty", "FINNIFTY": "finnifty", "MIDCPNIFTY": "midcpnifty",
             "SENSEX": "sensex"}


def _stamp(s):
    s = pd.to_datetime(s)
    return s.where(s != s.dt.normalize(), s + CLOSE)  # bare date -> that session's close


# ---------------- price sources: f(points with KEYS + ts) -> (price ndarray, liquid bool ndarray) ----------------
def eod_source(pts):
    def build():
        t = fo().set_index(["date"] + KEYS)[["close", "contracts"]]
        return t[~t.index.duplicated()].sort_index()
    tab = _load("eod", build)
    assert (pts.ts.dt.time == dt.time(15, 30)).all(), "eod_source prices session closes only"
    got = tab.reindex(pd.MultiIndex.from_arrays([pts.ts.dt.normalize(), pts.symbol, pts.expiry, pts.strike, pts.opt]))
    return got.close.to_numpy(float), (got.contracts > 0).to_numpy()


def model_source(pts):
    surf = _load("surf_idx", lambda: surface().set_index(["date", "symbol", "expiry"]).sort_index())
    ses, vix, off = sessions(), minute("vix"), official_close()
    pts = pts.reset_index(drop=True)
    out = np.full(len(pts), np.nan)
    day = pts.ts.dt.normalize()
    for (sym, d, e), g in pts.groupby([pts.symbol, day, pts.expiry]):
        i = ses.searchsorted(d)
        prev = ses[i - 1] if i > 0 else None
        if prev is None or (prev, sym, e) not in surf.index:
            continue
        sm = surf.loc[[(prev, sym, e)]].sort_values("k")
        if len(sm) < 3:
            continue
        F0, t0, S0 = sm.F.iloc[0], sm.tau.iloc[0], off.get((sym, prev), np.nan)
        carry = np.log(F0 / S0) / t0 if t0 > 0 else 0.0
        bar = g.ts.where(g.ts.dt.time != dt.time(15, 30), g.ts - pd.Timedelta(minutes=1))
        S = minute(SPOT_FILE[sym]).reindex(bar, method="ffill").to_numpy()
        v = vix.reindex(bar, method="ffill").to_numpy() / vix.asof(prev + CLOSE)
        T = lib.tau(g.ts, g.expiry)
        F = S * np.exp(carry * T)
        K = g.strike.to_numpy(float)
        # smile carried in standardized moneyness k/sqrt(T) (steepens as expiry nears; F9), flat beyond the last strike
        x = np.log(np.where(K > 0, K, 1) / F) / np.sqrt(np.maximum(T, 1e-9))
        iv = np.interp(x, sm.k / np.sqrt(t0), sm.iv) * v
        px = lib.black76(F, K, T, iv, (g.opt == "CE").to_numpy())
        out[g.index] = np.where(g.opt == "FUT", F, px)
    return out, np.ones(len(pts), bool)


# ---------------- engine ----------------
def run(legs, name, capital, source=eod_source, slip_mult=1.0, holdout=False, start=None, end=None, notes="", log=True):
    legs = legs.reset_index(drop=True).copy()
    legs["entry"], legs["exit"] = _stamp(legs.entry), _stamp(legs.exit)
    exp_close = pd.to_datetime(legs.expiry) + CLOSE
    legs["settled"] = legs.exit >= exp_close
    legs["exit"] = legs.exit.where(~legs.settled, exp_close)
    assert (legs.exit >= legs.entry).all(), "exit before entry"
    start = pd.Timestamp(start or legs.entry.min().normalize())
    end = max(pd.Timestamp(end or legs.exit.max().normalize()), legs.exit.max().normalize())
    _guard(name, end, holdout)

    closes = sessions() + CLOSE
    i0 = closes.searchsorted(legs.entry, side="right")
    i1 = closes.searchsorted(legs.exit, side="left")
    n_mid = np.maximum(i1 - i0, 0)
    mid_pos = np.concatenate([np.arange(a, b) for a, b in zip(i0, i1) if b > a] or [np.array([], int)])
    n = len(legs)
    pts = pd.DataFrame({"leg": np.r_[np.arange(n), np.repeat(np.arange(n), n_mid), np.arange(n)],
                        "kind": np.r_[np.zeros(n, int), np.ones(n_mid.sum(), int), np.full(n, 2)],
                        "ts": np.r_[legs.entry.values, closes.values[mid_pos], legs.exit.values]})
    pts = pts.sort_values(["leg", "kind", "ts"], kind="stable").reset_index(drop=True)
    L = legs.loc[pts.leg].reset_index(drop=True)
    for k in KEYS + ["tid", "qty", "settled"]:
        pts[k] = L[k].values

    px, liquid = source(pts[KEYS + ["ts"]])
    settle = (pts.kind == 2) & pts.settled
    S_fin = official_close().reindex(pd.MultiIndex.from_arrays([pts.symbol, pd.to_datetime(pts.expiry)])).to_numpy()
    intrinsic = np.where(pts.opt == "CE", np.maximum(S_fin - pts.strike, 0),
                         np.where(pts.opt == "PE", np.maximum(pts.strike - S_fin, 0), S_fin))
    pts["px"] = np.where(settle, intrinsic, px)
    bad = pts[(pts.kind != 1) & pts.px.isna()].tid.unique()  # no price at entry/exit -> drop the whole trade
    pts = pts[~pts.tid.isin(bad)].copy()
    pts["px"] = pts.groupby("leg").px.ffill()  # stale mid-life marks only

    q, p = pts.qty.to_numpy(float), pts.px.to_numpy(float)
    is_fut = (pts.opt == "FUT").to_numpy()
    pts["pnl"] = q * pts.groupby("leg").px.diff().fillna(0).to_numpy()
    ent, ext = (pts.kind == 0).to_numpy(), ((pts.kind == 2) & ~pts.settled).to_numpy()
    slip_u = np.where(is_fut, np.maximum(lib.TICK, 1e-4 * p), lib.slippage(p, slip_mult))
    fee_opt, fee_fut = lib.fees(p, np.where(ext, -q, q), "OPT"), lib.fees(p, np.where(ext, -q, q), "FUT")
    trade_cost = np.where(is_fut, fee_fut, fee_opt) + np.abs(q) * slip_u
    ex_stt = np.where(is_fut, 0, lib.exercise_stt(np.nan_to_num(p), q))
    pts["cost"] = np.where(ent | ext, trade_cost, 0) + np.where(settle.loc[pts.index].to_numpy(), ex_stt, 0)
    pts["date"] = pts.ts.dt.normalize()

    days = sessions()[(sessions() >= start) & (sessions() <= end)]
    daily = (pts.pnl - pts.cost).groupby(pts.date).sum().reindex(days, fill_value=0.0)
    trades = (pts.pnl - pts.cost).groupby(pts.tid).sum()
    res = lib.summarize(daily, capital, trades)
    fills = pts.kind != 1
    res.update(name=name, notes=notes, holdout=holdout, slip_mult=slip_mult, gross_pnl=pts.pnl.sum(), costs=pts.cost.sum(),
               cost_share=pts.cost.sum() / max(abs(pts.pnl.sum()), 1e-9), dropped_trades=len(bad),
               stale_fill_frac=float(1 - np.nanmean(pd.Series(liquid).reindex(pts.index).to_numpy()[fills.to_numpy()]))
               if fills.any() else 0.0)
    res["n_trials"] = _n_trials() + 1
    res["dsr"] = lib.deflated_sharpe(daily / capital, res["n_trials"])
    res["by_year"] = {int(y): round(float(v), 4) for y, v in (daily / capital).groupby(daily.index.year).sum().items()}
    if log:
        _log(res)
    return res, daily, trades


def _n_trials():
    f = RUNS / "trials.csv"
    return 0 if not f.exists() else len(pd.read_csv(f).query("holdout == False"))


def _guard(name, end, holdout):
    if not holdout:
        assert end < lib.HOLDOUT, f"{name}: touches holdout (>= {lib.HOLDOUT.date()}); pass holdout=True (once only)"
        return
    f = RUNS / "holdout.csv"
    if f.exists() and name in set(pd.read_csv(f).name):
        raise PermissionError(f"{name} already used its single holdout evaluation")
    RUNS.mkdir(exist_ok=True)
    pd.DataFrame([{"name": name, "at": dt.datetime.now().isoformat(timespec="seconds")}]).to_csv(
        f, mode="a", header=not f.exists(), index=False)


def _log(res):
    RUNS.mkdir(exist_ok=True)
    row = {k: v for k, v in res.items() if k != "by_year"}
    row["by_year"] = json.dumps(res["by_year"])
    row["at"] = dt.datetime.now().isoformat(timespec="seconds")
    f = RUNS / "trials.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(f, index=False)  # tolerates new columns


def show(res):
    keys = ["name", "start", "end", "n_trades", "ann_ret", "ann_vol", "sharpe", "dsr", "max_dd", "worst_day", "hit",
            "profit_factor", "cost_share", "stale_fill_frac", "dropped_trades"]
    print(" | ".join(f"{k}={res[k]:.3f}" if isinstance(res.get(k), float) else f"{k}={res.get(k)}" for k in keys))
    print("   by year:", res["by_year"])
