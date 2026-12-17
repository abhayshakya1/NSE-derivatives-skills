"""Quant core: Black-76 price/IV/Greeks, NSE trading-time, current cost model, performance metrics.
`python src/lib.py` runs the self-checks."""
import pathlib
import numpy as np, pandas as pd
from scipy.special import ndtr, ndtri

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = 0.065  # ponytail: flat INR rate; <0.5% of premium for T<3m, use a T-bill curve if rate sensitivity ever matters
LOT = {"NIFTY": 65, "BANKNIFTY": 30, "FINNIFTY": 60, "MIDCPNIFTY": 120, "NIFTYNXT50": 25,
       "SENSEX": 20, "BANKEX": 30}  # NSE/BSE lots as of 2026-09
TICK = 0.05
W_OVERNIGHT = 0.50  # share of a session's option time value priced overnight; fit on real 1-min tape Jul-Sep 2026 (V1)
E_EXTRA_DAY = 0.15  # extra time value per non-trading calendar day inside a gap (weekend = 2); from Monday bias, V1b
SESSION_MIN = 375  # 09:15-15:30
HOLDOUT = pd.Timestamp("2025-01-01")


# ---------- Black-76 (European options on a forward; NSE index options are European, cash-settled) ----------
def _d1(F, K, T, s):
    sT = s * np.sqrt(T)
    return (np.log(F / K) + 0.5 * sT * sT) / sT, sT


def black76(F, K, T, sigma, is_call, r=R):
    F, K, T, sigma, is_call = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma, is_call)))
    df = np.exp(-r * T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, sT = _d1(F, K, T, sigma)
        d2 = d1 - sT
        call = df * (F * ndtr(d1) - K * ndtr(d2))
        put = df * (K * ndtr(-d2) - F * ndtr(-d1))
    px = np.where(is_call, call, put)
    intrinsic = df * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    return np.where((T <= 0) | (sigma <= 0), intrinsic, px)


def greeks(F, K, T, sigma, is_call, r=R):
    """delta (per 1 pt of F), gamma, vega (per 1.00 vol), theta (per year, holding sigma)."""
    F, K, T, sigma, is_call = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma, is_call)))
    df = np.exp(-r * T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, sT = _d1(F, K, T, sigma)
        pdf = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi)
        delta = np.where(is_call, df * ndtr(d1), -df * ndtr(-d1))
        gamma = df * pdf / (F * sT)
        vega = df * F * pdf * np.sqrt(T)
        theta = -df * F * pdf * sigma / (2 * np.sqrt(T)) + r * black76(F, K, T, sigma, is_call, r)
    return delta, gamma, vega, theta


def implied_vol(price, F, K, T, is_call, r=R, iters=50):
    """Vectorized bisection. NaN where price is outside no-arbitrage bounds."""
    price, F, K, T, is_call = np.broadcast_arrays(*map(lambda x: np.asarray(x, float), (price, F, K, T, is_call)))
    is_call = is_call.astype(bool)
    lo, hi = np.full(price.shape, 1e-4), np.full(price.shape, 5.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_high = black76(F, K, T, mid, is_call, r) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    iv = 0.5 * (lo + hi)
    df = np.exp(-r * T)
    intrinsic = df * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = df * np.where(is_call, F, K)
    bad = (T <= 0) | (price <= intrinsic + 1e-9) | (price >= upper) | (iv > 4.99)
    return np.where(bad, np.nan, iv)


# ---------- trading time: T in years of 252 sessions; overnight gap = W_OVERNIGHT of a session ----------
def _holidays():
    f = ROOT / "data/raw/nse_fo/holidays.txt"
    return np.array(sorted(f.read_text().split()), dtype="datetime64[D]") if f.exists() else np.array([], dtype="datetime64[D]")


HOLIDAYS = _holidays()


def tau(ts, expiry):
    """Years (252-session basis) from timestamp(s) ts to expiry session close (15:30).
    ts at 15:30 (or a bare date) means end of that session. Each future session counts 1 (overnight W + intraday 1-W),
    each non-trading calendar day (weekend/holiday) adds E_EXTRA_DAY."""
    ts = pd.DatetimeIndex(np.atleast_1d(ts))
    exp = pd.DatetimeIndex(np.atleast_1d(expiry)).normalize()
    day = ts.normalize()
    mins = (ts - day).total_seconds().to_numpy() / 60 - 555  # minutes since 09:15
    mins = np.where((ts == day), SESSION_MIN, np.clip(mins, 0, SESSION_MIN))  # bare date == session end
    left_today = (1 - W_OVERNIGHT) * (SESSION_MIN - mins) / SESSION_MIN
    later = np.busday_count((day + pd.Timedelta(days=1)).values.astype("datetime64[D]"),
                            (exp + pd.Timedelta(days=1)).values.astype("datetime64[D]"), holidays=HOLIDAYS)
    cal = (exp - day).days.to_numpy()  # calendar days to expiry; cal - later = non-trading days still ahead
    t = np.where(day > exp, 0.0, left_today + np.maximum(later, 0) + E_EXTRA_DAY * np.maximum(cal - later, 0))
    return t / 252


# ---------- costs (Upstox + NSE + govt, as of 2026-09) ----------
def fee_parts(price, qty, inst="OPT"):
    """The charges of one executed order, part by part (rupees). qty signed (+buy/-sell) in units."""
    price, qty = np.asarray(price, float), np.asarray(qty, float)
    value = price * np.abs(qty)
    buy, sell = qty > 0, qty < 0
    if inst == "OPT":
        brokerage = np.where(qty != 0, 20.0, 0.0)
        exch, stt, stamp = 0.0003553 * value, 0.0015 * value * sell, 0.00003 * value * buy
    else:  # FUT
        brokerage = np.where(qty != 0, np.minimum(20.0, 0.0005 * value), 0.0)
        exch, stt, stamp = 0.0000183 * value, 0.0005 * value * sell, 0.00002 * value * buy
    sebi = 1e-6 * value
    return {"brokerage": brokerage, "exchange": exch, "sebi": sebi, "stt": stt, "stamp": stamp,
            "gst": 0.18 * (brokerage + exch + sebi)}


def fees(price, qty, inst="OPT"):
    """Charges for one executed order. qty signed (+buy/-sell) in units. Returns rupees (>0)."""
    return sum(fee_parts(price, qty, inst).values())


def exercise_stt(intrinsic, qty):
    """STT paid by the holder of a long ITM option settled at expiry (0.15% of intrinsic value)."""
    return 0.0015 * np.asarray(intrinsic) * np.maximum(np.asarray(qty, float), 0)


def slippage(price, mult=1.0):
    """Per-unit adverse fill vs mark = 1.5x the quoted half-spread. Half-spread ~ 0.0058*(p/2.5)^0.909, fit on 5,544 live
    NIFTY depth quotes (2026-09-30, C1/F32); previously Roll-based 0.0215*(p/2.5)^0.63 (F6). Rs 150 option -> 0.36/unit.
    Reflects 2026 liquidity (older years were likely wider). mult=2 for stress."""
    return mult * np.maximum(TICK / 2, 1.5 * 0.0058 * (np.asarray(price, float) / 2.5) ** 0.909)


# ---------- metrics ----------
def sharpe(daily):
    s = daily.std()
    return 0.0 if s == 0 else daily.mean() / s * np.sqrt(252)


def deflated_sharpe(daily, n_trials, sr_var=None):
    """Bailey & Lopez de Prado: P(true SR > 0) after selecting the best of n_trials. Daily returns in."""
    from scipy.stats import skew, kurtosis
    x = np.asarray(daily, float); n = len(x)
    if n < 30 or x.std() == 0:
        return float("nan")
    sr = x.mean() / x.std()  # per-period
    sr_var = sr_var if sr_var is not None else 1.0 / n  # variance of SR estimates across trials (fallback: sampling var)
    g = 0.5772156649
    n_trials = max(int(n_trials), 1)
    sr0 = 0.0 if n_trials == 1 else np.sqrt(sr_var) * ((1 - g) * ndtri(1 - 1 / n_trials) + g * ndtri(1 - 1 / (n_trials * np.e)))
    denom = np.sqrt(max(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr * sr, 1e-12))
    return float(ndtr((sr - sr0) * np.sqrt(n - 1) / denom))


def ols_nw(y, X, lags=5):
    """OLS with an intercept; returns (coefs, Newey-West HAC t-stats, R^2). X: 2-D array without the constant."""
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for L in range(1, lags + 1):
        G = Xe[L:].T @ Xe[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    return b, b / np.sqrt(np.diag(XtXi @ S @ XtXi)), 1 - e.var() / y.var()


def summarize(daily_pnl, capital, trades=None):
    """daily_pnl: Series of rupee PnL indexed by session date (0 on flat days). trades: per-trade net PnL Series."""
    ret = daily_pnl / capital
    eq = capital + daily_pnl.cumsum()
    dd = (eq / eq.cummax() - 1).min()
    out = {"start": str(daily_pnl.index.min().date()), "end": str(daily_pnl.index.max().date()),
           "days": len(ret), "ann_ret": ret.mean() * 252, "ann_vol": ret.std() * np.sqrt(252), "sharpe": sharpe(ret),
           "max_dd": dd, "worst_day": ret.min(), "best_day": ret.max(), "total_pnl": daily_pnl.sum()}
    if trades is not None and len(trades):
        wins, losses = trades[trades > 0], trades[trades <= 0]
        out.update(n_trades=len(trades), hit=len(wins) / len(trades), avg_win=wins.mean() if len(wins) else 0,
                   avg_loss=losses.mean() if len(losses) else 0,
                   profit_factor=wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf)
    return out


if __name__ == "__main__":
    # Hull Example (BSM): S=42, K=40, r=10%, sigma=20%, T=0.5 -> c=4.76, p=0.81. Black-76 with F = S e^{rT} must match.
    F = 42 * np.exp(0.1 * 0.5)
    c, p = black76(F, 40, 0.5, 0.2, True, r=0.1), black76(F, 40, 0.5, 0.2, False, r=0.1)
    assert round(float(c), 2) == 4.76 and round(float(p), 2) == 0.81, (c, p)
    assert abs((c - p) - np.exp(-0.05) * (F - 40)) < 1e-10  # put-call parity
    sig = np.array([0.08, 0.15, 0.3, 0.6, 1.2])
    for call in (True, False):
        px = black76(22800, 23000, 3 / 252, sig, call)
        assert np.allclose(implied_vol(px, 22800, 23000, 3 / 252, call), sig, atol=1e-8)
    d, g, v, th = greeks(22800, 22800, 5 / 252, 0.15, True)
    bump = (black76(22801, 22800, 5 / 252, 0.15, True) - black76(22799, 22800, 5 / 252, 0.15, True)) / 2
    assert abs(d - bump) < 1e-6 and abs(v - (black76(22800, 22800, 5 / 252, 0.1501, True) - black76(22800, 22800, 5 / 252, 0.1499, True)) / 0.0002) < 1e-3
    assert np.isnan(implied_vol(0.01, 22800, 22000, 3 / 252, True))  # below intrinsic -> NaN
    # trading time: Tue expiry. Mon close -> 1 session; Tue 09:15 -> 1-W; Tue 15:30 -> 0; Fri close -> 2 sessions + weekend
    e = pd.Timestamp("2026-09-29")
    assert np.allclose(tau(["2026-09-28", "2026-09-29 09:15", "2026-09-29 15:30", "2026-09-25"], [e] * 4) * 252,
                       [1, 1 - W_OVERNIGHT, 0, 2 + 2 * E_EXTRA_DAY])
    # costs: buy 65 NIFTY @100, sell @110 -> brokerage 40, exch 0.0003553*13650, stt 0.0015*7150, stamp 0.00003*6500
    tot = fees(100, 65) + fees(110, -65)
    exp_tot = 40 + 0.0003553 * 13650 + 1e-6 * 13650 + 0.0015 * 7150 + 0.00003 * 6500 + 0.18 * (40 + 0.0003553 * 13650 + 1e-6 * 13650)
    assert abs(tot - exp_tot) < 1e-9, (tot, exp_tot)
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(0, 0.01, 1000))
    assert deflated_sharpe(noise, 1) < 0.95 and deflated_sharpe(noise + 0.003, 1) > 0.95 > deflated_sharpe(noise + 0.001, 500)
    print("lib self-checks passed; round-trip fees on 1 NIFTY lot @100->110:", round(float(tot), 2))
