"""AV1: anytime-valid promotion gates (registered 2026-11-05, owner yes; see RESEARCH.md Queue).

(a) Empirical-Bernstein confidence sequence (Waudby-Smith--Ramdas 2020) + one-sided betting e-process
    for mean net P&L per cycle, cycle = the unit, truncation at a registered max-loss bound.
(b) Retrospective on every P1 variant's forward paper series (runs/paper/ledger.csv, Aug 2026 -> present):
    always-valid 95% CS today vs naive t CI; would any verdict-to-date change?
(c) Calibration on backtest_ref.json cycle distributions: type-I (false pass) under per-cycle monitoring
    for naive repeated t (mean>0 & t>1.5, the registered rule) vs CS/e-gate; power at 26 and 52 looks.

Analysis only: no trials, no holdout, no orders.
"""
import json
import numpy as np
import pandas as pd
import lib

ALPHA = 0.05
rng = np.random.default_rng(11)


def bounds(ref):
    """Truncation bounds from the backtest reference distribution: max-loss = 1.5x worst backtest
    cycle, max-gain = 1.5x best (short premium gain is premium-bounded anyway). Pre-stated rule."""
    r = np.asarray(ref, float)
    return 1.5 * r.min() - 1e-9, 1.5 * r.max() + 1e-9


def eb_cs(X, lo, hi):
    """WSR empirical-Bernstein CS, vectorized over rows (sims). X: (S, T) raw P&L, clipped to [lo,hi].
    Returns (lower, upper): (S, T) running 1-alpha CS for the mean, in raw units."""
    Z = (np.clip(X, lo, hi) - lo) / (hi - lo)
    S, T = Z.shape
    t = np.arange(1, T + 1)
    cz = np.cumsum(Z, 1)
    muhat = (0.5 + cz) / (t + 1)                      # shrunk running mean, used predictably
    mu_prev = np.concatenate([np.full((S, 1), 0.5), muhat[:, :-1]], 1)
    dev2 = (Z - mu_prev) ** 2
    sig2 = (0.25 + np.cumsum(dev2, 1)) / (t + 1)
    sig2_prev = np.concatenate([np.full((S, 1), 0.25), sig2[:, :-1]], 1)
    lam = np.minimum(np.sqrt(2 * np.log(2 / ALPHA) / (sig2_prev * t * np.log(t + 1))), 0.5)
    v = 4 * dev2
    psi = (-np.log1p(-lam) - lam) / 4
    clam = np.cumsum(lam, 1)
    center = np.cumsum(lam * Z, 1) / clam
    width = (np.log(2 / ALPHA) + np.cumsum(v * psi, 1)) / clam
    low = np.maximum(center - width, 0.0) * (hi - lo) + lo
    up = np.minimum(center + width, 1.0) * (hi - lo) + lo
    return low, up


def e_process(X, lo, hi, mu0=0.0):
    """One-sided betting e-process for H1: mean > mu0 (reject H0 when E >= 1/alpha). (S, T) -> E paths."""
    Z = (np.clip(X, lo, hi) - lo) / (hi - lo)
    m0 = (mu0 - lo) / (hi - lo)
    S, T = Z.shape
    t = np.arange(1, T + 1)
    cz = np.cumsum(Z, 1)
    muhat = (0.5 + cz) / (t + 1)
    mu_prev = np.concatenate([np.full((S, 1), 0.5), muhat[:, :-1]], 1)
    sig2 = (0.25 + np.cumsum((Z - mu_prev) ** 2, 1)) / (t + 1)
    sig2_prev = np.concatenate([np.full((S, 1), 0.25), sig2[:, :-1]], 1)
    lam = np.sqrt(2 * np.log(1 / ALPHA) / (sig2_prev * t * np.log(t + 1)))
    lam = np.clip(lam, 0.0, 0.75 / max(m0, 1e-9))     # keep 1 + lam*(z - m0) > 0
    return np.exp(np.cumsum(np.log1p(lam * (Z - m0)), 1))


def t_stats(X):
    """Running mean and t-stat per look (ddof=1), (S, T)."""
    t = np.arange(1, X.shape[1] + 1)
    m = np.cumsum(X, 1) / t
    ex2 = np.cumsum(X ** 2, 1) / t
    sd = np.sqrt(np.maximum(ex2 - m ** 2, 0) * t / np.maximum(t - 1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = m / sd * np.sqrt(t)
    return m, np.nan_to_num(ts)


def gates(X, lo, hi):
    """Per-sim booleans: did each gate ever pass within T looks (min 4 obs for t)."""
    m, ts = t_stats(X)
    rep_t = ((m > 0) & (ts > 1.5) & (np.arange(1, X.shape[1] + 1) >= 4)).any(1)
    low, _ = eb_cs(X, lo, hi)
    cs = (low > 0).any(1)
    ev = (e_process(X, lo, hi) >= 1 / ALPHA).any(1)
    return rep_t, cs, ev


def forward_cycles():
    """Per-variant forward cycle P&L series from the paper ledger (closed legs only), in entry order."""
    led = pd.read_csv(lib.ROOT / "runs/paper/ledger.csv")
    led = led[led.status == "closed"]
    out = {}
    for (v, s), g in led.groupby(["variant", "symbol"]):
        key = f"{v}|cycle" if v == "stock_short_rich" else f"{v}|{s}"
        cyc = g.groupby("entry_date").pnl.sum().sort_index()
        prev = out.get(key)
        out[key] = cyc if prev is None else prev.add(cyc, fill_value=0).sort_index()
    return out


def main():
    ref = json.load(open(lib.ROOT / "runs/paper/backtest_ref.json"))
    fwd = forward_cycles()

    print("=== (b) retrospective: forward series, naive t CI vs always-valid CS (95%) ===")
    for key, cyc in sorted(fwd.items()):
        r = ref.get(key)
        if r is None or len(cyc) < 2:
            print(f"{key:35s} n={len(cyc)}  (skipped: no ref or n<2)")
            continue
        lo, hi = bounds(r)
        x = cyc.to_numpy()[None, :]
        n = x.shape[1]
        m, ts = t_stats(x)
        mean, tval = m[0, -1], ts[0, -1]
        se = mean / tval * 1 if tval else np.nan
        sd = x.std(ddof=1)
        ci = 1.96 * sd / np.sqrt(n)
        low, up = eb_cs(x, lo, hi)
        E = e_process(x, lo, hi)[0, -1]
        rep_t, cs_p, ev_p = gates(x, lo, hi)
        print(f"{key:35s} n={n:2d} mean={mean:10.0f} t={tval:5.2f} "
              f"tCI=[{mean-ci:9.0f},{mean+ci:9.0f}] CS=[{low[0,-1]:9.0f},{up[0,-1]:9.0f}] "
              f"E={E:7.2f} pass(t/CS/e)={int(rep_t[0])}/{int(cs_p[0])}/{int(ev_p[0])}")

    print("\n=== (c) calibration: 5000 sims, per-cycle monitoring over 52 looks ===")
    print(f"{'variant':35s} {'fp_t':>6s} {'fp_CS':>6s} {'fp_e':>6s} "
          f"{'pow26_t1':>8s} {'pow26_CS':>8s} {'pow26_e':>8s} {'pow52_CS':>8s} {'pow52_e':>8s}  delta")
    sims = 5000
    agg = []
    for key, r in sorted(ref.items()):
        r = np.asarray(r, float)
        lo, hi = bounds(r)
        c = r - r.mean()                              # H0: zero-mean
        sd = c.std(ddof=1)
        X0 = rng.choice(c, (sims, 52))
        fp_t, fp_cs, fp_e = (g.mean() for g in gates(X0, lo, hi))
        row = [key, fp_t, fp_cs, fp_e]
        for delta in (0.25 * sd,):
            Xa = rng.choice(c, (sims, 52)) + delta
            # single-look registered t at n=26 (the honest fixed-horizon comparator)
            m, ts = t_stats(Xa[:, :26])
            pow_t1 = ((m[:, -1] > 0) & (ts[:, -1] > 1.5)).mean()
            g26 = gates(Xa[:, :26], lo, hi)
            g52 = gates(Xa, lo, hi)
            row += [pow_t1, g26[1].mean(), g26[2].mean(), g52[1].mean(), g52[2].mean(), delta]
        print(f"{row[0]:35s} {row[1]:6.3f} {row[2]:6.3f} {row[3]:6.3f} "
              f"{row[4]:8.3f} {row[5]:8.3f} {row[6]:8.3f} {row[7]:8.3f} {row[8]:8.3f}  {row[9]:.0f}")
        agg.append(row[1:9])
    a = np.array(agg)
    print(f"\nmedians: fp_t={np.median(a[:,0]):.3f} fp_CS={np.median(a[:,1]):.3f} fp_e={np.median(a[:,2]):.3f} "
          f"pow26_t1={np.median(a[:,3]):.3f} pow26_CS={np.median(a[:,4]):.3f} pow26_e={np.median(a[:,5]):.3f}")
    ok = (np.median(a[:, 1]) <= 0.05 and np.median(a[:, 2]) <= 0.05 and np.median(a[:, 0]) > 0.10
          and (np.median(a[:, 3]) - max(np.median(a[:, 4]), np.median(a[:, 5]))) <= 0.15)
    print(f"PASS BAR (fp e/CS<=5% where repeated-t>10%, 26w power loss <=15pts): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
