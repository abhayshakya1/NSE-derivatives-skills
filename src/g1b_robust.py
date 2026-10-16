"""G1b (registered it78): robustness of the F71 TabPFN cycle-skip pass. (a) feature-drop stability x9 + one
burn-in label-shuffle, (b) daily-level Sharpe with skipped cycles' days zeroed, (c) DSR filtered vs base.
Pass: daily filt Sharpe > base AND >=6/9 drop-runs keep a majority of the baseline skips AND DSR filt > base.
1 trial: G1b_tabpfn_robust."""
import numpy as np
import pandas as pd

import lib
from g1_cycleskip import build_panel, models, walk_forward
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, backtest, cycles, hv, load, select

HALF = BOOK / 2


def tab():
    return models()["G1_tabpfn"]


def skipped(X, y, fp):
    p = walk_forward(X, y, fp)
    return set(p[p < 0.5].index), p


def run():
    X, y, ret = build_panel()
    S0, p0 = skipped(X, y, tab())
    print(f"baseline: {len(S0)} skipped of {len(p0)} OOS cycles:", sorted(d.date() for d in S0), flush=True)

    # (a) stability
    keep_major = 0
    for col in X.columns:
        S, _ = skipped(X.drop(columns=[col]), y, tab())
        ov = len(S & S0) / max(1, len(S0))
        keep_major += ov > 0.5
        print(f"drop {col:8s}: {len(S)} skipped, overlap {ov:.0%}", flush=True)
    ysh = y.copy()
    tailswap = ysh.iloc[50:60].sample(frac=1, random_state=0).to_numpy()
    ysh.iloc[50:60] = tailswap
    Ssh, _ = skipped(X, ysh, tab())
    print(f"burn-in label shuffle: {len(Ssh)} skipped, overlap {len(Ssh & S0) / max(1, len(S0)):.0%}", flush=True)

    # (b) daily-level: zero the skipped cycles' days
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    d, t, *_ = backtest(P, opt, 1)
    cyc_t0 = pd.Series({E: t0 for _, _, E, t0, _, _ in cycles(opt)})
    d = d[d.index >= p0.index.min() - pd.Timedelta(days=45)]  # OOS era only
    mask = pd.Series(1.0, d.index)
    for E in S0:
        t0 = cyc_t0.get(E)
        if t0 is not None:
            mask[(d.index > t0) & (d.index <= E)] = 0.0
    base_d, filt_d = d / HALF, (d * mask) / HALF
    sh_b, sh_f = lib.sharpe(base_d), lib.sharpe(filt_d)
    n_tr = 4  # G1 logit/gbm/tabpfn + this
    dsr_b, dsr_f = lib.deflated_sharpe(base_d, n_tr), lib.deflated_sharpe(filt_d, n_tr)
    print(f"daily: base Sharpe {sh_b:.2f} DSR {dsr_b:.2f} -> filtered {sh_f:.2f} DSR {dsr_f:.2f}", flush=True)
    log_trial("G1b_tabpfn_robust", filt_d, t, "daily S2 with F71 TabPFN-skipped cycles zeroed")

    ok = sh_f > sh_b and keep_major >= 6 and dsr_f > dsr_b
    print(f"G1b bar: daily {sh_f:.2f}>{sh_b:.2f}? {sh_f > sh_b} | stability {keep_major}/9>=6? {keep_major >= 6} | "
          f"DSR {dsr_f:.2f}>{dsr_b:.2f}? {dsr_f > dsr_b} :: {'PASS' if ok else 'FAIL -> F71 pass was luck, G1 closed'}")


if __name__ == "__main__":
    run()
