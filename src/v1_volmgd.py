"""V1 (registered it74): vol-managed S2 premium sizing (Moreira-Muir 2017). Cycle multiplier
m = clip(med/sigma22, 0.5, 1.5): sigma22 = 22-session annualized RV of NIFTY near-month futures at entry
(strictly prior), med = expanding median over prior cycles (>= 20 burn-in, m=1 inside). Mirrors v5_ivtilt's
harness. 2 trials V1_volmgd_1x/_2x. Pass: managed Sharpe > base at 1x AND >= base at 2x AND worst-6 not worse."""
import numpy as np
import pandas as pd

import lib
from ml_m1 import log_trial
from strat_a1_fractal import front_futures
from strat_s1_xsvol import BOOK, backtest, cycles, hv, load, select

HALF = BOOK / 2


def run():
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    ses = pd.DatetimeIndex(np.sort(opt.date.unique()))

    close, _, _ = front_futures("NIFTY")
    sig22 = (np.log(close).diff().rolling(22).std() * np.sqrt(252)).shift(1)  # strictly prior at entry
    cyc_t0 = pd.Series({E: t0 for _, _, E, t0, _, _ in cycles(opt)})  # cycle -> entry session
    entry = cyc_t0.reindex(pd.Index(sorted(info[info.q == 0].cycle.unique()))).dropna().sort_index()
    s = pd.Series(sig22.reindex(entry.to_numpy(), method="ffill").to_numpy(), entry.index)
    med, n = s.expanding().median().shift(1), s.expanding().count().shift(1)
    m = (med / s).clip(0.5, 1.5).where(n >= 20, 1.0).fillna(1.0)

    out, w = {}, {}
    for tag in ("base", "mgd"):
        Px = P if tag == "base" else P.assign(qty=P.qty * P.expiry.map(m).to_numpy())
        denom = HALF * (1.0 if tag == "base" else float(m.reindex(pd.Index(P.expiry.unique())).mean()))
        for mult in (1, 2):
            d, t, g, c, _ = backtest(Px, opt, mult)
            r = (d / denom).reindex(ses[(ses >= d.index.min()) & (ses <= d.index.max())], fill_value=0.0)
            out[tag, mult] = (r, t, denom)
            if tag == "mgd":
                log_trial(f"V1_volmgd_{mult}x", d / denom, t,
                          "S2 short premium scaled by med/sigma22 NIFTY RV, clip [0.5,1.5]", sessions=ses)
    for tag in ("base", "mgd"):
        r1, t1, denom = out[tag, 1]
        yrs = r1.groupby(r1.index.year).sum()
        w[tag] = (t1.groupby(level="expiry").sum() / denom).nsmallest(6).sum()
        print(f"{tag}: Sharpe {lib.sharpe(r1):.2f} (2x {lib.sharpe(out[tag, 2][0]):.2f}), years + "
              f"{int((yrs > 0).sum())}/{len(yrs)}, worst-6 cycles {w[tag]:.3f}, straddles {len(t1)}")
    cyc = out["base", 1][1].groupby(level="expiry").sum() / HALF
    print(f"mean m {m.mean():.3f}, range [{m.min():.2f}, {m.max():.2f}], "
          f"corr(m, cycle ret) {np.corrcoef(m.reindex(cyc.index).fillna(1), cyc)[0, 1]:.3f}")
    ok = (lib.sharpe(out["mgd", 1][0]) > lib.sharpe(out["base", 1][0])
          and lib.sharpe(out["mgd", 2][0]) >= lib.sharpe(out["base", 2][0]) and w["mgd"] >= w["base"])
    print("V1 registered bar:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    run()
