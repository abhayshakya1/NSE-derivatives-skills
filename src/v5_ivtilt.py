"""V5 (registered it69): IV-tilted S2 premium sizing. F60: entry IV is the one robust correlate of S2's per-cycle
return (NW t 2.1-2.9) -> deploy more premium when entry IV is high. Cycle multiplier m = clip(1 + 0.5*z, 0.5, 1.5),
z = expanding z-score of the selected names' mean entry ATM IV over STRICTLY PRIOR cycles (>= 20 burn-in, m=1 inside).
Panel fo_stock_pre + fo_stock (2006-24, mirrors F60). Returns on MEAN deployed premium. 2 trials: V5_ivtilt_1x/_2x.
Pass: tilt Sharpe > same-run base at 1x AND >= base at 2x AND worst-6 cycles not worse."""
import numpy as np, pandas as pd
import lib
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, backtest, hv, load, select

HALF = BOOK / 2


def run():
    fut, opt = load(files=("fo_stock_pre", "fo_stock"))
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    ses = pd.DatetimeIndex(np.sort(opt.date.unique()))
    iv = info[info.q == 0].groupby("cycle").iv.mean().sort_index()  # mean entry ATM IV of the shorted quintile
    mu, sd, n = iv.expanding().mean().shift(1), iv.expanding().std(ddof=1).shift(1), iv.expanding().count().shift(1)
    m = ((1 + 0.5 * (iv - mu) / sd).clip(0.5, 1.5)).where(n >= 20, 1.0)
    out = {}
    for tag in ("base", "tilt"):
        Px = P if tag == "base" else P.assign(qty=P.qty * P.expiry.map(m).to_numpy())
        denom = HALF * (1.0 if tag == "base" else float(m.reindex(pd.Index(P.expiry.unique())).mean()))
        for mult in (1, 2):
            d, t, g, c, _ = backtest(Px, opt, mult)
            r = (d / denom).reindex(ses[(ses >= d.index.min()) & (ses <= d.index.max())], fill_value=0.0)
            out[tag, mult] = (r, t, denom)
            if tag == "tilt":
                log_trial(f"V5_ivtilt_{mult}x", d / denom, t,
                          "S2 short premium scaled by expanding-z entry IV, clip [0.5,1.5]", sessions=ses)
    w = {}
    for tag in ("base", "tilt"):
        r1, t1, denom = out[tag, 1]
        yrs = r1.groupby(r1.index.year).sum()
        w[tag] = (t1.groupby(level="expiry").sum() / denom).nsmallest(6).sum()
        print(f"{tag}: Sharpe {lib.sharpe(r1):.2f} (2x {lib.sharpe(out[tag, 2][0]):.2f}), years + "
              f"{int((yrs > 0).sum())}/{len(yrs)}, worst-6 cycles {w[tag]:.3f}, straddles {len(t1)}")
    cyc = out["base", 1][1].groupby(level="expiry").sum() / HALF
    print(f"cycles {iv.index.nunique()} ({iv.index.min().date()} -> {iv.index.max().date()}), "
          f"mean m {m.mean():.3f}, m range [{m.min():.2f}, {m.max():.2f}], burn-in {int((n < 20).sum())}, "
          f"corr(m, cycle ret) {np.corrcoef(m.reindex(cyc.index).fillna(1), cyc)[0, 1]:.3f}")
    ok = (lib.sharpe(out["tilt", 1][0]) > lib.sharpe(out["base", 1][0])
          and lib.sharpe(out["tilt", 2][0]) >= lib.sharpe(out["base", 2][0]) and w["tilt"] >= w["base"])
    print("V5 registered bar:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    run()
