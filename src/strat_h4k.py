"""H4k: pre-registered overlays on the seller strategies (it31): (a) VIX filter — skip if VIX > prior-250-session 80th pct;
(b) stop — exit at a close where the short strangle is worth > 3x the premium (loss > 2x premium). H4d = E-1 1σ strangle
(1 session: stop is a no-op), H4g = n=3 1σ strangle. Logged: H4d+a, H4g+a, H4g+b, H4g+a+b per index."""
import numpy as np, pandas as pd
import bt, lib
from strat_h4gh import with_n, ses
from c1_rerun import strangle_legs
from strat_h4c_ironfly import CAPITAL

vix = pd.read_parquet(lib.ROOT / "data/processed/index_daily.parquet").query("symbol == 'VIX'").set_index("date").close.sort_index()
q80 = vix.shift(1).rolling(250, min_periods=120).quantile(0.8)
calm = (vix <= q80) | q80.isna()


def apply_stop(legs, sym):
    """Move exits earlier where the strangle's close value exceeds 3x the entry premium at an intermediate session close."""
    px = bt.fo().query("symbol == @sym and inst == 'OPT'").set_index(["date", "expiry", "strike", "opt"]).close
    px = px[~px.index.duplicated()]
    out = []
    for tid, g in legs.groupby("tid"):
        d0, E = g.entry.iloc[0], g.expiry.iloc[0]
        prem = sum(px.get((d0, E, r.strike, r.opt), np.nan) for r in g.itertuples())
        new_exit = g.exit.iloc[0]
        for s in ses[(ses > d0) & (ses < E)]:
            v = sum(px.get((s, E, r.strike, r.opt), np.nan) for r in g.itertuples())
            if np.isfinite(v) and np.isfinite(prem) and v > 3 * prem:
                new_exit = s; break
        out.append(g.assign(exit=new_exit))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    rows = []
    for sym in ("NIFTY", "BANKNIFTY"):
        s = with_n(sym)
        e1 = s[(s.n == 1) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        n3 = s[(s.n == 3) & (s.expiry < lib.HOLDOUT)].reset_index(drop=True)
        variants = {
            f"H4k_H4d_vix_{sym}": strangle_legs(e1[e1.date.map(calm).fillna(True).astype(bool)], sym),
            f"H4k_H4g_vix_{sym}": strangle_legs(n3[n3.date.map(calm).fillna(True).astype(bool)], sym),
            f"H4k_H4g_stop_{sym}": apply_stop(strangle_legs(n3, sym), sym),
            f"H4k_H4g_vix_stop_{sym}": apply_stop(strangle_legs(n3[n3.date.map(calm).fillna(True).astype(bool)], sym), sym)}
        for name, legs in variants.items():
            res, _, _ = bt.run(legs, name, CAPITAL, notes="pre-registered overlay on seller strategy")
            rows.append({"variant": name, "trades": res.get("n_trades"), "sharpe": res["sharpe"], "ann": res["ann_ret"],
                         "max_dd": res["max_dd"], "worst_day": res["worst_day"],
                         "yrs_pos": f"{sum(v > 0 for v in res['by_year'].values())}/{len(res['by_year'])}", "dsr": res["dsr"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("baselines (F26/F32 C1): NIFTY H4d 0.56, H4g 0.47 | BANKNIFTY H4d 0.72, H4g 1.20")
