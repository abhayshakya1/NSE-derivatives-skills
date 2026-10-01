"""R1 (registered it44): tail control for S2. (a) R1_vix: skip cycles whose entry-day India VIX is above the 80th
percentile of its prior 250 closes; (b) R1_fly: long OTM wings at K +- 2 sigma*F on every S2 straddle (iron fly).
Same names, mechanics, costs and sample as S2 (pre-holdout)."""
import numpy as np, pandas as pd
import bt, lib
from ml_m1 import log_trial
from strat_s1_xsvol import BOOK, backtest, hv, load, select
from strat_h4k import vix

HALF = BOOK / 2


def add_wings(P, opt, info):
    """Iron-fly legs: S2 short legs plus long wings at the listed strikes just beyond K +- 2 sigma*F. A wing must have
    a price that day (close if traded, else settle > 0) or the whole name leaves this variant."""
    o = opt[opt.date.isin(P.t0.unique()) & opt.symbol.isin(P.symbol.unique())]
    o = o.assign(px=np.where(o.contracts > 0, o.close, np.where(o.settle > 0, o.settle, np.nan)))
    chains = {k: g for k, g in o.groupby(["date", "symbol", "expiry"])}
    keep, wings, dropped, risk = [], [], 0, []
    for (E, sym), legs in P.groupby(["expiry", "symbol"]):
        t0, r = legs.t0.iloc[0], info[info.cycle == E].loc[sym]
        g = chains.get((t0, sym, E))
        d = 2 * r.iv * np.sqrt(float(lib.tau(t0, E)[0])) * r.F
        c = None if g is None else g[(g.opt == "CE") & (g.strike >= r.strike + d)].sort_values("strike").head(1)
        p = None if g is None else g[(g.opt == "PE") & (g.strike <= r.strike - d)].sort_values("strike").tail(1)
        if g is None or c.empty or p.empty or c.px.isna().any() or p.px.isna().any():
            dropped += 1
            continue
        q = abs(legs.qty.iloc[0])
        base = legs.iloc[0].to_dict()
        keep.append(legs)
        wings += [{**base, "strike": float(c.strike.iloc[0]), "opt": "CE", "qty": q, "wing": True},
                  {**base, "strike": float(p.strike.iloc[0]), "opt": "PE", "qty": q, "wing": True}]
        credit = r.ce + r.pe - float(c.px.iloc[0]) - float(p.px.iloc[0])
        risk.append((E, q * (max(float(c.strike.iloc[0]) - r.strike, r.strike - float(p.strike.iloc[0])) - credit)))
    F = pd.concat(keep + [pd.DataFrame(wings)], ignore_index=True)
    F["wing"] = F["wing"].astype("boolean").fillna(False).astype(bool)
    return F, dropped, pd.DataFrame(risk, columns=["expiry", "max_loss"]).groupby("expiry").max_loss.sum()


def stats(name, d, t, capital, log=True):
    days = bt.sessions()[(bt.sessions() >= d.index.min()) & (bt.sessions() <= d.index.max())]
    cum = d.reindex(days, fill_value=0.0).cumsum()
    res = log_trial(name, d / HALF, t, "R1 S2 tail control") if log else {"sharpe": lib.sharpe(d.reindex(days, fill_value=0.0))}
    return {"variant": name, "sharpe": res["sharpe"], "worst_cycle_lakh": t.groupby(level="expiry").sum().min() / 1e5,
            "max_dd_lakh": float((cum - cum.cummax()).min()) / 1e5, "margin_lakh": capital / 1e5,
            "ann_on_margin": float(d.sum()) / capital / (len(days) / 252), "dsr": res.get("dsr", np.nan)}


if __name__ == "__main__":
    fut, opt = load()
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1),))
    st = P.drop_duplicates(["expiry", "symbol"])
    naked = 0.25 * float((st.qty.abs() * st.F).groupby(st.expiry).sum().mean())
    rows = [stats("S2_base", *backtest(P, opt)[:2], naked, log=False)]
    q80 = vix.shift(1).rolling(250, min_periods=120).quantile(0.8)
    calm = ((vix <= q80) | q80.isna())
    Pv = P[P.t0.map(calm).fillna(True).astype(bool)]
    print("R1_vix skips", P.expiry.nunique() - Pv.expiry.nunique(), "of", P.expiry.nunique(), "cycles:",
          sorted(set(P.expiry.dt.strftime("%Y-%m")) - set(Pv.expiry.dt.strftime("%Y-%m"))))
    rows.append(stats("R1_vix", *backtest(Pv, opt)[:2], naked))
    Fly, dropped, max_loss = add_wings(P, opt, info)
    print(f"R1_fly: {dropped} of {P.groupby(['expiry', 'symbol']).ngroups} straddles dropped (unpriced wing)")
    rows.append(stats("R1_fly", *backtest(Fly, opt)[:2], float(max_loss.mean())))
    rows.append(stats("R1_fly_slip2x", *backtest(Fly, opt, 2)[:2], float(max_loss.mean())))
    R = pd.DataFrame(rows).set_index("variant")
    print(R.round(3).to_string())
    b = R.loc["S2_base"]
    def ok(v):
        r = R.loc[v]
        return (r.sharpe >= 0.8 * b.sharpe and abs(r.worst_cycle_lakh) <= 0.7 * abs(b.worst_cycle_lakh)
                and abs(r.max_dd_lakh) <= 0.7 * abs(b.max_dd_lakh))
    print("R1_vix registered bar:", "PASS" if ok("R1_vix") else "FAIL")
    print("R1_fly registered bar:", "PASS" if ok("R1_fly") and R.sharpe["R1_fly_slip2x"] >= 0.8 else "FAIL")
