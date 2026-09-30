"""Data for the S2 results page (F43): per-cycle, daily and per-quintile series -> runs/s2_report.json. Re-runs the
registered S1/S2 backtests (same code, same data, pre-holdout); logs no new trials."""
import json
import numpy as np, pandas as pd
import bt
from strat_s1_xsvol import BOOK, backtest, hv, load, select

HALF = BOOK / 2

if __name__ == "__main__":
    fut, opt = load()
    P, info = select(fut, opt, hv(fut), spec=(("short", (0,), -1), ("all", (0, 1, 2, 3, 4), -1), ("long", (4,), 1)))
    runs = {"short_q1": ("short", 1, False), "short_q1_slip2x": ("short", 2, False), "short_q1_lag1": ("short", 1, True),
            "short_all": ("all", 1, False), "long_q5": ("long", 1, False)}
    cyc, res = {}, {}
    for k, (side, mult, lag) in runs.items():
        res[k] = backtest(P[P.side == side], opt, mult, lag)
        cyc[k] = res[k][1].groupby(level="expiry").sum() / HALF
    C = pd.DataFrame(cyc).sort_index()
    d, t = res["short_q1"][0], res["short_q1"][1]
    short = P[P.side == "short"].drop_duplicates(["expiry", "symbol"])
    margin = 0.25 * float((short.qty.abs() * short.F).groupby(short.expiry).sum().mean())
    days = bt.sessions()[(bt.sessions() >= d.index.min()) & (bt.sessions() <= d.index.max())]
    eq = d.reindex(days, fill_value=0.0).cumsum() / margin
    dd = (1 + eq) / (1 + eq).cummax() - 1
    ta = res["short_all"][1].reset_index().merge(info.reset_index()[["cycle", "symbol", "q", "iv", "hv"]],
                                                 left_on=["expiry", "symbol"], right_on=["cycle", "symbol"])
    ta["ret"] = ta.pnl * ta.groupby("expiry").symbol.transform("size") / HALF  # each name got HALF/n of premium
    quint = ta.groupby("q").agg(ret=("ret", "mean"), hit=("ret", lambda r: float((r > 0).mean())), iv=("iv", "mean"),
                                hv=("hv", "mean"), n=("ret", "size")).reset_index()
    names = t.groupby(level="symbol").agg(["sum", "size"]).sort_values("sum", ascending=False)
    out = {"margin_capital": margin,
           "cycles": [{"expiry": str(e.date()), **{k: (None if pd.isna(v) else round(float(v), 4)) for k, v in r.items()}}
                      for e, r in C.iterrows()],
           "equity": [{"date": str(x.date()), "eq": round(float(e), 4), "dd": round(float(g), 4)}
                      for x, e, g in zip(eq.index, eq.to_numpy(), dd.to_numpy())][::3],
           "yearly": {str(y): {k: round(float(v), 4) for k, v in r.items()} for y, r in C.groupby(C.index.year).sum().iterrows()},
           "quintiles": quint.round(4).to_dict("records"),
           "names_top": [{"symbol": s, "pnl": round(float(r["sum"])), "times": int(r["size"])} for s, r in names.head(12).iterrows()],
           "names_bottom": [{"symbol": s, "pnl": round(float(r["sum"])), "times": int(r["size"])} for s, r in names.tail(6).iterrows()],
           "worst_cycles": [{"expiry": str(e.date()), "ret": round(float(v), 4)} for e, v in C.short_q1.nsmallest(8).items()],
           "best_cycles": [{"expiry": str(e.date()), "ret": round(float(v), 4)} for e, v in C.short_q1.nlargest(5).items()]}
    (bt.lib.ROOT / "runs/s2_report.json").write_text(json.dumps(out))
    print("cycles", len(C), "| margin ₹", round(margin), "| quintile short returns:", quint.set_index("q").ret.round(3).to_dict())
