"""H15 (registered it45): failed breakdown -> reclaim, long. A level known at 09:15 (previous close, previous session
low, or a round 100 within 1% of the open) that NIFTY opens below: if the first 15 one-minute closes stay below it and a
close reclaims it by 11:59, buy at the next bar's close; exit 15:20 (A) or on a close below the pre-signal low (B).
Futures proxy with the H3 cost model and a long ATM call priced by bt.model_source; 2016-2024 (pre-holdout)."""
import numpy as np, pandas as pd
import bt, lib
from ml_m1 import log_trial

SYM, CAPITAL = "NIFTY", 5e5


def signals(m, pc):
    prev_low = m.low.groupby(m.index.normalize()).min().shift(1)
    out = []
    for day, g in m.groupby(m.index.normalize()):
        t = g.index.strftime("%H:%M")
        if len(g) < 300 or "15:20" not in t or pd.isna(pc.get(day)) or pd.isna(prev_low.get(day)):
            continue
        c, lo, o = g.close.to_numpy(), g.low.to_numpy(), g.open.iloc[0]
        kinds = {pc[day]: "prev_close", prev_low[day]: "prev_low",
                 **{k * 100.0: "round100" for k in range(int(o // 100) + 1, int(o * 1.01 // 100) + 1)}}
        lv = [x for x in kinds if o < x <= pc[day]]
        if not lv or (c[:15] >= min(lv)).any():
            continue
        L = min(lv)
        end, last = int(np.where(t == "15:20")[0][0]), int(np.where(t <= "11:59")[0][-1])
        b = next((i for i in range(15, min(last, end - 1) + 1) if c[i] >= L), None)
        if b is None:
            continue
        e, floor = b + 1, lo[:b + 1].min()
        s = next((i for i in range(e + 1, end) if c[i] < floor), None)
        xb = min(s + 1, end) if s is not None else end
        out.append({"day": day, "level": L, "kind": kinds[L], "gap_bp": 1e4 * (o / pc[day] - 1), "t_entry": g.index[e],
                    "entry": c[e], "t_A": g.index[end], "exit_A": c[end], "t_B": g.index[xb], "exit_B": c[xb],
                    "stopped": s is not None})
    return pd.DataFrame(out)


def fut_net(df, ex):  # H3 cost model: futures fees both sides + slippage 1 bp per side (tick floor)
    lot = lib.LOT[SYM]
    fee_pts = (lib.fees(df.entry, lot, "FUT") + lib.fees(df[ex], -lot, "FUT")) / lot
    net = df[ex] - df.entry - fee_pts - 2 * np.maximum(lib.TICK, 1e-4 * df.entry)
    return 1e4 * (df[ex] - df.entry) / df.entry, 1e4 * net / df.entry, net * lot


def call_pnl(df):
    fo = bt.fo()
    fo = fo[(fo.symbol == SYM) & (fo.inst == "OPT") & (fo.opt == "CE") & fo.date.isin(df.day)]
    pick = []
    for r in df.itertuples():
        f = fo[(fo.date == r.day) & (fo.expiry > r.day)]
        if f.empty:
            pick.append((pd.NaT, np.nan)); continue
        E = f.expiry.min()
        ks = f[f.expiry == E].strike.unique()
        pick.append((E, float(ks[np.abs(ks - r.entry).argmin()])))
    df = df.assign(expiry=[p[0] for p in pick], strike=[p[1] for p in pick]).dropna(subset=["expiry"])
    pts = pd.concat([df.assign(ts=df[c])[["expiry", "strike", "ts"]] for c in ("t_entry", "t_A", "t_B")], ignore_index=True)
    px, _ = bt.model_source(pts.assign(symbol=SYM, opt="CE")[bt.KEYS + ["ts"]])
    px = np.asarray(px, float).reshape(3, -1)
    q = lib.LOT[SYM]
    out = {}
    for j, ex in ((1, "A"), (2, "B")):
        cost = lib.fees(px[0], q) + lib.slippage(px[0]) * q + lib.fees(px[j], -q) + lib.slippage(px[j]) * q
        gross = q * (px[j] - px[0])
        out[ex] = pd.DataFrame({"day": df.day.to_numpy(), "gross": gross, "cost": cost, "net": gross - cost}).dropna()
    return out


if __name__ == "__main__":
    m = pd.read_parquet(lib.ROOT / f"data/processed/minute_{bt.SPOT_FILE[SYM]}.parquet")
    m = m[(m.index >= "2016-01-01") & (m.index < lib.HOLDOUT)]
    oc = bt.official_close().loc[SYM]
    ses = bt.sessions()
    pc = oc.reindex(ses).shift(1)
    sig = signals(m, pc)
    print(f"triggers {len(sig)} of {m.index.normalize().nunique()} days; by level {sig.kind.value_counts().to_dict()}; "
          f"stopped (B) {sig.stopped.mean():.0%}; median gap {sig.gap_bp.median():.0f} bp")
    rows, calls = [], call_pnl(sig)
    for ex in ("A", "B"):
        gbp, nbp, rupees = fut_net(sig, f"exit_{ex}")
        res = log_trial(f"H15_fut_{ex}", pd.Series(rupees.to_numpy() / CAPITAL, index=sig.day), rupees, "H15 reclaim long, futures proxy")
        yrs = nbp.groupby(sig.day.dt.year).mean()
        rows.append({"variant": f"H15_fut_{ex}", "trades": len(sig), "gross_bp": gbp.mean(), "net_bp": nbp.mean(),
                     "net_t": nbp.mean() / nbp.std() * np.sqrt(len(nbp)), "hit": (nbp > 0).mean(),
                     "yrs_pos": f"{int((yrs > 0).sum())}/{len(yrs)}", "sharpe": res["sharpe"], "dsr": res["dsr"]})
        c = calls[ex]
        res = log_trial(f"H15_call_{ex}", pd.Series(c.net.to_numpy() / CAPITAL, index=c.day), c.net, "H15 reclaim long, ATM call")
        yrs = c.net.groupby(c.day.dt.year).sum()
        rows.append({"variant": f"H15_call_{ex}", "trades": len(c), "gross_bp": np.nan, "net_bp": np.nan,
                     "net_t": c.net.mean() / c.net.std() * np.sqrt(len(c)), "hit": (c.net > 0).mean(),
                     "yrs_pos": f"{int((yrs > 0).sum())}/{len(yrs)}", "sharpe": res["sharpe"], "dsr": res["dsr"],
                     "mean_net_rs": c.net.mean(), "cost_share": c.cost.sum() / abs(c.gross.sum())})
    R = pd.DataFrame(rows).set_index("variant")
    print(R.round(3).to_string())
    fut_ok = any(R.loc[v].net_bp >= 10 and R.loc[v].net_t >= 2 and int(R.loc[v].yrs_pos.split("/")[0]) >= 7
                 and R.loc[v].trades >= 100 for v in ("H15_fut_A", "H15_fut_B"))
    call_ok = any(R.loc[v].sharpe >= 0.7 and int(R.loc[v].yrs_pos.split("/")[0]) >= 6 and R.loc[v].trades >= 100
                  for v in ("H15_call_A", "H15_call_B"))
    print("H15 registered bar: futures", "PASS" if fut_ok else "FAIL", "| call", "PASS" if call_ok else "FAIL")
