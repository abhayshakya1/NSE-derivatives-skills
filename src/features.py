"""Daily feature matrix at the close of day t (information known by then), per index, plus next-day targets.
Participant OI is published the evening of t, so participant features are LAGGED one session (known at close t)."""
import numpy as np, pandas as pd
import bt, lib, har, events


def participant():
    po = pd.read_parquet(lib.ROOT / "data/processed/participant_oi.parquet")
    w = po.pivot_table(index="date", columns="who", values=["future_index_long", "future_index_short", "option_index_call_long",
                       "option_index_call_short", "option_index_put_long", "option_index_put_short"])
    dz = lambda s: s.diff() / s.diff().rolling(250, min_periods=60).std()
    fl, fs = w[("future_index_long", "FII")], w[("future_index_short", "FII")]
    net = lambda kind, who: w[(f"option_index_{kind}_long", who)] - w[(f"option_index_{kind}_short", who)]
    f = pd.DataFrame({"fii_ratio": fl / (fl + fs), "fii_dnet_z": dz(fl - fs), "cli_call_dz": dz(net("call", "Client")),
                      "cli_put_dz": dz(net("put", "Client")), "fii_call_dz": dz(net("call", "FII")), "fii_put_dz": dz(net("put", "FII"))})
    return f.shift(1)  # published after the close -> usable from the next session's close


def build(symbol):
    idx = pd.read_parquet(lib.ROOT / "data/processed/index_daily.parquet")
    x = idx[idx.symbol == symbol].set_index("date").sort_index()
    o, h, l, c = (np.log(x[k]) for k in ("open", "high", "low", "close"))
    f = pd.DataFrame({"ret1": c.diff(), "ret5": c.diff(5), "ret21": c.diff(21), "gap": o - c.shift(), "oc": c - o, "range": h - l})
    rv = har.realized(symbol)
    f["rv_d"], f["rv_w"], f["rv_m"] = np.log(rv), np.log(rv.rolling(5).mean()), np.log(rv.rolling(22).mean())
    vix = idx[idx.symbol == "VIX"].set_index("date").close
    f["vix"], f["dvix"] = vix, np.log(vix).diff()
    ivd = pd.read_parquet(lib.ROOT / "data/processed/iv_daily.parquet").query("symbol == @symbol").set_index("date")
    f["iv_1w"], f["iv_1m"], f["rr25"] = ivd.iv_1w, ivd.iv_1m, ivd.front_rr25
    f["term"] = f.iv_1m - f.iv_1w
    f["vrp"] = np.log(f.iv_1w ** 2 / 252) - f.rv_w
    f = f.join(participant())
    o_ = bt.fo().query("symbol == @symbol and inst == 'OPT'")[["date", "expiry", "opt", "oi"]]
    o_ = o_[o_.expiry > o_.date]
    front = o_[o_.expiry == o_.groupby("date").expiry.transform("min")]
    oi = front.pivot_table(index="date", columns="opt", values="oi", aggfunc="sum")
    f["pcr"] = np.log(oi.PE / oi.CE)
    fe = front.groupby("date").expiry.first()
    ses = bt.sessions()
    f["dte"] = [int(((ses > d) & (ses <= e)).sum()) if pd.notna(e) else np.nan for d, e in zip(f.index, fe.reindex(f.index))]
    f["dow"] = f.index.dayofweek
    nxt = pd.Series(ses[1:], index=ses[:-1]).reindex(f.index)
    ev = events.impact_sessions(ses)
    f["event_next"] = nxt.isin(set(ev[ev.kind != "FOMC"].session)).astype(int) + 2 * nxt.isin(set(ev[ev.kind == "FOMC"].session)).astype(int)
    f["y_oc"] = f.oc.shift(-1)
    f["y_dir"] = (f.y_oc > 0).astype(float).where(f.y_oc.notna())
    f["y_vol"] = np.log(f.y_oc.abs() + 1e-4)
    return f[(f.index >= "2016-02-01") & (f.index < lib.HOLDOUT)]


FEATS = ["ret1", "ret5", "ret21", "gap", "oc", "range", "rv_d", "rv_w", "rv_m", "vix", "dvix", "iv_1w", "iv_1m", "rr25",
         "term", "vrp", "fii_ratio", "fii_dnet_z", "cli_call_dz", "cli_put_dz", "fii_call_dz", "fii_put_dz", "pcr", "dte",
         "dow", "event_next"]
