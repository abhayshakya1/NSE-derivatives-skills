"""IN2-c (pre-registered it-in2c-1, RESEARCH.md 23-Oct): entry and exit time as free variables over recorded 5 s paths.
  python in2c.py train      # sessions 1-4: per-policy mean net of dense random entries -> runs/in2c_train.csv
  python in2c.py validate   # ONCE, after all 5 validation sessions exist (26-30 Oct)
  python in2c.py demo"""
import sys

import numpy as np
import pandas as pd

import lib
from in2b_replay import exit_bid

ROOT = lib.ROOT
TRAIN = ["20261019", "20261021", "20261022", "20261023"]
VALID = ["20261026", "20261027", "20261028", "20261029", "20261030"]
POLICIES = ([(f"fixed{h}", None) for h in (15, 30, 60, 120, 300, 600, 900, 1800)]
            + [(f"trail{x}", x / 100) for x in (5, 10, 20, 30)]
            + [(f"brk{tp}_{sl}", (tp / 100, sl / 100)) for tp in (10, 20, 30, 50) for sl in (5, 10, 15, 20)])
N_BOOT, N_NULL = 2000, 2000


def load(day):
    q = pd.read_parquet(ROOT / f"runs/in2/quotes_{day}.parquet")
    q["ts"] = pd.to_datetime(q.ts)
    q = q[(q.bid > 0) & (q.ask > 0)]
    paths = {k: g.sort_values("ts")[["ts", "bid"]].reset_index(drop=True) for k, g in q.groupby(["symbol", "opt", "strike"])}
    return q, paths


def dense_entries(q, day):
    snaps = np.sort(q.ts.unique())
    grid = pd.date_range(f"{day[:4]}-{day[4:6]}-{day[6:]} 09:20", f"{day[:4]}-{day[4:6]}-{day[6:]} 14:55", freq="60s")
    rows = []
    for t in grid:
        k = np.searchsorted(snaps, np.datetime64(t))
        if k == len(snaps) or (snaps[k] - np.datetime64(t)) > np.timedelta64(10, "s"):
            continue
        s = q[q.ts == snaps[k]]
        for (sym, opt), g in s.groupby(["symbol", "opt"]):
            r = g.iloc[(g.strike - g.spot_now).abs().argsort().iloc[0]]
            rows.append({"day": day, "t_in": r.ts, "symbol": sym, "opt": opt, "strike": r.strike, "ask": r.ask})
    return pd.DataFrame(rows)


def evaluate(entries, paths):
    """entries: day,t_in,symbol,opt,strike,ask -> long frame entry x policy with net PnL."""
    out = []
    for i, e in enumerate(entries.itertuples()):
        p = paths.get((e.symbol, e.opt, e.strike))
        if p is None:
            continue
        path = p[p.ts > e.t_in]
        lot = lib.LOT.get(e.symbol, 20)
        for name, par in POLICIES:
            r = exit_bid(path, e.t_in, e.ask, name, par)
            if r is None:
                continue
            xb = r[0]
            net = (xb - e.ask) * lot - float(lib.fees(e.ask, lot) + lib.fees(xb, -lot))
            out.append({"i": i, "day": e.day, "hour": e.t_in.hour, "symbol": e.symbol, "opt": e.opt,
                        "policy": name, "net": net})
    return pd.DataFrame(out)


def block_ci(df, rng):
    blocks = [g.net.to_numpy() for _, g in df.groupby(["day", "hour"])]
    means = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(blocks), len(blocks))
        means.append(np.concatenate([blocks[j] for j in pick]).mean())
    return np.percentile(means, [2.5, 97.5])


def dense(days):
    ents, res = [], []
    for d in days:
        q, paths = load(d)
        e = dense_entries(q, d)
        r = evaluate(e, paths)
        r["i"] = r["i"].astype(str) + "_" + d
        ents.append(e); res.append(r)
        print(d, len(e), "entries", flush=True)
    return pd.concat(ents, ignore_index=True), pd.concat(res, ignore_index=True)


def train():
    _, r = dense(TRAIN)
    tab = r.groupby("policy").net.agg(["mean", "count"]).sort_values("mean", ascending=False)
    tab["per_day_mean"] = [str(r[r.policy == p].groupby("day").net.mean().round(1).to_dict()) for p in tab.index]
    tab.to_csv(ROOT / "runs/in2c_train.csv")
    print(tab.round(1).to_string())
    print("TRAIN-BEST:", tab.index[0])
    return tab.index[0]


def validate():
    missing = [d for d in VALID if not (ROOT / f"runs/in2/quotes_{d}.parquet").exists()]
    if missing:
        sys.exit(f"validation sessions missing: {missing} — run only once all 5 exist")
    best = pd.read_csv(ROOT / "runs/in2c_train.csv", index_col=0).index[0]
    rng = np.random.default_rng(20261023)
    _, r = dense(VALID)
    v = r[r.policy == best]
    lo, hi = block_ci(v, rng)
    rank = r.groupby("policy").net.mean().rank(ascending=False)[best]
    print(f"H1 policy {best}: valid mean {v.net.mean():+.1f}/entry, 95% CI [{lo:+.1f}, {hi:+.1f}], "
          f"n {len(v)}, rank {int(rank)}/28 -> {'PASS' if v.net.mean() > 0 and lo > 0 else 'FAIL'}")
    trig = []
    for d in VALID:
        t = pd.read_csv(ROOT / f"runs/in2/trades_{d}.csv")
        t = t[t.arm == "trig"].drop_duplicates(["t_in", "symbol", "opt", "strike"])
        trig.append(pd.DataFrame({"day": d, "t_in": pd.to_datetime(t.t_in), "symbol": t.symbol, "opt": t.opt,
                                  "strike": t.strike, "ask": t.entry_ask}))
    trig = pd.concat(trig, ignore_index=True)
    obs = []
    for d in VALID:
        _, paths = load(d)
        obs.append(evaluate(trig[trig.day == d], paths))
    obs = pd.concat(obs)
    obs = obs[obs.policy == best]
    mix = obs.groupby(["day", "symbol", "opt"]).size()
    pool = {k: g.net.to_numpy() for k, g in v.groupby(["day", "symbol", "opt"])}
    null = [np.concatenate([rng.choice(pool[k], n) for k, n in mix.items() if k in pool]).mean() for _ in range(N_NULL)]
    p = float(np.mean(np.array(null) >= obs.net.mean()))
    print(f"H2 trigger mean {obs.net.mean():+.1f} (n {len(obs)}) vs random null mean {np.mean(null):+.1f}: "
          f"p = {p:.3f} -> {'PASS' if p < 0.05 else 'FAIL'}")
    r.to_csv(ROOT / "runs/in2c_valid.csv", index=False)


def demo():
    ts = pd.date_range("2026-01-05 10:00:05", periods=400, freq="5s")
    path = pd.DataFrame({"ts": ts, "bid": np.linspace(100, 140, 400)})
    t_in = pd.Timestamp("2026-01-05 10:00:00")
    assert exit_bid(path, t_in, 100.5, "fixed1800", None)[1] == 1800
    assert exit_bid(path.iloc[:100], t_in, 100.5, "fixed1800", None)[1] == 500  # path ends early: last quote
    xb, _ = exit_bid(path, t_in, 100.0, "brk10_5", (0.10, 0.05))
    assert abs(xb - 110) < 0.2, xb
    assert len(POLICIES) == 28
    q = pd.DataFrame({"ts": [pd.Timestamp("2026-01-05 09:20:03")] * 2, "symbol": "NIFTY", "opt": "CE",
                      "strike": [23000.0, 23050.0], "spot_now": 23040.0, "bid": 1.0, "ask": 1.1})
    e = dense_entries(q, "20260105")
    assert len(e) == 1 and e.strike.iloc[0] == 23050.0, e
    print("demo ok")


if __name__ == "__main__":
    {"train": train, "validate": validate, "demo": demo}[sys.argv[1]]()
