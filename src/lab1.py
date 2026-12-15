"""LAB1 (roster v1 registered in 7a1a501 before this file existed): paper tournament of 70 rule variants on the IN2
collector's recorded 5-second option quotes. PAPER ONLY: it reads parquet files and writes results; it cannot place
an order and never talks to the broker.
  python lab1.py run [YYYYMMDD ...]   replay sessions (default: every recorded session without a result file)
  python lab1.py board train|valid|forward|all    leaderboard (descriptive)
  python lab1.py stage1               the registered selection on TRAIN -> runs/lab1/stage1.json
  python lab1.py stage2               the registered single look on VALID (needs stage1.json)
  python lab1.py carry                the registered list carried into the forward test -> runs/lab1/carry.json
  python lab1.py stage3               the registered forward looks (after 20 and after 40 forward sessions)
  python lab1.py parity               descriptive: box (put-call parity) violations after quoted prices and entry fees
  python lab1.py log                  count the 70 variants in runs/trials.csv, once
  python lab1.py demo                 offline self-check of fills, costs, exits and the no-look-ahead property
Fills (registered): a signal at snapshot i fills at the next snapshot (within 30 s) where every leg has 0 < bid <= ask;
bought legs at the ask, sold legs at the bid; exit at the first usable snapshot at or after the exit time; everything
is closed at 15:20; lib.fees on every leg and side; 1 lot; one open position per variant and symbol."""
import json
import sys
from collections import namedtuple

import numpy as np
import pandas as pd

import lib

IN2, OUT = lib.ROOT / "runs/in2", lib.ROOT / "runs/lab1"
TRAIN = ["20261019", "20261021", "20261022", "20261023", "20261026", "20261027", "20261028", "20261029", "20261030",
         "20261104", "20261105", "20261106", "20261109"]
VALID = ["20261112", "20261113", "20261116", "20261117", "20261203", "20261204", "20261207", "20261208", "20261215"]
SYMS, FORCE, WAIT = ("NIFTY", "SENSEX"), 15 * 3600 + 20 * 60, 30  # symbols; forced close 15:20; seconds a signal waits for a fill
CALL, PUT, STRADDLE, FLY = 1, 2, 3, 4  # what a signal asks for
Tape = namedtuple("Tape", "day sym ts sec K bid ask bq aq spot expiry")
Rule = namedtuple("Rule", "name family sig hold cool once exit_now exit_clock eligible h_min")
clock = lambda hh, mm: hh * 3600 + mm * 60


def load(day, sym):
    q = pd.read_parquet(IN2 / f"quotes_{day}.parquet")
    q = q[q.symbol == sym].copy()
    q["ts"] = pd.to_datetime(q.ts)
    ts, K = pd.DatetimeIndex(np.sort(q.ts.unique())), np.sort(q.strike.unique())
    cols = pd.MultiIndex.from_product([K, ["CE", "PE"]])
    cube = lambda c: (q.pivot_table(index="ts", columns=["strike", "opt"], values=c, aggfunc="last")
                      .reindex(index=ts, columns=cols).to_numpy(float).reshape(len(ts), len(K), 2))
    spot = q.groupby("ts").spot_now.last().reindex(ts).to_numpy(float)
    sec = np.asarray((ts - ts.normalize()).total_seconds())
    return Tape(day, sym, ts, sec, K, cube("bid"), cube("ask"), cube("bid_qty"), cube("ask_qty"), spot, pd.Timestamp(str(q.expiry.iloc[0])))


def usable(t):
    return (t.bid > 0) & (t.ask >= t.bid)


def atm(t):
    """Index of the recorded strike nearest the spot at each snapshot (ties -> the lower strike)."""
    return np.abs(t.K[None, :] - t.spot[:, None]).argmin(1)


def legs_for(t, ok, i, what, a):
    """Legs (strike index, 0 call / 1 put, +1 long / -1 short) for a signal at snapshot i; None if it cannot be built."""
    if what == CALL:
        return [(a, 0, 1)]
    if what == PUT:
        return [(a, 1, 1)]
    if what == STRADDLE:
        return [(a, 0, 1), (a, 1, 1)]
    lo, hi = np.flatnonzero(ok[i, :, 1]), np.flatnonzero(ok[i, :, 0])  # iron fly: wings = lowest put, highest call quoted now
    if not len(lo) or not len(hi) or lo[0] >= a or hi[-1] <= a:
        return None
    return [(a, 0, -1), (a, 1, -1), (lo[0], 1, 1), (hi[-1], 0, 1)]


def settle(t, legs, i_in, i_out):
    """Gross and fees in rupees of a position opened at snapshot i_in and closed at i_out."""
    lot, gross, fees = lib.LOT[t.sym], 0.0, 0.0
    for k, o, d in legs:
        p_in = t.ask[i_in, k, o] if d > 0 else t.bid[i_in, k, o]
        p_out = t.bid[i_out, k, o] if d > 0 else t.ask[i_out, k, o]
        gross += lot * d * (p_out - p_in)
        fees += float(lib.fees(p_in, d * lot)) + float(lib.fees(p_out, -d * lot))
    return gross, fees


def simulate(t, r, A=None, ok=None):
    """Replay one rule on one tape -> list of trades. Decisions at snapshot i use data up to i only: r.sig and
    r.exit_now are arrays computed causally, fills come from later snapshots."""
    A, ok = atm(t) if A is None else A, usable(t) if ok is None else ok
    n, out, i, next_ok, done = len(t.sec), [], 0, -1.0, False
    all_ok = lambda legs, j: all(ok[j, k, o] for k, o, _ in legs)
    fire = np.flatnonzero(r.sig)
    while i < n:
        k = np.searchsorted(fire, i)  # jump to the next snapshot that carries a signal
        if k == len(fire):
            break
        i = int(fire[k])
        what = r.sig[i]
        if not what or t.sec[i] < next_ok or t.sec[i] >= FORCE or (r.once and done) or not np.isfinite(t.spot[i]):
            i += 1
            continue
        legs = legs_for(t, ok, i, what, A[i])
        j = i + 1
        while legs and j < n and t.sec[j] - t.sec[i] <= WAIT and not all_ok(legs, j):
            j += 1
        if not legs or j >= n or t.sec[j] - t.sec[i] > WAIT or t.sec[j] >= FORCE:  # nothing is opened at or after 15:20
            i += 1
            continue
        due = r.exit_clock if r.exit_clock is not None else t.sec[j] + r.hold
        x, hit = j + 1, False
        while x < n:  # an exit signal seen at one snapshot is filled at the next usable one, like an entry
            hit = hit or (r.exit_now is not None and bool(r.exit_now[what][x - 1]))
            if all_ok(legs, x) and (hit or t.sec[x] >= min(due, FORCE)):
                break
            x += 1
        forced = x >= n  # the tape ended first: close at the last usable snapshot after the entry (or flat at the entry)
        if forced:
            x = next((y for y in range(n - 1, j, -1) if all_ok(legs, y)), j)
        gross, fees = settle(t, legs, j, x)
        out.append(dict(day=t.day, variant=r.name, family=r.family, symbol=t.sym, what=int(what), strike=float(t.K[legs[0][0]]),
                        t_sig=t.ts[i], t_in=t.ts[j], t_out=t.ts[x], gross=gross, fees=fees, net=gross - fees, tape_end=forced))
        next_ok, done, i = t.sec[x] + r.cool, True, x + 1
    return out


def lookback(t, minutes):
    """Index of the last snapshot at or before `minutes` ago (-1 where the tape does not reach back or has a gap > 30 s)."""
    target = t.sec - minutes * 60
    i0 = np.searchsorted(t.sec, target, side="right") - 1
    return np.where((i0 >= 0) & (target - t.sec[np.maximum(i0, 0)] <= WAIT), i0, -1)


def sigma(t, A):
    """ATM Black-76 implied vol at mid prices on the put-call-parity forward of that strike (NaN where not quotable)."""
    n, ok = len(t.sec), usable(t)
    r = np.arange(n)
    good = ok[r, A, 0] & ok[r, A, 1]
    c, p = (t.bid[r, A, 0] + t.ask[r, A, 0]) / 2, (t.bid[r, A, 1] + t.ask[r, A, 1]) / 2
    T = np.asarray(lib.tau(t.ts, pd.DatetimeIndex([t.expiry] * n)), float)  # lib.tau wants one expiry per timestamp
    F = t.K[A] + (c - p) * np.exp(lib.R * T)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = lib.implied_vol(np.where(good, c, np.nan), F, t.K[A], T, True)
    return np.where(good & (T > 0), s, np.nan)


def rules(t, A=None):
    """The registered roster for one tape: 70 variants, the reference r3_1030 and four random-entry controls."""
    A = atm(t) if A is None else A
    n, R, z0 = len(t.sec), [], np.zeros(len(t.sec), int)
    add = lambda name, fam, sig, hold=0, cool=0, once=False, exit_now=None, exit_clock=None, eligible=True, h_min=None: R.append(
        Rule(name, fam, sig, hold, cool, once, exit_now, exit_clock, bool(eligible), h_min if h_min is not None else hold / 60))
    early = t.sec[0] <= clock(9, 20)
    # A momentum, B reversal
    for m in (1, 5, 15):
        i0 = lookback(t, m)
        ret = np.where(i0 >= 0, t.spot / t.spot[np.maximum(i0, 0)] - 1, np.nan)
        for x in (0.0010, 0.0020):
            up, dn = ret >= x, ret <= -x
            for h in (3, 15, 60):
                add(f"mom_{m}_{x * 1e4:.0f}bp_{h}", "A", np.where(up, CALL, np.where(dn, PUT, 0)), h * 60, m * 60)
                add(f"rev_{m}_{x * 1e4:.0f}bp_{h}", "B", np.where(up, PUT, np.where(dn, CALL, 0)), h * 60, m * 60)
    # C opening range
    for rmin in (15, 30):
        end = clock(9, 15) + rmin * 60
        w = t.sec <= end
        hi, lo = (np.nanmax(t.spot[w]), np.nanmin(t.spot[w])) if early and w.any() else (np.inf, -np.inf)
        brk = np.where(~w & (t.spot > hi), CALL, np.where(~w & (t.spot < lo), PUT, 0))
        for h in (30, 120):
            add(f"orb_{rmin}_{h}", "C", brk, h * 60, 0, once=True, eligible=early)
            add(f"orbfade_{rmin}_{h}", "C", np.where(brk == CALL, PUT, np.where(brk == PUT, CALL, 0)), h * 60, 0, once=True, eligible=early)
    # D intraday implied vol, cheap or rich against its own last 30 minutes
    s = pd.Series(sigma(t, A), index=t.ts)
    roll = s.rolling("30min", min_periods=180)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = ((s - roll.mean()) / roll.std()).to_numpy()
    for zz in (1.5, 2.5):
        for h in (15, 60):
            add(f"ivlong_{zz}_{h}", "D", np.where(z <= -zz, STRADDLE, 0), h * 60, 900, exit_now={STRADDLE: z >= 0})
            add(f"ivfly_{zz}_{h}", "D", np.where(z >= zz, FLY, 0), h * 60, 900, exit_now={FLY: z <= 0})
    # E order-book imbalance of the ATM call against the ATM put, averaged over the last 3 snapshots
    r = np.arange(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        imb = lambda o: (t.bq[r, A, o] - t.aq[r, A, o]) / (t.bq[r, A, o] + t.aq[r, A, o])
        d = pd.Series(imb(0) - imb(1)).rolling(3, min_periods=3).mean().to_numpy()
    for th in (0.6, 1.0):
        up, dn = d >= th, d <= -th
        for h in (1, 3, 15):
            add(f"obi_{th}_{h}", "E", np.where(up, CALL, np.where(dn, PUT, 0)), h * 60, h * 60)
            add(f"obirev_{th}_{h}", "E", np.where(up, PUT, np.where(dn, CALL, 0)), h * 60, h * 60)
    # F time of day
    at = lambda c: np.where((t.sec >= c) & (t.sec < c + 60), 1, 0)  # the first snapshot of that minute fires (once per day)
    for name, what, c_in, c_out in (("tod_straddle_0920_1030", STRADDLE, clock(9, 20), clock(10, 30)),
                                    ("tod_straddle_1030_1515", STRADDLE, clock(10, 30), clock(15, 15)),
                                    ("tod_straddle_1300_1515", STRADDLE, clock(13, 0), clock(15, 15)),
                                    ("tod_fly_0920_1515", FLY, clock(9, 20), clock(15, 15)),
                                    ("tod_fly_1030_1515", FLY, clock(10, 30), clock(15, 15)),
                                    ("tod_fly_1330_1515", FLY, clock(13, 30), clock(15, 15))):
        add(name, "F", at(c_in) * what, 0, 0, once=True, exit_clock=c_out, eligible=t.sec[0] <= c_in and t.sec[-1] >= c_out, h_min=60)
    # reference: OB1's first-hour rule on this tape (not a trial)
    k = np.flatnonzero(t.sec >= clock(10, 30))
    sig = z0.copy()
    if early and len(k):
        k = k[0]
        move, proxy = t.spot[k] / t.spot[0] - 1, np.nanmean(t.spot[:k + 1])
        if abs(move) > 0.004 and np.sign(t.spot[k] - proxy) == np.sign(move):
            sig[k] = CALL if move > 0 else PUT
    add("r3_1030", "ref", sig, 0, 0, once=True, exit_clock=clock(15, 15), eligible=early, h_min=60)
    # controls: random side at random snapshots, about 20 entries per symbol per full session, seeded by the date
    for h in (1, 3, 15, 60):
        g = np.random.default_rng([int(t.day), SYMS.index(t.sym) if t.sym in SYMS else 9, h])
        add(f"rand_{h}", "ctl", np.where(g.random(n) < 20 / 4392, g.integers(CALL, PUT + 1, n), 0), h * 60, 0)
    return R


def run(days):
    OUT.mkdir(parents=True, exist_ok=True)
    for day in days:
        trades, rows = [], {}
        for sym in SYMS:
            t = load(day, sym)
            if len(t.sec) < 100:
                continue
            A, ok = atm(t), usable(t)
            for r in rules(t, A):
                tr = simulate(t, r, A, ok) if r.eligible else []
                trades += tr
                e = rows.setdefault(r.name, dict(day=day, variant=r.name, family=r.family, h_min=r.h_min, eligible=False, trades=0, net=0.0))
                e["eligible"] |= r.eligible
                e["trades"] += len(tr)
                e["net"] += sum(x["net"] for x in tr)
        pd.DataFrame(trades).to_parquet(OUT / f"trades_{day}.parquet")
        pd.DataFrame(list(rows.values())).to_parquet(OUT / f"day_{day}.parquet")
        print(f"{day}: {len(trades)} paper trades, {len(rows)} rules", flush=True)


def sessions(which):
    done = sorted(f.stem[4:] for f in OUT.glob("day_*.parquet"))
    return {"train": [d for d in done if d in TRAIN], "valid": [d for d in done if d in VALID],
            "forward": [d for d in done if d > VALID[-1]], "all": done}[which]


def stats(days):
    """Per variant over the given sessions: eligible sessions, trades, mean net per session m, its sd and t."""
    D = pd.concat([pd.read_parquet(OUT / f"day_{d}.parquet") for d in days])
    D = D[D.eligible]
    g = D.groupby(["family", "variant", "h_min"]).net
    s = pd.DataFrame({"sessions": g.size(), "trades": D.groupby(["family", "variant", "h_min"]).trades.sum(), "m": g.mean(), "sd": g.std()})
    s["t"] = s.m / (s.sd / np.sqrt(s.sessions))
    s["per_trade"] = (g.sum() / s.trades.where(s.trades > 0)).round(1)
    return s.reset_index()


def board(which):
    days = sessions(which)
    s = stats(days).sort_values("m", ascending=False)
    print(f"LAB1 leaderboard, {which}: {len(days)} sessions {days[0]}..{days[-1]} — descriptive (best of many)")
    print(s.round(2).to_string(index=False))


def control_for(s, h_min):
    c = s[s.family == "ctl"]
    return c.iloc[(np.log(c.h_min) - np.log(max(h_min, 0.5))).abs().argsort().iloc[0]]


def stage1():
    s = stats([d for d in TRAIN if (OUT / f"day_{d}.parquet").exists()])
    assert len(sessions("train")) == len(TRAIN), "replay every TRAIN session first"
    cand = {}
    for fam, g in s[s.family.isin(list("ABCDEF"))].groupby("family"):
        g = g[g.trades >= 20].sort_values("m", ascending=False)
        if len(g) and g.iloc[0].m > 0:
            cand[fam] = g.iloc[0].variant
        print(f"family {fam}: " + (f"candidate {g.iloc[0].variant} (m {g.iloc[0].m:,.0f} per session, t {g.iloc[0].t:.2f}, {int(g.iloc[0].trades)} trades)"
                                 if fam in cand else "no candidate (no variant with 20 trades and a positive mean)"))
    (OUT / "stage1.json").write_text(json.dumps(cand, indent=1))


def look(cand, days, alpha, label):
    """One registered look: each rule's mean net per session over `days` against zero (one-sided t) and against the
    random-entry control with the nearest holding time on the rule's own sessions."""
    from scipy.stats import t as tdist
    s, D = stats(days), pd.concat([pd.read_parquet(OUT / f"day_{d}.parquet") for d in days])
    out = {}
    for fam, v in cand.items():
        if not (s.variant == v).any():
            print(f"family {fam} {v}: no session in which it could trade")
            continue
        r = s[s.variant == v].iloc[0]
        c = control_for(stats(sorted(D[(D.variant == v) & D.eligible].day.unique())), r.h_min)  # control on the same sessions
        p = float(tdist.sf(r.t, r.sessions - 1)) if np.isfinite(r.t) else 1.0
        out[v] = bool(r.m > 0 and p < alpha and r.m > c.m)
        print(f"family {fam} {v}: {label} m {r.m:,.0f} per session over {int(r.sessions)} sessions, {int(r.trades)} trades (t {r.t:.2f}, one-sided p {p:.4f}, "
              f"bar {alpha:.4f}); control {c.variant} m {c.m:,.0f} -> {'PASS' if out[v] else 'fail'}")
    return out


def stage2():
    cand = json.loads((OUT / "stage1.json").read_text())
    assert len(sessions("valid")) == len(VALID), "replay every VALID session first"
    look(cand, VALID, 0.05 / max(len(cand), 1), "VALID")


def stage3():
    """The registered forward looks: after 20 and after 40 forward sessions, on the forward sessions alone, each carried
    rule at one-sided p < 0.05 / (2 x carried rules). Between the looks this prints nothing but the count."""
    cand, fwd = json.loads((OUT / "carry.json").read_text()), sessions("forward")
    if len(fwd) < 20:
        return print(f"{len(fwd)} forward sessions recorded; the first registered look is after 20")
    n = 40 if len(fwd) >= 40 else 20
    print(f"registered look after {n} forward sessions ({fwd[0]}..{fwd[n - 1]}); {len(fwd)} recorded")
    look(cand, fwd[:n], 0.05 / (2 * max(len(cand), 1)), f"FORWARD-{n}")


def carry():
    """Registered Stage 3 list: per family the variant with the highest t on TRAIN + VALID together, carried forward
    only if its mean per session is positive in both halves -> runs/lab1/carry.json."""
    a, tr, va = stats(TRAIN + VALID), stats(TRAIN).set_index("variant").m, stats(VALID).set_index("variant").m
    out = {}
    for fam, g in a[a.family.isin(list("ABCDEF"))].groupby("family"):
        b = g.sort_values("t", ascending=False).iloc[0]
        ok = tr.get(b.variant, -1) > 0 and va.get(b.variant, -1) > 0
        print(f"family {fam}: best t {b.variant} (m {b.m:,.0f} per session, t {b.t:.2f}, {int(b.trades)} trades; TRAIN m {tr.get(b.variant, float('nan')):,.0f}, "
              f"VALID m {va.get(b.variant, float('nan')):,.0f}) -> {'carried forward' if ok else 'not carried'}")
        if ok:
            out[fam] = b.variant
    (OUT / "carry.json").write_text(json.dumps(out, indent=1))


def parity():
    """Descriptive, no trades: how often a box between two recorded strikes (long call K1, short call K2, long put K2,
    short put K1: worth K2 - K1 at expiry for certain) could be bought below, or sold above, its discounted payoff at
    the quoted prices after entry fees, and what the same box is worth if filled one snapshot later (the registered
    fill convention). The exercise tax at expiry is left out, so the counts are upper bounds."""
    rows = []
    for day in sessions("all"):
        for sym in SYMS:
            t = load(day, sym)
            ok, lot, n = usable(t), lib.LOT[sym], len(t.sec)
            pv = np.exp(-lib.R * np.asarray(lib.tau(t.ts, pd.DatetimeIndex([t.expiry] * n)), float))
            ca, cb, pa, pb = t.ask[:, :, 0], t.bid[:, :, 0], t.ask[:, :, 1], t.bid[:, :, 1]
            c = dict(day=day, symbol=sym, quotes=0, violations=0, best=-np.inf, next_ok=0, next_still=0, next_sum=0.0)
            for a in range(len(t.K)):
                for b in range(a + 1, len(t.K)):
                    g = ok[:, a, 0] & ok[:, a, 1] & ok[:, b, 0] & ok[:, b, 1]
                    w = (t.K[b] - t.K[a]) * pv
                    buy = lot * (w - (ca[:, a] - cb[:, b] + pa[:, b] - pb[:, a])) - (
                        lib.fees(ca[:, a], lot) + lib.fees(cb[:, b], -lot) + lib.fees(pa[:, b], lot) + lib.fees(pb[:, a], -lot))
                    sell = lot * ((cb[:, a] - ca[:, b] + pb[:, b] - pa[:, a]) - w) - (
                        lib.fees(cb[:, a], -lot) + lib.fees(ca[:, b], lot) + lib.fees(pb[:, b], -lot) + lib.fees(pa[:, a], lot))
                    c["quotes"] += int(g.sum())
                    for e in (buy, sell):  # at most one side can be positive at a snapshot
                        v = g & (e > 0)
                        if v.any():
                            f = v & np.r_[g[1:], False]  # the next snapshot is quotable too
                            nxt = np.r_[e[1:], np.nan][f]
                            c["violations"], c["best"] = c["violations"] + int(v.sum()), max(c["best"], float(e[v].max()))
                            c["next_ok"], c["next_still"], c["next_sum"] = c["next_ok"] + len(nxt), c["next_still"] + int((nxt > 0).sum()), c["next_sum"] + float(nxt.sum())
            rows.append(c)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "parity.csv", index=False)
    g = d.groupby("symbol")[["quotes", "violations", "next_ok", "next_still", "next_sum"]].sum()
    print(pd.DataFrame({"box_quotes": g.quotes, "violations": g.violations, "share": (g.violations / g.quotes).round(5),
                        "best_rupees": d.groupby("symbol").best.max().round(0), "still_there_next": (g.next_still / g.next_ok).round(4),
                        "mean_if_filled_next": (g.next_sum / g.next_ok).round(1)}).to_string())


def log_trials():
    """Count the 70 roster variants in the project's trial log (runs/trials.csv), once."""
    f = lib.ROOT / "runs/trials.csv"
    old = pd.read_csv(f)
    if old.name.astype(str).str.startswith("LAB1_").any():
        return print("LAB1 rows are already in the trial log")
    s = stats(TRAIN + VALID)
    s = s[s.family.isin(list("ABCDEF"))].reset_index(drop=True)
    new = pd.DataFrame({"name": "LAB1_" + s.variant, "start": "2026-10-19", "end": "2026-12-15", "days": s.sessions, "n_trades": s.trades,
                        "total_pnl": s.m * s.sessions, "sharpe": s.m / s.sd * np.sqrt(252), "holdout": False,
                        "n_trials": len(old.query("holdout == False")) + 1 + s.index,
                        "notes": "LAB1 roster v1: paper replay on recorded 5-second quotes, rupees per session over TRAIN + VALID",
                        "at": pd.Timestamp.now().isoformat(timespec="seconds")})
    pd.concat([old, new], ignore_index=True).to_csv(f, index=False)
    print(f"trial log: {len(old)} rows -> {len(old) + len(new)}")


def demo():
    """A synthetic tape: 7 strikes, 1-point spreads, spot flat at 100 then +1% at snapshot 13 (one minute in)."""
    n = 5000
    ts = pd.DatetimeIndex(pd.Timestamp("2026-01-05 09:16:00") + pd.to_timedelta(np.arange(n) * 5, "s"))
    sec = np.asarray((ts - ts.normalize()).total_seconds())
    K = np.arange(97.0, 104.0)
    spot = np.where(np.arange(n) >= 13, 101.0, 100.0)
    call = np.maximum(spot[:, None] - K[None, :], 0) + 2.0
    put = np.maximum(K[None, :] - spot[:, None], 0) + 2.0
    bid = np.stack([call, put], axis=2)
    t = Tape("20260105", "NIFTY", ts, sec, K, bid, bid + 1.0, np.full(bid.shape, 100.0), np.full(bid.shape, 100.0), spot, pd.Timestamp("2026-01-06"))
    sig = np.zeros(n, int)
    sig[13] = CALL
    r = Rule("x", "A", sig, 180, 60, False, None, None, True, 3)
    tr = simulate(t, r)
    assert len(tr) == 1 and tr[0]["t_in"] == ts[14] and tr[0]["t_out"] == ts[14 + 36], tr  # filled one snapshot later, out after 180 s
    ask_in, bid_out, lot = 101 - 101 + 2 + 1.0, 2.0, lib.LOT["NIFTY"]  # ATM strike 101 at the signal: call bid 2, ask 3
    fee = float(lib.fees(ask_in, lot)) + float(lib.fees(bid_out, -lot))
    assert abs(tr[0]["gross"] - lot * (bid_out - ask_in)) < 1e-9 and abs(tr[0]["net"] - (lot * (bid_out - ask_in) - fee)) < 1e-9, tr
    t2 = t._replace(bid=np.where((np.arange(n) > 60)[:, None, None], bid * 3, bid), ask=np.where((np.arange(n) > 60)[:, None, None], bid * 3 + 1, bid + 1))
    assert simulate(t2, r)[0]["net"] == tr[0]["net"]  # quotes after the exit cannot change the trade
    t3 = t._replace(bid=np.where((np.arange(n) == 14)[:, None, None], 0.0, bid))  # no usable quote at the first fill snapshot
    assert simulate(t3, r)[0]["t_in"] == ts[15]
    sig2 = np.full(n, CALL)
    many = simulate(t, r._replace(sig=sig2))
    gaps = [(b["t_in"] - a["t_out"]).total_seconds() for a, b in zip(many, many[1:])]
    assert min(gaps) >= 60 and all(x["t_out"] <= ts[np.searchsorted(sec, FORCE)] for x in many), (min(gaps), many[-1])
    fly = simulate(t, Rule("f", "F", np.where(np.arange(n) == 20, FLY, 0), 0, 0, True, None, clock(10, 0), True, 60))
    assert len(fly) == 1 and abs(fly[0]["gross"] - lot * -4.0) < 1e-9, fly  # four legs, each loses its 1-point spread
    ex = np.arange(n) == 30
    tz = simulate(t, Rule("z", "D", np.where(np.arange(n) == 20, STRADDLE, 0), 3600, 0, True, {STRADDLE: ex}, None, True, 60))
    assert tz[0]["t_in"] == ts[21] and tz[0]["t_out"] == ts[31], tz  # an exit signal seen at snapshot 30 is filled at 31
    R = rules(t)
    assert len([x for x in R if x.family in "ABCDEF"]) == 70 and len({x.name for x in R}) == len(R) == 75, len(R)
    mom = next(x for x in R if x.name == "mom_1_10bp_3")
    assert mom.sig[13] == CALL and mom.sig[12] == 0 and (mom.sig[26:] == 0).all(), mom.sig[10:30]  # +1% seen from snapshot 13 for one minute
    assert lookback(t, 1)[13] == 1 and lookback(t, 1)[5] == -1
    if (OUT / "stage1.json").exists() and len(sessions("valid")) == len(VALID):  # on the server: the VALID look must reproduce F98's four fails
        res = look(json.loads((OUT / "stage1.json").read_text()), VALID, 0.0125, "VALID (re-check)")
        assert len(res) == 4 and not any(res.values()), res
    print("demo ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        todo = a[1:] or sorted(f.stem[7:] for f in IN2.glob("quotes_????????.parquet") if not (OUT / f"day_{f.stem[7:]}.parquet").exists())
        run(todo)
    else:
        {"board": lambda: board(a[1] if len(a) > 1 else "all"), "stage1": stage1, "stage2": stage2, "stage3": stage3, "carry": carry, "parity": parity,
         "log": log_trials, "demo": demo}[a[0]]()
