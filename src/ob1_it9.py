"""OB1 Iteration 9 "go with the flow" (RESEARCH.md queue, registered 2346969 on 16-Dec-2026 before any run; 9 counted
trials). Spike entries scaled to the prior day's ATM IV, adaptive exits (stop, trail, 15:15), the same entries held to
15:15, and R3 with the adaptive exit. NIFTY + BANKNIFTY minute bars 2016-01-01..2024-12-31; days, option model, spreads
and fees exactly as ob1_it2 (Black-76 at the prior day's ATM IV, constant intraday). Control: the other side at the
same moments with the exit rule applied to that side, 10,000 random flips.
  python ob1_it9.py run    -> runs/ob1/it9_trades.parquet, report, 9 rows in runs/trials.csv (once)
  python ob1_it9.py demo   -> offline self-check (exits, entries, no look-ahead, pricing = it-2's)"""
import sys

import numpy as np
import pandas as pd

import lib
import ob1_it2 as it2

SPIKE = [(m, k) for m in (5, 15) for k in (2, 3)]
S_STOP, A_TRAIL, B_GIVE, M_R3 = 1.0, 1.0, 0.5, 60
J0, J1, J1030, JEND, CAP = 15, 315, 75, 360, 3  # minutes after 09:15: 09:30, 14:30, 10:30, 15:15; entries a symbol-day
NSHUF, ALPHA = 10_000, 0.05 / 9
OUT = lib.ROOT / "runs/ob1/it9_trades.parquet"


def sigma(iv, m):
    return iv * np.sqrt(m / (252 * 375))


def grid(bars, d):
    """Price at every bar end 09:15..15:30 (index = minutes after 09:15), forward-filled; index 0 = the first open."""
    end = bars.close.copy()
    end.index = end.index + pd.Timedelta(minutes=1)  # a bar's close is the price at its end
    g = end.reindex(pd.date_range(pd.Timestamp(f"{d} 09:15"), periods=376, freq="min"))
    g.iloc[0] = bars.open.iloc[0]
    return g.ffill().to_numpy(float)


def exit_at(p, ji, side, unit):
    """Adaptive exit from a fill at bar end ji -> (fill index, reason). A trigger seen at bar end j fills at j + 1,
    or at 15:15 if that is later; untriggered positions leave at 15:15."""
    E, best = p[ji], 0.0
    for j in range(ji + 1, JEND):
        fav = side * (p[j] - E)
        best = max(best, fav)
        if fav <= -S_STOP * unit:
            return min(j + 1, JEND), "stop"
        if best >= A_TRAIL * unit and fav <= (1 - B_GIVE) * best:
            return min(j + 1, JEND), "trail"
    return JEND, "time"


def day_trades(p, iv, m, k):
    """Spike entries for one symbol-day: one position at a time, m-minute cool-down after an exit, at most CAP."""
    sm, out, j = sigma(iv, m), [], J0
    while j <= J1 and len(out) < CAP:
        r = np.log(p[j] / p[j - m])
        if abs(r) >= k * sm:
            side, ji = (1 if r > 0 else -1), j + 1
            unit = sm * p[ji]
            jo, why = exit_at(p, ji, side, unit)
            jo2, why2 = exit_at(p, ji, -side, unit)
            out.append(dict(j=j, ji=ji, side=side, jo=jo, why=why, jo_other=jo2, why_other=why2, unit=unit))
            j = jo + m
            continue
        j += 1
    return out


def leg(sym, ts_in, s_in, ts_out, s_out, expiry, iv, call, hs):
    """it-2's trade() with its parts -> (net ₹, premium in, gross ₹ mid to mid, net ₹ with the half-spread doubled)."""
    K = round(s_in / it2.SYMS[sym]) * it2.SYMS[sym]
    mid_in = float(lib.black76(s_in, K, lib.tau(ts_in, expiry)[0], iv, call))
    mid_out = float(lib.black76(s_out, K, lib.tau(ts_out, expiry)[0], iv, call))
    lot = lib.LOT[sym]

    def net(h):
        a, b = mid_in * (1 + h), mid_out * (1 - h)
        return float((b - a) * lot - lib.fees(a, lot) - lib.fees(b, -lot))
    return net(hs), mid_in * (1 + hs), (mid_out - mid_in) * lot, net(2 * hs)


def record(sym, d, name, ji, jo, jo2, why, side, unit, p, iv, exp_ts, hs, is_exp):
    t0 = pd.Timestamp(f"{d} 09:15")
    q = lambda a, b, c: leg(sym, t0 + pd.Timedelta(minutes=int(a)), p[a], t0 + pd.Timedelta(minutes=int(b)), p[b],
                            exp_ts, iv, c, hs)
    call = side > 0
    net, prem, gross, net2 = q(ji, jo, call)
    hold, _, hgross, hold2 = q(ji, JEND, call)
    return dict(sym=sym, day=d, variant=name, call=call, ji=ji, jo=jo, why=why, pnl=net, prem=prem, gross=gross,
                pnl_2hs=net2, pnl_other=q(ji, jo2, not call)[0], hold=hold, hold_gross=hgross, hold_2hs=hold2,
                hold_other=q(ji, JEND, not call)[0], expiry_day=is_exp,
                **{f"y{h}": side * (p[min(ji + h, JEND)] - p[ji]) / unit for h in (5, 15, 30, 60)})


def days():
    """it-2's day loop: minute bars, the PRIOR day's ATM IV and the nearest expiry live that day."""
    hs = it2.half_spread()
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet")
    for sym in it2.SYMS:
        mb = pd.read_parquet(lib.ROOT / f"data/processed/minute_{sym.lower()}.parquet").loc[it2.START:it2.END + " 23:59"]
        a = atm[atm.symbol == sym].sort_values(["date", "expiry"])
        near = a[a.tau > 0].groupby("date").first()
        for d, bars in mb.groupby(mb.index.date):
            d = pd.Timestamp(d)
            prev = near.index[near.index < d]
            live = a[(a.date == prev[-1]) & (a.expiry >= d)] if len(prev) else a.iloc[:0]
            if live.empty:
                continue
            iv, expiry = live.iloc[0].atm_iv, pd.Timestamp(live.iloc[0].expiry)
            yield sym, d.strftime("%Y-%m-%d"), bars, iv, expiry + pd.Timedelta(hours=15.5), hs[sym], expiry == d
        print(sym, "days done", flush=True)


def run():
    rows, nday = [], 0
    for sym, d, bars, iv, exp_ts, hs, is_exp in days():
        t = bars.index
        if t[0].strftime("%H:%M") != "09:15" or t[-1] < pd.Timestamp(f"{d} 15:15") or not np.isfinite(iv):
            continue
        p, nday = grid(bars, d), nday + 1
        for m, k in SPIKE:
            for x in day_trades(p, iv, m, k):
                rows.append(record(sym, d, f"m{m}_k{k}", x["ji"], x["jo"], x["jo_other"], x["why"], x["side"], x["unit"],
                                   p, iv, exp_ts, hs, is_exp))
        for r in it2.day_rows(sym, d, bars, iv, exp_ts, hs, None):
            if r["rule"] == "R3_trend":
                side = 1 if r["call"] else -1
                unit = sigma(iv, M_R3) * p[J1030]
                (jo, why), (jo2, _) = exit_at(p, J1030, side, unit), exit_at(p, J1030, -side, unit)
                rows.append(record(sym, d, "R3_adaptive", J1030, jo, jo2, why, side, unit, p, iv, exp_ts, hs, is_exp)
                            | {"it2_pnl": r["pnl"], "it2_other": r["pnl_other"]})
    tr = pd.DataFrame(rows)
    tr["sym_days"] = nday
    tr.to_parquet(OUT)
    report(tr)
    log_trials(tr)


def pval(a, b, seed=9):
    """Random-side control: mean of the flips and the share of flips whose mean >= the actual mean."""
    rng, dlt, null = np.random.default_rng(seed), b - a, []
    for _ in range(NSHUF // 1000):
        null.append(a.mean() + (rng.random((1000, len(a))) < 0.5) @ dlt / len(a))
    null = np.concatenate(null)
    return null.mean(), (null >= a.mean()).mean()


def bar_line(name, g, col, other, col2, years):
    a = g[col].to_numpy()
    rnd, p = pval(a, g[other].to_numpy())
    yrs = g.groupby(years)[col].mean()
    ok = a.mean() > 0 and (yrs > 0).sum() >= 7 and p < ALPHA and len(a) >= 100 and g[col2].mean() > 0
    print(f"{name:18s} {len(a):6d} {a.mean():7.0f} {a.std():6.0f} {(a > 0).mean():4.0%} {(yrs > 0).sum():2d}/{len(yrs)} "
          f"{rnd:7.0f} {p:7.4f} {g[col2].mean():7.0f}  {'PASS' if ok else 'FAIL'}")
    print(f"{'':18s} by year: " + " ".join(f"{y}:{v:.0f}" for y, v in yrs.items()))
    return ok


def report(tr):
    years = pd.to_datetime(tr.day).dt.year
    print(f"symbol-days {tr.sym_days.iloc[0]}; bar: mean>0, >=7/9 yrs, p<{ALPHA:.4f} vs random side, n>=100, mean>0 at 2x spread")
    print(f"{'variant':18s} {'n':>6s} {'mean':>7s} {'sd':>6s} {'win':>4s} {'yrs':>5s} {'random':>7s} {'p':>7s} {'2xhs':>7s}")
    for v in [f"m{m}_k{k}" for m, k in SPIKE] + ["R3_adaptive"]:
        g = tr[tr.variant == v]
        bar_line(v, g, "pnl", "pnl_other", "pnl_2hs", years[g.index])
        if v != "R3_adaptive":
            bar_line(v + "_hold", g, "hold", "hold_other", "hold_2hs", years[g.index])
    g = tr[tr.variant == "R3_adaptive"]
    dd = g.pnl - g.hold
    print(f"R3_adaptive minus R3 to 15:15 (paired): {dd.mean():.0f} a trade, t {dd.mean() / dd.std() * np.sqrt(len(dd)):.2f}; "
          f"R3 recomputed vs it-2's rows: max |diff| {(g.hold - g.it2_pnl).abs().max():.6f}")
    rec = pd.read_parquet(lib.ROOT / "runs/ob1/it2_trades.parquet").query("rule == 'R3_trend'")
    mg = g.merge(rec[["sym", "day", "pnl"]], on=["sym", "day"], suffixes=("", "_rec"))
    print(f"R3 vs the recorded it2_trades.parquet: {len(mg)} of {len(rec)} rows matched, max |diff| {(mg.hold - mg.pnl_rec).abs().max():.6f}")
    print("\ndescriptive (adaptive exits): trades/symbol-day, hold min (median), win, mean win / loss, by exit, by symbol, "
          "expiry day vs other, index move after entry in sigma_m units (+5/+15/+30/+60), cost a trade")
    for v, g in tr.groupby("variant"):
        hold = (g.jo - g.ji).median()
        w, l = g.pnl[g.pnl > 0].mean(), g.pnl[g.pnl <= 0].mean()
        ys = " ".join(f"{g[c].mean():+.2f}(t{g[c].mean() / g[c].std() * np.sqrt(len(g)):.1f})" for c in ("y5", "y15", "y30", "y60"))
        print(f"{v:12s} {len(g) / g.sym_days.iloc[0]:.2f}/day hold {hold:.0f}m win {(g.pnl > 0).mean():.0%} "
              f"+{w:.0f}/{l:.0f} cost {(g.gross - g.pnl).mean():.0f}")
        print("   exits: " + " ".join(f"{k} {int(n)} ({m:.0f})" for k, (n, m) in g.groupby("why").pnl.agg(["size", "mean"]).iterrows())
              + " | sym: " + " ".join(f"{k} {m:.0f}" for k, m in g.groupby("sym").pnl.mean().items())
              + f" | expiry {g.pnl[g.expiry_day].mean():.0f} other {g.pnl[~g.expiry_day].mean():.0f}")
        print(f"   move after entry: {ys}")


def log_trials(tr):
    """The nine variants in the project's trial log (runs/trials.csv), once."""
    f = lib.ROOT / "runs/trials.csv"
    old = pd.read_csv(f)
    if old.name.astype(str).str.startswith("OB1_it9_").any():
        return print("OB1_it9 rows are already in the trial log")
    rows = []
    for v in [f"m{m}_k{k}" for m, k in SPIKE] + ["R3_adaptive"]:
        for col, sfx in (("pnl", ""), ("hold", "_hold")):
            if v == "R3_adaptive" and col == "hold":
                continue  # R3 to 15:15 is it-2's counted rule, not a new trial
            g = tr[tr.variant == v]
            day = g.groupby("day")[col].sum()
            rows.append({"name": f"OB1_it9_{v}{sfx}", "start": "2016-01-01", "end": "2024-12-31", "days": len(day),
                         "n_trades": len(g), "total_pnl": g[col].sum(), "sharpe": day.mean() / day.std() * np.sqrt(252),
                         "holdout": False, "notes": "OB1 it-9: option-priced history (it-2 model), rupees; sharpe over days with trades"})
    new = pd.DataFrame(rows)
    new["n_trials"] = len(old.query("holdout == False")) + 1 + new.index
    new["at"] = pd.Timestamp.now().isoformat(timespec="seconds")
    pd.concat([old, new], ignore_index=True).to_csv(f, index=False)
    print(f"trial log: {len(old)} rows -> {len(old) + len(new)}")


def demo():
    assert abs(sigma(0.14, 5) - 0.001018) < 2e-6 and abs(sigma(0.14, 60) - 0.003528) < 2e-6
    E, u = 100.0, 1.0
    p = np.full(JEND + 16, E)
    p[11:14] = [101.2, 101.5, 100.7]          # best +1.5 >= a*u; at 13 fav 0.7 <= 0.75 -> trail, filled at 14
    assert exit_at(p, 10, 1, u) == (14, "trail"), exit_at(p, 10, 1, u)
    assert exit_at(p, 10, -1, u) == (12, "stop"), exit_at(p, 10, -1, u)  # the put side: -1.2 <= -1 at 11 -> stop at 12
    assert exit_at(np.full(JEND + 16, E), 10, 1, u) == (JEND, "time")
    q = np.full(JEND + 16, E)
    q[JEND - 1] = 98.0                        # a stop seen at 15:14 fills at 15:15
    assert exit_at(q, 10, 1, u) == (JEND, "stop")
    # entries: a spike up at minute 100 is taken on the next bar end; later prices cannot change the decision
    iv = 0.14
    day = np.full(376, 20000.0)
    day[100:] = 20000 * (1 + 3 * sigma(iv, 5))
    a = day_trades(day, iv, 5, 2)
    assert a[0]["j"] == 100 and a[0]["ji"] == 101 and a[0]["side"] == 1, a
    alt = day.copy()
    alt[101:] = 19000.0
    assert day_trades(alt, iv, 5, 2)[0]["j"] == 100 and day_trades(alt, iv, 5, 2)[0]["side"] == 1
    saw = 20000 * (1 + 3 * sigma(iv, 5) * np.sign(np.sin(np.arange(376) / 3)))  # many spikes: the cap holds
    b = day_trades(saw, iv, 5, 2)
    assert len(b) <= CAP and all(b[i + 1]["j"] >= b[i]["jo"] + 5 for i in range(len(b) - 1)), b
    # pricing is it-2's trade(), unchanged
    exp, t0, t1 = pd.Timestamp("2024-01-25 15:30"), pd.Timestamp("2024-01-22 09:30"), pd.Timestamp("2024-01-22 15:15")
    for c in (True, False):
        mine, ref = leg("NIFTY", t0, 21500, t1, 21650, exp, 0.13, c, 0.0011), it2.trade("NIFTY", t0, 21500, t1, 21650, exp, 0.13, c, 0.0011)
        assert abs(mine[0] - ref[0]) < 1e-9 and abs(mine[1] - ref[1]) < 1e-9 and mine[3] < mine[0], (mine, ref)
    a_, b_ = np.array([1.0, 2, 3, 4]), np.array([-1.0, -2, -3, -4])
    rnd, pv = pval(a_, b_)
    assert abs(rnd) < 0.2 and pv < 0.1, (rnd, pv)
    print("demo ok")


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
