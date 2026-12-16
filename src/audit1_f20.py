"""AUDIT-1 (registered a0c0ae4, RESEARCH.md queue): F20's signed rule with the like-for-like signal.
(1) Reproduces F20 as it stands: strat_h1_voltiming.cycles + strat_h1b_hedged.hedged_long (both unchanged).
(2) The same rule with s' = s - log(tau*252/n): tau = atm.parquet's tau of the entry, n = cycles()'s n.
  python audit1_f20.py        -> both symbols; trial rows AUDIT1_F20_signed_* in runs/trials.csv (once)
  python audit1_f20.py demo   -> self-check"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import bt
import lib

F20 = {"BANKNIFTY": "444 cycles, signed -208 a cycle, Sharpe -0.14, years 5/9",
       "NIFTY": "331 cycles, signed -677 a cycle, Sharpe -0.59, years 3/8"}


def shift(tau, n):
    """log(tau*252/n): how far s sits above the like-for-like signal."""
    return np.log(np.asarray(tau, float) * 252 / np.asarray(n, float))


def rule(h, sig, ses):
    """F20's signed rule as in strat_h1b_hedged's __main__: net per cycle, Sharpe of the daily series, year sums."""
    signed = np.where(np.asarray(sig) > 0, 1, -1) * h.gross.to_numpy() - h.cost.to_numpy()
    yr = pd.Series(signed, index=h.date).groupby(lambda d: d.year).sum()
    days = ses[(ses >= h.date.min()) & (ses <= h.expiry.max())]
    daily = pd.Series(signed, index=h.expiry).groupby(level=0).sum().reindex(days, fill_value=0.0) / 5e5
    return signed, float(lib.sharpe(daily)), yr, len(days)


def rho_t(sig, g):
    r = spearmanr(sig, g)[0]
    return r, r * np.sqrt(len(g) - 1)


def run(symbol):
    from strat_h1_voltiming import cycles
    from strat_h1b_hedged import hedged_long
    c = cycles(symbol)
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @symbol")[["date", "expiry", "tau"]]
    assert not atm.duplicated(["date", "expiry"]).any()
    c = c.merge(atm, on=["date", "expiry"], how="left", validate="one_to_one")
    assert c.tau.notna().all(), c[c.tau.isna()]
    gap = np.abs(c.tau.to_numpy() - np.asarray(lib.tau(c.date, c.expiry), float)).max()
    h = hedged_long(symbol, c).merge(c[["date", "expiry", "n", "tau"]], on=["date", "expiry"], how="left", validate="one_to_one")
    ses, n = bt.sessions(), len(h)
    sh = shift(h.tau, h.n)
    s2 = h.s.to_numpy() - sh
    old, new = rule(h, h.s, ses), rule(h, s2, ses)
    flips = int(((h.s.to_numpy() > 0) != (s2 > 0)).sum())
    print(f"{symbol}: {n} cycles {h.date.min().date()}..{h.expiry.max().date()}; atm.parquet tau vs lib.tau max |diff| {gap:.2e}")
    print(f"  (1) reproduction: hedged long gross mean {h.gross.mean():,.0f} (t {h.gross.mean() / h.gross.std() * np.sqrt(n):.2f}), "
          f"cost {h.cost.mean():,.0f}; std hedged {h.gross.std():,.0f} vs unhedged {h.unhedged.std():,.0f}")
    r, t = rho_t(h.s, h.gross)
    print(f"      spearman(s, gross) {r:.3f} (t {t:.2f}) | signed net {old[0].mean():,.0f} a cycle, Sharpe {old[1]:.2f}, "
          f"years + {int((old[2] > 0).sum())}/{len(old[2])} | F20 recorded: {F20[symbol]}")
    print("      signed net by year:", old[2].round(0).to_dict())
    r2, t2 = rho_t(s2, h.gross)
    print(f"  (2) like-for-like: shift log(tau*252/n) mean {sh.mean():.3f} min {sh.min():.3f} max {sh.max():.3f}; "
          f"longs {int((h.s > 0).sum())} -> {int((s2 > 0).sum())}, sides flipped {flips}")
    print(f"      spearman(s', gross) {r2:.3f} (t {t2:.2f}) | signed net {new[0].mean():,.0f} a cycle, Sharpe {new[1]:.2f}, "
          f"years + {int((new[2] > 0).sum())}/{len(new[2])}; change {new[0].mean() - old[0].mean():+,.0f} a cycle")
    print("      signed net by year:", new[2].round(0).to_dict())
    fl = (h.s.to_numpy() > 0) != (s2 > 0)
    print(f"      flipped cycles: hedged long gross mean {h.gross[fl].mean():,.0f}, net change {(-2 * h.gross[fl]).sum() / n:+,.0f} a cycle")
    ok = new[1] >= 0.67 and (new[2] > 0).sum() >= np.ceil(2 / 3 * len(new[2]))
    return dict(symbol=symbol, t=t2, rule_ok=ok, signed=new[0], sharpe=new[1], days=new[3], start=h.date.min(), end=h.expiry.max(), n=n)


def log_trials(res):
    f = lib.ROOT / "runs/trials.csv"
    old = pd.read_csv(f)
    if old.name.astype(str).str.startswith("AUDIT1_F20_").any():
        return print("AUDIT1 rows are already in the trial log")
    new = pd.DataFrame([{"name": f"AUDIT1_F20_signed_{r['symbol']}", "start": r["start"].date().isoformat(), "end": r["end"].date().isoformat(),
                         "days": r["days"], "n_trades": r["n"], "total_pnl": float(r["signed"].sum()), "sharpe": r["sharpe"], "holdout": False,
                         "notes": "AUDIT-1: F20 signed rule (hedged ATM straddle, B1 cycles) with s' = s - log(tau*252/n); rupees, 1 lot"} for r in res])
    new["n_trials"] = len(old.query("holdout == False")) + 1 + new.index
    new["at"] = pd.Timestamp.now().isoformat(timespec="seconds")
    pd.concat([old, new], ignore_index=True).to_csv(f, index=False)
    print(f"trial log: {len(old)} rows -> {len(old) + len(new)}")


def demo():
    assert abs(shift(4.3 / 252, 4) - np.log(4.3 / 4)) < 1e-12 and abs(shift(5 / 252, 5)) < 1e-12  # weekly cycle with a weekend; no break
    ses = pd.DatetimeIndex(pd.bdate_range("2020-01-06", periods=12))
    h = pd.DataFrame({"date": ses[[0, 5]], "expiry": ses[[4, 9]], "gross": [1000.0, -500.0], "cost": [100.0, 100.0]})
    signed, _, yr, nd = rule(h, np.array([0.05, -0.2]), ses)
    assert signed.tolist() == [900.0, 400.0] and nd == 10 and yr.to_dict() == {2020: 1300.0}
    s2 = np.array([0.05, -0.2]) - shift([4.3 / 252, 4.3 / 252], [4, 4])  # 0.05 < log(4.3/4) = 0.072: the long becomes a short
    assert rule(h, s2, ses)[0].tolist() == [-1100.0, 400.0]
    print("demo ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        demo()
    else:
        res = [run(s) for s in ("BANKNIFTY", "NIFTY")]
        bank = next(r for r in res if r["symbol"] == "BANKNIFTY")
        verdict = bank["t"] > 2 and any(r["rule_ok"] for r in res)
        print(f"bar (H1b's original): BANKNIFTY spearman t {bank['t']:.2f} (> 2), signed rule Sharpe >= 0.67 with 2/3 of years: "
              + ", ".join(f"{r['symbol']} {r['sharpe']:.2f} {'meets' if r['rule_ok'] else 'fails'}" for r in res) + f" -> {'PASS' if verdict else 'FAIL'}")
        log_trials(res)
