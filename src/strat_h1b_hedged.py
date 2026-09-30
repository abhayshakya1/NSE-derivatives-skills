"""H1b: delta-hedged ATM straddles over B1 cycles, signed by the HAR signal s (design in RESEARCH.md, it13).
Fractional daily hedges on official closes = upper bound on how well variance-forecast skill can be monetized."""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import bt, lib
from strat_h1_voltiming import cycles

HEDGE_COST, REBAL_FEE = 0.00038, 20 * 1.18


def hedged_long(symbol, c):
    lot = lib.LOT[symbol]
    px = bt.fo().query("symbol == @symbol and inst == 'OPT'").set_index(["date", "expiry", "strike", "opt"]).close
    px = px[~px.index.duplicated()]
    atm = pd.read_parquet(lib.ROOT / "data/processed/atm.parquet").query("symbol == @symbol").set_index(["date", "expiry"]).atm_iv
    S = bt.official_close().loc[symbol]
    ses = bt.sessions()
    out = []
    for r in c.itertuples():
        days = ses[(ses >= r.date) & (ses <= r.expiry)]
        if len(days) < 2:
            continue
        K, E = r.strike, r.expiry
        opt_pnl = hedge_pnl = cost = 0.0
        prev_delta = 0.0
        C0, P0 = r.CE, r.PE
        cost += float(lib.fees(C0, lot) + lib.fees(P0, lot) + lot * (lib.slippage(C0) + lib.slippage(P0)))
        for d0, d1 in zip(days[:-1], days[1:]):
            iv = atm.get((d0, E), np.nan)
            iv = r.atm_iv if not np.isfinite(iv) else iv  # missing/NaN ATM IV -> entry IV
            T = float(lib.tau(d0, E)[0])
            dc, _, _, _ = lib.greeks(S[d0], K, T, iv, True)
            dp, _, _, _ = lib.greeks(S[d0], K, T, iv, False)
            delta = float(dc + dp)  # straddle delta per unit; hedge = -delta
            trade = abs(delta - prev_delta) * lot * S[d0]
            cost += HEDGE_COST * trade + (REBAL_FEE if trade > 0 else 0)
            hedge_pnl += -delta * lot * (S[d1] - S[d0])
            prev_delta = delta
        cost += HEDGE_COST * abs(prev_delta) * lot * S[days[-1]]  # unwind hedge at expiry
        ST = S[E]
        intr_c, intr_p = max(ST - K, 0), max(K - ST, 0)
        opt_pnl = lot * (intr_c + intr_p - C0 - P0)
        cost += float(lib.exercise_stt(intr_c, lot) + lib.exercise_stt(intr_p, lot))
        out.append({"date": r.date, "expiry": E, "s": r.s, "gross": opt_pnl + hedge_pnl, "cost": cost,
                    "unhedged": opt_pnl, "prem": lot * (C0 + P0)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    for symbol in ("BANKNIFTY", "NIFTY"):
        c = cycles(symbol)
        h = hedged_long(symbol, c)
        long_net = h.gross - h.cost
        signed = np.where(h.s > 0, 1, -1) * h.gross - h.cost
        rho, _ = spearmanr(h.s, h.gross)
        n = len(h)
        yr = pd.Series(signed.values, index=h.date).groupby(lambda d: d.year).sum()
        daily = pd.Series(signed.values, index=h.expiry).groupby(level=0).sum()
        days = bt.sessions()[(bt.sessions() >= h.date.min()) & (bt.sessions() <= h.expiry.max())]
        daily = daily.reindex(days, fill_value=0.0) / 5e5
        print(f"{symbol}: {n} cycles | hedged long gross mean ₹{h.gross.mean():,.0f} (t {h.gross.mean() / h.gross.std() * np.sqrt(n):.2f}),"
              f" cost ₹{h.cost.mean():,.0f}/cycle, unhedged mean ₹{h.unhedged.mean():,.0f}; std hedged {h.gross.std():,.0f} vs unhedged {h.unhedged.std():,.0f}")
        print(f"   spearman(s, hedged gross) {rho:.3f} (t {rho * np.sqrt(n - 1):.2f}) | signed rule net mean ₹{signed.mean():,.0f},"
              f" Sharpe {lib.sharpe(daily):.2f}, years + {int((yr > 0).sum())}/{len(yr)} | long-only net Sharpe "
              f"{lib.sharpe(pd.Series(long_net.values, index=h.expiry).groupby(level=0).sum().reindex(days, fill_value=0.0) / 5e5):.2f}")
        print("   signed net by year:", yr.round(0).to_dict())
