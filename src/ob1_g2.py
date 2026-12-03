"""OB1 it-3 gate G2 (registered 2026-12-03): R3/R4 signals on real-quote stream days, ACTUAL chain fills vs model.
Not a pass gate (n is small) -- measures model optimism.  python ob1_g2.py run"""
import glob
import sys
import numpy as np
import pandas as pd
import lib
import ob1_it2 as o
import ob1_stageA as sa

ROOT = lib.ROOT
DAYS = ("20261023", "20261117")


def actual(chain, sym, ts_in, call):
    """Real fill: ATM at entry minute, buy at ask, sell same contract at bid at 15:14/15:15. None if quotes missing."""
    c = chain[chain.symbol == sym]
    d = ts_in.strftime("%Y%m%d")
    exp = min(e for e in c.expiry.unique() if str(e)[:10].replace("-", "") >= d)
    c = c[c.expiry == exp].sort_values("ts").groupby(["m", "strike", "opt"]).last()
    m_in = ts_in.floor("min")
    if m_in not in c.index.get_level_values(0):
        return None
    snap = c.loc[m_in]
    spot = snap.spot.iloc[0]
    ks = snap.index.get_level_values(0).unique().to_numpy()
    K, opt = ks[np.abs(ks - spot).argmin()], "CE" if call else "PE"
    for mm in ("15:15", "15:14", "15:13"):
        key = (pd.Timestamp(f"{ts_in.date()} {mm}"), K, opt)
        if key in c.index and c.loc[key].bid > 0:
            ask, bid, lot = snap.loc[(K, opt)].ask, c.loc[key].bid, lib.LOT[sym]
            return float((bid - ask) * lot - lib.fees(ask, lot) - lib.fees(bid, -lot)), float(ask), float(bid)
    return None


def run():
    hs = o.half_spread()
    atm = pd.read_parquet(ROOT / "data/processed/atm.parquet")
    rows = []
    days = [d.split("/")[-1] for d in sorted(glob.glob(str(ROOT / "runs/stream/2026*")))]
    for day in [d for d in days if DAYS[0] <= d <= DAYS[1]]:
        chain = sa.load(day, "chain")
        if chain is None:
            continue
        D = pd.Timestamp(day)
        for sym in o.SYMS:
            mb = pd.read_parquet(ROOT / f"data/processed/minute_{sym.lower()}.parquet").loc[D.strftime("%Y-%m-%d")]
            a = atm[atm.symbol == sym]
            prev = a[a.date < D].date.max()
            live = a[(a.date == prev) & (a.expiry >= D)].sort_values("expiry")
            if live.empty or mb.empty:
                continue
            exp = pd.Timestamp(live.iloc[0].expiry) + pd.Timedelta(hours=15.5)
            for r in o.day_rows(sym, D.strftime("%Y-%m-%d"), mb, live.iloc[0].atm_iv, exp, hs[sym], None):
                if r["rule"] not in ("R3_trend", "R4_pullback"):
                    continue
                act = actual(chain, sym, r["ts_in"], r["call"])
                rows.append({**r, "actual": None if act is None else act[0],
                             "ask_in": None if act is None else act[1], "bid_out": None if act is None else act[2]})
    t = pd.DataFrame(rows)
    t.to_parquet(ROOT / "runs/ob1/g2_fills.parquet")
    print(t[["day", "sym", "rule", "call", "ts_in", "prem", "ask_in", "bid_out", "pnl", "actual"]].round(1).to_string(index=False))
    ok = t.dropna(subset=["actual"])
    print("\nn with real fills", len(ok), "of", len(t))
    print(ok.groupby("rule")[["pnl", "actual"]].agg(["count", "mean"]).round(0).to_string())
    print("model minus actual, mean per trade:", round((ok.pnl - ok.actual).mean()))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
