"""OB1 Iteration 1 / Stage A diagnostic (RESEARCH.md queue, registered 2026-12-03, 0 trials).
Per minute 09:30-14:50 on TRAIN stream days, NIFTY/SENSEX/BANKNIFTY: net P&L of buying the ATM CE / PE at t (ask)
and selling the same contract at t+H (bid), H in 10/20/30 min, vs features known at t.
  python ob1_stageA.py run    -> runs/ob1/stageA_panel.parquet + printed report
  python ob1_stageA.py demo   -> self-check of the P&L arithmetic"""
import glob
import sys
import numpy as np
import pandas as pd
import lib

ROOT = lib.ROOT
SYMS = {"NIFTY": "NIFTY_FUT", "SENSEX": "SENSEX_FUT", "BANKNIFTY": "BANKNIFTY_FUT"}
SECTORS = ["Nifty IT", "Nifty Auto", "Nifty Pharma", "Nifty Metal", "Nifty FMCG", "Nifty Energy", "Nifty Realty",
           "Nifty PSU Bank", "Nifty Next 50"]
NON_STOCK = set(SYMS) | set(SYMS.values()) | set(SECTORS) | {
    "FINNIFTY", "MIDCPNIFTY", "BANKEX", "India VIX", "MIDCPNIFTY_FUT", "FINNIFTY_FUT", "BANKEX_FUT",
    "CRUDEOIL_FUT", "SILVER_FUT", "GOLD_FUT", "NATURALGAS_FUT"}
HS = (10, 20, 30)
TRAIN = ("20261023", "20261106")
FEATS = ["ret5", "ret15", "ret30", "vwap_dist", "orb", "vol_surge", "obi", "obi_chg5", "vix", "vix_chg15",
         "breadth15", "sector15", "pcr", "doi15", "atm_iv", "iv_chg15", "spread_pct", "mins", "dte", "fii_long"]


def net(entry_ask, exit_bid, lot):
    return ((exit_bid - entry_ask) * lot - lib.fees(entry_ask, lot) - lib.fees(exit_bid, -lot))


def load(day, kind):
    fs = sorted(glob.glob(str(ROOT / f"runs/stream/{day}/{kind}_*.parquet")))
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d["ts"] = pd.to_datetime(d.ts)
    d["m"] = d.ts.dt.floor("min")
    return d


def fii_prior(day):
    fs = sorted(f for f in glob.glob(str(ROOT / "data/raw/nse_part/*.csv")) if f[-12:-4] < day)
    p = pd.read_csv(fs[-1], skiprows=1)
    r = p[p.iloc[:, 0].str.strip() == "FII"].iloc[0]
    lo, sh = float(r["Future Index Long"]), float(r["Future Index Short"])
    return lo / (lo + sh)


def tick_panel(t, mins):
    t = t.sort_values("ts").groupby(["m", "name"]).last()
    px = t.ltp.unstack().reindex(mins).ffill(limit=3)
    stocks = [c for c in px.columns if c not in NON_STOCK]
    common = pd.DataFrame(index=mins)
    common["vix"] = px["India VIX"]
    common["vix_chg15"] = px["India VIX"].diff(15)
    common["breadth15"] = (px[stocks].pct_change(15, fill_method=None) > 0).mean(axis=1) - 0.5
    sec = [c for c in SECTORS if c in px.columns]
    common["sector15"] = (px[sec].pct_change(15, fill_method=None) > 0).mean(axis=1) - 0.5
    out = {}
    for s, f in SYMS.items():
        if s not in px.columns or f not in px.columns:
            continue
        g = t.xs(f, level="name").reindex(mins).ffill(limit=3)
        d = common.copy()
        spot = px[s]
        for k in (5, 15, 30):
            d[f"ret{k}"] = spot.pct_change(k, fill_method=None)
        d["vwap_dist"] = g.ltp / g.avg_px - 1
        opening = spot[spot.index.time < pd.Timestamp("09:30").time()]
        d["orb"] = np.sign((spot > opening.max()).astype(int) - (spot < opening.min()).astype(int))
        n = np.arange(1, len(mins) + 1)
        d["vol_surge"] = g.volume.diff(5) / (g.volume / n * 5)
        d["obi"] = g.tbq / (g.tbq + g.tsq) - 0.5
        d["obi_chg5"] = d.obi.diff(5)
        out[s] = d
    return out


def chain_panel(c, s, day, hours):
    c = c[c.symbol == s]
    if c.empty:
        return None
    exp = min(e for e in c.expiry.unique() if str(e)[:10].replace("-", "") >= day)
    c = c[c.expiry == exp].sort_values("ts").groupby(["m", "strike", "opt"]).last().reset_index()
    spot = c.groupby("m").spot.last()
    strikes = np.sort(c.strike.unique())
    step = np.median(np.diff(strikes))
    q = c.set_index(["m", "strike", "opt"])
    lot = lib.LOT.get(s, 20)
    rows = []
    for m in spot.index[(spot.index.time >= hours[0]) & (spot.index.time <= hours[1])]:
        K = strikes[np.abs(strikes - spot[m]).argmin()]
        try:
            ce, pe = q.loc[(m, K, "CE")], q.loc[(m, K, "PE")]
        except KeyError:
            continue
        band = q.loc[m].loc[(q.loc[m].index.get_level_values(0) >= K - 3 * step)
                            & (q.loc[m].index.get_level_values(0) <= K + 3 * step)]
        r = {"m": m, "sym": s, "K": K, "spot": spot[m], "ce_ask": ce.ask, "ce_bid": ce.bid, "pe_ask": pe.ask,
             "pe_bid": pe.bid, "lot": lot, "atm_iv": (ce.iv + pe.iv) / 2,
             "spread_pct": ((ce.ask - ce.bid) / ((ce.ask + ce.bid) / 2) + (pe.ask - pe.bid) / ((pe.ask + pe.bid) / 2)) / 2,
             "dte": (pd.Timestamp(exp) - pd.Timestamp(day)).days}
        oi = band.oi.groupby(level="opt").sum()
        r["pcr"] = oi.get("PE", np.nan) / oi.get("CE", np.nan)
        m15 = m - pd.Timedelta(minutes=15)
        if m15 in q.index.get_level_values(0):
            b15 = q.loc[m15].reindex(band.index)
            d = (band.oi - b15.oi).groupby(level="opt").sum()
            r["doi15"] = (d.get("CE", 0) - d.get("PE", 0)) / max(oi.sum(), 1)
            r["iv_chg15"] = r["atm_iv"] - b15.loc[[(K, "CE"), (K, "PE")]].iv.mean() if (K, "CE") in b15.index else np.nan
        for h in HS:
            mh = m + pd.Timedelta(minutes=h)
            for o in ("ce", "pe"):
                key = (mh, K, o.upper())
                b = q.bid.get(key, np.nan)
                r[f"{o}{h}"] = net(r[f"{o}_ask"], b, lot) if b > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def build_day(day):
    c, t = load(day, "chain"), load(day, "tick")
    if c is None or t is None or c.m.nunique() < 120:
        return None
    mins = pd.date_range(f"{day} 09:15", f"{day} 15:29", freq="min")
    tp = tick_panel(t, mins)
    fii = fii_prior(day)
    parts = []
    for s in SYMS:
        cp = chain_panel(c, s, day, (pd.Timestamp("09:30").time(), pd.Timestamp("14:50").time()))
        if cp is None or cp.empty or s not in tp:
            continue
        cp = cp.join(tp[s], on="m")
        cp["mins"] = (cp.m - pd.Timestamp(f"{day} 09:15")).dt.total_seconds() / 60
        cp["fii_long"] = fii
        cp["day"] = day
        parts.append(cp)
    return pd.concat(parts, ignore_index=True) if parts else None


def report(p):
    ok = (p.ce_bid > 0) & (p.pe_bid > 0) & (p.spread_pct < 0.2)
    p = p[ok].copy()
    print(f"panel: {len(p):,} minute-rows, {p.day.nunique()} days, syms {sorted(p.sym.unique())}")
    print("\n== Q1 base rates (net Rs per 1-lot trade, every minute = one alternative, not additive)")
    for s in sorted(p.sym.unique()):
        for h in HS:
            g = p[p.sym == s]
            ce, pe = g[f"ce{h}"], g[f"pe{h}"]
            best = np.fmax(ce, pe)
            print(f"{s:9s} H={h:2d}  n={ce.notna().sum():5d}  CE mean {ce.mean():8.0f} win {(ce > 0).mean():.0%}  "
                  f"PE mean {pe.mean():8.0f} win {(pe > 0).mean():.0%}  ORACLE best mean {best.mean():7.0f} "
                  f"pays {(best > 0).mean():.0%}")
    p["tod"] = pd.cut(p.mins, [0, 75, 165, 255, 340], labels=["09:30-10:30", "10:30-12:00", "12:00-13:30",
                                                            "13:30-14:50"])
    p["best20"] = np.fmax(p.ce20, p.pe20)
    print("\n== Q1b H=20 oracle by time of day / expiry day (all syms)")
    print(p.groupby(["tod", p.dte == 0], observed=True).best20.agg(n="count", mean="mean",
          pays=lambda x: (x > 0).mean()).round(2).to_string())
    print("\n== Q2 information: Spearman IC vs direction (CE net - PE net) and vs opportunity (oracle best), H=20")
    p["dir20"] = p.ce20 - p.pe20
    rows = []
    for f in FEATS:
        x = p[[f, "dir20", "best20", "day"]].dropna()
        if x[f].nunique() < 3:
            rows.append((f, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
        daily = x.groupby("day").apply(lambda g: g[f].corr(g.dir20, method="spearman") if g[f].nunique() > 2 else np.nan,
                                       include_groups=False).dropna()
        t = daily.mean() / (daily.std() / np.sqrt(len(daily))) if len(daily) > 2 else np.nan
        rows.append((f, x[f].corr(x.dir20, method="spearman"), daily.mean(), (np.sign(daily) == np.sign(daily.mean())).mean(),
                     t, x[f].corr(x.best20, method="spearman")))
    print(pd.DataFrame(rows, columns=["feature", "IC_dir_pooled", "IC_dir_daymean", "same_sign_days", "t_days",
                                      "IC_size_pooled"]).round(3).to_string(index=False))


def run():
    days = sorted(d.split("/")[-1] for d in glob.glob(str(ROOT / "runs/stream/2026*")))
    days = [d for d in days if TRAIN[0] <= d <= TRAIN[1]]
    parts = []
    for d in days:
        x = build_day(d)
        print(d, 0 if x is None else len(x), "rows", flush=True)
        if x is not None:
            parts.append(x)
    p = pd.concat(parts, ignore_index=True)
    (ROOT / "runs/ob1").mkdir(exist_ok=True)
    p.to_parquet(ROOT / "runs/ob1/stageA_panel.parquet")
    report(p)


def demo():
    lot = 65
    flat = net(100.0, 100.0, lot)
    assert flat < 0, flat  # no move: lose fees
    win = net(100.0, 110.0, lot)
    assert abs((win - flat) - 10 * lot) < 3.0, (win, flat)  # 10-pt rise adds ~650 less ~1.3 extra sell-side fees
    print("demo ok", round(flat, 1), round(win, 1))


if __name__ == "__main__":
    {"run": run, "demo": demo}[sys.argv[1]]()
