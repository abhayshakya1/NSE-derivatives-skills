"""H3: opening-range breakout on index 1-min bars (design in RESEARCH.md, it7). No lookahead: breakout seen at the
close of bar b, filled at the close of b+1; stop seen at close of s, filled at close of s+1; else exit 15:20."""
import numpy as np, pandas as pd
import bt, lib


def orb(m, N):
    out = []
    for day, g in m.groupby(m.index.normalize()):
        t = g.index.strftime("%H:%M")
        c = g.close.to_numpy()
        if len(g) < 300 or "15:20" not in t:
            continue
        hi, lo = g.high.iloc[:N].max(), g.low.iloc[:N].min()
        end = int(np.where(t == "15:20")[0][0])
        brk = next((i for i in range(N, end - 1) if c[i] > hi or c[i] < lo), None)
        if brk is None:
            continue
        d = 1 if c[brk] > hi else -1
        e = brk + 1
        stop_lvl = lo if d == 1 else hi
        s = next((i for i in range(e + 1, end) if (c[i] < stop_lvl if d == 1 else c[i] > stop_lvl)), None)
        x = min(s + 1, end) if s is not None else end
        out.append({"day": day, "dir": d, "entry": c[e], "exit": c[x], "stopped": s is not None,
                    "t_entry": t[e], "range_bp": 1e4 * (hi - lo) / c[e]})
    df = pd.DataFrame(out)
    df["gross_pts"] = df.dir * (df.exit - df.entry)
    return df


def net(df, symbol):
    lot = lib.LOT[symbol]
    fee_pts = (lib.fees(df.entry, lot, "FUT") + lib.fees(df.exit, -lot, "FUT")) / lot
    slip = 2 * np.maximum(lib.TICK, 1e-4 * df.entry)
    df["net_pts"] = df.gross_pts - fee_pts - slip
    df["gross_bp"], df["net_bp"] = 1e4 * df.gross_pts / df.entry, 1e4 * df.net_pts / df.entry
    return df


rows = []
for symbol in ("NIFTY", "BANKNIFTY"):
    m = pd.read_parquet(lib.ROOT / f"data/processed/minute_{bt.SPOT_FILE[symbol]}.parquet")
    m = m[(m.index >= "2016-01-01") & (m.index < lib.HOLDOUT)]
    for N in (15, 30):
        df = net(orb(m, N), symbol)
        tstat = lambda x: x.mean() / x.std() * np.sqrt(len(x))
        yrs = df.groupby(df.day.dt.year).net_bp.mean()
        rows.append({"symbol": symbol, "N": N, "trades": len(df), "gross_bp": df.gross_bp.mean(), "gross_t": tstat(df.gross_bp),
                     "net_bp": df.net_bp.mean(), "net_t": tstat(df.net_bp), "hit": (df.net_pts > 0).mean(),
                     "stopped": df.stopped.mean(), "long_gross_bp": df[df.dir == 1].gross_bp.mean(),
                     "short_gross_bp": df[df.dir == -1].gross_bp.mean(), "yrs_net_pos": int((yrs > 0).sum()),
                     "by_year_net_bp": yrs.round(1).to_dict()})
r = pd.DataFrame(rows)
print(r.drop(columns="by_year_net_bp").round(3).to_string(index=False))
for x in rows:
    print(x["symbol"], "N", x["N"], "net bp by year:", x["by_year_net_bp"])
