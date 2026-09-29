"""H8: time-series momentum on rolled front-month index futures (design in RESEARCH.md, it4)."""
import sys
import numpy as np, pandas as pd
import bt, lib

CAPITAL = 1e6


def contract_path(symbol):
    """Per session t: futures contract held over (t, t+1] = nearest monthly expiry strictly after session t+1."""
    ses = bt.sessions()
    ses = ses[(ses >= "2016-01-01") & (ses < lib.HOLDOUT)]
    fut = bt.fo().query("symbol == @symbol and inst == 'FUT'")
    exps = np.sort(fut.expiry.unique())
    nxt = ses[1:]
    held = [exps[exps > n][0] for n in nxt]
    return pd.Series(held, index=ses[:-1])


def signal(symbol, L, mode):
    close = bt.official_close().loc[symbol]
    pos = np.sign(np.log(close).diff(L))
    return pos.clip(lower=0) if mode == "long_flat" else pos


def legs(symbol, L, mode):
    path = contract_path(symbol)
    pos = signal(symbol, L, mode).reindex(path.index).fillna(0) if mode != "buy_hold" else pd.Series(1.0, index=path.index)
    ses = bt.sessions()
    exit_of = pd.Series(ses[1:], index=ses[:-1])
    key = pd.DataFrame({"pos": pos, "c": path})
    seg = (key.ne(key.shift()).any(axis=1)).cumsum()
    rows = []
    for tid, g in key.groupby(seg):
        if g.pos.iloc[0] == 0:
            continue
        rows.append({"tid": tid, "symbol": symbol, "expiry": g.c.iloc[0], "strike": 0.0, "opt": "FUT",
                     "qty": g.pos.iloc[0] * lib.LOT[symbol], "entry": g.index[0], "exit": exit_of[g.index[-1]]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = []
    for symbol in ("NIFTY", "BANKNIFTY"):
        variants = [("buy_hold", 0)] + [(m, L) for m in ("long_short", "long_flat") for L in (21, 5, 10)]
        for mode, L in variants:
            lg = legs(symbol, L, mode)
            res, daily, trades = bt.run(lg, f"H8_{mode}_L{L}_{symbol}", CAPITAL, start="2016-02-01",
                                        notes=f"TSMOM front futures, sign of {L}d return, {mode}")
            yrs = res["by_year"]
            out.append({"symbol": symbol, "mode": mode, "L": L, "segments": len(lg), "sharpe": res["sharpe"],
                        "t": res["sharpe"] * np.sqrt(len(yrs)), "ann_ret": res["ann_ret"], "max_dd": res["max_dd"],
                        "yrs_pos": np.mean([v > 0 for v in yrs.values()]), "cost_share": res["cost_share"],
                        "dsr": res["dsr"], "by_year": yrs})
    df = pd.DataFrame(out)
    print(df.drop(columns="by_year").round(3).to_string(index=False))
    for r in out:
        if r["mode"] != "buy_hold" and r["L"] == 21:
            print(r["symbol"], r["mode"], "by year:", r["by_year"])
