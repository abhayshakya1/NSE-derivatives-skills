"""Export today's IN2 state for the Scalp Lab page (web/in2_desk.py): runs/in2/dash/in2_trades_today.json, in2_open.json,
in2_days.json (under the project root: owner rule 14-Dec, nothing in /tmp on the server).
  python in2_dash.py [YYYYMMDD]"""
import datetime as dt
import glob
import json
import pathlib
import sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "runs/in2/dash"


def rid(t_in, symbol, strike, opt, hold):
    return f"{t_in}|{symbol}{strike}{opt}|{hold}"


def main(day):
    OUT.mkdir(parents=True, exist_ok=True)
    tf = ROOT / f"runs/in2/trades_{day}.csv"
    trades = []
    if tf.exists():
        t = pd.read_csv(tf)
        t["id"] = [rid(*r) for r in t[["t_in", "symbol", "strike", "opt", "hold"]].itertuples(index=False)]
        cols = ["id", "t_in", "t_out", "symbol", "opt", "strike", "arm", "hold", "entry_ask", "exit_bid", "lot", "gross", "fees", "pnl"]
        trades = json.loads(t[cols].to_json(orient="records"))
    (OUT / "in2_trades_today.json").write_text(json.dumps(trades))

    of = ROOT / f"runs/in2/open_{day}.json"
    rows = json.loads(of.read_text()) if of.exists() else []
    for r in rows:
        r["id"] = rid(r.get("t_in"), r.get("symbol"), r.get("strike"), r.get("opt"), r.get("hold"))
    (OUT / "in2_open.json").write_text(json.dumps({"rows": rows}, default=str))

    days = []
    for fn in sorted(glob.glob(str(ROOT / "runs/in2/trades_202*.csv"))):
        if "_am" in fn:
            continue
        d, dd = pd.read_csv(fn), fn[-12:-4]
        for r in d.groupby(["arm", "hold"]).pnl.agg(["sum", "count"]).reset_index().itertuples():
            days.append({"id": f"{dd}|{r.arm}|{r.hold}", "day": dd, "arm": r.arm, "hold": int(r.hold),
                         "trades": int(r.count), "pnl": round(float(r.sum), 1)})
    (OUT / "in2_days.json").write_text(json.dumps(days))
    net = sum(x["pnl"] for x in trades)
    print(f"trades {len(trades)} net {net:+.0f} | open {len(rows)} | day rows {len(days)}")
    if rows:
        print("open keys:", sorted(rows[0].keys()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else dt.date.today().strftime("%Y%m%d"))
