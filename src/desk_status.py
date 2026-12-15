"""Compact text status of the paper desk from runs/dashboard.json (--fresh regenerates it first). Read-only."""
import json, pathlib, subprocess, sys
import lib

R = lib.ROOT / "runs"
inr = lambda v: "—" if v is None else f"{'−' if v < 0 else ''}₹{abs(v):,.0f}"

if __name__ == "__main__":
    if "--fresh" in sys.argv:
        subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("dashboard.py"))], capture_output=True)
    d = json.loads((R / "dashboard.json").read_text())
    print(f"NSE Paper Desk · generated {d['generated']} · positions marked {d['mark_day']} 15:28 IST")
    print("jobs:", ", ".join(f"{h['job']} {h['date']} {'ok' if h['exit'] == 0 else 'EXIT ' + str(h['exit'])}" for h in d["health"]))
    last = (d.get("daily") or [{}])[-1]
    print(f"P&L: day {inr(last.get('day'))} · total {inr(last.get('equity'))}")
    for b in d["book"]:
        print(f"  {b['variant']:<20} open legs {b['open_legs']:>3} · unrealized {inr(b['unrealized']):>10} · realized {inr(b['realized']):>9}")
    k = sum(p["mark"] is None for p in d["positions"])
    if k:
        print(f"  NOTE: {k} open leg(s) have no price at all (no trade in 30 days) and are left out of these totals")
    print("open trades:")
    for t in d["trades"]:
        if t["status"] == "open":
            print(f"  {t['name'][:38]:<38} {t['symbol']:<10} in {t['entry_date']} → {t['exit_plan']:<26} {inr(t['pnl']):>9}")
    print("closed trades:", sum(t["status"] == "closed" for t in d["trades"]))
    print("next:", " | ".join(f"{e['date']} {e['event']}" for e in d["schedule"][:4]))
    # findings and the last log line are not printed here: the journal lives on the laptop (deriv/RESEARCH.md) and the
    # server's copy is not kept current; only the trial count is the server's own (runs/trials.csv)
    print(f"research: {d['research']['trials']} logged trials · findings and journal: deriv/RESEARCH.md on the laptop")
