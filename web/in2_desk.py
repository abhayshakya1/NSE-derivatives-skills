#!/usr/bin/env python3
"""Render the IN2 Scalp Lab (option-buying experiment) dashboard HTML.

Usage: in2_desk.py <in2_trades_today.json> <in2_open.json> <in2_days.json> <out.html>
Inputs are the files src/in2_dash.py writes to runs/in2/dash/ on the server; web/refresh_in2.sh fetches and renders.
"""
import collections
import datetime
import html
import json
import pathlib
import sys


def inr(x):
    s = f"{abs(x):,.0f}"
    return ("−₹" if x < 0 else "₹") + s


def main():
    trades_p, open_p, days_p, out_p = sys.argv[1:5]
    trades = json.loads(pathlib.Path(trades_p).read_text())
    open_rows = json.loads(pathlib.Path(open_p).read_text())["rows"]
    days = json.loads(pathlib.Path(days_p).read_text())

    per_day = collections.defaultdict(lambda: {"pnl": 0.0, "trades": 0})
    for d in days:
        per_day[d["day"]]["pnl"] += d["pnl"]
        per_day[d["day"]]["trades"] += d["trades"]
    day_keys = sorted(per_day)
    cum = 0.0
    day_list = []
    for k in day_keys:
        cum += per_day[k]["pnl"]
        day_list.append((k, per_day[k]["pnl"], per_day[k]["trades"], cum))

    today = day_keys[-1]
    today_pnl = per_day[today]["pnl"]
    today_trades = per_day[today]["trades"]
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # per-arm/hold breakdown for today
    arm_today = [d for d in days if d["day"] == today]
    arm_today.sort(key=lambda d: d["pnl"])

    # daily bar chart (inline SVG)
    w, h, pad = 720, 220, 30
    n = len(day_list)
    bw = (w - 2 * pad) / max(n, 1)
    mx = max(abs(p) for _, p, _, _ in day_list) or 1
    zero_y = h / 2
    bars = []
    for i, (k, p, _, _) in enumerate(day_list):
        bh = abs(p) / mx * (h / 2 - pad)
        x = pad + i * bw + bw * 0.15
        y = zero_y - bh if p >= 0 else zero_y
        cls = "pos" if p >= 0 else "neg"
        label = f"{k[6:8]}/{k[4:6]}"
        bars.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{bw*0.7:.1f}" height="{max(bh,1):.1f}" rx="2">'
            f"<title>{label}: {inr(p)} ({per_day[k]['trades']} trades)</title></rect>"
            f'<text x="{x+bw*0.35:.1f}" y="{h-8}" text-anchor="middle" class="axis">{label}</text>'
        )
    chart = (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Daily net P&L">'
        f'<line x1="{pad}" y1="{zero_y}" x2="{w-pad}" y2="{zero_y}" class="zero"/>'
        + "".join(bars)
        + "</svg>"
    )

    def row(cells, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

    day_tbl = "".join(
        row([f"{k[:4]}-{k[4:6]}-{k[6:8]}", t, inr(p), inr(c)])
        for k, p, t, c in reversed(day_list)
    )
    arm_tbl = "".join(
        row([html.escape(str(d["arm"])), f'{d["hold"]}s', d["trades"], inr(d["pnl"])])
        for d in arm_today
    )
    open_tbl = "".join(
        row([
            html.escape(r["symbol"]), f'{r["strike"]:g} {r["opt"]}', r["expiry"],
            r["t_in"][11:], f'{r["hold"]}s', f'{r["entry_ask"]:g}', r["lot"],
        ])
        for r in open_rows
    ) or row(["none", "", "", "", "", "", ""])
    worst = sorted(trades, key=lambda t: t["pnl"])[:8]
    best = sorted(trades, key=lambda t: -t["pnl"])[:8]
    def trade_rows(ts):
        return "".join(
            row([
                t["t_in"][11:], html.escape(t["symbol"]), f'{t["strike"]:g} {t["opt"]}',
                f'{t["hold"]}s', f'{t["entry_ask"]:g}→{t["exit_bid"]:g}', inr(t["pnl"]),
            ])
            for t in ts
        )

    page = f"""<title>IN2 Scalp Lab</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {{ --bg:#faf9f6; --fg:#1c1b18; --muted:#6b675e; --card:#ffffff; --line:#e4e1d8;
  --pos:#1a7f4e; --neg:#b3382e; --accent:#8a5a00; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#16150f; --fg:#eceadf;
  --muted:#9b968a; --card:#1f1e17; --line:#35332a; --pos:#4cc98a; --neg:#e8705f; --accent:#d9a84e; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#16150f; --fg:#eceadf; --muted:#9b968a; --card:#1f1e17; --line:#35332a;
  --pos:#4cc98a; --neg:#e8705f; --accent:#d9a84e; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system,system-ui,sans-serif;
  padding-left:max(16px,env(safe-area-inset-left,0px)); padding-right:max(16px,env(safe-area-inset-right,0px));
  padding-block:24px; max-width:860px; margin:0 auto; }}
h1 {{ font-size:1.5rem; margin:0; text-wrap:balance }}
.sub {{ color:var(--muted); margin:4px 0 20px }}
.tiles {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:24px }}
.tile {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; min-width:140px; flex:1 }}
.tile .k {{ font-size:.72rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted) }}
.tile .v {{ font-size:1.35rem; font-weight:600 }}
.pos-t {{ color:var(--pos) }} .neg-t {{ color:var(--neg) }}
section {{ margin-bottom:28px }}
h2 {{ font-size:1.05rem; margin:0 0 8px }}
svg {{ width:100%; height:auto; background:var(--card); border:1px solid var(--line); border-radius:10px }}
svg .pos {{ fill:var(--pos) }} svg .neg {{ fill:var(--neg) }}
svg .zero {{ stroke:var(--line); stroke-width:1 }}
svg .axis {{ fill:var(--muted); font-size:10px }}
.twrap {{ overflow-x:auto }}
table {{ border-collapse:collapse; width:100%; background:var(--card); border:1px solid var(--line); border-radius:10px }}
th,td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); font-size:.86rem; min-width:0 }}
th {{ color:var(--muted); font-size:.72rem; letter-spacing:.05em; text-transform:uppercase }}
tr:last-child td {{ border-bottom:none }}
.note {{ color:var(--muted); font-size:.82rem }}
</style>
<h1>IN2 Scalp Lab</h1>
<p class="sub">Option-buying scalp experiment &middot; paper only &middot; day {len(day_keys)} of ~15 &middot; generated {now} IST</p>
<div class="tiles">
  <div class="tile"><div class="k">Today net</div><div class="v {'pos-t' if today_pnl>=0 else 'neg-t'}">{inr(today_pnl)}</div></div>
  <div class="tile"><div class="k">Cumulative</div><div class="v {'pos-t' if cum>=0 else 'neg-t'}">{inr(cum)}</div></div>
  <div class="tile"><div class="k">Trades today</div><div class="v">{today_trades}</div></div>
  <div class="tile"><div class="k">Open now</div><div class="v">{len(open_rows)}</div></div>
</div>
<section><h2>Daily net P&amp;L</h2>{chart}</section>
<section><h2>Open positions</h2><div class="twrap"><table>
<tr><th>Symbol</th><th>Strike</th><th>Expiry</th><th>Entered</th><th>Hold</th><th>Entry ask</th><th>Lot</th></tr>
{open_tbl}</table></div></section>
<section><h2>Today by arm &times; hold</h2><div class="twrap"><table>
<tr><th>Arm</th><th>Hold</th><th>Trades</th><th>Net</th></tr>{arm_tbl}</table></div></section>
<section><h2>Today's worst trades</h2><div class="twrap"><table>
<tr><th>Time</th><th>Symbol</th><th>Strike</th><th>Hold</th><th>Fill</th><th>Net</th></tr>{trade_rows(worst)}</table></div></section>
<section><h2>Today's best trades</h2><div class="twrap"><table>
<tr><th>Time</th><th>Symbol</th><th>Strike</th><th>Hold</th><th>Fill</th><th>Net</th></tr>{trade_rows(best)}</table></div></section>
<section><h2>Day history</h2><div class="twrap"><table>
<tr><th>Day</th><th>Trades</th><th>Net</th><th>Cumulative</th></tr>{day_tbl}</table></div></section>
<p class="note">Fees included in all nets. Data from runs/in2 on the research server; refreshed by the session loop.</p>
"""
    pathlib.Path(out_p).write_text(page)
    print(f"wrote {out_p} ({len(page)} bytes), {len(day_keys)} days, cum {cum:.0f}")


if __name__ == "__main__":
    main()
