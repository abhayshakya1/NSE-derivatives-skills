# AGENTS.md

Guide for coding agents (Codex, Cursor, Copilot, Gemini and others) working in this repository. Claude Code users
get the same through the plugin's skills and commands.

## What is here

Research code for Indian index and stock derivatives (NSE/BSE): a cost model, a Black-76 and trading-time core,
a backtester with a holdout guard, a read-only market-data client, a paper-trading desk, and 86 published findings.
Each folder in `skills/` has a `SKILL.md` that says when to use it and how; read the one that matches the task.

| Task | Read | Run |
| --- | --- | --- |
| Cost and break-even of a trade | `skills/india-fno-costs/SKILL.md` | `python skills/india-fno-costs/scripts/roundtrip.py NIFTY 150 165` |
| Is a backtest real or luck | `skills/nse-fno-research/SKILL.md` | `python skills/nse-fno-research/scripts/backtest_check.py returns.csv 200` |
| Risk report for indices or stocks | `skills/upstox-readonly/SKILL.md` | `python skills/upstox-readonly/scripts/nse_report.py NIFTY RELIANCE` |
| Design or run a study | `skills/nse-fno-research/SKILL.md`, `docs/FINDINGS.md` | scripts in `src/` |
| Paper trading and the desk page | `skills/paper-desk/SKILL.md` | `python src/paper.py report` |
| Check a proposed paper order | `skills/fo-risk/SKILL.md` | `python src/fo_risk.py check orders.json` |
| Market clock, quotes, alerts | `skills/nse-alerts/SKILL.md` | `python src/nse_alerts.py clock` |

Setup: `pip install -r requirements.txt`. Tests: `bash tests/selfcheck.sh` (offline).

## Rules

- Never write code that places, modifies or cancels orders, or reads holdings, positions, funds or margin. The only
  broker client is `src/upstox.py`: GET requests to an allowlist of market-data paths.
- Keep costs on in every backtest (`lib.fees`, `lib.slippage`), count every variant tried, and keep data from
  2025-01-01 out of development work (`bt.run` enforces it).
- Check `docs/FINDINGS.md` before testing an idea; most simple ones have already failed after costs.
- Never commit `.env`, tokens or market data.
- Results describe the past. Nothing here is investment advice.
