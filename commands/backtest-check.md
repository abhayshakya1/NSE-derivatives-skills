---
description: Is a backtest's Sharpe real or luck? Probabilistic and deflated Sharpe ratio, drawdown and tail risk from a CSV of daily returns
argument-hint: returns.csv [TRIALS] [--capital RUPEES] [--col NAME]
---

Use the nse-fno-research skill to check this backtest: $ARGUMENTS

1. If the number of variants tried (TRIALS) is missing, ask for it before running. Every parameter set, filter and
   rule tried on the same data counts; the best of many random strategies looks good by chance.
2. Run from this plugin's root:
   `python3 "${CLAUDE_PLUGIN_ROOT}/skills/nse-fno-research/scripts/backtest_check.py" $ARGUMENTS`
   In a clone, run `python3 skills/nse-fno-research/scripts/backtest_check.py ...` from the repository root; if the
   path does not resolve, use `find ~/.claude/plugins -path '*nse-fno-research/scripts/backtest_check.py' | head -1`.
   If the column holds daily rupee P&L, the script asks for `--capital`: ask the user for it.
3. Show the output, then the verdict in one sentence with the numbers behind it (PSR, DSR), and what would raise
   confidence: an untouched holdout period, fewer trials, a longer sample, costs that are really included.
4. Never call a strategy profitable or recommend trading it.

To try it: `/backtest-check examples/returns_example.csv 100` (synthetic data).
