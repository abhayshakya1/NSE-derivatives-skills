# Changelog

## 1.1.0 (2026-12-17)

- Three slash commands: `/fno-cost` (every charge of a trade and its break-even), `/backtest-check` (probabilistic
  and deflated Sharpe ratio, drawdown, tail risk, a verdict) and `/nse-report` (return, drawdown, realised volatility,
  and at-the-money implied volatility against realised when a token is set).
- `lib.fee_parts`: the cost model split into brokerage, exchange charges, SEBI fee, STT, stamp duty and GST;
  `lib.fees` is their sum, unchanged.
- README: a question-first guide to the skills, real command outputs, prompts to try, references.
- `AGENTS.md` for other coding agents; `examples/returns_example.csv` (synthetic) to try `/backtest-check` on.

## 1.0.0 (2026-12-17)

First public release.

- Six Claude Code skills: `nse-fno-research`, `india-fno-costs`, `upstox-readonly`, `paper-desk`, `fo-risk`,
  `nse-alerts`, with plugin and marketplace manifests.
- The research code from 30 Sep to 16 Dec 2026: cost model, Black-76 and trading-time core, backtester with a
  holdout guard, NSE/BSE data pipeline, read-only Upstox client and recorders, strategy and study scripts, paper
  desk and HTML dashboard.
- `docs/FINDINGS.md`: 86 published findings.
- Offline self-checks in `tests/selfcheck.sh`, run in CI.
