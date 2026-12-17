# Contributing

Thanks for helping. This project values a well-run failed test as much as a passing one.

## Proposing a study

Open an issue with the **Research proposal** template *before* running anything. It asks for:

- the question and the mechanism you expect,
- the data and the window (development 2016-2024; the 2025+ holdout is opened once, through a gate),
- the exact entry and exit rule, the instruments and the size,
- costs (always `lib.fees` and `lib.slippage`),
- the pass bar, and how many variants (trials) you will run.

Then open a pull request with the script in `src/` and the result added to `docs/FINDINGS.md`, whatever it is.
A change to the rule after seeing results is a new trial and is reported as one.

## Code

- One script per study in `src/`, runnable from that folder, using `lib.py` and `bt.py` rather than new copies of
  pricing or cost code.
- Give non-trivial logic an offline self-check (`python your_script.py demo`) and add it to `tests/selfcheck.sh`.
- Run `bash tests/selfcheck.sh` before opening the pull request.

## Never

- No code that places, modifies or cancels orders, or that reads holdings, positions, funds or margin. The Upstox
  client stays GET-only with its allowlist.
- No secrets, tokens or `.env` files in commits.
- No market data files: exchange and broker data is not ours to redistribute.
