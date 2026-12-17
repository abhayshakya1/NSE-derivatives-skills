<p align="center">
  <img src="assets/logo.png" width="132" alt="A long-straddle payoff drawn over candlesticks">
</p>

<h1 align="center">NSE Derivatives Skills</h1>

<p align="center">
  <em>Claude Code skills and a research codebase for Indian index and stock derivatives.<br>
  Real costs. Registered tests. Paper trading only.</em>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0f1720?style=flat-square" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-0f1720?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Claude%20Code-plugin-f5a524?style=flat-square" alt="Claude Code plugin">
  <a href="docs/FINDINGS.md"><img src="https://img.shields.io/badge/findings-86%20published-0f1720?style=flat-square" alt="86 published findings"></a>
  <img src="https://img.shields.io/badge/trading-paper%20only-b42318?style=flat-square" alt="Paper trading only">
  <a href="https://github.com/abhayshakya1/NSE-derivatives-skills/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/abhayshakya1/NSE-derivatives-skills/ci.yml?branch=main&style=flat-square&label=self-checks" alt="Self-checks"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#the-skills">Skills</a> ·
  <a href="#what-the-research-found">Findings</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#safety">Safety</a> ·
  <a href="#data">Data</a>
</p>

---

> [!WARNING]
> **Research and education only, not investment advice.** No strategy in this repository showed an edge that
> survives costs and an out-of-sample test. Everything trades on paper, and the code has no way to place an order.

Most option "edges" on NSE die on costs. This repository is eleven weeks of disciplined research on NIFTY,
BANKNIFTY, FINNIFTY, MIDCPNIFTY, SENSEX and NSE stock options and futures: **86 published findings**, 56 of them
clean failures, a cost model calibrated on live quotes, a read-only market-data client, a backtester with a holdout
guard, and a paper desk that has traded the surviving ideas at live prices since 30 September 2026.

The tooling is packaged as [Claude Code](https://claude.com/claude-code) skills and three one-line commands, so an
agent can run a study with the same discipline: write the test down first, keep costs on, count every trial, and
report what failed.

## Install

**As a Claude Code plugin**

```text
/plugin marketplace add abhayshakya1/NSE-derivatives-skills
/plugin install nse-derivatives-skills@nse-derivatives-skills
```

**Or copy the skills by hand**

```bash
git clone https://github.com/abhayshakya1/NSE-derivatives-skills
cp -r NSE-derivatives-skills/skills/* ~/.claude/skills/
```

**Python environment** (3.10 or newer; scripts run from `src/`)

```bash
cd NSE-derivatives-skills
python3 -m venv env && env/bin/pip install -r requirements.txt
cp .env.example .env            # Upstox API key and secret; needed only for live quotes
env/bin/python src/lib.py       # prints "lib self-checks passed"
```

Then try `/fno-cost NIFTY 150 165`, `/nse-report NIFTY BANKNIFTY` or `/backtest-check examples/returns_example.csv 100`.
Other coding agents (Codex, Cursor, Copilot and the like) can start from [AGENTS.md](AGENTS.md).

## Ask it a question

Each skill answers one question; three of them also come as one-line commands.

| The question | Skill | Command |
| --- | --- | --- |
| What does this trade really cost? | [`india-fno-costs`](skills/india-fno-costs/SKILL.md) | `/fno-cost NIFTY 150 165` |
| Is my backtest real, or luck? | [`nse-fno-research`](skills/nse-fno-research/SKILL.md) | `/backtest-check returns.csv 200` |
| How risky is this underlying right now? | [`upstox-readonly`](skills/upstox-readonly/SKILL.md) | `/nse-report NIFTY BANKNIFTY` |
| Has this idea been tested already? | [`nse-fno-research`](skills/nse-fno-research/SKILL.md) | [docs/FINDINGS.md](docs/FINDINGS.md) |
| How is my paper book doing, and what squares off this week? | [`paper-desk`](skills/paper-desk/SKILL.md) | |
| May I paper-trade this order? | [`fo-risk`](skills/fo-risk/SKILL.md) | |
| Is the market open? Tell me if NIFTY crosses 25,000. | [`nse-alerts`](skills/nse-alerts/SKILL.md) | |

## Commands

**`/fno-cost NIFTY 150 165`**: one NIFTY lot bought at ₹150 and sold at ₹165.

```text
NIFTY option · 1 lot × 65 units · buy ₹150.00 → sell ₹165.00

                     buy order  sell order       total
brokerage                20.00       20.00       40.00
exchange charges          3.46        3.81        7.27
SEBI fee                  0.01        0.01        0.02
STT                       0.00       16.09       16.09
stamp duty                0.29        0.00        0.29
GST                       4.23        4.29        8.51
charges                  27.99       44.20       72.19
slippage (est.)                                  48.87
gross P&L                                       975.00
net P&L                                         853.94

break-even move: ₹1.86 per unit, 1.24% of the buy price
```

**`/nse-report NIFTY BANKNIFTY SENSEX RELIANCE`**: daily closes to 16 Dec 2026. The two implied-volatility columns
need the day's Upstox token; everything else works without one.

```text
TICKER              LAST   RETURN   MAX DD     VOL  VOL 1M  ATM IV   IV-RV
NIFTY          25,666.70    -0.4%   -15.6%   14.9%   15.9%   12.6%    -3.3
BANKNIFTY      63,250.95    +7.3%   -18.3%   18.7%   22.1%   16.4%    -5.7
SENSEX         83,537.32    -1.0%   -16.5%   15.2%   16.0%   14.1%    -1.9
RELIANCE        1,240.00   -19.3%   -27.3%   24.8%   21.2%   19.8%    -1.5
```

**`/backtest-check examples/returns_example.csv 100`**: synthetic returns that look good (Sharpe 0.84, eight
positive years out of nine) until you count the hundred variants it took to find them.

```text
Sharpe (annual)     0.84
max drawdown        -19.5%
years positive      8 of 9
PSR (vs 0)          99.5%   P(true Sharpe > 0) for this one strategy
DSR (100 trials)    51.6%   the same after picking the best of 100

verdict: UNCLEAR: positive, but not clearly beyond what the best of 100 tries gives by chance.
```

## Try these prompts

- *"What does a BANKNIFTY option scalp from ₹400 to ₹420 cost, two lots?"*
- *"I tried 60 parameter sets; these are the daily returns of the best one. Is it real?"*
- *"Compare implied and realised volatility for NIFTY and BANKNIFTY."*
- *"Has an opening-range breakout on NIFTY been tested here? What happened?"*
- *"Register and backtest a short strangle the day before NIFTY expiry, costs on."*
- *"Risk-check a NIFTY 25,000/24,900 bull put spread, one lot."*

## What the research found

Every finding, with its numbers and its script, is in **[docs/FINDINGS.md](docs/FINDINGS.md)**. The short version:

1. **Costs decide most questions.** A one-lot index-option round trip costs about ₹64-68 in charges. Across 34,391
   simulated intraday trades by 70 simple rules, costs came to about ₹99 a trade (₹27 of spread, ₹72 of charges),
   and no rule earned more than its costs.
2. **Buyers of options pay a premium.** Implied volatility exceeds realized volatility on average, bought options
   are roughly fair once the market's drift is removed, and straddles into RBI or FOMC days are fairly priced.
3. **Direction is hard to find and harder to monetize.** Momentum, breakouts, participant flows, opening gaps and
   ML direction models all fail after costs. The one option-buying rule with a positive history, first-hour trend
   continuation, kept its size on 2025-26 data but missed its registered holdout gate (p 0.08).
4. **Selling premium works in-sample and keeps its tail.** The NIFTY expiry-session short passes with a VIX filter;
   short straddles on IV-rich stocks pass every robustness check on 2016-24 but not before 2016, and no overlay
   removes the tail.
5. **Intraday scalping lost to random entries.** On recorded 5-second quotes every exit policy lost money, and the
   entry signal did worse than random entries.
6. **Forward tests are slow.** A 26-week forward test of a short-volatility rule has little power and a real
   false-pass risk.

| | |
| --- | --- |
| Published findings | 86 (56 fail · 6 pass · 2 mixed · 14 descriptive · 8 engineering) |
| Paper trades in the intraday tournament | 34,391 by 70 rules on 22 recorded sessions |

## How it works

```mermaid
flowchart LR
  subgraph data [Data]
    A["NSE / BSE daily archives<br/>bhavcopy, index closes, participant OI"] --> B["build_*.py<br/>parquet tables"]
    U["Upstox API<br/>GET-only allowlist"] --> C["recorders<br/>stream, depth, in2"]
  end
  B --> L["lib.py<br/>Black-76, trading time, costs"]
  L --> E["bt.py<br/>backtest engine, holdout guard"]
  E --> S["strategy and study scripts"]
  S --> T[("runs/trials.csv")]
  U --> P["paper.py<br/>paper desk"]
  C --> P
  P --> W["dashboard.py<br/>HTML desk"]
```

**The research protocol** (the `nse-fno-research` skill):

1. Write the hypothesis, data window, rule, costs, pass bar and number of variants down and commit them before the
   first run.
2. Run every backtest through `bt.run`, which charges brokerage, exchange charges, STT, stamp duty, GST and
   slippage on every leg.
3. Count every run in `runs/trials.csv` and judge the best variant with a deflated Sharpe ratio.
4. Develop on 2016-2024. The 2025+ holdout opens once per strategy, and only after the development bar is met.
5. Report the outcome, whatever it is.

**Daily schedule** for the recorders and the paper desk (server clock in IST):

```cron
15 9  * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh stream
16 9  * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh in2
20 9  * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh depth
45 9  * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh depth     # retry for a late token
15 10 * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh depth     # retry for a late token
30 15 * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh paper-enter
45 15 * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh tape
30 17 * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh tape
30 7  * * 1-5  /path/to/NSE-derivatives-skills/src/daily.sh eod
```

Live recorders need the day's Upstox token: run `python3 tools/upstox_token.py` each morning before 09:15
(tokens expire at 03:30 IST).

## Safety

- **Read-only by construction.** `src/upstox.py` sends only HTTP GET requests, and only to market-data path
  prefixes in `ALLOWED`. `python src/upstox.py` checks that order, portfolio and funds paths are refused.
- **No order code anywhere.** The paper desk writes rows to CSV files; nothing is sent to a broker.
- **Secrets stay local.** Keys and the daily token live in `.env` (git-ignored, mode 600); the token helper never
  prints them. See [SECURITY.md](SECURITY.md).

## Repository layout

```text
.
├── .claude-plugin/      plugin and marketplace manifests, icon
├── skills/              the six skills, one SKILL.md each, with their scripts
├── commands/            /fno-cost, /backtest-check, /nse-report
├── src/                 lib, backtester, data pipeline, strategies, studies, paper desk, recorders
├── web/                 desk template, renderers and refresh scripts
├── tools/               Upstox token helper
├── docs/FINDINGS.md     every published finding
├── examples/            a synthetic returns file to try /backtest-check on
├── AGENTS.md            the same guide for other coding agents
└── tests/selfcheck.sh   offline self-checks, also run in CI
```

## Data

No market data ships with this repository. NSE and BSE publish daily archives (F&O bhavcopy, official index closes,
participant-wise open interest) that `src/fetch_bhavcopy.py` and `src/fetch_bse.py` download. Minute bars, quotes
and option chains come from your own Upstox account through the read-only client. Index minute bars before 2022
came from a public Kaggle dataset; put it under `data/raw/intraday/kaggle_nifty_min/` if you want that history.
Please do not redistribute exchange or broker data.

## Notes on the code

The docstrings are the original research notes. They mention a research log (`RESEARCH.md`), iteration tags such
as `it41`, and registration commits from the project's working history; the log itself is not published, and
[docs/FINDINGS.md](docs/FINDINGS.md) carries its results. Strategy IDs in file names (H4c, S2, OB1, ...) match the
finding titles. A few scripts on volatility forecasting models are not part of this release.

## Development

```bash
bash tests/selfcheck.sh      # lib self-checks, the Upstox guard and 19 script demos; no data, token or network
```

CI runs the same checks on every push. Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md); new
studies start as a registered proposal.

## References

- Black (1976): pricing options on futures, the Black-76 model in `lib.py`.
- Corsi (2009): the HAR model of realised volatility (`har.py`).
- Bailey and López de Prado (2014): the deflated Sharpe ratio (`lib.deflated_sharpe`, `/backtest-check`).
- Roll (1984); Abdi and Ranaldo (2017): effective spreads estimated from prices (`validate_spread.py`).
- Goyal and Saretto (2009): the cross-section of option returns and volatility (`strat_s1_xsvol.py`).
- Moreira and Muir (2017): volatility-managed portfolios (`v1_volmgd.py`).
- Heston et al. (2023): option momentum (`strat_s4_optmom.py`).

## License

[MIT](LICENSE) © 2026 Abhay Shakya. Market data belongs to its providers and is not covered by this license.

<sub>Nothing here is a recommendation to buy or sell any security. Options and futures can lose more than the
premium or margin you put in. Past results, paper or backtested, do not predict future returns.</sub>
