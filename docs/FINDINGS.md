# Findings

Every result from eleven weeks of registered research (30 Sep to 16 Dec 2026) on NIFTY, BANKNIFTY, FINNIFTY,
MIDCPNIFTY, SENSEX and NSE stock options and futures. Each test was written down before it ran, costs were always
on, and a failure is reported like any other result. Numbers are as recorded at the time; later findings sometimes
refine earlier ones, and say so.

**86 findings:** 56 fail · 6 pass · 2 mixed · 14 descriptive · 8 engineering.

> Not included here: a separate set of results on forecasting models for volatility (19 entries), which will be
> published later. Finding numbers are kept as recorded, so the gaps are intentional.

## Lessons

1. **Costs decide most questions.** A one-lot index-option round trip costs about ₹64-68 in charges. Across 34,391
   simulated intraday trades by 70 rules, costs came to about ₹99 a trade (₹27 of spread, ₹72 of charges) and no
   rule earned more than its costs (F98). Index-option spreads are tight (F6, F32); stock options cost 0.4-0.55% of
   mid per side in calm sessions (F74, F80).
2. **Buyers of options pay a premium.** Implied volatility exceeds realized on average (F1), though by less than
   5-minute data suggests (F8); bought options are roughly fair once the drift is removed (F12), and straddles into
   scheduled events are fairly priced (F21).
3. **Direction is hard to find and harder to monetize.** Momentum, breakouts, flows, gaps and ML direction models
   fail after costs (F9, F11, F13, F14, F22, F24, F67, F68). The one buying rule with a positive history,
   first-hour trend continuation (F82), kept its size on 2025-26 but missed its holdout gate (F83).
4. **Selling premium works in-sample and keeps its tail.** The NIFTY expiry-session short passes with a VIX filter
   (F38, F41); short IV-rich stock straddles pass every robustness check on 2016-24 (F43, F47) but not before 2016
   (F59), and tail overlays do not remove the tail (F44).
5. **Intraday scalping lost to random entries.** On recorded 5-second quotes every exit policy lost money and the
   signal did worse than random entries (F77, F78).
6. **Forward tests are slow.** A 26-week forward test of a short-volatility rule has little power and a real
   false-pass risk (F48, F49); plan for months, not weeks.

## Market facts, data and the pricing model

What the market looks like before any strategy: the volatility premium, the surface, and how well the model prices real options.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F1 | 2026-09-30 | 📊 descriptive | VIX-based variance risk premium is large and persistent ([`study_vrp.py`](../src/study_vrp.py)) |
| F2 | 2026-09-30 | 🔧 engineering | Surface validated |
| F3 | 2026-09-30 | 📊 descriptive | Baselines (NIFTY, 1 lot, capital ₹5L, 2016–2024; [`strat_baselines.py`](../src/strat_baselines.py)) |
| F5 | 2026-09-30 | 🔧 engineering | V1: model_source vs 86k REAL option prices ([`validate_model.py`](../src/validate_model.py)) |
| F6 | 2026-09-30 | 🔧 engineering | V2: real spreads are tight → slippage recalibrated ([`validate_spread.py`](../src/validate_spread.py)) |
| F8 | 2026-09-30 | 📊 descriptive | Variance ratio > 1: 5-min RV understates option-relevant variance; F1 overstated |
| F10 | 2026-09-30 | 🔧 engineering | V1b: model_source on REAL expired NIFTY weeklies; two structural fixes ([`validate_model.py expired`](../src/validate_model.py)) |

## Costs and fills

Calibrating spreads and charges on live quotes.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F32 | 2026-09-30 | 🔧 engineering | V2b live depth + C1: the cost model was conservative; recalibrating changes no verdict ([`depth.py`](../src/depth.py), [`c1_refit.py`](../src/c1_refit.py), [`c1_rerun.py`](../src/c1_rerun.py)) |
| F46 | 2026-10-01 | 🔧 engineering | Live stock-option spreads: the registered 1.5% slippage is ~3× conservative ([`depth.py stocks`](../src/depth.py)) |
| F55 | 2026-10-05 | 🔧 engineering | P1f's own legs: live spreads are ~⅓ of the booked 1.5% slippage (analysis, no trial) |
| F74 | 2026-10-22 | 🔧 engineering | C2: live stock-option half-spreads, median 0.54% of mid (p90 1.03%), are not stable enough across sessions to replace the flat 1.5% assumption ([`depth.py stocks`](../src/depth.py)) |
| F80 | 2026-11-05 | ❌ fail | C2b: the registered premium/DTE half-spread model FAILS validation; stock-option half-spreads sit at 0.38-0.55%, about 3x below the flat 1.5% ([`c2b_refit.py`](../src/c2b_refit.py)) |

## Volatility timing and hedging

Can a variance forecast be turned into money?

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F7 | 2026-09-30 | ❌ fail | H1/S1b: HAR vol timing of unhedged straddles FAILS ([`har.py`](../src/har.py), [`strat_h1_voltiming.py`](../src/strat_h1_voltiming.py)) |
| F20 | 2026-09-30 | ❌ fail | H1b: variance-forecast skill is real in BANKNIFTY but not monetizable after hedging costs ([`strat_h1b_hedged.py`](../src/strat_h1b_hedged.py)) |
| F103 | 2026-12-16 | ❌ fail | F20's signed rule with the like-for-like signal is worse, not better (BANKNIFTY −₹734 a cycle against −₹211, NIFTY −₹740 against −₹668); FAIL, F20's verdict stands — 2 trials ([`audit1_f20.py`](../src/audit1_f20.py)) |

## Direction on the index

Trend, breakouts, gaps, flows and pinning.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F9 | 2026-09-30 | ❌ fail | H5a: overnight gaps do NOT continue; the opening 5-min move reverses ([`study_gap.py`](../src/study_gap.py)) |
| F11 | 2026-09-30 | ❌ fail | H8: time-series momentum on rolled index futures is DEAD ([`strat_h8_trend.py`](../src/strat_h8_trend.py)) |
| F12 | 2026-09-30 | ❌ fail | H7: long calls = drift (beta) with defined risk; options ≈ fairly priced ex-drift ([`strat_h7_calls.py`](../src/strat_h7_calls.py)) |
| F13 | 2026-09-30 | ❌ fail | H9: FII futures flow does NOT predict direction; FII long ratio adds a little vol info ([`study_h9_participant.py`](../src/study_h9_participant.py), [`study_h9b_volsignal.py`](../src/study_h9b_volsignal.py)) |
| F14 | 2026-09-30 | ❌ fail | H3: opening-range breakout has a small gross edge, dead after costs ([`study_h3_orb.py`](../src/study_h3_orb.py)) |
| F15 | 2026-09-30 | ❌ fail | H4a: no expiry-day pinning to the max-OI strike (close-to-close) ([`study_h4a_pin.py`](../src/study_h4a_pin.py)) |
| F45 | 2026-10-01 | ❌ fail | H15: "failed breakdown → reclaim" drifts up, but too little for futures ([`study_h15_reclaim.py`](../src/study_h15_reclaim.py)) |
| F67 | 2026-10-14 | ❌ fail | A1: Williams-fractal breakout trend-following on index futures — FAIL, 4 trials ([`strat_a1_fractal.py`](../src/strat_a1_fractal.py)) |
| F68 | 2026-10-14 | ❌ fail | VA1: yesterday's-value-area breakout on NIFTY — FAIL, 1 trial ([`strat_va1.py`](../src/strat_va1.py)) |

## Selling premium on index options

The expiry session, the weekly cycle, relative value between indices, and overlays.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F4 | 2026-09-30 | 📊 descriptive | S1: held-to-expiry premium by delta is small; calls were UNDER-priced ([`strat_s1_premium.py`](../src/strat_s1_premium.py)) |
| F16 | 2026-09-30 | ❌ fail | H4: the last session before expiry is priced rich; short side fails the bar but is positive every recent year ([`strat_h4_lastsession.py`](../src/strat_h4_lastsession.py)) |
| F17 | 2026-09-30 | ❌ fail | H4c: defined-risk expiry-session short fails the gate; regime shift real in BANKNIFTY ([`strat_h4c_ironfly.py`](../src/strat_h4c_ironfly.py)) |
| F18 | 2026-09-30 | ❌ fail | H4d: richness filter and 1σ short strangles improve the expiry-session short; still fails the gate ([`strat_h4d.py`](../src/strat_h4d.py)) |
| F19 | 2026-09-30 | ❌ fail | D1: expiry-session short does NOT replicate on SENSEX 2023-05 → 2024-12 ([`strat_d1_sensex.py`](../src/strat_d1_sensex.py)) |
| F21 | 2026-09-30 | ❌ fail | H2: scheduled-event straddles are fairly priced (RBI, FOMC) ([`study_h2_events.py`](../src/study_h2_events.py), [`events.py`](../src/events.py)) |
| F25 | 2026-09-30 | 📊 descriptive | H4f: the short-premium edge has a TERM STRUCTURE across the weekly cycle ([`study_h4f_termstructure.py`](../src/study_h4f_termstructure.py)) |
| F26 | 2026-09-30 | ❌ fail | H4g late-cycle short / H4h early-cycle long: strong, but both miss the registered bar ([`strat_h4gh.py`](../src/strat_h4gh.py)) |
| F27 | 2026-09-30 | 📊 descriptive | H4i: the structure is WEEKDAY NIGHTS vs WEEKENDS, not early vs late cycle ([`study_h4i_mechanism.py`](../src/study_h4i_mechanism.py), [`study_h4i_2way.py`](../src/study_h4i_2way.py)) |
| F28 | 2026-09-30 | ❌ fail | H4j weekday-night short (flat weekends): big since 2019 in BANKNIFTY/FINNIFTY, weak NIFTY; fails ([`strat_h4j.py`](../src/strat_h4j.py)) |
| F30 | 2026-09-30 | ❌ fail | H10: retail net option POSITIONS don't predict the next-night seller premium ([`study_h10_retail.py`](../src/study_h10_retail.py)) |
| F31 | 2026-09-30 | ❌ fail | H10b: option VOLUME "predicts" the seller premium only as a proxy for cycle position ([`study_h10b_volume.py`](../src/study_h10b_volume.py), [`study_h10b_control.py`](../src/study_h10b_control.py)) |
| F33 | 2026-09-30 | ❌ fail | H12: BANKNIFTY/NIFTY vol-ratio RV is consistent but below the bar ([`strat_h12_volrv.py`](../src/strat_h12_volrv.py)) |
| F34 | 2026-09-30 | ❌ fail | H12b: vol-ratio RV is fairly robust and uncorrelated with the sellers, but fails "no sign flips" ([`strat_h12b.py`](../src/strat_h12b.py)) |
| F35 | 2026-09-30 | ❌ fail | P1c: H12 with a one-session signal lag is fragile → not forward-tested ([`p1c_lagged.py`](../src/p1c_lagged.py)) |
| F36 | 2026-09-30 | ❌ fail | H13: skew (25Δ RR) mean reversion fails, costs 2× gross ([`strat_h13_skew.py`](../src/strat_h13_skew.py)) |
| F37 | 2026-09-30 | ❌ fail | H14: term-structure calendar mean reversion fails ([`strat_h14_calendar.py`](../src/strat_h14_calendar.py)) |
| F38 | 2026-09-30 | ✅ pass | H4k: a VIX-regime filter makes the NIFTY expiry-session short pass its registered bar ([`strat_h4k.py`](../src/strat_h4k.py), [`strat_h4k_stress.py`](../src/strat_h4k_stress.py)) |
| F39 | 2026-09-30 | 📊 descriptive | P2: a diversified book of forward-implementable components is positive every year ([`p2_portfolio.py`](../src/p2_portfolio.py)) |
| F40 | 2026-09-30 | 📊 descriptive | P1e check: SENSEX 1σ strangles in-sample (2023-05 → 2024-12, short history) ([`p1e_sensex_check.py`](../src/p1e_sensex_check.py)) |
| F41 | 2026-09-30 | ✅ pass | H4k-b: the F38 VIX-filtered strangle sits on a plateau, not a spike ([`strat_h4k_b.py`](../src/strat_h4k_b.py)) |

## Stock options and futures

The cross-section of NSE stock straddles and futures.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F42 | 2026-10-01 | ❌ fail | S1: the stock-option cross-section fails as registered; the IV-rich SHORT leg is strong ([`strat_s1_xsvol.py`](../src/strat_s1_xsvol.py)) |
| F43 | 2026-10-01 | ✅ pass | S2: short IV-rich stock straddles pass every registered robustness check ([`strat_s2_short_rich.py`](../src/strat_s2_short_rich.py)) |
| F44 | 2026-10-01 | ❌ fail | R1: neither tail overlay passes; 2σ wings cut margin ~70% but not the tail ([`strat_r1_tail.py`](../src/strat_r1_tail.py)) |
| F47 | 2026-10-01 | ✅ pass | S2b: S2's edge survives every implementation choice tested ([`strat_s2b_impl.py`](../src/strat_s2b_impl.py)) |
| F51 | 2026-10-01 | ❌ fail | E1: earnings-event short straddles FAIL — the IV crush is real but smaller than costs ([`strat_e1_earnings.py`](../src/strat_e1_earnings.py)) |
| F52 | 2026-10-01 | ❌ fail | X1: cross-sectional momentum in stock futures FAILS (weak spread, 2020 crash) ([`strat_x1_momentum.py`](../src/strat_x1_momentum.py)) |
| F53 | 2026-10-05 | 📊 descriptive | S3: the stock IV term-structure slope can't be measured from traded prices; not run ([`strat_s3_termslope.py`](../src/strat_s3_termslope.py)) |
| F54 | 2026-10-05 | ❌ fail | S4: option momentum FAILS in NSE stock options ([`strat_s4_optmom.py`](../src/strat_s4_optmom.py)) |
| F56 | 2026-10-05 | 📊 descriptive | Where S2's P&L comes from: both legs are needed; puts give ⅔ of it (analysis, no trial) |
| F57 | 2026-10-06 | 📊 descriptive | Two checks of claims seen on social media: S2 is point-in-time and mostly stock-specific (analysis, no trials) |
| F59 | 2026-10-07 | ❌ fail | S2P: S2 does NOT replicate before 2016 → FAIL; the edge belongs to the 2016–24 regime ([`strat_s2p_presample.py`](../src/strat_s2p_presample.py), 2 trials) |
| F60 | 2026-10-07 | ❌ fail | S2R: option-market activity does NOT explain S2's regime beyond a time trend ([`s2r_regime.py`](../src/s2r_regime.py), no trials) |
| F61 | 2026-10-07 | ❌ fail | D1: vega-neutral reverse dispersion FAILS — a small gross edge, eaten by stock-option costs ([`strat_d1_dispersion.py`](../src/strat_d1_dispersion.py), 2 trials) |
| F64 | 2026-10-12 | ❌ fail | V5: IV-tilted S2 sizing FAILS — the tilt loads premium into the fat-tail cycles ([`v5_ivtilt.py`](../src/v5_ivtilt.py), 2 trials) |
| F69 | 2026-10-14 | ❌ fail | V1: vol-managed S2 (Moreira-Muir) is a wash — FAIL, 2 trials ([`v1_volmgd.py`](../src/v1_volmgd.py)) |

## Machine learning

Gradient boosting, neural nets and a tabular foundation model as filters or forecasters.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F22 | 2026-09-30 | ❌ fail | M1a: LightGBM on 26 daily features fails all three targets ([`features.py`](../src/features.py), [`ml_m1.py`](../src/ml_m1.py)) |
| F23 | 2026-09-30 | ❌ fail | M1b(iii): ML cannot pick which expiry sessions to sell; family scorecard across 4 NSE indices ([`ml_m1b.py`](../src/ml_m1b.py)) |
| F24 | 2026-09-30 | ❌ fail | M2: intraday temporal CNN on GPU — no direction skill, worse than linear on vol ([`m2_intraday.py`](../src/m2_intraday.py)) |
| F29 | 2026-09-30 | ❌ fail | M3: neural residual pricer improves validation but NOT out-of-time; fails ([`m3_pricer.py`](../src/m3_pricer.py), `m3_run.sh`) |
| F71 | 2026-10-16 | ➖ mixed | G1: classical cycle-skip models fail; TabPFN v2 passes the bar THINLY — 3 trials ([`g1_cycleskip.py`](../src/g1_cycleskip.py)) |
| F72 | 2026-10-16 | ❌ fail | G1b: the TabPFN cycle-skip pass does not survive robustness — FAIL, 1 trial ([`g1b_robust.py`](../src/g1b_robust.py)) |

## Intraday option buying

Recorded 5-second quotes, a scalping lab, a 70-rule tournament and day-side rules.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F70 | 2026-10-16 | ❌ fail | IN1 Stage A: intraday spikes are frequent but NOT predictable in time to pay option costs — gate CLOSED, 0 trials ([`in1_spikes.py`](../src/in1_spikes.py)) |
| F73 | 2026-10-21 | ❌ fail | IN2-b: on two recorded sessions every adaptive exit policy is positive for the trigger arm (exploratory) ([`in2b_replay.py`](../src/in2b_replay.py)) |
| F75 | 2026-10-22 | ❌ fail | IN2-b, third session: the trailing-stop pattern breaks; only the two wider brackets stay positive ([`in2b_replay.py`](../src/in2b_replay.py)) |
| F76 | 2026-10-23 | ❌ fail | IN2-b, fourth session: a choppy day is negative for every exit policy on both arms ([`in2b_replay.py`](../src/in2b_replay.py)) |
| F77 | 2026-10-23 | ❌ fail | IN2-c train: on 4,944 dense random entries every one of 28 exit policies loses money; best −₹65.5 per entry ([`in2c.py`](../src/in2c.py)) |
| F78 | 2026-10-30 | ❌ fail | IN2-c validation: both registered hypotheses FAIL (best exit −₹99.5 per entry, 95% CI −125 to −73; trigger −₹303 vs random −₹70, p 0.998); the scalping line is closed ([`in2c.py`](../src/in2c.py)) |
| F81 | 2026-12-03 | ❌ fail | Stage A: at 20–30 min holds costs stop binding; direction is everything, and none of 20 inputs gives a tradable direction on train — 0 trials ([`ob1_stageA.py`](../src/ob1_stageA.py)) |
| F82 | 2026-12-03 | ➖ mixed | Day-side rules on 2016–24: first-hour TREND continuation passes the history stage; FII tilt and gap-follow fail — 4 trials ([`ob1_it2.py`](../src/ob1_it2.py)) |
| F83 | 2026-12-03 | ❌ fail | First-hour trend: effect size REPLICATES on the 2025–26 holdout but FAILS the registered gate (p 0.08); the gate had 24% power — 2 holdout looks ([`ob1_it2.py`](../src/ob1_it2.py), [`ob1_g2.py`](../src/ob1_g2.py)) |
| F84 | 2026-12-04 | ❌ fail | Debit spreads on the first-hour trend signal: BOTH FAIL; capping the payoff cuts away the edge — 2 trials ([`ob1_it4.py`](../src/ob1_it4.py)) |
| F85 | 2026-12-14 | ✅ pass | Vol-regime conditioning of R3: LOW-IV half passes the registered bar, but only by cutting noise, not by raising the mean — 2 trials ([`ob1_it5.py`](../src/ob1_it5.py)) |
| F98 | 2026-12-15 | ❌ fail | Paper tournament, roster v1: 34,391 paper trades by 70 simple intraday rules on 22 sessions of recorded 5-second quotes; no rule is distinguishable from its costs, all four TRAIN candidates fail the single VALID look, three thin rules go forward |
| F99 | 2026-12-15 | ✅ pass | Momentum into the close on NIFTY: the registered Stage A gate is met, narrowly (strong days +0.030% from 15:00 to 15:25, t 3.2, 8 of 9 years), but the pattern is absent in BANKNIFTY, no stronger on big days than on quiet ones, and flat since 2022 — 0 trials ([`ob1_it7.py`](../src/ob1_it7.py)) |
| F100 | 2026-12-15 | ❌ fail | The first-hour rule in single stocks FAILS both registered bars: continuation +0.064% (t 1.5, bar 0.15% with t ≥ 3), beyond the index +0.049% (t 1.7, bar t ≥ 3). Thirteen stock signals a day carry the information of two or three independent bets — the stock branch of R3 is closed, 0 trials ([`ob1_it6.py`](../src/ob1_it6.py)) |
| F101 | 2026-12-15 | ❌ fail | Drift after quarterly results in the 50 most traded option names: +0.20% over ten sessions (t 0.9) against a bar of 0.70% with t ≥ 3 — FAILS all four registered conditions; after an up reaction there is no drift at all. Closed, 0 trials ([`ob1_it8.py`](../src/ob1_it8.py)) |
| F102 | 2026-12-16 | ❌ fail | Go with the flow: buying on fast moves with exits that book profit FAILS all nine variants; the trailing exit costs money, and fast moves carry on by only 0.1–0.2 σ in 30 minutes — 9 trials ([`ob1_it9.py`](../src/ob1_it9.py)) |

## Method: power, gates and forward tests

How much a forward test can tell, and how to promote a rule.

| # | Date | Outcome | Finding |
| --- | --- | --- | --- |
| F48 | 2026-10-01 | 📊 descriptive | Monte Carlo of S2/P1f: the 12-cycle forward test has only ~49% power (analysis, no trial) |
| F49 | 2026-10-01 | 📊 descriptive | The 26-week forward rules are low-power AND anti-conservative for short-vol ([`power_p1.py`](../src/power_p1.py), analysis) |
| F50 | 2026-10-01 | 📊 descriptive | P1b's own in-sample reference is NEGATIVE on SENSEX ([`power_p1.py export`](../src/power_p1.py), analysis) |
| F79 | 2026-11-05 | ❌ fail | AV1: anytime-valid promotion gates control false passes perfectly but have no power at our sample sizes; not adopted ([`av1_gates.py`](../src/av1_gates.py)) |
