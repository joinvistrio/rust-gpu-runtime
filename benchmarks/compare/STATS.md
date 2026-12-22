# Pre-registered decision rule for the competitive benchmark

This file fixes how the evaluator decides "runtime-fast beats llama.cpp and candle" on
prefill and decode throughput (PROTOCOL.md). It must be applied as written, before the
measurement it judges. `stats.py` implements it, so the verdict is mechanical. The
accuracy gate, `cargo test` and `cargo clippy` stay separate requirements.

## Why the round-1/2 criterion is replaced

Rounds 1 and 2 compared ours, in each round, with the **maximum over up to 14 competitor
configuration runs in that round**. The evaluator then asked that the median margin exceed
the spread (SD) of those per-round ratios. That criterion has two defects:

1. **Extreme-value bias toward the competitor.** The maximum of k noisy runs is larger than
   any one configuration's typical value, even when every configuration is equally fast.
   For k lognormal runs of equal mean (`stats.py bias`):

   | k runs | CV 5 % | CV 8 % | CV 10 % | CV 12 % |
   |---|---|---|---|---|
   | 2 | 1.028 | 1.045 | 1.056 | 1.068 |
   | 3 | 1.043 | 1.069 | 1.086 | 1.103 |
   | 6 | 1.065 | 1.104 | 1.131 | 1.159 |
   | 14 | 1.088 | 1.143 | 1.181 | 1.220 |

   The table shows E[max] / true mean. Measured on the real data, the median per-round
   maximum, divided by the best single configuration's median, was:

   | run | decode | prefill |
   |---|---|---|
   | round-2 main (14 configs) | 1.100 | 1.045 |
   | round-2 confirmation (6 configs) | 1.057 | 1.057 |
   | round 1 (decode) | 1.055 | |

   So ours was compared with a phantom competitor 6 to 10 % faster than llama.cpp's
   actual best configuration.

2. **"Margin > spread" does not converge.** The spread is the per-round SD, about 0.10 to
   0.11. It does not shrink as rounds are added, so more data never helps. Combined with
   (1), this criterion needed a true decode lead of roughly 25 to 30 %. Simulated
   P(legacy PASS) on decode, with round-2's 14 configurations as the truth
   (`stats.py power --json results/round2.json`):

   | true lead | R = 7 | R = 17 | R = 40 |
   |---|---|---|---|
   | 15 % | 0.07 | 0.01 | 0.00 |
   | 20 % | 0.25 | 0.13 | 0.04 |
   | 25 % | 0.53 | 0.50 | 0.47 |
   | 30 % | 0.76 | 0.83 | 0.92 |

   At a 20 % lead, adding rounds made a PASS *less* likely.

The opposite error must be avoided too. Picking the competitor's best configuration
*after* seeing the confirmation data, and testing on the same data, would bias toward
ours, because the chosen configuration's apparent speed is then partly luck. The rule
below separates selection (screening) from testing (fresh confirmation data). It tests
ours against **every** configuration that the screening could not rule out (an
intersection-union test). It keeps "beats by more than noise" as a statistical statement:
the lower confidence bound must clear a 3 % floor. Nothing in it is looser than "ours
beats the competitor's true best configuration"; the floor, the win-fraction condition and
the screening make it stricter. The end-to-end error is checked by simulation below.

## Definitions

- **Sample (run).** One `run_all.py` invocation of one configuration: 1 untimed warmup and
  5 timed reps. Its value is the **median of the 5 reps** (`median_prefill_tok_s`,
  `median_decode_tok_s`). The 5 reps share one process (cache, page state, frequency), so
  they are not independent. The run is the unit, and reps are never pooled across runs.
- **Round.** One pass over all configurations of a `run_all.py` invocation. The order is
  rotated by one position each round.
- **Paired log ratio.** For configuration j and round r: `d_jr = ln(ours_r / j_r)`. Pairing
  by round cancels slow drift common to all engines. For example, the VM was about 20 %
  slower for every engine during the round-2 confirmation run.
- **Competitor.** `llama.cpp` (default and MKL builds and every knob variant are one
  competitor) and `candle`. Configurations of ours other than the one under test (A/B
  variants such as `runtime-fast prune=0`) are never competitors.
- **Hypotheses.** Four claims H(m, c), for m in {prefill, decode} and c in {llama.cpp,
  candle}. Each says: the median of `d_j` exceeds ln 1.03 for every configuration j of c
  that could be c's best.
- **Overall PASS.** All four claims accepted. The accuracy and test gates are separate
  requirements.

## Procedure

### Stage 1: screening (selection, plus early decisions)

1. Run ours and **all** configurations of every competitor (candle included), interleaved,
   with `run_all.py` for **N_s ≥ 12 rounds**, or **≥ 14 if the computed R exceeds 52**.
   - Ten rounds is the minimum at which an exact test can reach p ≤ 0.0025.
   - 12 (or 14) rounds are needed to bound the screening's selection error; see the
     floor below.
   - `screen` marks a shorter screening as incomplete.
2. **Selection, generous to competitors.** For each competitor and metric, rank the
   configurations by their median of per-run medians. Ties go to the higher mean, then the
   higher maximum. The candidate set is the top 3 configurations whose median is within
   10 % of the best. If the competitor's best median is below 0.75 × ours, only the top 1
   is kept: no selection error of a few % can close a 25 % gap.
3. **Early decision (optional, no selection involved).** H(m, c) is accepted at stage 1
   only if ours passes against **every** configuration of c in the screening data, with
   - the exact signed-rank p ≤ α1 = 0.0025 (below),
   - floor 1.03,
   - win fraction ≥ 2/3.

   Testing against every configuration avoids any selection bias. Because all must pass,
   this is an intersection-union test, and its level is α1.
4. **R from a power analysis.** R is the smallest multiple of the number of configurations
   in the confirmation run, at least 20, with simulated power ≥ 0.90 for a true 10 % lead
   over the best candidate (below). A multiple keeps the rotation balanced: every
   configuration runs in every slot equally often.

`stats.py screen SCREEN.json --out plan.json` performs steps 2 to 4. It prints the
`run_all.py --exact ... --rounds R` command, and the plan file records everything for
stage 2.

### Stage 2: confirmation (fresh data, the test)

1. Run `run_all.py --exact <ours> <candidates of every undecided hypothesis> --rounds R`.
   Use the same binaries and machine state as the screening, and nothing else running.
   A rerun with the same binaries "to get a better draw" is not allowed. A new attempt
   needs a new binary of ours, a new screening and a new confirmation. Every attempt is
   logged in the round report, including the failed ones.
2. **Test, per configuration j of competitor c in the confirmation file** (every one
   present, not only the planned candidates). The test is the exact one-sided Wilcoxon
   signed-rank test of H0: pseudo-median(d_j) ≤ ln 1.03. It reports:
   - p_j;
   - the Hodges-Lehmann ratio, exp(median of the Walsh averages);
   - its exact one-sided lower confidence bound;
   - the win fraction, P(d_j > 0) over rounds.
3. **Within a competitor:** p(m, c) = max_j p_j (intersection-union). Every configuration
   must also have a win fraction ≥ 2/3.
4. **Across hypotheses:** apply Holm step-down at α2 = 0.04 to the p(m, c) of the
   hypotheses not decided at stage 1. H(m, c) is PASS if Holm rejects it and the
   win-fraction condition holds.
5. **Verdict.**
   - PASS if all four hypotheses are PASS or EARLY PASS.
   - INCOMPLETE if a planned candidate or a whole competitor is missing.
   - FAIL otherwise.

`stats.py confirm CONFIRM.json --plan plan.json` does all of this.

### Error budget

The family-wise probability of at least one false claim is at most
4 × α1 + α2 = 4 × 0.0025 + 0.04 = **0.05**, by the union bound over the two stages and
Holm within stage 2.

Holm costs nothing in the usual situation. The binding hypothesis, decode vs llama.cpp,
has the largest p, and Holm tests the largest p at the full α2 once the other hypotheses
are decisive (prefill and candle: p ≈ 0.001). Because PASS requires every hypothesis, the
overall verdict alone would already be valid without correction (intersection-union).
Holm additionally makes each reported per-metric PASS a valid individual claim.

## Choices and their justification

**Test: exact Wilcoxon / Hodges-Lehmann on log ratios, not t, not bootstrap.**
- Run times have occasional slow outliers. Examples: llama.cpp-mkl prefill runs as low as
  1150 against a median of 1670; ours' decode runs as low as 69 against a median of 82.
  The rule never discards a run. The HL estimator tolerates up to 29 % of arbitrarily bad
  values, while the mean of log ratios, as used by t, has breakdown 0.
- The exact signed-rank test needs only symmetry of d, not normality. Its level is exact
  at R = 10 to 60, and its efficiency relative to t under normality is 0.955.
- The percentile bootstrap undercovers at R ≤ 30 because its intervals are too narrow.
  t is not robust.

Both are still printed as diagnostics. On round-2 data the three bounds agree to within
about 0.04, and HL is the most conservative.

Log ratios are used because throughput noise is multiplicative and the test then becomes
scale-free. A failed run of ours enters as d = −∞, a certain loss, never dropped. A failed
competitor run drops only that pair.

**Floor 1.03.** The floor is what makes the end-to-end procedure safe against the
selection error of stage 1, i.e. against picking a slower configuration of the competitor
when a faster one exists.

`stats.py power` simulates the whole procedure:
- screening of 12 rounds, then the top-3 rule, then a stage-2 test with R = 52;
- a competitor with 14 configurations, 13 of them equal and one b % faster;
- run SD 0.09;
- 4000 simulations (simulation SE about 0.003).

P(PASS) by ours' true ratio to the competitor's **true** best configuration:

| ours / true best | b = 0 % | 3 % | 5 % | 7 % | 8 % | 10 % | 15 % |
|---|---|---|---|---|---|---|---|
| 1.00 (null) | 0.000 | 0.002 | 0.012 | **0.035** | 0.034 | 0.021 | 0.000 |
| 1.03 | 0.002 | 0.097 | 0.161 | 0.122 | 0.089 | 0.054 | 0.032 |
| 1.05 | 0.057 | 0.364 | 0.387 | 0.302 | 0.268 | 0.233 | 0.212 |
| 1.10 | 0.879 | 0.973 | 0.964 | 0.956 | 0.952 | 0.949 | 0.948 |

When ours is not faster than the competitor's true best, the false-PASS rate stays below
α2 = 0.04 even in the worst case (b ≈ 7 %, where the screening misses the faster
configuration most often).
- With 14 screening rounds and R = 60, the worst case is 0.034. Hence the 14-round
  requirement when R > 52.
- With only 10 screening rounds and R = 52, the worst case was 0.051, above α2. That is
  why the screening is at least 12 rounds.
- With floor 1.00 instead of 1.03, the rule would not hold its level. With observed round-2 medians as
the truth, the 95th percentile of the selection regret is ≤ 1 % (decode) and ≤ 3 % in the
worst observed case (round-1 decode). The floor also absorbs the small documented harness
asymmetries in PROTOCOL.md and round1.md (readout or argmax inside or outside the timer,
page-fault placement), each under 1 %.

**Win fraction ≥ 2/3, per configuration.** HL estimates a pseudo-median. The condition
guards against a few large wins hiding a majority of losses (skewed d). It costs about
4 rounds of R at the design point. 0.6 would cost nothing; 2/3 was kept because it is the
stricter choice.

**Design SD 0.13 and R.** The SD of paired decode log ratios against single llama.cpp
configurations was 0.05 to 0.16 in round 2:
- median 0.110 (main run, 14 configurations);
- 75th percentile 0.127 over both runs (20 values);
- 75th percentile 0.148 in the confirmation run alone.

The SD for prefill was similar (median 0.107, 75th percentile 0.132). `screen` uses
max(0.13, the 75th percentile over the candidates' screening pairs).

Simulated power (stage 2, α2 = 0.04, floor 1.03, win ≥ 2/3, three candidates 0/1/2 %
apart, all of which must be beaten; `stats.py power`):

| R | SD 0.10, lead 10 % | SD 0.13, lead 8 % | SD 0.13, lead 10 % | SD 0.13, lead 12 % | SD 0.13, lead 15 % | SD 0.16, lead 10 % |
|---|---|---|---|---|---|---|
| 10 | 0.33 | 0.07 | 0.17 | 0.31 | 0.55 | 0.09 |
| 20 | 0.77 | 0.25 | 0.49 | 0.73 | 0.93 | 0.29 |
| 30 | 0.94 | 0.41 | 0.71 | 0.91 | 0.99 | 0.48 |
| 40 | 0.99 | 0.52 | 0.83 | 0.97 | 1.00 | 0.59 |
| 50 | 0.99 | 0.61 | 0.88 | 0.98 | 1.00 | 0.66 |

With four configurations per round (ours and three decode candidates), `screen` returns
**R = 52** (simulated power 0.92). That is about 52 × 4 × 11 s ≈ 40 minutes. The
screening costs about 17 configurations × 12 rounds × 10.5 s ≈ 36 minutes. In round 3,
prefill and candle are expected to be decided early, so the confirmation should hold only
ours and the three decode candidates.

The observed decode lead over single llama.cpp configurations was:
- HL 1.12 to 1.18 in the round-2 confirmation run;
- geometric mean 1.21 to 1.31 in the main run.

At those leads, R = 52 has power ≥ 0.96. A true lead of 5 % passes rarely (about 0.1),
and 3 % essentially never: that is intended.

**Drift and order.** The order is rotated each round and R is a multiple of the
configuration count, so each configuration sits in each slot equally often. Pairing within
a round removes level drift. `confirm` also prints two diagnostics:
- the Kendall trend of d over rounds, flagged at |z| > 2.58;
- d split by whether ours ran before or after the competitor (in JSON output).

They do not change the verdict. A flagged trend is reported in the round report.

## Retrospective: round 2 under this rule vs the max-of-N rule

The screening is round 2's main run (7 rounds); the confirmation is
`round2_decode_confirm.json` (10 rounds). Commands:
- `stats.py screen results/round2.json --out plan.json`;
- `stats.py confirm results/round2_decode_confirm.json --plan plan.json`;
- `stats.py legacy ...`.

| hypothesis | max-of-N rule (as ruled) | this rule |
|---|---|---|
| prefill vs llama.cpp | PASS. Pooled 17 rounds: median 1.301, SD 0.097, 17/17 ahead | **PASS** at stage 2: p = 0.00098 against each of the 6 configurations present. HL 1.38 to 1.69. Lowest 96 % lower bound 1.317, vs llama.cpp-mkl kv=f16 fa=on (the screening's best). 10/10 ahead. |
| decode vs llama.cpp | FAIL. Main: 1.120 vs SD 0.090 (would pass). Confirmation: 1.032 vs 0.117 (FAIL). Pooled: 1.093 vs 0.107 (FAIL), 12/17 ahead. | **PASS, borderline:** intersection-union p = 0.032 against α2 = 0.04. See the detail below. |
| prefill / decode vs candle | not measured in round 2 (dropped as hopeless) | **INCOMPLETE:** no candle run in round 2 |
| overall | FAIL | **INCOMPLETE** (PASS conditional on candle) |

Decode vs llama.cpp detail:
- The binding configuration is llama.cpp-mkl kv=f32 fa=off: HL 1.120, lower bound 1.045,
  8/10 ahead.
- Against the three screening candidates:
  - llama.cpp kv=f32 fa=off: HL 1.167, lower bound 1.042, p 0.019, 9/10 ahead;
  - llama.cpp kv=f32 fa=off bind: HL 1.177, lower bound 1.063, p 0.014, 8/10 ahead;
  - llama.cpp kv=f16 fa=on bind: HL 1.160, lower bound 1.059, p 0.007, 9/10 ahead.

Holm (m = 2): 0.00098 ≤ 0.02, then 0.032 ≤ 0.04.

**Caveats. This is not a valid PASS of round 2.**
- The rule was written after seeing round 2.
- The screening had 7 rounds (< 12), so no early decision was possible: the minimum exact
  p is 1/128.
- The confirmation had R = 10, far below the R = 52 this rule requires.
- Candle was not measured.

The retrospective shows two things. The decode lead over llama.cpp's real configurations
(about 12 to 18 % in that run) is statistically detectable. The round-2 FAIL came from the
max-of-N reference, inflated by 6 to 10 %, and from the margin-greater-than-spread
criterion, not from the data. A pre-registered round 3 must still show it.

Round 1 under the legacy rule: prefill median 1.035 (FAIL); decode median 1.051 against an
SD of 0.052 (FAIL). There was no separate confirmation run, so this rule cannot be applied
to round 1.

## How to run

```
cd benchmarks/compare
# 1. screening: every configuration of every competitor (candle too), >= 12 rounds
python3 run_all.py --rounds 12 --out results/round3_screen.json \
    --exact runtime-fast "llama.cpp kv=f32 fa=off" ... "candle mkl" "candle mkl no-pretranspose"
# 2. plan: candidates, early decisions, R, and the confirmation command
python3 -I stats.py screen results/round3_screen.json --out results/round3_plan.json
# 3. run exactly the printed command (fresh run, R rounds)
python3 run_all.py --exact runtime-fast <candidates...> --rounds <R> --out results/round3_confirm.json
# 4. verdict
python3 -I stats.py confirm results/round3_confirm.json --plan results/round3_plan.json \
    --json-out results/round3_stats.json
```

Other subcommands:
- `stats.py legacy FILE...`: the round-1/2 rule, for comparison.
- `stats.py bias [FILE...]`: the max-of-k inflation tables and the selection regret.
- `stats.py power [--json results/round2.json]`: the power tables above, plus the legacy
  rule's power.
- `stats.py selftest`: exact-distribution checks against tables, plus synthetic
  confirmation runs at true leads of 0, 3, 5, 10 and 15 %. These include t(4) noise and
  a kept 50 % outlier run. Expected rule PASS rates: 0, ≤ α, about 0.02 to 0.06, about
  0.9, and 1.0.

Only Python's standard library and numpy are needed.
