# Round 3 evaluation: runtime-fast vs llama.cpp and candle (CPU, F32, model m)

Evaluator: independent. No changes to runtime code or tests. Date 2026-12-21, 06:18 to
07:37 UTC. Runtime under test: branch `feat/fast-cpu-decoder`, commit `81d0402`. The bench
binary was rebuilt from a clean `runtime-fast` target at 06:18:53 (sha256
`fe596e49...8ff8d86`) and was unchanged through all measurements. Decision rule:
`STATS.md` / `stats.py`, pre-registered in `9793339` before any round-3 measurement, applied
as written (thresholds, R and test unchanged). The evaluator edited only files in this
directory. `run_all.py` and `llamacpp/README.md` were not changed.

## Verdict: **PASS**

Under the pre-registered rule, all four hypotheses were decided at **stage 1 (EARLY PASS)**.
Each was tested against **every** configuration of the competitor, with exact signed-rank
p <= alpha1 = 0.0025, floor 1.03 and win fraction >= 2/3. So `stats.py screen` produced no
confirmation candidates and printed no confirmation command ("every hypothesis decided
early; no confirmation run needed"), and stage 2 did not run.

`stats.py confirm` was then run with the plan. It produced the verdict file
`round3_verdict.json` (PASS). Its data argument was the screening file only because the
command needs an input that contains ours: with every hypothesis decided early, no stage-2
test is computed on it.

The gates also pass: accuracy tier f32 on s and m, `cargo test`, and `cargo clippy -D warnings`.

| hypothesis | status | configs tested | max p (exact, n = 14) | min win fraction | lowest 99.75 % HL lower bound |
|---|---|---|---|---|---|
| prefill vs llama.cpp | EARLY PASS | 17 | 6.1e-5 | 14/14 | 1.327 (llama.cpp-mkl kv=f16 fa=on mkl-nodynamic) |
| decode vs llama.cpp | EARLY PASS | 17 | 1.22e-4 | 14/14 | 1.198 (llama.cpp-mkl kv=f16 fa=on active bind) |
| prefill vs candle | EARLY PASS | 4 | 6.1e-5 | 14/14 | 2.410 (candle mkl) |
| decode vs candle | EARLY PASS | 4 | 6.1e-5 | 14/14 | 1.505 (candle mkl) |

Error budget per STATS.md: 4 x 0.0025 (stage 1) + 0.04 (stage 2, unused) <= 0.05 family-wise.

## Ours vs each competitor's best configuration (screening medians, 14 rounds)

"Best" is the configuration with the highest median of per-run medians, as `screen` ranks
them. HL, the lower bound (one-sided 99.75 %, exact) and p come from the paired per-round log
ratios d = ln(ours / config), tested against the 1.03 floor.

| metric | runtime-fast median tok/s | competitor best config | its median tok/s | ratio of medians | HL ratio | lower bound | p | win |
|---|---|---|---|---|---|---|---|---|
| prefill | **2521.6** | llama.cpp-mkl kv=f16 fa=on iomp (f16kv) | 1741.7 | 1.448 | 1.490 | 1.331 | 6.1e-5 | 14/14 |
| decode | **99.4** | llama.cpp kv=f16 fa=off (f16kv) | 77.1 | 1.289 | 1.353 | 1.226 | 6.1e-5 | 14/14 |
| prefill | 2521.6 | candle mkl | 941.8 | 2.677 | 2.720 | 2.410 | 6.1e-5 | 14/14 |
| decode | 99.4 | candle mkl | 62.6 | 1.588 | 1.684 | 1.505 | 6.1e-5 | 14/14 |

Best f32-tier llama.cpp configuration: prefill llama.cpp-mkl kv=f32 fa=off nommap at 1457.3
(HL 1.761); decode llama.cpp-mkl kv=f32 fa=off active at 74.5 (HL 1.375).

The weakest pairings were the tightest any single configuration came to ours:
- prefill: llama.cpp-mkl kv=f16 fa=on mkl-nodynamic, HL 1.426, lower bound 1.327;
- decode: llama.cpp kv=f16 fa=off, HL 1.353, lower bound 1.226;
- decode: llama.cpp-mkl kv=f16 fa=on active bind, lower bound 1.198, smallest single-round
  ratio 1.002.

Every configuration's HL and lower bound are in `round3_analysis.txt`.

### Information only (not the rule)
- **Old max-of-N statistic** (`stats.py legacy`; ours divided by the per-round max over all
  21 competitor configurations):
  - prefill: median 1.340, SD 0.095, 14/14 ahead. The legacy rule passes.
  - decode: median 1.254, SD 0.155, 14/14 ahead. The legacy rule passes.
- **Plain medians** per configuration (tok/s, median of per-run medians, 14 runs each):

| configuration | tier | prefill | min to max (CV) | decode | min to max (CV) |
|---|---|---|---|---|---|
| **runtime-fast** | f32 | **2521.6** | 2208 to 2981 (9.2 %) | **99.4** | 88.8 to 117.4 (8.6 %) |
| llama.cpp-mkl kv=f16 fa=on iomp | f16kv | 1741.7 | 1385 to 2172 (13.8 %) | 74.5 | 60.7 to 91.9 (11.2 %) |
| llama.cpp-mkl kv=f16 fa=on nommap | f16kv | 1738.2 | 1340 to 2154 (14.0 %) | 74.2 | 56.0 to 90.0 (12.6 %) |
| llama.cpp kv=f16 fa=on active bind | f16kv | 1714.9 | 1452 to 1959 (9.5 %) | 72.3 | 60.1 to 88.9 (12.2 %) |
| llama.cpp-mkl kv=f16 fa=on mkl-nodynamic | f16kv | 1713.9 | 1476 to 2148 (11.8 %) | 72.7 | 65.9 to 85.2 (8.6 %) |
| llama.cpp-mkl kv=f16 fa=on active | f16kv | 1675.1 | 1143 to 1996 (13.5 %) | 72.4 | 58.1 to 88.5 (12.0 %) |
| llama.cpp kv=f16 fa=on | f16kv | 1641.5 | 1243 to 2105 (13.5 %) | 71.3 | 58.1 to 97.8 (15.1 %) |
| llama.cpp kv=f16 fa=on bind | f16kv | 1616.5 | 1425 to 1880 (9.3 %) | 69.7 | 59.7 to 87.9 (12.7 %) |
| llama.cpp-mkl kv=f16 fa=on active bind | f16kv | 1615.1 | 1443 to 2139 (14.3 %) | 70.6 | 66.1 to 94.0 (10.9 %) |
| llama.cpp-mkl kv=f16 fa=on bind | f16kv | 1597.9 | 1401 to 2189 (13.4 %) | 70.1 | 58.0 to 86.5 (10.4 %) |
| llama.cpp-mkl kv=f16 fa=on | f16kv | 1567.9 | 1141 to 2089 (17.5 %) | 70.2 | 49.6 to 84.3 (14.0 %) |
| llama.cpp-mkl kv=f32 fa=off nommap | f32 | 1457.3 | 1147 to 1753 (11.7 %) | 73.4 | 61.0 to 82.0 (10.3 %) |
| llama.cpp kv=f16 fa=off | f16kv | 1432.1 | 1110 to 1611 (10.1 %) | **77.1** | 61.4 to 86.1 (10.5 %) |
| llama.cpp kv=f32 fa=off bind | f32 | 1426.2 | 1219 to 1705 (9.6 %) | 70.6 | 60.5 to 85.3 (11.0 %) |
| llama.cpp kv=f32 fa=off | f32 | 1389.6 | 1127 to 1602 (9.8 %) | 73.8 | 59.5 to 88.9 (11.3 %) |
| llama.cpp-mkl kv=f32 fa=off active | f32 | 1386.9 | 1120 to 1873 (14.3 %) | 74.5 | 62.6 to 86.4 (8.9 %) |
| llama.cpp-mkl kv=f32 fa=off bind | f32 | 1345.1 | 1021 to 1703 (13.9 %) | 67.5 | 58.4 to 87.7 (13.1 %) |
| llama.cpp-mkl kv=f32 fa=off | f32 | 1337.9 | 1037 to 1766 (15.6 %) | 69.7 | 56.4 to 88.0 (13.0 %) |
| candle mkl | f32 | 941.8 | 719 to 1098 (11.2 %) | 62.6 | 48.3 to 67.0 (9.9 %) |
| candle mkl KMP_BLOCKTIME=0 | f32 | 940.5 | 812 to 992 (5.0 %) | 37.2 | 32.1 to 39.3 (5.4 %) |
| candle mkl no-pretranspose | f32 | 825.1 | 762 to 1131 (12.2 %) | 57.2 | 49.6 to 67.3 (8.3 %) |
| candle default | f32 | 589.6 | 520 to 656 (6.4 %) | 22.8 | 20.0 to 26.3 (8.0 %) |

All 308 runs, every configuration, produced the same generated tokens.

## Procedure as run
1. **Screening.** `run_all.py --rounds 14 --exact <ours + all 21 competitor configurations>`
   produced `round3_screen.json` and `round3_screen.log`, from 06:20 to 07:29 UTC, with no
   failed run.
   - The configurations were the 17 llama.cpp configurations (default and MKL builds, with
     every knob variant defined in `run_all.py`) and the 4 candle configurations. Ours' A/B
     variants were not included, since they are not competitors.
   - 14 rounds were chosen before any data, so the screening would be long enough even if
     R exceeded 52. The rule asks for at least 12, or at least 14 when R > 52.
2. **Plan.** `python3 -I stats.py screen results/round3_screen.json --out
   results/round3_plan.json` produced `round3_plan.json` and `round3_plan.log`. All four
   hypotheses came out EARLY PASS, so R = 0 and there was no confirmation command.
3. **Stage 2.** Not needed under the rule, so no confirmation run was made. Attempts this
   round: one screening and no confirmation. There are no failed or discarded attempts.
4. **Verdict.** `python3 -I stats.py confirm results/round3_screen.json --plan
   results/round3_plan.json --json-out results/round3_verdict.json` gave **PASS**.

The screening's decode candidates would have been llama.cpp kv=f16 fa=off, llama.cpp-mkl
kv=f16 fa=on iomp and llama.cpp-mkl kv=f32 fa=off active. Design SD 0.130.

## Gates
- **Accuracy, tier f32** (`accuracy.py`, FP64 oracle; logits come from the bench's warmup
  run, greedy 32 from `--generated`):
  - model s: max|err|/σ 2.93e-6, PASS (tolerance 5e-5); greedy 32/32 PASS;
  - model m: max|err|/σ 6.80e-6, PASS; greedy 32/32 PASS.

  These are the same as round 2, as expected: prefill numerics are unchanged, and the gang
  decode path matches the per-op path bit for bit (tests `gang_decode_matches_per_op_path_*`).
  Raw files: `round3_accuracy_{s,m}_ours.txt`.
- **`cargo test --release --workspace`:** exit 0, with 118 passed, 0 failed and 5 ignored
  (round 2: 113 passed). Log: `round3_cargo_test.log`.
- **`cargo clippy --workspace --all-targets -- -D warnings`:** exit 0. It was run in a fresh
  target directory, so no cached result was used. Log: `round3_clippy.log`.

## Fairness audit of the round-3 changes (`git diff 4b62805 81d0402 -- crates/runtime-fast`)

Changed: `decoder.rs`, `pool.rs`, `gemm.rs`, `ops.rs`, the tests, and a new
`examples/decode_ab.rs`, which is not used by the benchmark.

`examples/bench.rs` is **unchanged**, as are `run_all.py`, the competitor harnesses and the
Cargo manifests. So the protocol and the timing boundaries are the same as in round 2:
- prefill is one `forward_last_into` call;
- decode is 128 single-token forward calls plus argmax;
- the warmup uses a fresh cache, and the timed reps reuse one cache emptied by `reset()`
  (audited in round 2 as equivalent to llama.cpp).

1. **Gang decode** (`decode_step`, used when n == 1). Each decode token is one pool job.
   The 4 threads run every layer together:
   - qkv GEMV;
   - per-head RoPE, K/V store and attention over slot + 1 positions;
   - o-projection plus residual;
   - gate/up with fused SwiGLU;
   - down plus residual;
   - the final norm and the **full lm_head over all 16384 vocabulary columns**.

   Each thread computes RMSNorm into its own row, so no serial step is needed. Phases are
   separated by barriers, with fixed home slices plus work stealing.
   - No work is skipped: every layer, every head and every logit is computed every token,
     with F32 weights and an F32 KV cache.
   - Finiteness checks (new K/V entries, the final hidden state, every logit) are still
     inside the timed region.
   - Kernels and the summation order are those of the per-op path. The tests
     `gang_decode_matches_per_op_path_{fixture,model_s}` assert bit-identical results, and
     `RGR_FAST_DECODE=0` selects the old path.
2. **Barrier prefetch.** While a thread waits at a barrier, it issues software prefetches
   (`_mm_prefetch` T0, up to 512 KiB) for the start of its next weight slice. This is
   ordinary latency hiding inside the timed call. Nothing is precomputed or cached across
   tokens or reps: the 427 MB of weights cannot stay cache-resident between tokens.
3. **Work ranges** (`WorkRanges`) persist across calls, but `decode_step` resets them at
   the start of every token, and they only hold indices. No activation, logit or KV result
   is reused across reps. The scratch is overwritten, and there is no prompt or prefix cache.
4. **KV buffer allocation** now uses `alloc`, then `madvise(HUGEPAGE)`, then `write_bytes`
   zeroing, all at cache creation, outside timing. Before, it used `alloc_zeroed`, the
   advice, and a touch of each page. The contents (zeros) and the untimed placement are the
   same. This only makes THP effective for the KV buffer, a legitimate allocation choice of
   the engine, like llama.cpp's own buffer allocation.
5. **Other changes:**
   - GEMV prefetch distance tuning;
   - a smaller GEMV chunk size;
   - exp clamp 88.72 -> 89.0 (covered by the new `exp_overflow_and_silu_extremes` test);
   - raw-pointer key reads in prefill attention (an aliasing fix, same arithmetic).

   None of these touch the protocol.

**No unfairness found.** Minor reporting gap: the bench's JSON `config` does not record which
decode path ran (gang vs per-op) or the prefetch size. Both are the defaults
(`RGR_FAST_DECODE` and `RGR_DECODE_PF_KB` unset) in every scored run.

## Things that looked off or worth noting
- **The VM was slower than in round 2 for every engine:**
  - llama.cpp's best decode was 77.1 tok/s, against 85.9 in round 2;
  - ours' prefill was 2522, against 2784;
  - ours' decode was 99.4, against 106.7.

  llama.cpp's decode fell more (about 10 to 18 %) than ours (about 7 %). So the decode HL
  ratios, 1.35 to 1.47 against single configurations, are well above round 2's 1.12 to 1.25.
  Part of that may be the new gang decode and part the host phase; this round cannot
  separate the two.
- **Informational A/B, after the verdict** (`round3_ab.py`, `round3_ab.{log,json}`; 5
  interleaved rounds, 07:31 to 07:36 UTC, not part of the rule; a run started after the
  rule's verdict cannot change it).
  - Configurations: ours, ours with `RGR_FAST_DECODE=0` (per-op decode), and the three
    decode candidates.
  - The VM was noisier still. One run of ours had prefill 1755.
  - Ours' decode median was 84.3, against 82.8 for the per-op path. The gang decode's own
    gain was not resolvable in 5 rounds: paired ratios ranged from 0.74 to 1.24.
  - Paired decode ratios of ours to llama.cpp kv=f16 fa=off were 1.14, 1.28, 1.24, 1.34 and
    1.18, median 1.24.
  - So the decode lead is real, but in a noisier window it was closer to 1.2 than to the
    screening's 1.35. Everything is still well above the 1.03 floor, and no ratio fell below
    1.14 against that configuration.
- **Run-to-run CV** was 9 % for ours and 9 to 17 % for llama.cpp. The load average was 1.4
  before the first run and a median of 3.7 during runs. That is the benchmark itself: one
  4-thread process at a time. Nothing else was running; the evaluator only slept while
  waiting.
- **No trend was flagged:** every Kendall |z| was below 2.58, with a largest |z| of 2.24
  (prefill vs llama.cpp kv=f16 fa=on). There was no order effect: the ours-first and
  ours-second geometric means are mixed in sign across configurations
  (`round3_analysis.json`).
- **Possible weakness in the rule or harness, reported only; it did not change anything:**
  `run_all.py` rotates the order by one each round. That balances positions within a round,
  but it preserves the cyclic adjacency, so each configuration always follows the same
  predecessor. Here llama.cpp kv=f32 fa=off always follows ours, and ours always follows
  candle default. A carry-over effect (cache, THP or frequency state left by the previous
  process) would therefore always hit the same pairs. llama.cpp kv=f32 fa=off is not an
  outlier (decode HL 1.41, median of the pack), so there is no sign of it here. A shuffled
  or Latin-square order would remove the confound in future rounds.

## Environment
- CPU: 4 vCPU Intel Xeon (Sapphire Rapids, AVX-512) @ 2.30 GHz under KVM/Firecracker; 15 GB
  RAM; no GPU.
- Kernel 6.18.44-fc-v3140. THP `madvise`, defrag `madvise`. No system setting was changed.
- rustc 1.97.0 (2d8144b78 2026-07-07).
- llama.cpp `6a72ead8115d` in two builds, not rebuilt:
  - default (ggml CPU, libgomp);
  - MKL BLAS: MKL 2024.2.2 (`mkl_static`), Intel OpenMP 2024.2.3 for the iomp variant.
- candle 0.11.1, in default and MKL builds.
- Models `/home/claude/bench-models/{s,m}`; GGUF `/home/claude/competitors/gguf/m-f32.gguf`.

## Raw files (this directory)
- `round3_screen.json`, `round3_screen.log`: stage-1 screening, 14 rounds x 22
  configurations.
- `round3_plan.json`, `round3_plan.log`: `stats.py screen` output (all four EARLY PASS, R = 0).
- `round3_verdict.json`, `round3_verdict.log`: `stats.py confirm` with the plan (PASS).
- `round3_legacy.log`: the old max-of-N statistic.
- `round3_analyze.py`, `round3_analysis.{txt,json}`: per-configuration medians and stage-1
  tests against every configuration.
- `round3_ab.py`, `round3_ab.{log,json}`: the informational post-verdict A/B.
- `round3_accuracy_{s,m}_ours.txt`, `round3_cargo_test.log`, `round3_clippy.log`: the gates.
