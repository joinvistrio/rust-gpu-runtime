# Round 2 evaluation: runtime-fast vs llama.cpp and candle (CPU, F32, model m)

Evaluator: independent, no changes to runtime code or tests. Date 2026-12-21, 04:20 to
05:13 UTC. Runtime under test: branch `feat/fast-cpu-decoder`, commit `fe496e7` (bench
binary built 04:20:52, unchanged through all measurements). The evaluator edited only
`benchmarks/compare/run_all.py`, `benchmarks/compare/llamacpp/README.md` and this
directory. (`docs/fast-cpu-numerics.md` shows an uncommitted edit made at 04:32 by another
process; it is documentation, not runtime code, and does not affect anything measured.)

## Verdict: **FAIL** (prefill passes clearly; decode is ahead but not beyond the noise)

| metric | runtime-fast | best competitor config (tier) | ratio | best f32-tier competitor | ratio |
|---|---|---|---|---|---|
| prefill tok/s | **2784.4** | 1919.0 llama.cpp-mkl kv=f16 fa=on (f16kv) | **1.451** | 1792.0 llama.cpp-mkl kv=f32 fa=off nommap | 1.554 |
| decode tok/s | **106.7** | 85.9 llama.cpp kv=f32 fa=off (f32) | **1.242** | 85.9 llama.cpp kv=f32 fa=off | 1.242 |

Scores: main run (`round2.json`), 7 interleaved rounds, order rotated each round, median of
each configuration's per-run medians (1 warmup + 5 reps per run).

Same-round paired ratios, runtime-fast / the fastest competitor run in that round (a max
over 14 configurations in the main run and 6 in the confirmation run, so biased toward the
competitors):

| metric | run | ratio per round | median | min | ahead | sd of ratios |
|---|---|---|---|---|---|---|
| prefill | main (7) | 1.267 1.338 1.401 1.289 1.268 1.517 1.478 | 1.338 | 1.267 | 7/7 | 0.10 |
| prefill | confirm (10) | 1.495 1.283 1.346 1.258 1.235 1.398 1.420 1.216 1.238 1.301 | 1.292 | 1.216 | 10/10 | 0.09 |
| prefill | pooled (17) | | **1.301** | 1.216 | **17/17** | 0.10 |
| decode | main (7) | 1.189 1.093 1.253 1.160 1.033 0.994 1.120 | 1.120 | 0.994 | 6/7 | 0.09 |
| decode | confirm (10) | 1.159 0.995 0.953 1.256 1.021 1.226 1.125 0.983 0.917 1.042 | 1.032 | 0.917 | 6/10 | 0.12 |
| decode | pooled (17) | | **1.093** | 0.917 | **12/17** | 0.107 |

Noise: run-to-run CV of per-run medians is 4 to 17 % (runtime-fast main run: prefill 5.9 %,
decode 8.0 %; confirmation run: 8.5 % / 11.3 %); the paired ratios themselves have a
standard deviation of about 10 %.

Criteria:
- Prefill: **met.** Ahead in all 17 paired rounds, the smallest ratio is 1.216, and the median
  margin (30 to 34 %) is about three times the spread. It also holds without last-layer
  pruning (below).
- Decode: **not met.** Ahead of the best competitor run in 12 of 17 rounds. The pooled median
  margin (9.3 %) is smaller than the spread of the paired ratios (10.7 %) and than ours'
  run-to-run CV (8 to 11 %). The main run alone would pass (12.0 % against a 9.0 % spread),
  but the confirmation run (3.2 % against an 11.7 % spread) does not. So the decode win is not
  established beyond noise. Against any one fixed configuration it is clear: ahead in 15 or
  16 of 17 rounds, with a median ratio of 1.12 (llama.cpp kv=f32 fa=off) to 1.25. It falls
  short only against the per-round best of several configurations.
- Accuracy, tier f32: **met** (model s and m, logits and 32 greedy tokens).
- `cargo test --release --workspace`: **met** (113 passed, 0 failed, 5 ignored).
- `cargo clippy --workspace --all-targets -- -D warnings`: **met** (exit 0, run from a clean
  target directory so no cached result).

Paired ratios against the best f32-tier competitor run in the same round: prefill pooled
median about 1.52 (main 1.508, confirm 1.525, 17/17 ahead); decode is the same as above,
because the best decode competitor is f32-tier.

## Accuracy (benchmarks/compare/accuracy.py, FP64 oracle)

| engine | model s max\|err\|/σ | model m max\|err\|/σ | tier | greedy 32 (s, m) |
|---|---|---|---|---|
| runtime-fast fe496e7 | 2.93e-6 | 6.80e-6 | **f32 PASS** (tol 5e-5) | 32/32, 32/32 |
| runtime-fast 4ef6ea4 (round 1) | 2.51e-6 | 3.20e-6 | f32 PASS | 32/32, 32/32 |

The error on m doubled with the 12x32 kernel and pruning, but it is still 7.5x inside the
f32 tolerance and inside the range measured for correct F32 engines (up to 7.1e-6). The
dumped logits come from the warmup run (fresh cache, pruning on). Every timed rep, all on
the reused cache, must generate the same 129 tokens as the warmup (the bench asserts this),
and every run of every configuration produced the same tokens. Competitors' accuracy is
unchanged from round 1: no competitor was rebuilt, and the new variants only change the
environment. Raw: `round2_accuracy_{s,m}_ours.txt`.

## Fairness audit of the round-2 changes

1. **KV cache reuse across timed reps** (`examples/bench.rs`). The warmup uses a fresh cache.
   The timed reps share one cache, created and pre-faulted before the first rep, untimed,
   and emptied with `reset()` before each rep (`len = 0`, `next_position = 0`, no zeroing).
   - llama.cpp (`llamacpp/bench.cpp`) does the same. It keeps one context, so one KV buffer,
     for the warmup and all reps, and calls `llama_memory_clear(mem, false)` before each rep.
     That resets cell metadata only, without zeroing the data. Its buffer is also allocated
     and committed before timing, at context creation and by the warmup.
   - candle builds a new `KvCache` per rep. It allocates lazily inside the timed region, which
     is candle's harness choice and a small handicap for candle. It is irrelevant to the
     verdict: candle is at 40 to 55 % of llama.cpp.
   - Stale slots: the tests `reset_reuses_cache` and `results_do_not_depend_on_call_history`
     show that a reset cache produces bit-identical contents to a fresh one.
   - Measured A/B (`round2_decode_confirm.json`): "runtime-fast fresh-cache reps=1" runs
     warmup 1 + 1 timed rep, so the timed rep uses a never-used cache. It scored 2191 / 80.1
     against 2146 / 82.2 for the reuse configuration in the same 10 rounds, i.e. no
     measurable advantage from reuse.
   - Verdict: fair and equivalent to llama.cpp.
2. **Last-layer pruning** (`decoder.rs`, `forward_last_*` only). In the last layer, K/V are
   computed and stored for every prompt token. Only the last token goes through q-attention,
   o_proj, the residual and the FFN.
   - The protocol asks for logits of the last prompt token only, so pruning is
     output-equivalent. The cache is bit-identical (`pruned_prefill_matches_unpruned_*`
     tests, `same_contents`), and decode after a pruned prefill matches.
   - It prunes slightly more than llama.cpp, whose `inp_out_ids` prunes after attention and
     o_proj. That is legitimate: no protocol output depends on the skipped work.
   - A/B with `RGR_FAST_PRUNE=0` in the same 7 rounds: 2591.8 / 104.5 against 2784.4 / 106.7.
     Pruning gives +7.4 % prefill and nothing on decode.
   - Scored without pruning, ours still beats the best competitor on prefill: paired median
     1.272, 7/7 ahead, minimum 1.004.
3. **Timing boundaries.** These are unchanged from round 1:
   - prefill = one `forward_last_into` call (argmax excluded, as in llama.cpp);
   - decode = 128 forward calls plus argmax.
   Cache creation was already untimed. The only change is that its page faults now land at
   creation rather than in the first forward call, which equals llama.cpp's pre-committed
   buffer. No result is cached across reps: the scratch is overwritten, there is no prompt
   or prefix cache, and every rep runs the full prefill and decode. Finiteness checks still
   run inside the timed region.
4. Nothing the protocol requires is skipped. Logits for the last prompt token and greedy
   decode of 128 tokens are all computed, in F32, with an F32 KV cache.

No unfairness found. Ours is scored as shipped (pruning on, reuse on); both A/B variants
are reported above.

## Final measurement (run_all.py)

Main run `round2.json` (7 rounds, 16 configurations). The 1-minute load average was 0.9
before the first run and about 4.0 during runs, which is the benchmark itself: one 4-thread
process at a time, nothing else running.

| configuration | tier | prefill median | run medians min to max (CV) | decode median | min to max (CV) |
|---|---|---|---|---|---|
| **runtime-fast** | f32 | **2784.4** | 2496 to 2949 (5.9 %) | **106.7** | 92.0 to 116.7 (8.0 %) |
| runtime-fast prune=0 | f32 | 2591.8 | 2213 to 2931 (8.8 %) | 104.5 | 94.5 to 113.2 (6.8 %) |
| llama.cpp-mkl kv=f16 fa=on | f16kv | 1919.0 | 1647 to 2204 (8.0 %) | 85.2 | 74.4 to 91.3 (7.4 %) |
| llama.cpp-mkl kv=f16 fa=on bind | f16kv | 1910.8 | 1387 to 2128 (11.8 %) | 84.3 | 77.4 to 87.1 (3.6 %) |
| llama.cpp kv=f16 fa=on bind | f16kv | 1848.8 | 1337 to 1895 (10.3 %) | 85.4 | 67.4 to 87.9 (8.7 %) |
| llama.cpp kv=f16 fa=on | f16kv | 1811.0 | 1589 to 1839 (4.7 %) | 84.2 | 70.9 to 91.1 (7.8 %) |
| llama.cpp-mkl kv=f16 fa=on nommap | f16kv | 1792.1 | 1543 to 2014 (8.2 %) | 79.4 | 74.0 to 85.2 (4.3 %) |
| llama.cpp-mkl kv=f32 fa=off nommap | f32 | 1792.0 | 1238 to 1919 (12.3 %) | 84.1 | 71.2 to 94.5 (8.4 %) |
| llama.cpp-mkl kv=f16 fa=on active bind | f16kv | 1729.8 | 1317 to 2166 (16.6 %) | 80.3 | 66.6 to 90.1 (8.9 %) |
| llama.cpp-mkl kv=f32 fa=off bind | f32 | 1717.2 | 1178 to 1872 (14.6 %) | 83.8 | 70.8 to 97.6 (10.3 %) |
| llama.cpp-mkl kv=f16 fa=on active | f16kv | 1687.6 | 1277 to 2059 (14.8 %) | 76.7 | 73.0 to 88.2 (7.8 %) |
| llama.cpp-mkl kv=f32 fa=off active | f32 | 1670.3 | 1150 to 1831 (12.7 %) | 82.9 | 77.9 to 92.8 (6.5 %) |
| llama.cpp kv=f32 fa=off | f32 | 1664.1 | 1517 to 1728 (4.8 %) | **85.9** | 76.6 to 97.1 (8.0 %) |
| llama.cpp-mkl kv=f32 fa=off | f32 | 1598.7 | 1354 to 1956 (10.1 %) | 85.0 | 77.7 to 97.7 (7.4 %) |
| llama.cpp kv=f32 fa=off bind | f32 | 1575.8 | 1484 to 1668 (4.0 %) | 85.4 | 77.0 to 92.8 (6.7 %) |
| llama.cpp kv=f16 fa=off | f16kv | 1544.2 | 1471 to 1622 (3.3 %) | 80.6 | 76.5 to 87.1 (4.5 %) |

Decode confirmation run `round2_decode_confirm.json`: 10 rounds of ours, ours with a fresh
cache, and the 6 best decode competitors. The VM was about 20 % slower for every engine
during this run, a host effect with nothing else running in the guest:

| configuration | tier | prefill | decode (min to max, CV) |
|---|---|---|---|
| runtime-fast fresh-cache reps=1 | f32 | 2191.3 | 80.1 (71.7 to 90.0, 7.1 %) |
| runtime-fast | f32 | 2146.4 | 82.2 (69.1 to 94.7, 11.3 %) |
| llama.cpp kv=f16 fa=on bind | f16kv | 1582.9 | 70.3 (56.6 to 81.3, 11.2 %) |
| llama.cpp kv=f16 fa=on | f16kv | 1561.7 | 69.1 (62.2 to 80.7, 7.4 %) |
| llama.cpp-mkl kv=f16 fa=on | f16kv | 1535.8 | 69.1 (53.1 to 81.7, 11.7 %) |
| llama.cpp-mkl kv=f32 fa=off | f32 | 1303.0 | 70.9 (67.3 to 78.5, 5.5 %) |
| llama.cpp kv=f32 fa=off bind | f32 | 1278.6 | 67.2 (56.9 to 86.8, 11.3 %) |
| llama.cpp kv=f32 fa=off | f32 | 1229.1 | 67.8 (59.9 to 82.5, 10.2 %) |

Pooled over both runs (17 rounds), ours / each single configuration in the same round,
decode: llama.cpp kv=f32 fa=off median 1.120, 16/17 ahead; llama.cpp-mkl kv=f32 fa=off
1.156, 15/17; llama.cpp-mkl kv=f16 fa=on 1.220, 16/17; llama.cpp kv=f16 fa=on bind 1.215,
16/17; llama.cpp kv=f16 fa=on 1.224, 16/17; llama.cpp kv=f32 fa=off bind 1.248, 15/17.

Dropped as hopeless: candle, which was more than 25 % behind the best competitor on both
metrics in round 1. In the round-2 screen, candle mkl no-pretranspose scored 836 / 54.4.

## Competitor tuning tried this round (screen, `round2_screen.json`, 2 rounds)
On top of round 1's knobs (pinning, `--ubatch`, no-mmap, KV dtype x FA, MKL BLAS backend,
THP):
- `OMP_WAIT_POLICY=ACTIVE` on the MKL build, with and without pinning;
- `MKL_DYNAMIC=FALSE MKL_NUM_THREADS=4`;
- Intel OpenMP instead of libgomp for both ggml and MKL (`LD_PRELOAD=libiomp5.so`, which
  provides the GOMP entry points, the runtime equivalent of the `mkl_intel_thread` layer;
  KMP_BLOCKTIME 200 also tried by hand);
- no-mmap with F16 KV + FA.

None beat plain llama.cpp-mkl kv=f16 fa=on or its pinned variant by more than the noise.
ACTIVE, ACTIVE+bind and nommap stayed in the final run; iomp (1730 / 77.0) and
mkl-nodynamic (1669 / 77.1) were dropped. `--ubatch` cannot matter for a 128-token prompt
that fits one ubatch (round 1: noise). AMX in ggml covers only quantized types. MKL's BF16
compute modes are not F32 compute, so they are excluded by the protocol.

## Where runtime-fast spends time (`--breakdown`, 2 runs, profiling on; `round2_breakdown.txt`)

```
run 1 (2190 / 78.2 tok/s, slow VM phase)
profile prefill (per call): total 61.897 ms | gemm 56.065 (90.6%) | attention 2.990 (4.8%) | lm_head 1.881 (3.0%) | norm 0.865 (1.4%) | other 0.097
profile decode (per token): total 13.110 ms | gemm 10.722 (81.8%) | attention 0.448 (3.4%) | lm_head 1.887 (14.4%) | norm 0.024 | other 0.029
gemm-only: prefill 43.80 ms (525 GFLOP/s), decode 9.058 ms/token (47.1 GB/s weights)
run 2 (2408 / 98.9 tok/s)
profile prefill (per call): total 52.950 ms | gemm 48.152 (90.9%) | attention 2.329 (4.4%) | lm_head 1.569 (3.0%) | norm 0.828 (1.6%) | other 0.072
profile decode (per token): total 10.203 ms | gemm 8.335 (81.7%) | attention 0.366 (3.6%) | lm_head 1.461 (14.3%) | norm 0.022 | other 0.020
gemm-only: prefill 42.21 ms (545 GFLOP/s), decode 8.580 ms/token (49.7 GB/s weights)
```

Remaining gap, decode only:
- Ours needs a decode margin over the per-round best competitor clearly larger than about
  11 %, the paired-ratio spread. Today the pooled median margin is 9.3 %.
- A token streams 427 MB of F32 weights. At 106.7 tok/s that is about 45.5 GB/s, roughly 92
  to 97 % of the 47 to 50 GB/s that isolated GEMV reaches on this VM. llama.cpp's 86 tok/s is
  about 37 GB/s.
- The bandwidth ceiling (about 115 tok/s) leaves at most about 8 % on the table. That alone
  would barely clear the bar, so expect to need both:
  - squeeze the last few %: lm_head is 14 % of a token; there is barrier slack between the
    per-layer GEMVs (in-model GEMM 8.3 to 10.7 ms vs 8.6 to 9.1 ms isolated, including
    lm_head); prefetch the next region's weights during barriers;
  - lower measurement variance: more rounds, or a quieter host. Variance, not the median, is
    what blocks the decode PASS.
- Prefill is no longer the bottleneck: 91 % GEMM at 525 to 545 GFLOP/s in isolation, up from
  430. In-model GEMM (48 to 56 ms) is still 10 to 25 % above isolated (42 to 44 ms).

## Environment
Same as round 1:
- 4 vCPU Sapphire Rapids under KVM/Firecracker, 15 GB RAM, THP `madvise`; no system
  setting was changed this round;
- rustc 1.97.0; llama.cpp 6a72ead8115d (default and MKL builds, not rebuilt);
- models `/home/claude/bench-models/{s,m}`, GGUF `/home/claude/competitors/gguf/m-f32.gguf`.

## Raw files
- `round2.json`, `round2_run_all.log`: main run.
- `round2_decode_confirm.json`, `round2_decode_confirm.log`: confirmation run.
- `round2_screen.json`, `round2_screen.log`: screening.
- `round2_analysis.{txt,json}`, `round2_decode_confirm_analysis.{txt,json}`: per-configuration
  scores and paired ratios, from `round2_analyze.py`.
- `round2_accuracy_*`, `round2_breakdown*`: accuracy gate and breakdown outputs.
