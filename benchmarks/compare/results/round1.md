# Round 1 evaluation: runtime-fast vs llama.cpp and candle (CPU, F32, model m)

Evaluator: independent, no changes to runtime code or tests. Date 2026-12-21,
03:04 to 03:28 UTC. Runtime under test: branch `feat/fast-cpu-decoder`, commit
`4ef6ea4` (clean tree; the evaluator only edited `benchmarks/compare/run_all.py`,
`benchmarks/compare/llamacpp/README.md` and this directory).

## Verdict: **FAIL**

| metric | runtime-fast | best competitor configuration (tier) | ratio | best f32-tier competitor | ratio |
|---|---|---|---|---|---|
| prefill tok/s | 1940.6 | 2064.6 llama.cpp-mkl kv=f16 fa=on (f16kv) | **0.94** | 1639.3 llama.cpp kv=f32 fa=off | 1.18 |
| decode tok/s | 99.4 | 89.9 llama.cpp kv=f16 fa=on bind (f16kv) | **1.105** | 88.1 llama.cpp kv=f32 fa=off | 1.13 |

Scores are the median over 5 interleaved rounds of each configuration's per-run median
(1 warmup + 5 reps per run). Competitors are scored at their best configuration
regardless of accuracy tier, as instructed.

Noise: run-to-run coefficient of variation of the per-run medians is 7 to 16 % on this VM
(runtime-fast: prefill 11.2 %, decode 7.3 %; llama.cpp-mkl kv=f16 fa=on: 9.7 % / 10.8 %;
llama.cpp kv=f16 fa=on bind: 8.4 % / 10.7 %); individual reps within one run spread up
to +-15 %. Paired per-round comparison (runtime-fast vs the fastest competitor run in the
same round, a max over 14 configurations, so biased toward the competitors):

| metric | ratio per round (r0..r4) | median | min | max |
|---|---|---|---|---|
| prefill | 0.862, 0.924, 1.075, 1.120, 1.035 | 1.035 | 0.862 | 1.120 |
| decode | 1.051, 1.052, 1.020, 1.137, 1.001 | 1.051 | 1.001 | 1.137 |

Criteria:
- Prefill: **not met.** runtime-fast is 6 % below the best competitor configuration
  (llama.cpp with the MKL BLAS backend, F16 KV, flash attention) and loses 2 of 5 paired
  rounds.
- Decode: ahead in all 5 rounds and by 10.5 % on the medians, but the paired margin
  (median 5 %, minimum 0.1 %) is not larger than the measured noise (about 10 % CV), so
  the win is **not established beyond noise**.
- Accuracy gate, tier f32: **met** (model s and m, logits and greedy tokens).
- `cargo test --release --workspace`: **met** (102 passed, 0 failed, 5 ignored).
- `cargo clippy --workspace --all-targets -- -D warnings`: **met** (exit 0).

## Accuracy (benchmarks/compare/accuracy.py, FP64 oracle, prompt protocol)

Last-prompt-token logits, max|err| / std(oracle). Greedy: first 32 generated tokens vs
the oracle (`--greedy 32 --generated`).

| engine / config | model s | model m | tier | greedy 32 (s, m) |
|---|---|---|---|---|
| **runtime-fast** | 2.51e-6 | 3.20e-6 | **f32 PASS** | 32/32, 32/32 |
| llama.cpp kv=f32 fa=off | 1.42e-6 | 2.40e-6 | f32 PASS | 32/32, 32/32 |
| llama.cpp-mkl kv=f32 fa=off | 2.53e-6 | 3.67e-6 | f32 PASS | 32/32, 32/32 |
| llama.cpp kv=f32 fa=on | 4.51e-4 | 6.06e-4 | f16kv (f32 FAIL) | 32/32, 32/32 |
| llama.cpp kv=f16 fa=off | 4.57e-4 | 6.44e-4 | f16kv (f32 FAIL) | 32/32, 32/32 |
| llama.cpp kv=f16 fa=on | 4.51e-4 | 6.06e-4 | f16kv (f32 FAIL) | 32/32, 32/32 |
| llama.cpp-mkl kv=f32 fa=on | 4.78e-4 | 6.30e-4 | f16kv (f32 FAIL) | 32/32, 32/32 |
| llama.cpp-mkl kv=f16 fa=off | 4.80e-4 | 6.57e-4 | f16kv (f32 FAIL) | 32/32, 32/32 |
| llama.cpp-mkl kv=f16 fa=on | 4.78e-4 | 6.30e-4 | f16kv (f32 FAIL) | 32/32, 32/32 |
| candle 0.11.1 default (gemm) | 3.26e-6 | 7.13e-6 | f32 PASS | 32/32, 32/32 |
| candle 0.11.1 mkl | 2.86e-6 | 4.96e-6 | f32 PASS | 32/32, 32/32 |

Tolerances: tier f32 5e-5 sigma (4.99e-5 on s, 5.08e-5 on m), tier f16kv 5e-3 sigma. Every
f16kv config passes at tier f16kv. Pinning, no-mmap and KMP_BLOCKTIME variants do not change
numerics (same binaries and kernels); all runs of all configurations produced the same
generated tokens (`generated_consistent: true`). Raw: `round1_accuracy_{s,m}_{f32,f16kv}.txt`
(last line JSON).

## Final measurement (run_all.py, 5 interleaved rounds, order rotated each round)

Load average 2.1 at start and 3.4 at end (the 1-minute load is dominated by the benchmark
itself: one 4-thread process at a time, nothing else running).

| configuration | tier | prefill median | prefill run medians min to max | decode median | decode min to max |
|---|---|---|---|---|---|
| llama.cpp-mkl kv=f16 fa=on | f16kv | 2064.6 | 1744 to 2170 | 86.2 | 75.9 to 99.3 |
| **runtime-fast** | f32 | **1940.6** | 1809 to 2312 | **99.4** | 90.0 to 107.8 |
| llama.cpp kv=f16 fa=on bind | f16kv | 1869.9 | 1687 to 2059 | 89.9 | 74.3 to 100.7 |
| llama.cpp kv=f16 fa=on | f16kv | 1807.1 | 1804 to 1884 | 81.8 | 75.5 to 89.1 |
| llama.cpp-mkl kv=f16 fa=on bind | f16kv | 1749.1 | 1710 to 2029 | 84.1 | 76.2 to 88.7 |
| llama.cpp kv=f32 fa=off | f32 | 1639.3 | 1530 to 1725 | 88.1 | 78.3 to 94.8 |
| llama.cpp-mkl kv=f32 fa=off nommap | f32 | 1601.9 | 1514 to 1824 | 84.0 | 74.1 to 86.0 |
| llama.cpp-mkl kv=f32 fa=off bind | f32 | 1566.1 | 1253 to 1745 | 87.3 | 78.8 to 90.8 |
| llama.cpp kv=f16 fa=off | f16kv | 1549.1 | 1417 to 1636 | 87.2 | 79.2 to 90.2 |
| llama.cpp-mkl kv=f32 fa=off | f32 | 1546.1 | 1212 to 1828 | 86.1 | 80.7 to 92.1 |
| llama.cpp kv=f32 fa=off bind | f32 | 1520.4 | 1440 to 1684 | 85.9 | 76.3 to 93.4 |
| candle mkl KMP_BLOCKTIME=0 | f32 | 996.8 | 941 to 1093 | 39.9 | 34.2 to 41.2 |
| candle mkl | f32 | 959.6 | 871 to 1474 | 65.6 | 59.3 to 73.3 |
| candle mkl no-pretranspose | f32 | 934.7 | 885 to 1384 | 66.5 | 65.3 to 68.9 |
| candle default | f32 | 647.0 | 597 to 669 | 24.2 | 22.1 to 28.2 |

Best per engine: llama.cpp 2064.6 prefill (MKL, f16kv) / 89.9 decode (f16kv, pinned);
candle 996.8 prefill (MKL, KMP_BLOCKTIME=0) / 66.5 decode (MKL). Pooled over all 25 reps,
runtime-fast is 1988 / 101.6 and llama.cpp-mkl kv=f16 fa=on 2065 / 86.2 (same conclusion).
`bind` = `OMP_PROC_BIND=close OMP_PLACES=cores`; `nommap` = `--load-mode none` (weights in an
anonymous buffer). Raw: `round1.json` (summary + every run's JSON), `round1_run_all.log`.

### Competitor tuning tried (screening, `round1_screen.json`, 2 interleaved rounds)
llama.cpp: `OMP_WAIT_POLICY=ACTIVE` (worse: 1615 / 82.9 vs 1685 / 88.3), pinning (decode
+3 %, prefill -4 %, noise), `--ubatch 128` (noise), no-mmap (noise), KV f16/f32 x FA on/off
(FA on + F16 KV is the only knob that helps prefill: +10 to 15 %, tier f16kv only); MKL BLAS
backend: prefill noise-level for kv=f32 fa=off, best overall with F16 KV + FA. Transparent
huge pages `always` (temporarily set system-wide, restored to `madvise`; `round1_thp_always.json`,
3 rounds): llama.cpp-mkl kv=f16 fa=on nommap 2006 / 87.7 vs 1884 / 84.5 mmap, within noise.
candle MKL: `KMP_BLOCKTIME=0` slightly faster prefill but decode collapses (40 vs 66);
`--no-pretranspose` and `--kv cat` noise-level or worse; candle default (gemm crate) far behind.

## Protocol audit (bench.rs, llamacpp/bench.cpp, candle/src/main.rs)

All three: prompt `token[i] = (i*7+1) % vocab`, positions 0..127, one prefill call with
logits for the last token only, 128 single-token greedy decode calls fed back at
positions 128..255, argmax ties to the lowest index, 1 untimed warmup + 5 timed reps,
4 threads, model loading excluded, wall clock. Same first 32 tokens in every engine.

No discrepancy that favours runtime-fast was found. Details:
- runtime-fast: fresh `new_kv_cache()` per rep, created before the timer (zeroed, lazily
  committed, so its page faults land inside the timed region: a small handicap); no state
  survives between reps besides weights and the activation scratch (which is overwritten);
  decode time covers all 128 forward calls plus argmax; prefill excludes the argmax (as
  llama.cpp does). It computes every layer for all 128 prompt tokens (no last-layer
  pruning), whereas llama.cpp prunes the last layer to the output token (`inp_out_ids`):
  a legitimate llama.cpp advantage of about 12 % of prefill FLOPs. Finiteness checks run
  inside the timed region (cost to ours). Weights are packed into `MADV_HUGEPAGE` buffers
  (implementation choice; llama.cpp's equivalent knob was tried, see above).
- llama.cpp: `llama_memory_clear` (untimed) per rep; `n_ctx = 256` (prompt + gen); without
  FA it attends over all 256 padded cells every step (tiny handicap); prefill time includes
  the synchronizing logits readout; decode includes readout + argmax.
- candle: new `KvCache` per rep (lazy allocation inside the timed region); prefill time
  includes the argmax/host copy and the host-built causal mask (both negligible); decode
  copies the narrowed K/V view to contiguous each step (candle's own cost; the `--kv cat`
  alternative was slower).
- Minor bookkeeping: candle's `generated` list starts with the prefill argmax like the
  others, so the 32-token comparison is aligned.

## Where runtime-fast loses time (`--breakdown`, two runs, profiling on)

```
profile prefill (per call): total 68.459 ms | gemm 59.880 (87.5%) | attention 3.967 (5.8%) | lm_head 1.602 (2.3%) | other 3.010 (4.4%)
profile decode (per token): total 10.867 ms | gemm 8.795 (80.9%) | attention 0.468 (4.3%) | lm_head 1.534 (14.1%) | other 0.071 (0.6%)
gemm-only: prefill 53.91 ms (427 GFLOP/s), decode 8.042 ms/token (53.1 GB/s weights)
profile prefill (per call): total 71.458 ms | gemm 62.233 (87.1%) | attention 4.464 (6.2%) | lm_head 1.760 (2.5%) | other 3.001 (4.2%)
profile decode (per token): total 12.402 ms | gemm 10.019 (80.8%) | attention 0.533 (4.3%) | lm_head 1.775 (14.3%) | other 0.074 (0.6%)
gemm-only: prefill 52.96 ms (435 GFLOP/s), decode 9.633 ms/token (44.3 GB/s weights)
```

Most promising gaps, in order:
1. **Prefill GEMM efficiency.** 60 ms of a 68 ms prefill is GEMM; in isolation the GEMMs
   run at about 430 GFLOP/s, 57 % of the measured 4-core FMA peak (764 GFLOP/s).
   `docs/fast-cpu-performance-model.md` targets 600 to 650 GFLOP/s, which would cut about
   15 to 20 ms (prefill toward 2600 tok/s). Also: in-model GEMM time (60 ms) is 11 % above
   the isolated time (54 ms), which points at cold activations or dispatch between GEMMs.
2. **Last-layer pruning in prefill** (llama.cpp has it): 11.9 % of prefill FLOPs, about
   7 ms. Bit-identical for the last token.
3. **Prefill attention + elementwise**: 4.0 ms + 3.0 ms for 0.24 GFLOP of attention and a
   few MB of elementwise traffic; the performance model budgets about 1.5 ms in total.
4. **Decode**: about 39 to 42 GB/s effective, i.e. 85 to 90 % of measured DRAM read
   bandwidth, so headroom is small (model ceiling about 103 to 110 tok/s at 45 to 48 GB/s).
   lm_head is 14 % of a token at about 44 GB/s. Remaining levers from the performance
   model: per-thread fused QKV + RoPE + attention regions (fewer barriers), barrier-slack
   prefetch of the next region's weights, fused lm_head argmax. To clear the noise bar,
   decode needs roughly another +10 % or a measurement with much lower variance (more
   rounds).

Required to PASS next round: prefill above about 2400 tok/s (beats 2065 by more than the
~10 % noise) and a decode margin that holds in every paired round by more than the noise.

## Environment

- CPU: 4 vCPU "Intel(R) Xeon(R) Processor @ 2.30GHz" under KVM/Firecracker (Sapphire
  Rapids flags: AVX-512, AVX512-BF16/FP16, AMX), 1 thread per core, L2 2 MiB per core,
  15 GB RAM, no swap, THP `madvise` (temporarily `always` only for the THP screen).
- Kernel 6.18.44-fc-v3140; rustc 1.97.0 (2d8144b78 2026-07-07), cargo 1.97.0;
  gcc 13.3.0; cmake 3.28.3.
- runtime-fast: commit 4ef6ea4, `cargo build --release -p runtime-fast --example bench`
  (runtime AVX-512 dispatch, `ops: avx512`), F32 weights, F32 KV.
- llama.cpp: commit 6a72ead8115d (2026-12-20), Release, `GGML_NATIVE=ON GGML_OPENMP=ON`
  (llamafile sgemm on); second build `build-mkl` with `GGML_BLAS=ON`, Intel MKL 2024.2.2
  static (`mkl_gf_lp64 + mkl_gnu_thread + mkl_core`, libgomp), commands in
  `benchmarks/compare/llamacpp/README.md`. GGUF `/home/claude/competitors/gguf/m-f32.gguf`.
- candle 0.11.1 (candle-core / candle-nn), default gemm backend and MKL 2024.2 static
  (`intel-mkl-src` `mkl-static-lp64-iomp`), `target-cpu=native`, fat LTO.
- Models: `/home/claude/bench-models/m` (sha256 4d1107c4...), `/home/claude/bench-models/s`
  (sha256 ce78e9d0...).
