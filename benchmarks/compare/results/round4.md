# Round 4 evaluation: runtime-fast vs llama.cpp and candle (CPU, F32, model m)

Evaluator: independent; wrote none of the code and did not start the main runs. This is an audit
of the raw files. Date 2026-12-22, screening 04:03 to 05:18 UTC. Runtime under test: branch
`feat/fast-cpu-decoder`, commit `720f398` (runtime sources unchanged since `ab2ae5c`). The binary
(`r4-final`, sha256 `40b54e92...5dda16`) is reproducible: the evaluator's own clean build of
`720f398` has the same hash. Decision rule: `STATS.md` / `stats.py`, unchanged since `9793339`.

## Verdict: **PASS**

All four hypotheses are decided at **stage 1 (EARLY PASS)**, each against **every** screened
configuration, so R = 0 and there was no stage 2. Rerunning `stats.py` gave the same plan and
verdict. A separate implementation (own signed-rank distribution and Walsh averages) gave the same
medians, HL ratios, bounds, p values and wins.

| hypothesis | status | configs | max p (exact, n = 14) | min wins | lowest 99.75 % HL lower bound |
|---|---|---|---|---|---|
| prefill vs llama.cpp | EARLY PASS | 19 | 6.1e-5 | 14/14 | 1.365 (llama.cpp-mkl kv=f16 fa=on nommap thp) |
| decode vs llama.cpp | EARLY PASS | 19 | 6.1e-5 | 14/14 | 1.536 (llama.cpp-mkl kv=f16 fa=on nommap thp) |
| prefill vs candle | EARLY PASS | 6 | 6.1e-5 | 14/14 | 1.790 (candle mkl pool1 thp) |
| decode vs candle | EARLY PASS | 6 | 6.1e-5 | 14/14 | 1.841 (candle mkl pool1 thp) |

**The size of the lead depends on the session.** The interrupted first screening gave a smaller
decode lead (below). A fair summary against llama.cpp's best configurations is **about 1.4x to 1.6x
in prefill and 1.4x to 1.7x in decode**, and about 2x against candle in both. The lower bounds above
cover noise inside this session, not differences between sessions.

## Ours vs each competitor's best configuration (screening medians, 14 rounds)

"Best" = highest median of per-run medians. HL, lower bound (one-sided 99.75 %, exact) and p (against
the 1.03 floor) come from paired per-round log ratios.

| metric | runtime-fast tok/s | competitor best config | its tok/s | ratio of medians | HL | lower bound | p | wins |
|---|---|---|---|---|---|---|---|---|
| prefill | **2533.5** | llama.cpp-mkl kv=f16 fa=on mkl-nodynamic (f16kv) | 1620.0 | 1.564 | 1.568 | 1.373 | 6.1e-5 | 14/14 |
| decode | **157.4** | llama.cpp-mkl kv=f16 fa=on nommap thp (f16kv) | 93.3 | 1.687 | 1.659 | 1.536 | 6.1e-5 | 14/14 |
| prefill | 2533.5 | candle mkl pool1 thp | 1229.3 | 2.061 | 2.042 | 1.790 | 6.1e-5 | 14/14 |
| decode | 157.4 | candle mkl pool1 thp | 77.7 | 2.026 | 1.999 | 1.841 | 6.1e-5 | 14/14 |

- Best f32-tier llama.cpp: llama.cpp-mkl kv=f32 fa=off nommap, 1342.7 prefill (HL 1.911) and 92.3
  decode (HL 1.692).
- Lowest HL of any pairing: prefill 1.531 (llama.cpp-mkl kv=f16 fa=on nommap), decode 1.659.
  Smallest single-round ratio: prefill 1.168, decode 1.364.
- Against the best competitor of each round, picked afterwards: median 1.403 prefill, 1.528 decode, 14/14.
- Every configuration is in `round4_analysis.txt`.

## Round 4 vs round 3 (ours against ours; not part of the rule)

| source | pairs | prefill r4/r3 | decode r4/r3 |
|---|---|---|---|
| main screening, HL [one-sided 95 % lower, upper] | 14 | 1.188 [1.089, 1.208], 11/14 | 1.188 [1.115, 1.239], 13/14 |
| dedicated A/B after the verdict, HL [same bounds] | 24 | 1.093 [1.041, 1.143], 20/24 | 1.203 [1.159, 1.244], 22/24 |
| same A/B, median [quartiles], as in `round4_ab_r3.txt` | 24 | 1.072 [1.020, 1.202] | 1.221 [1.145, 1.266] |
| aborted screening, HL | 6 | 1.048 (0.998 to 1.738) | 1.220 (1.084 to 1.445) |

- **Decode: about 1.2x.** Three sessions agree. The 28-bit weights alone gave 1.118 in the engineers'
  A/B (`docs/fast-cpu-performance-model.md`, 7.2).
- **Prefill: a small gain, about 1.05x to 1.10x. The 1.19 of the main run should not be quoted alone.**
  There r3 is one of 29 processes per round and rarely adjacent to r4; the back-to-back A/B is the
  better design and gives 1.07 to 1.09. The engineers also reported 1.01 to 1.02 (GEMM) and 1.017
  (prefill tail) from in-process A/Bs, about 1.03 together; those raw data are not in this directory,
  so they are not confirmed here. They point to the low end.

## Opt-in AMX modes (not headlines, not competitors, not the configuration under test)

| variant | prefill | vs default, HL [95 % lower] | decode vs default | status |
|---|---|---|---|---|
| `RGR_FAST_AMX=1` (6 products) | 3181.6 | 1.244 [1.173], 13/14 | 0.968, not significant | F32 accuracy, **gain not reproduced** |
| `RGR_FAST_AMX=1`, 3 products | 4911.0 | 1.931 [1.840], 14/14 | 1.018, not significant | **not F32 accuracy** |

- **6 products:** 1.24x here, but the numerics work measured 0.98x and 1.01x in two sessions of 16 pairs, and
  the aborted screening ranged from 0.77 to 1.24. The gain depends on the session, so no speedup can be claimed.
- **3 products:** passes the gate on the protocol prompt by 1.02x (4.89e-5 against 5e-5) and fails on 1 of
  12 other prompts (5.01e-5; `docs/fast-cpu-split-precision.md`, `docs/fast-cpu-numerics.md`). Its speedup
  also varies: 1.49x and 1.57x in the numerics sessions, 1.13x to 1.66x in the aborted one.

## Gates
- **Accuracy, tier f32** (tolerance 5e-5, max|err|/σ): default s 3.10e-6, m 7.21e-6; amx s 1.42e-6, m 5.91e-6;
  amx3 s 3.03e-5, m 4.89e-5. All PASS. The default is as accurate as in round 3 (m 6.80e-6).
- **Tokens:** the `round4_accuracy_*` files hold no greedy check, so it was done on the screening data: in
  **all 406 runs** (29 configurations x 14) the 32 recorded tokens equal the oracle's first 32
  (`round3_accuracy_m_ours.txt`). The other 96 decode tokens are not recorded.
- **`cargo test`:** 133 passed, 0 failed, 5 ignored. **`cargo clippy -D warnings`:** clean. (Logs read, not rerun.)

## Memory
Peak RSS on m, one rep, remeasured by the evaluator: **r4 1356 MB, r3 991 MB, llama.cpp-mkl 502 MB** (with and
without mmap). Round 4 pays 365 MB for its decode gain, because prefill keeps the F32 panels next to the 28-bit copy.
It uses **2.7x the memory of llama.cpp**, and any speed claim should say so.

## Fairness audit (`git diff e2ea692 HEAD`)
**No unfairness found.**

1. **Protocol and timer.** `bench.rs` changed only in reporting: the timed calls are the same. Prefill is one
   `forward_last_into`; decode is 128 calls plus argmax. `stats.py`, `STATS.md` and `accuracy.py` are unchanged.
2. **28-bit weights.** A storage format, not a quantization: values outside the exponent window are kept in full
   as exceptions, and a test checks the round trip bit for bit. All weights are used for every token. Columns with
   an exception differ from the F32 kernel in summation order only. It is built in `FastDecoder::new`, outside
   timing, like candle's pre-transposition and other untimed loading.
3. **Work done.** Every layer, head and all 16384 logits are computed for each token, and the finiteness checks of
   K/V, hidden state and logits are inside the timer. The last layer's q, attention output and FFN are computed only
   for the last prompt token, since nothing reads the others; the protocol asks only for that token's logits. Skipping
   the unused q is new in round 4; the rest was there in round 3.
4. **Nothing reused between reps.** `reset()` empties the cache and scratch is overwritten. There is no prompt or
   logit cache. Only weights, buffers and thread state persist, as in the competitors.
5. **AMX off by default.** The scored runs record `prefill_gemm: f32`; `run_all.py` strips `RGR_FAST_*` from the shell.
6. **Competitors got stronger, not weaker.** Four configurations were added: llama.cpp with hugepages (two) and candle
   with its own pool at 1 thread (two; now candle's best, prefill 1229 against 958). All 25 competitor
   configurations defined in `run_all.py` were run.
7. **llama.cpp binaries.** Both `rgr-bench` files are bit-identical to the evaluator's rebuild from HEAD's `bench.cpp`.
   They record commit `6a72ead8115d` (`+blas-mkl` for the MKL build), AVX-512 and 4 threads. The recorded environment
   and load mode of every run match the configuration's name.

## Things that looked off or worth noting
- **An interrupted first screening.** It started about 02:28 and stopped in round 6 when the container restarted
  (`round4_screen_aborted.log`; the last boot was 04:02). Six rounds are complete for ours, too few for a decision
  (smallest possible p 1/64). The run was then repeated with, as far as the files show, the same binary.
  - STATS.md bans repeating a confirmation for a better draw. This was a screening cut short from outside, and its
    partial result was favourable too, so the evaluator does not count it as such. It is reported as an attempt.
  - **It agrees on the direction:** ours was ahead of all 25 configurations in 6/6 rounds on both metrics.
  - **It does not agree on the size in decode:** the median lead over the closest llama.cpp configuration was 1.37
    (nommap thp bind), against 1.66 to 1.69 in the final run, and below the final run's lower bounds. Prefill was
    1.41 against 1.53 to 1.59.
  - Speeds climbed during it: ours went from 2378 to 3482 prefill and from 139 to 214 decode.
  - Its round orders are the seed-1 design applied to the same 29 configurations listed in another order. The
    original command was not kept.
- **Not comparable with round 3's absolute numbers.** The CPU now reports 2.10 GHz (2.30 in round 3) and another
  kernel build. Only paired ratios within a session mean anything.
- **Order balance.** 14 rounds of a 29-configuration Williams design (58 for full balance) balance slots and predecessors
  only on average. Ours had 10 different predecessors in 13 rounds, so round 3's fixed-neighbour confound is gone.
- **No trend flagged:** largest |z| 2.14 (prefill vs candle mkl). CV was 7.6 % for ours, 5 to 14 % for llama.cpp.
- **Scope.** One synthetic model with Gaussian weights, 128 + 128 tokens, 4 threads, one CPU type. The 28-bit format
  relies on weights using few exponents; other models may gain less, and tensors that do not fit stay F32.

## Environment
4 vCPU Intel Xeon (Sapphire Rapids, AVX-512, AMX) @ 2.10 GHz, KVM/Firecracker, 16 GB RAM, no GPU. Kernel
6.18.44-fc-v4990. THP `madvise`, defrag `madvise`. rustc 1.97.0. llama.cpp `6a72ead8115d` (default and MKL 2024.2.2
builds), candle 0.11 (default and MKL builds). Median load before a run 3.8, which is the benchmark itself.

## Raw files (this directory)
- `round4_screen.{json,log}`: screening, 14 rounds x 29 configurations. `round4_screen_aborted.log`: the interrupted one.
- `round4_plan.{json,log}`, `round4_verdict.{json,log}`: `stats.py screen` and `confirm`.
- `round4_analyze.py`, `round4_analysis.{txt,json}`: tables for every configuration.
- `round4_secondary.{py,txt,json}`: r4/r3, amx, amx3. `round4_ab_r3.{txt,json}`: the A/B after the verdict.
- `round4_accuracy_{s,m}_{ours,amx,amx3}.txt`, `round4_cargo_test.log`, `round4_clippy.log`: the gates.
