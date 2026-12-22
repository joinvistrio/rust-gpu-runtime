# Fast CPU decoder: performance model for benchmark model `m`

Scope: CPU F32 inference of the `tiny_decoder` model `m` from `tools/bench_model.py`
(vocab 16384, hidden 1024, intermediate 2816, 7 layers, 16 heads, head_dim 64)
under `benchmarks/compare/PROTOCOL.md` (prefill 128 tokens, then 128 greedy decode
steps, 4 threads). The document gives machine measurements, exact work counts,
roofline bounds, and ranked recommendations for `crates/runtime-fast`.

Sections 1 to 6 describe the VM of rounds 1 to 3. **Round 4 ran on a different VM with
other limits: section 7; do not compare absolute numbers across the two.**

Scratch code and raw logs: `/home/claude/perfmodel/` (`bw.c`, `fma.c`, `gemm.c`,
`barrier.c`, `lat.c`, `model.py`, `sweep.log`). `python3 model.py` regenerates
every count in sections 2 and 3.

## 1. Machine measurements

4 vCPU Xeon under KVM ("@ 2.30GHz" nominal; KVM reports family 6 model 167, but the
flags AMX, AVX512-FP16 and AVX512-BF16 identify Sapphire Rapids; the 504 MiB L3 it reports is not credible), AVX-512 with 2 x 512-bit FMA ports per core, L1d 48 KiB, L2 2 MiB per core,
15 GB RAM, 1 NUMA node. THP is `madvise` (huge pages only on `MADV_HUGEPAGE`;
verified that a madvised buffer gets AnonHugePages).

**The CPU was heavily shared during these measurements** (load average 4 to 17 from
other agents compiling llama.cpp and candle and running benchmarks). Every probe was
repeated; we report the max (best estimate of the uncontended machine) and the spread.
Two short quiet windows were caught (02:07 to 02:12); the 8-minute sweep in
`sweep.log` ran at load 6 to 17 and shows what contended runs look like.

| Quantity | Best (max) | Spread / notes |
|---|---|---|
| FMA F32, 1 core (16 independent zmm chains) | **224 GFLOP/s** | 196 to 224 quiet; 118 to 220 contended. 224/64 FLOP/cycle = 3.5 GHz turbo |
| FMA F32, 4 cores | **764 GFLOP/s** | 751 to 764 quiet (= 2.95 to 3.0 GHz all-core AVX-512, about 190 per core); 144 to 296 contended |
| DRAM read, 1 core, 1 GiB buffer | 13.9 GB/s | 8.4 to 13.9; with software prefetch 4 KiB ahead: 14.3 to 15.0 (+10 to 20%) |
| DRAM read, 2 cores | 25.3 GB/s | 15 to 25 |
| DRAM read, 4 cores | **44.8 GB/s**, 48.4 with SW prefetch | quiet window 2: 35 to 48 (mean 41 to 43); quiet window 1 (just after boot): 22 to 30; contended: 8 to 16 |
| Read, 4 cores, 16 to 64 MiB total (beyond L2) | 97 to 100 GB/s | 78 to 100 quiet; 20 to 36 contended. There is a sizeable shared L3 behind the 8 MiB of L2 |
| Read, 1 core, 1 MiB (L2) | 174 GB/s | 120 to 174 |
| Read, 4 cores, 8 MiB total (2 MiB per core, L2 edge) | 197 GB/s | 96 to 197 |
| Load-to-use latency (pointer chase) | L1 1.33 ns, L2 4.9 to 5.5 ns (<= 1 MiB), 7.6 ns at 1.5 MiB, about 36 ns at 4 MiB, 185 to 213 ns at >= 16 MiB (4 KiB pages, includes TLB misses) | single run, pinned to cpu 2 |
| 4-thread spin barrier (one parallel region) | **2.0 to 2.3 us** | 10 to 650 us during contention bursts; futex (pthread) barrier 95 to 233 us contended |

Takeaways:
- Machine balance (quiet): 764 GFLOP/s / 45 GB/s = **17 FLOP per DRAM byte**.
- A single core gets only about 1/3 of DRAM bandwidth (concurrency-limited); 2 cores
  get about half. **Decode must stream with all 4 cores**, and software prefetch
  helps per-core streams.
- Contention cuts bandwidth by 3 to 5x and turns a 2 us barrier into tens or hundreds
  of microseconds. Benchmarks taken in this state (the current competitor JSONs:
  llama.cpp 273 / 17 tok/s, candle 122 / 21 and 230 / 11 tok/s) are about 10x below
  the roofline and mostly measure the scheduler. Compare engines **interleaved, in
  the same time window**, and design for robustness to being descheduled (section 4.4).

## 2. Exact work counts (model m)

Notation: T = 128 prompt tokens, h = 1024, I = 2816, V = 16384, 7 layers, 16 heads x 64.

Weights:
- Per layer matmul weights: 4h^2 + 3hI = 12,845,056 elements = 49.0 MiB.
- 7 layers: 89.92 M elements = 359.7 MB. lm_head: 67.1 MB. Embedding: 67.1 MB, but only
  one 4 KiB row per token is read. Total artifact 123.5 M params = 493.9 MB.
- **Streamed per decode token: 426.8 MB** (layers + lm_head) + 4 KiB embedding row.

### Prefill (128 tokens, one call)

| Item | FLOPs |
|---|---|
| GEMMs per layer, 2T(4h^2+3hI) | 3.288 G |
| Attention per layer, causal (QK^T + PV, only j <= i) | 33.8 M (67.1 M if the mask is applied to a full 128x128 product) |
| lm_head, last token only | 33.5 M |
| **Total, all layers computed for all tokens** | **23.29 G** |
| **Total with last-layer pruning** (layer 6 computes K,V for all tokens, but Q, attention, o_proj and FFN only for the last token) | **20.53 G (-11.9%)** |

Of the pruned total, 20.27 GFLOP are M = 128 GEMMs (compute-bound, 64 FLOP per weight byte,
3.8x above machine balance). The rest of the last layer plus lm_head is a
bandwidth-bound tail: 110 MB of weights used by a single token.
Activation working sets are small: T x h = 512 KiB, T x I = 1.4 MiB (both fit one
core's 2 MiB L2). KV written per layer: 1 MiB (F32).

### Decode (128 steps at positions 128..255; step at position p attends Lk = p + 1 keys)

Sum of Lk over the 128 steps = 24,640 (mean 192.5). KV bytes read per key per layer
= 2 x h x bytes.

| | KV read total | Weight read total | Total | Mean per token | KV share |
|---|---|---|---|---|---|
| F32 KV | 1.413 GB | 54.63 GB | 56.04 GB | 437.8 MB | 2.5% |
| F16 KV | 0.706 GB | 54.63 GB | 55.33 GB | 432.3 MB | 1.3% |

FLOPs per token: 213.4 M in matmuls + 5.5 M (mean) in attention, so the
arithmetic intensity is 0.51 FLOP/B, 33x below machine balance. Decode is purely a
weight-streaming problem. KV at L = 256 is 14.7 MB F32 (all layers), which does not
stay resident in L2 while weights stream through.

## 3. Roofline bounds

Prefill time = max(GEMM compute, GEMM weight stream) + attention + tail stream. Decode time
= bytes per token / bandwidth. (`model.py`, quiet machine.)

| Peak used | Bandwidth | Prefill bound | Decode bound (F32 KV) |
|---|---|---|---|
| 760 GFLOP/s (100% FMA) | 45 GB/s | **4357 tok/s** (29.4 ms: GEMM 26.7, tail 2.4) | **102.8 tok/s** (9.7 ms) |
| 760 | 35 | 4255 | 79.9 |
| 760 | 25 | 4085 | 57.1 |
| 600 (79%, realistic GEMM) | 45 | 3501 (36.6 ms) | 102.8 |
| 600 | 25 | 3323 | 57.1 |

Realistic targets for an excellent implementation on a quiet machine:
- **Prefill: about 3300 to 3600 tok/s.** That assumes GEMM at 600 to 650 GFLOP/s (80 to
  85%), attention plus elementwise ops about 1.5 ms, and the 110 MB tail at about 42 GB/s
  (2.6 ms). Prefill is **compute-bound**. Its weight stream needs only 360 MB / 33 ms
  = 11 GB/s, so with prefetching it overlaps fully. Only the tail (last-layer GEMVs plus
  lm_head, about 8% of prefill time) is bandwidth-bound.
- **Decode: about 90 to 95 tok/s** at 90% of 45 GB/s (ceiling 103 to 110 tok/s at
  45 to 48 GB/s). Decode is **bandwidth-bound**, about 33x below the compute roof. Measured:
  in a GEMM probe (`gemm.c`, prepacked weights, 6x64 kernel, naive intrinsics)
  one core reached 160 to 172 GFLOP/s (75 to 80% of 1-core peak), and 4 cores reached up
  to 492 GFLOP/s on the 128x2816x1024 gate/up shape streaming weights from DRAM, even
  under load 12 to 16.

Tolerable dispatch overhead at decode: a quiet token takes about 10 ms. To stay under
1% (100 us) with about 30 regions, each region may cost at most about 3 us (2 us at 50
regions). A spin barrier (measured 2 us, likely under 1 us when idle) fits. A futex
wake (5 to 20 us idle, 100 to 200 us contended) does not: 50 x 20 us = 1 ms = 10%.
Load imbalance costs the same as overhead. Each barrier also drains the DRAM pipe:
roughly 0.5 to 1 us of latency plus ramp-up per region, about 0.3% at 30 regions.

## 4. Recommendations, ranked by expected gain

### 4.1 Prefill GEMM: prepacked weights + outer-product AVX-512 microkernel (gain 1.2 to 1.4x over a tinyBLAS-class kernel)
- **Layout:** at load, pack every weight matrix W (N x K, row-major) into panels of
  NR = 64 output rows, K-major inside the panel (`panel[k][64]`, 64-byte aligned). Each
  panel is one contiguous stream of 64 x K x 4 bytes (256 KiB for K = 1024, 704 KiB for
  K = 2816). 64 divides 1024, 2816, 3072 (fused QKV), 5632 (fused gate/up) and 16384,
  so there are no N tails. The same layout serves decode GEMV (4.3), so keep one copy.
- **Microkernel:** C(MR x 64) += A(MR x K) * panel, with 4 zmm per row:
  **MR = 6 gives 24 accumulators + 4 B registers + 1 broadcast = 29 zmm**, no spills.
  Per k it does 4 vector loads + 6 broadcasts for 24 FMAs (0.42 loads/FMA, well under
  SPR's 2 loads per cycle). 24 independent chains cover 4-cycle FMA latency x 2 ports
  three times over. Measured (1 core, contended, best of 6 runs): 6x64 160 to 172 GFLOP/s;
  8x48 152 to 159; 12x32 143 to 160; 14x32 126 to 145; 7x64 spills under gcc (avoid
  unless written in asm with memory-operand broadcasts `{1to16}`). M = 128 = 20 x 6 + 2 x 4,
  so add a 4x64 tail kernel instead of padding (padding to 132 wastes 3%).
- **No hsum, no runtime B packing.** tinyBLAS (llama.cpp's F32 path on AVX-512) uses a
  dot-product 4x6 tile on unpacked rows. It keeps one zmm accumulator per output and
  pays a horizontal sum per output per tile. With K = 1024 that is 24 hsums per
  64 k-steps x 24 FMAs. The hsum shuffles run on port 5, which is also SPR's second
  512-bit FMA port, so expect a 5 to 12% loss, plus 10 strided row streams per tile.
  The outer-product kernel has neither.
- **Blocking:** each thread owns whole panels (disjoint N ranges), so every weight byte
  is read from DRAM exactly once in total. Every thread needs all of A (the normalized
  activations), which fits in its own L2: 512 KiB for K = 1024, 1.4 MiB for K = 2816.
  Loop order: panel, then all M tiles (B panel reused 21x from L2, A reused across
  panels). For K = 2816 (down_proj), use **kc = 1408** (2 K-blocks: A block 704 KiB +
  B block 352 KiB = 1.06 MiB in L2), because A + full panel = 2.1 MiB overflows L2.
  For K = 1024, kc = K.
- **Prefetch** the next panel with `prefetcht1` (L2) about 1 to 4 KiB per k-step ahead.
  Panels are contiguous, so the hardware prefetcher also helps. Needed bandwidth is only
  about 3 GB/s per core.
- **Avoid the activation pass:** whatever writes A (RMSNorm, SiLU*up) can write it in
  the layout the kernel broadcasts from (row-major is fine; a K-major MR-interleaved
  pack measured no better). Fuse RMSNorm into the start of the region that consumes it.
  Each thread can normalize the whole 128 x 1024 block itself (about 20 to 40 us, no
  barrier), or split the norm with one barrier.
- Expected: 600 to 650 GFLOP/s on 4 cores with an unrolled (k by 4) intrinsics or asm
  kernel, giving prefill of about 3300 to 3600 tok/s.

### 4.2 Do not compute what is not needed in prefill (gain: 11.9% of prefill FLOPs)
- lm_head for the last prompt token only (a GEMV, 67 MB, about 1.6 ms).
- **Last-layer pruning:** in layer 6, compute K and V for all 128 tokens (decode needs
  the cache), but Q, attention, o_proj, the residual, ffn_norm and the FFN only for
  token 127. This saves 2.76 GFLOP. llama.cpp does this (`inp_out_ids` in the last
  layer); candle's llama path does not. Results are equal for the last token up to
  F32 summation order (its q, o and FFN products run as GEMVs).
- Causal attention should skip the masked half (34 M instead of 67 M FLOP per layer;
  under 1% either way).

### 4.3 Decode: bandwidth-saturating fused GEMVs, about 29 regions per token (target 90% of DRAM bandwidth)
- All 4 threads stream; each thread streams **one contiguous range per region**
  (hardware prefetchers love long sequential streams). With the 64-row panel layout,
  GEMV per k is broadcast x[k] (L1-resident) + 4 loads + 4 FMAs into 4 zmm
  accumulators: no hsum, and far below compute limits (each core needs about 3 B/cycle).
- **Fused, head-partitioned QKV:** thread t owns heads 4t..4t+3, which are rows
  [256t, 256t+256) of each of Wq, Wk, Wv. Pack them per thread as one contiguous 3 MiB
  block. The same thread then applies RoPE, appends K and V, and runs attention for its
  own 4 heads, **with no barrier between the QKV GEMV and attention.**
- **Fused gate/up:** interleave gate and up panels per thread (rows [704t, 704t+704)),
  so SiLU(g)*u is computed in registers and only the 2816-float activation is written.
- Regions per layer: (1) RMSNorm (redundant per thread, 1024 floats) + QKV + RoPE + KV
  write + attention, (2) o_proj + residual, (3) RMSNorm + gate/up + SiLU*mul,
  (4) down + residual. That is 28 regions, plus 1 for lm_head with a **fused argmax**
  (per-thread local max/index, then thread 0 reduces with ties to the lowest index).
- **Software prefetch** in the GEMV loop: `prefetcht0` 2 to 4 KiB ahead (tune
  1 to 8 KiB). Measured +10 to 20% per core and +3 to 8% at 4 cores.
- **Barrier-slack prefetch:** a thread that finishes its share early should prefetch
  (`prefetcht1`) the first 0.5 to 1 MiB of its *next* region's weights before
  spinning. This turns imbalance and barrier time into useful DRAM traffic and restarts
  the stream hot. Expected 1 to 3% quiet, more when contended.
- Attention: parallelize **by head** in both phases (16 heads / 4 threads, balanced).
  Splitting by sequence (flash-decoding) is pointless at Lk <= 256: KV is 2.5% of
  traffic and attention is 5.5 MFLOP per token. Prefill attention is 0.2 GFLOP (1%); a
  simple vectorized per-head loop with causal skipping is enough.
- KV dtype: F16 KV saves at most 1.3% of decode bytes and adds conversions and
  accuracy risk. Keep F32 unless everything else is done.
- Non-temporal loads do not help: `vmovntdqa` on write-back memory behaves like a
  normal load. `prefetchnta` could keep L2 for KV, but the gain is at most 1 to 2% and
  it is risky. Skip both.
- **Huge pages:** allocate the packed-weight arena 2 MiB-aligned and
  `madvise(MADV_HUGEPAGE)` (THP is `madvise` here; verified to take effect). 427 MB
  per token is 104K 4 KiB pages, so this removes about 100K page walks per token.
  Not measurable under the noise here; expected 0 to 5%, and it costs nothing.

### 4.4 Synchronization and scheduling: few barriers, spin briefly, survive preemption
- The pool's design (caller is thread 0, persistent workers, spin about 300 us then park)
  fits the model: decode gaps between regions are microseconds, so workers stay in the
  spin phase. Never run 4 workers + a separately spinning main thread on 4 vCPUs (that
  breaks timing badly; we hit exactly this in our first bandwidth probe).
- **Contention robustness is worth more than any kernel tweak right now.** When the
  machine is shared, any thread can lose its vCPU for a scheduler slice (ms), and every
  barrier waits for the slowest thread. Do it as follows:
  (a) Minimize barriers: about 29 per decode token and about 28 per prefill (4 per layer)
      with the fusions above.
  (b) Use static contiguous ranges, each split into chunks (for example 32 rows for GEMV,
      or one panel x half of M for GEMM). A thread takes chunks from the front of its own
      range and steals from the back of others' ranges when done, using per-thread atomic
      cursors. Quiet runs keep perfect streaming; preempted threads get covered.
  (c) Spin with `pause`, then `sched_yield` (measured 2.7 to 3.0 us vs 2.0 to 2.3 us
      per barrier for pure spin), then park. Make hard pinning optional (env) and
      benchmark both: pinning keeps A hot in L2 for prefill, but under contention a pinned
      thread cannot move to a vCPU its waiting sibling would free.
- Preallocate every buffer (activations, KV for 512 positions, logits); no allocation on
  the decode path.

### 4.5 Smaller items
- RoPE: precompute the cos/sin table (max_seq x 32) at load.
- lm_head GEMV in prefill and decode: 4 threads x 4096 rows (16 MB each), fused argmax.
  Write logits only for `--dump-logits` (prefill) or keep them in place.
- The prefill tail (110 MB at bandwidth, about 2.6 ms, 8% of prefill): experimental
  idea, prefetch the last layer's o_proj/FFN and lm_head weights into L3
  (`prefetcht2`, paced) while layers 5 and 6 run compute-bound GEMMs. Those GEMMs use
  only about 11 of 45 GB/s, and the L3 here sustains 80 to 100 GB/s at 64 MiB. Potential
  -1 to -1.5 ms. Only try it after 4.1 to 4.4.
- Out of protocol, not recommended: BF16/F16 *weights* would roughly double decode
  tok/s (decode is weight-bound), but the protocol fixes F32 weights and compute, and
  the competitors run F32 GGUF / F32 safetensors.

## 5. Where competitors likely lose

- **llama.cpp, decode:** ggml rebuilds and allocates the graph on every `llama_decode`
  (tens to hundreds of microseconds), then runs roughly 20 compute nodes per layer
  (norm, mul, 3 mul_mat, 2 rope, 2 cpy, KQ mul_mat, soft_max, KQV mul_mat, cont, o
  mul_mat, add, norm, mul, gate, up, swiglu, down, add). That is about 150 nodes per
  token, each followed by a threadpool barrier. Quiet, that costs about 1 to 3%.
  **Contended, 5x more barriers than our 29 is the dominant cost**: at 50 us per
  barrier, 150 barriers = 7.5 ms per token, which is close to the whole quiet token
  time. F32 GEMV goes through tinyBLAS with a 4x1 tile and hsum per output. It is
  bandwidth-bound and fine, though not prefetch-tuned.
- **llama.cpp, prefill:** tinyBLAS F32 4x6 dot-product tiles on unpacked rows (see
  4.1), with an hsum per output on port 5, which competes with the second FMA unit.
  Likely 55 to 70% of FMA peak, versus a reachable 80 to 85% with prepacked
  outer-product panels. llama.cpp does prune the last layer, so do the same to stay
  even. Without flash attention it builds full 128x128 masked KQ and softmax per head
  (2x attention FLOPs, about 1% of prefill). F16 KV adds F32-to-F16 conversion of Q and
  K/V per op (small, about 1%) and buys at most 1.3% of decode bandwidth.
- **candle:** a fresh tensor allocation per op (about 15 to 20 per layer). Prefill
  activations of 0.5 to 1.4 MiB go through glibc `malloc`, which mmaps large blocks, so
  the engine pays page-fault zeroing each time (hundreds of faults per op, ms per
  prefill). Transposes and reshapes for attention (`contiguous()` copies of q/k/v per
  layer). It computes the full last layer for all tokens (+13.4% prefill FLOPs vs
  pruned). The `gemm` crate packs B (weights) on every call, which adds an extra L2
  write pass and rayon fork/join per matmul. The MKL backend showed lower decode than
  the default gemm backend in the existing (contended) run, consistent with OpenMP and
  rayon thread oversubscription. Their harness already uses a preallocated KV cache and
  fused QKV/gate-up, so the cat-copy cost of the stock example does not apply.
- **Both:** generic per-op dispatch cannot fuse attention into the QKV region or SiLU
  into gate/up, and neither does barrier-slack prefetch or steals work from a preempted
  thread. Those are our structural advantages on a 4-vCPU shared VM.

## 6. Summary numbers

| Phase | Bound type | Ceiling (quiet) | Realistic target | What decides it |
|---|---|---|---|---|
| Prefill 128 | compute (64 FLOP/B vs 17 balance) | 4357 tok/s | 3300 to 3600 tok/s | GEMM efficiency (4.1), pruning (4.2), tail bandwidth |
| Decode x128 | DRAM bandwidth (0.51 FLOP/B) | 103 to 110 tok/s | 90 to 95 tok/s | fraction of 45 GB/s sustained (4.3), barriers and preemption (4.4) |

## 7. Round 4 (a different VM)

Rounds 1 to 3 used another virtual machine. This one is also a 4 vCPU Sapphire Rapids guest (AMX, 2 MiB L2 per
core), but with **more DRAM bandwidth and less all-core FMA throughput**, so ratios to sections 1 to 6 mean nothing;
only paired runs on one host do. Probes: `/home/claude/r4/bw.c`, `fma.c`; codec: `/home/claude/r4/codec/NOTES.md`.
The host is noisy; "best" is the maximum over 12 repetitions.

### 7.1 Limits

| Quantity | Round 4 VM | Rounds 1 to 3 VM (best) |
|---|---|---|
| FMA F32, 1 core / 4 cores | about 160 / **620 GFLOP/s** (573 to 638) | 224 / 764 |
| DRAM read, 1 core | 15.8 GB/s median, 16.8 best | 13.9 to 15.0 |
| DRAM read, 2 cores | 28 median, 31 best | 25.3 |
| DRAM read, 4 cores | **53 to 59 median, 60 to 65 best** | 44.8 to 48.4 |
| Machine balance | about 10 FLOP per DRAM byte | 17 |

Bandwidth scales with the cores (4 x 16 = 64): the limit is what one core keeps in flight (lines / latency), not the
memory controller. More streams or a prefetch into L2 far ahead raise the 4-core median from 46 to 58 GB/s,
`prefetchnta` halves it. That is why the GEMV kernels now prefetch at two distances.

### 7.2 Decode bound with 28-bit weights

The entropy of m's F32 weights is **26.46 bits/weight** (sign 1.00, exponent 2.55, mantissa 22.91), so no lossless
code of independent weights goes below 352.9 MB. The shipped format takes 28.01 bits, exceptions included.

| | Weights + KV per token | Bound at 60 / 65 GB/s | Gain over F32 |
|---|---|---|---|
| F32 | 426.8 + 11.0 = 437.8 MB | 137 / 148 tok/s | 1 |
| **28-bit** | 373.6 + 11.0 = 384.6 MB | **156 / 169 tok/s** | 1.138x |
| Entropy limit | 352.9 + 11.0 = 363.9 MB | 165 / 179 tok/s | 1.203x |

Measured (16 interleaved pairs, commit 8d70185, `RGR_FAST_PACKED=0` as the control): 150.5 tok/s median, 163.4 best, against 134.4 and
144.9 with F32 weights; paired ratio **1.118 [1.078 1.156]**, ahead in 14 of 16. That is 58 GB/s (median) and 63 GB/s (best) of
streamed bytes in both formats: decode runs at the memory limit, and the format returns nearly all of its byte saving. Cost:
374 MB more memory, since prefill keeps the F32 panels.

### 7.3 Where a prefill spends its time

`bench --breakdown`, m, 128 tokens, 20 calls each in 4 runs (53 to 60 ms per call: slow windows; the shares are stable):

| Phase | Share | Note |
|---|---|---|
| GEMMs (M = 128, 20.27 GFLOP) | **92 %** | 370 to 415 GFLOP/s in these windows; about 500 in the best process medians (2880 to 2950 tok/s) |
| Tail: last layer's q, attention, o, FFN for one token, lm_head | 3.7 to 4.3 % | 2.0 to 2.6 ms for 96 MB of 28-bit weights: 38 to 48 GB/s |
| Attention, RoPE, K/V store | 2.9 to 3.5 % | 1.7 to 1.9 ms |
| Norms | 0.8 % | |

Bound: 20.27 GFLOP at 620 GFLOP/s = 32.7 ms, plus the tail at 60 GB/s = 1.6 ms, gives **3730 tok/s**; with attention and norms as
measured, about 3500. The GEMMs run at 60 to 80 % of the FMA probe.

### 7.4 What is left

- **Decode, format: at most 1.057x** (28.01 to 26.46 bits), and that needs an entropy coder at DRAM speed. The best
  practical candidate, 27 bits with 16-bit escapes, is worth 1.022x in bytes for 5x the decoding work per weight: not worth it.
- **Decode, bandwidth:** 58 of 60 to 65 GB/s, so 1.03x to 1.12x at best, mostly noise of the host. Attention is 5 % of a
  token, everything else is weight streaming. F32 decode of m is essentially finished on this machine.
- **Prefill, GEMM:** the only large item. Reaching the FMA roof would give 1.2x to 1.5x; the kernel alone is at about 95 % of
  peak on one core from cache, so the loss is in the weight stream, shared activations and frequency under load, not in the instruction mix.
- **Prefill, tail:** fetching its weights ahead during the last GEMMs (section 4.5) could save up to about 1.5 ms (3 %). Untried.
- **AMX split precision** (`fast-cpu-split-precision.md`): 6 products (F32 accuracy) gives no measurable gain on m,
  1.01x [0.93 1.16] and 0.98x [0.89 1.04]. 3 products gives 1.5x but is not F32 and is at the edge of the accuracy gate.
- **Checkpoints that are really 16-bit** (BF16/F16 stored as F32) could be streamed losslessly at 16 bits: bound 1.95x in decode. Not
  applicable to m, whose mantissas are full.
