# Competitive CPU benchmark protocol

Every engine (this runtime's `runtime-fast`, llama.cpp, candle) runs the same
synthetic artifact produced by `tools/bench_model.py` and is measured the same way.

## Workload
- Model: `tools/bench_model.py m DIR` (main) and `s DIR` (numerics). F32 weights,
  architecture `tiny_decoder` = Llama-style MHA, RMSNorm (eps 1e-5), RoPE on
  adjacent pairs `(2j, 2j+1)` with theta^(-2j/head_dim) (llama.cpp "normal"/GPT-J
  interleaved style, `candle_nn::rotary_emb::rope_i`), SwiGLU FFN, no biases,
  untied `lm_head`.
- Prompt: 128 tokens, `token[i] = (i * 7 + 1) % vocab_size`, positions 0..127.
- Prefill: evaluate the whole prompt in one call; logits are needed only for the
  last prompt token.
- Decode: greedy, 128 tokens, one token per call, each fed back at the next
  position. Argmax ties break to the lowest index.
- Threads: 4 (all cores). F32 compute. Any KV-cache dtype/attention variant the
  engine offers may be used, but the result records it; competitors are scored
  at their best configuration.

## Procedure
- One untimed warmup run (prefill + decode), then 5 timed repetitions, each from
  an empty cache. Model loading is excluded. Wall clock (`Instant`/`steady_clock`).
- prefill tok/s = 128 / prefill seconds; decode tok/s = 128 / total decode seconds.
- Report the median over repetitions, plus all samples.

### Order of the configurations (`run_all.py`, since round 4)
Rounds 1 to 3 rotated a fixed list by one position per round, so every configuration always
ran directly after the same neighbour, and any carry-over between runs was confounded with
the configuration. `run_all.py` now draws the orders from a randomized Williams design
(`--seed`, default 1): each block of n rounds (n = number of configurations) is a Latin
square, so every configuration sits in every slot once, as under the rotation; and over n
rounds (n even) or 2n rounds (n odd) every configuration directly follows every other one
equally often. In a run shorter than that the predecessors are balanced only on average.
The balance STATS.md relies on (R a multiple of n) is kept, and nothing in STATS.md or
`stats.py` changes. The output JSON records `order` (`design`, `seed`, and the order of each
round), and each run its `_round`, `_slot` and `_env` (the environment the configuration sets).

### Competitor settings added in round 4
llama.cpp: hugepages for the weights (`nommap thp`, `nommap thp bind`), see
`llamacpp/README.md`, "Round-4 knobs". candle: `CANDLE_NUM_THREADS=1` (`candle mkl pool1`).
candle 0.11 runs its elementwise ops on its own spinning thread pool; with MKL, that pool and
MKL's OpenMP threads compete for the 4 cores during prefill. The variable sizes only that
pool: MKL and rayon keep 4 threads. Ratios to `candle mkl` (1063 / 87.4 tok/s), median
[quartiles] of interleaved per-round ratios:

| candle setting | pairs | prefill | decode |
|---|---|---|---|
| **`pool1`** | 15 | 1.513 [1.286 1.586] | 1.021 [0.991 1.073] |
| **`pool1 thp`** | 15 | 1.386 [1.144 1.633] | 1.023 [0.955 1.059] |
| pool1 + `KMP_AFFINITY=granularity=fine,compact` | 15 | 1.329 [1.196 1.552] | 1.040 [0.947 1.069] |
| `CANDLE_BARRIER_POOL_SPIN_LIMIT=0` | 15 | 1.313 [1.164 1.509] | 1.012 [0.902 1.053] |
| THP alone | 4 | 1.138 [0.904 1.338] | 1.020 [1.003 1.060] |
| `KMP_BLOCKTIME` = 1 (ms) / 200us / 50us | 3 to 4 | 1.184 / 1.325 / 1.280 | 1.096 / 0.924 / 0.841 |
| `KMP_AFFINITY=granularity=fine,compact` alone | 5 | 0.775 [0.741 0.815] | 0.989 [0.934 1.036] |
| `MKL_DYNAMIC=FALSE` | 5 | 0.715 [0.671 0.914] | 0.981 [0.949 1.046] |
| gemm backend with AVX-512 (`gemm/x86-v4`), no MKL | 5 | 0.942 [0.878 0.990] | 0.289 [0.276 0.303] |

Plain `candle mkl` prefill is bimodal (about 1050 or 1450 tok/s, switching even within a
process), so its small-sample ratios are unreliable. `RAYON_NUM_THREADS` is already 4: the
harness sets it from `--threads`. `pool1` stays in accuracy tier f32 (max error 5.0e-6,
32/32 greedy tokens).

### Variants of ours
Configurations whose name starts with `runtime-fast` are ours and never competitors
(`stats.py` excludes them). `runtime-fast` is the default and the one under test;
`runtime-fast amx` sets `RGR_FAST_AMX=1` (6 products) and `runtime-fast amx3` also
`RGR_FAST_AMX_PRODUCTS=3`; `runtime-fast r3` exists only with
`--ours-old BINARY` and runs that older binary in the same rounds. `run_all.py` removes
`RGR_FAST_*` variables inherited from the caller's shell, so only a configuration sets them.

## Output (one JSON object on stdout)
```
{"engine": "...", "config": {...}, "threads": 4,
 "prefill_tok_s": [5 floats], "decode_tok_s": [5 floats],
 "median_prefill_tok_s": f, "median_decode_tok_s": f,
 "generated": [first 32 generated token ids]}
```
With `--dump-logits FILE`, write the last prompt token's logits as raw
little-endian f32 (vocab_size values) for the accuracy gate.

## Accuracy gate
Logits of the last prompt token on model `s` and `m` are compared against an FP64
NumPy oracle (`benchmarks/compare/accuracy.py`); the first generated tokens must
match the oracle's greedy continuation where the oracle's top-2 logit gap exceeds
the documented tolerance.
