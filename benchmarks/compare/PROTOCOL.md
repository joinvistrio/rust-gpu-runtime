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

### Variants of ours
Configurations whose name starts with `runtime-fast` are ours and never competitors
(`stats.py` excludes them). `runtime-fast` is the default and the one under test;
`runtime-fast amx` sets `RGR_FAST_AMX=1`; `runtime-fast r3` exists only with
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
