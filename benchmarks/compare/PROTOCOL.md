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
