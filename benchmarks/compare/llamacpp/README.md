# llama.cpp competitor harness

Measures llama.cpp on the synthetic `tiny_decoder` artifacts exactly per
[`../PROTOCOL.md`](../PROTOCOL.md). Reference build: llama.cpp commit
`6a72ead8115d`, CPU only, Release, `-DGGML_NATIVE=ON -DGGML_OPENMP=ON`.

## Files
- `convert_gguf.py MODEL_DIR OUT.gguf` - artifact -> GGUF F32, architecture
  `llama`, MHA (`head_count_kv = head_count`), rope dim = head_dim, no tokenizer
  (`tokenizer.ggml.model = "none"` + `llama.vocab_size`, so llama.cpp makes dummy
  tokens and only ids are fed). Q/K are not permuted: the artifact's adjacent-pair
  RoPE is llama.cpp's native LLAMA ("normal") rope; `check.py` confirms it.
  Uses `gguf` from `$LLAMA_CPP_DIR/gguf-py` (falls back to `pip install gguf`).
- `bench.cpp` - links libllama; 128-token prompt `(i*7+1) % vocab`, one prefill
  call with logits for the last token only, 128 greedy single-token decode steps,
  1 warmup + 5 timed reps from an empty KV cache, JSON on stdout.
- `build.sh [OUT]` - builds libllama if missing, then the harness
  (default `$LLAMA_CPP_DIR/build/bin/rgr-bench`).
- `check.py MODEL_DIR LOGITS.f32 [--generated ids]` - FP64 NumPy forward (same math
  as `tools/reference_oracle.py`) vs the `--dump-logits` output; optionally checks
  the greedy continuation.

## Build
```
# llama.cpp itself (done once; build.sh does this too if libllama.so is missing)
cmake -S /home/claude/competitors/llama.cpp -B /home/claude/competitors/llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /home/claude/competitors/llama.cpp/build -j4 --target llama
# harness (equivalent one-liner is in build.sh)
benchmarks/compare/llamacpp/build.sh
```

## Run
```
python3 benchmarks/compare/llamacpp/convert_gguf.py /home/claude/bench-models/m /home/claude/competitors/gguf/m-f32.gguf
B=/home/claude/competitors/llama.cpp/build/bin/rgr-bench
$B /home/claude/competitors/gguf/m-f32.gguf --threads 4 --kv f16 --fa off      # llama.cpp defaults-ish
$B /home/claude/competitors/gguf/m-f32.gguf --threads 4 --kv f32 --fa on
# accuracy
$B /home/claude/competitors/gguf/s-f32.gguf --kv f32 --fa off --dump-logits /tmp/s.f32
python3 benchmarks/compare/llamacpp/check.py /home/claude/bench-models/s /tmp/s.f32
```
Options: `--kv f16|f32` (K and V cache type, default f16), `--fa on|off|auto`
(default off), `--threads N` (default 4), `--prompt/--gen/--reps`, `--ctx N`
(default prompt+gen = 256), `--ubatch N` (default max(512, prompt); llama.cpp
clamps n_batch/n_ubatch to n_ctx), `--verbose` (llama.cpp logs on stderr).
All are recorded in the JSON `config`.

## Timing details
- Prefill time: the prefill `llama_decode` plus `llama_get_logits_ith(-1)`
  (synchronizes). generated[0] = argmax of those logits (untimed, trivial).
- Decode time: 128 `llama_decode` calls of one token each (token generated[s] at
  position 128+s), each followed by logit readout and argmax.
- Between reps: `llama_memory_clear(mem, false)` (empty KV cache), untimed.
- `--dump-logits` writes the warmup run's last-prompt-token logits.

## Accuracy (model s, commit 6a72ead8115d)
| KV | FA | max abs err vs FP64 | argmax |
|----|----|---------------------|--------|
| f32 | off | 1.4e-6 | match, 32/32 greedy tokens match oracle |
| f32 | on  | 4.5e-4 | match |
| f16 | off | 4.6e-4 | match |
| f16 | on  | 4.5e-4 | match |

Model m, KV f32 / FA off: max abs err 2.4e-6, argmax match, first 16 greedy
tokens match the oracle; KV f16 / FA off: 6.5e-4, argmax match.

(FA on the CPU rounds K/V to F16 internally, hence the same error as f16 KV.)

## Caveat: oversubscribed CPU
With the OpenMP build every ggml op ends in an `omp barrier`; when other processes
keep the 4 cores busy, 4-thread runs can slow down by 100x or more (each barrier
waits for a scheduler slice). Benchmark on an otherwise idle machine. On a
shared machine `OMP_WAIT_POLICY=PASSIVE` (or `GOMP_SPINCOUNT=0`) keeps runs usable
(model s decode under load: 1.3 tok/s spinning vs 72-159 tok/s passive), but it
understates llama.cpp on an idle box; both env vars are recorded in `config`.

## Preliminary results (model m, 4 threads, OMP_WAIT_POLICY=PASSIVE, shared CPU, load ~10-13)
Very noisy; rerun on an idle machine with default OpenMP settings before scoring.
| KV | FA | median prefill tok/s | median decode tok/s |
|----|----|----------------------|---------------------|
| f16 | off | 273 | 17.0 |
| f16 | on  | 391 | 17.1 |
| f32 | off | 850 | 25.4 |
| f32 | on  | 608 | 17.9 |
Raw JSON: `/home/claude/competitors/results/m_*_passive.json`.
