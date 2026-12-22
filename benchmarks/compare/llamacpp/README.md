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
  (default `$LLAMA_BUILD_DIR/bin/rgr-bench`, with `LLAMA_BUILD_DIR` defaulting to
  `$LLAMA_CPP_DIR/build`). `LLAMA_TAG` is appended to the recorded build id.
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
clamps n_batch/n_ubatch to n_ctx), `--verbose` (llama.cpp logs on stderr),
`--load-mode auto|none|mmap|mlock|mmap+mlock|dio` (`llama_model_params.load_mode`,
default auto = llama.cpp's default; `none` reads the weights into an anonymous buffer),
and `--poll 0..100`, `--prio -1..3`, `--strict-cpu`, each of which attaches a persistent
ggml threadpool with that parameter, as `llama-cli` does (default: none attached; ggml
then uses the libgomp team in OpenMP builds). A build with `GGML_OPENMP=OFF` needs one of
these three, because without an attached pool ggml creates its threads for every graph.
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

## Second build: BLAS backend with Intel MKL (evaluator, 2026-12-21)
A legitimate llama.cpp configuration: `GGML_BLAS=ON` routes F32 `mul_mat` with batch
>= 32 (i.e. prefill) to MKL `sgemm`; decode (batch 1) stays in ggml's CPU kernels.
MKL 2024.2.2 static libraries come from the PyPI wheels `mkl-static` 2024.2.2 and
`mkl-include` 2024.2.2, and Intel OpenMP from `intel-openmp` **2024.2.3** (the paths here,
in `run_all.py` and in `../candle/run.sh` contain that version), all unpacked in
`/home/claude/competitors/mkl/root`. Two MKLROOT trees are assembled from them:
`mklroot-full` for this build, where symlinked directories are fine because CMake gets
explicit paths, and `mklroot` for candle, whose `include` must be a **real directory**:
`intel-mkl-src` does not follow directory symlinks, does not find `mkl.h`, and the link fails
(`../candle/run.sh mklroot` makes it). The GNU-OpenMP threading layer
(`mkl_gnu_thread`, `mkl_gf_lp64`) is used so MKL shares libgomp with ggml's OpenMP
threadpool (no second OpenMP runtime in the process). `FindBLAS` does not locate the
wheel layout, so the libraries are passed explicitly.
```
M=/home/claude/competitors/mkl
(cd /home/claude/rust-gpu-runtime/benchmarks/compare/candle && ./run.sh mklroot)   # $M/mklroot, used by candle
mkdir -p $M/mklroot-full/lib
ln -sfn $M/root/mkl_include-2024.2.2.data/data/include $M/mklroot-full/include
ln -sfn $M/root/mkl_static-2024.2.2.data/data/lib $M/mklroot-full/lib/intel64
LIB=$M/mklroot-full/lib/intel64
cd /home/claude/competitors/llama.cpp
MKLROOT=$M/mklroot-full cmake -S . -B build-mkl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_CCACHE=OFF \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp \
  "-DBLAS_LIBRARIES=-Wl,--start-group;$LIB/libmkl_gf_lp64.a;$LIB/libmkl_gnu_thread.a;$LIB/libmkl_core.a;-Wl,--end-group;-fopenmp;-lpthread;-lm;-ldl" \
  -DBLAS_INCLUDE_DIRS=$M/mklroot-full/include
cmake --build build-mkl -j4 --target llama
# harness against the MKL build
LLAMA_BUILD_DIR=$PWD/build-mkl LLAMA_TAG=+blas-mkl \
  /home/claude/rust-gpu-runtime/benchmarks/compare/llamacpp/build.sh
```
`--verbose` shows `backend_ptrs.size() = 2` (CPU + BLAS). Accuracy (model m): KV f32 / FA
off max|err| 3.7e-6 (tier f32 PASS), KV f16 or FA on 6.4e-4 to 6.7e-4 (tier f16kv);
32/32 greedy tokens match the oracle in every configuration.

### Load mode (formerly `rgr-bench-knobs`)
Rounds 1 to 3 measured the `nommap` configurations with a separate binary,
`rgr-bench-knobs`, whose source was not in the repository. `bench.cpp` now has that option
itself (`--load-mode`, recorded as `config.load_mode`), so `run_all.py` runs the same
`rgr-bench` for them. With the default `auto` nothing changes: logits are bit-identical to
the round-3 binary's (model m, MKL build, KV f32 / FA off).

Other knobs tried in round 1 (all through env or existing flags): `OMP_WAIT_POLICY=ACTIVE`,
`OMP_PROC_BIND=close OMP_PLACES=cores`, `--ubatch 128`, KV f16/f32, FA on/off. Screening
(2 interleaved rounds, `/home/claude/competitors/eval/screen1.json`): none changes
prefill or decode by more than the run-to-run noise (about +-10 % on this VM) except FA on
with an F16 KV cache, which raises prefill by about 10 to 15 % (tier f16kv only).
`benchmarks/compare/run_all.py` includes the MKL build, pinning and no-mmap variants.

### Round-2 knobs (evaluator, 2026-12-21)
Screened with no rebuild, through the environment (`run_all.py` names in brackets):
- `OMP_WAIT_POLICY=ACTIVE` on the MKL build, alone and with pinning (`active`,
  `active bind`);
- `MKL_DYNAMIC=FALSE MKL_NUM_THREADS=4` (`mkl-nodynamic`);
- Intel OpenMP for both ggml and MKL via
  `LD_PRELOAD=/home/claude/competitors/mkl/root/intel_openmp-2024.2.3.data/data/lib/libiomp5.so`
  (`iomp`; libiomp5 provides the GOMP_* entry points, so this is the runtime equivalent of
  linking `mkl_intel_thread`);
- no-mmap with F16 KV + FA (`kv=f16 fa=on nommap`).

None beats `llama.cpp-mkl kv=f16 fa=on` (or its `bind` variant) by more than the run-to-run
noise. See `../results/round2.md`.

### Round-4 knobs (4 vCPU Sapphire Rapids host, 2026-12-22)
Interleaved, order shuffled per round, 3 reps per run, on a shared and noisy host. Ratios are
the median [quartiles] of the per-round ratio to `llama.cpp-mkl kv=f16 fa=on` (MKL build,
KV f16, FA on: 2274 / 125.8 tok/s in the 15-round run). Names in **bold** were added to
`run_all.py`; the rest is slower or indistinguishable.

| setting | pairs | prefill | decode |
|---|---|---|---|
| **MKL, `nommap thp bind`** | 15 | 1.016 [0.979 1.043] | 1.025 [1.015 1.049] |
| **MKL, `nommap thp`** | 15 | 1.003 [0.964 1.028] | 1.028 [0.972 1.066] |
| MKL, no-mmap without hugepages | 15 | 1.008 [0.944 1.054] | 0.998 [0.930 1.024] |
| no OpenMP (ggml threadpool), `--poll 100`, no-mmap, THP | 15 | 0.916 [0.887 0.973] | 1.005 [0.967 1.069] |
| default build, KV f16, FA off | 15 | 0.777 [0.765 0.809] | 0.986 [0.932 1.024] |
| clang 18, no OpenMP, `--poll 100`, no-mmap, THP | 5 | 0.985 [0.946 1.059] | 0.892 [0.866 0.952] |
| no OpenMP, `--poll 50` / `100` / `100 --strict-cpu` | 5 | 0.923 / 0.931 / 0.906 | 1.010 / 1.012 / 0.951 |
| default build, `--prio 2` | 5 | 0.903 [0.888 0.919] | 0.932 [0.897 0.965] |
| MKL, `--ubatch 64` / `32` | 5 | 0.669 / 0.486 | 0.912 / 1.010 |
| default build, `--ubatch 128` / `64` / `32` | 5 | 0.872 / 0.832 / 0.691 | 0.904 / 0.875 / 0.998 |
| MKL, `MKL_BLAS_COMPUTE_MODE=FLOAT_TO_BF16` | 5 | 1.025 [0.842 1.091] | 0.991 [0.955 1.055] |
| MKL, `MKL_ENABLE_INSTRUCTIONS=AVX512_E4` | 5 | 0.948 [0.866 1.007] | 0.987 [0.848 1.072] |

- `thp` is `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`: glibc then asks for transparent
  hugepages for malloc'd memory. With `--load-mode none` 502 of 509 MB of the process were on
  hugepages, against 0 without the variable.
- **No AMX or BF16 path applies to F32 weights.** ggml's AMX buffer type accepts Q4_0, Q4_1,
  Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS (`qtype_has_amx_kernels`), its `tiled` kernels and repack
  only quantized types, and tinyBLAS uses `dpbf16ps` only when both operands are BF16. F32
  runs the AVX-512 FMA tinyBLAS kernel, or MKL `sgemm`.
- **MKL's compute mode does nothing here.** `MKL_BLAS_COMPUTE_MODE` leaves the logits
  bit-identical (KV f32, FA off), and the string is not in the static CPU libraries. AVX512_E4,
  the level that includes AMX, is already the default on this CPU (`MKL_VERBOSE=1` reports it);
  MKL uses it for its int8 and bf16 routines, not for `sgemm`.
- An F16 or BF16 GGUF would use less memory bandwidth, but it is not the protocol's F32 model.
- To build the no-OpenMP variant: the default cmake line with `-DGGML_OPENMP=OFF`, then
  `LLAMA_BUILD_DIR=... build.sh`, and run it with `--poll`.
