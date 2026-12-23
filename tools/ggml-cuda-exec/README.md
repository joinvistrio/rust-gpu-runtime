# Local `ggml-cuda` Numerical Decoder Bridge

This directory builds a private, CUDA-only (`GGML_CPU=OFF`, `GGML_BACKEND_DL=OFF`)
native shared library (`libggml_cuda_exec.so`) against the pinned upstream `ggml`
commit (`4b326040f9303c302abf1ab9703261be2286b167`).

It implements the complete `tiny_decoder` forward pass with persistent per-layer
GPU KV cache (`prefill`, incremental single-token `decode`, and chunked
continuation), verifying every graph node via `ggml_backend_dev_supports_op`
and rejecting non-finite outputs before committing cache state.

## Build (on a host with CUDA Toolkit + CMake)

```sh
python3 tools/ggml-cuda-exec/build.py \
  --source /path/to/verified/ggml-4b326040f9303c302abf1ab9703261be2286b167 \
  --output /tmp/ggml-cuda-exec \
  --cuda-arch 75
```

Artifacts produced under `GGML_CUDA_EXEC_DIR=/tmp/ggml-cuda-exec`:
- `libggml_cuda_exec.so`
- `build/src/libggml.so`
- `build/src/libggml-base.so`
- `build/src/ggml-cuda/libggml-cuda.so`

## Link and run with `backend-nvidia`

Cargo's `rustc-link-arg` rpaths apply to `backend-nvidia`'s own test binaries
and are not guaranteed to propagate transitively to external consuming
executables. External Linux consumers must set their own rpath or set
`LD_LIBRARY_PATH` to all three library directories:

```sh
export GGML_CUDA_EXEC_DIR=/tmp/ggml-cuda-exec
export LD_LIBRARY_PATH="$GGML_CUDA_EXEC_DIR:$GGML_CUDA_EXEC_DIR/build/src:$GGML_CUDA_EXEC_DIR/build/src/ggml-cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --locked -p backend-nvidia --features ggml-cuda-exec --test cuda_decoder_gpu -- --ignored --nocapture
```

## Profile

`CudaDecoderExecutor::start_profile` turns on timers inside the bridge: wall time per phase
(`Phases`), or also every graph node run alone and synchronized (`Ops`, for shares, not
speed). They are off by default. `crates/backend-nvidia/examples/gpu_bench.rs --profile`
prints both; see `benchmarks/compare/gpu/README.md`.
