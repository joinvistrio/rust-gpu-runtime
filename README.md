# Rust GPU Inference MVP

A correctness-first Rust inference prototype for one synthetic dense decoder.
Model loading, CPU reference logits, greedy token generation and a local benchmark
smoke harness are implemented. This is not a released GPU executor or a trained
language model. Training is not implemented.

## Development

From a checkout with Rust/Cargo installed and the locked dependencies available:

```sh
cargo test --locked --workspace --all-targets --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run --locked -p runtime-cli -- --model tests/fixtures/oracle_decoder --tokens 1,3 --generate 2
```

The CLI command was checked on Linux aarch64 with rustc 1.100.1 and generated
token IDs `[6,4]`. Inputs are integer IDs, not text: no tokenizer or chat template
is included. Use `--offline` as well when all dependencies are cached. Initial
Cargo dependency retrieval can access the network.

The reference uses F32 weights/output and F64 intermediate arithmetic. CPU sessions
store per-layer keys/values and evaluate only appended tokens during decode.
The uncached full forward remains available for differential checks. A small CPU run proves the
measurement path only, without an external baseline or speed claim:

```sh
cargo run --release --locked -p runtime-bench -- --backend cpu --fixture tiny_decoder --warmup 2 --repetitions 5
```

Latest local checks (aarch64, no GPU, offline/locked): fmt and clippy pass;
`--all-features` 82 pass / 12 ignored; `--no-default-features` 80 pass / 5 ignored.
See the [release checklist](docs/release-checklist.md).

### Optimized CPU decoder (`runtime-fast`)

`crates/runtime-fast` is a multithreaded F32 decoder for the same architecture:
persistent std thread pool, panel-packed AVX-512 GEMM/GEMV (AVX2 and scalar
fallbacks), fused QKV and gate/up, last-layer pruning for last-token prefill,
and one pool job per decode token. It matches the FP64 oracle to ~7e-6 of the
logit spread (tier f32 in `docs/fast-cpu-numerics.md`).

Against llama.cpp (6a72ead8115d, incl. an MKL BLAS build and F16-KV/flash-attention
variants) and candle 0.11.1 (incl. MKL), on a 4-core Sapphire Rapids VM, synthetic
~123M-parameter model, 128-token prompt and 128 greedy tokens, 4 threads:

| metric | runtime-fast | best llama.cpp config | best candle config |
| --- | --- | --- | --- |
| prefill tok/s | 2522 | 1742 (1.49x) | 942 (2.72x) |
| decode tok/s | 99.4 | 77.1 (1.35x) | 62.6 (1.68x) |

Ratios are Hodges-Lehmann estimates over 14 interleaved rounds; ours led in every
round against every competitor configuration, under the decision rule pre-registered
in `benchmarks/compare/STATS.md`. Method, raw data and the earlier failed rounds:
`benchmarks/compare/PROTOCOL.md` and `benchmarks/compare/results/round{1,2,3}.md`.
This is a CPU result on one machine; no GPU performance is claimed.

```sh
python3 tools/bench_model.py m /tmp/bench-m
cargo run --release -p runtime-fast --example bench -- --model /tmp/bench-m --threads 4
```

### NVIDIA (experimental, opt-in)

A CUDA-only decoder built on pinned ggml (`4b326040...`, MIT) is available behind
the non-default `ggml-cuda-exec` feature, with no silent CPU fallback:

```sh
cargo run --release --locked -p runtime-cli --features ggml-cuda-exec -- \
  --model tests/fixtures/oracle_decoder --backend nvidia --device 0 --tokens 1,3 --generate 2
```

You must first build the native library with a local CUDA Toolkit; see
[tools/ggml-cuda-exec](tools/ggml-cuda-exec/README.md). Validated only on a Tesla
T4 (SM 7.5, driver 580.82.07, CUDA 13.0, Ubuntu 24.04 x86_64): generated `[6, 4]`,
matching the CPU reference. Other GPUs/OS are not validated; benchmark numbers
are a smoke run, not a speed claim. See the [support matrix](docs/support-matrix.md).

Fixture hashes and origin are in [model artifacts](docs/model-artifacts.md).
Dependency license evidence and the separate CUDA review are in
[dependency licenses](docs/dependency-licenses.md). Read [SECURITY](SECURITY.md)
before loading artifacts and [CONTRIBUTING](CONTRIBUTING.md) before changes.

Project code is GPL-2.0-only (source-only release); see [LICENSE](LICENSE) and
[NOTICE](NOTICE). Dependencies retain their own terms (`cargo-audit` and
`cargo-deny` checked clean on the locked graph). No CUDA Toolkit, ggml binaries,
external model weights or tokenizer are bundled. Binary/container redistribution
and reproducible binary release artifacts are outside the scope of this release.
