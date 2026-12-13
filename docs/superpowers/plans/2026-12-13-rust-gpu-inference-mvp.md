# Rust GPU Inference MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a correctness-first, single-process Rust inference path for one dense decoder-only transformer, with a CPU reference and an optional NVIDIA GPU backend that can be benchmarked honestly.

**Architecture:** Keep public contracts in `runtime-core`, model loading and validation in `runtime-model`, a CPU reference in `runtime-reference`, and GPU integration behind a capability-reporting backend. Start with statically linked Cargo features and an existing mature tensor/CUDA implementation where possible; add direct CUDA FFI only after profiling proves a gap.

**Tech Stack:** Rust stable, Cargo workspace, `safetensors`, JSON configuration, CPU reference tensors, optional Candle/CUDA adapter selected after preflight, optional CUDA FFI crate, Linux x86_64, NVIDIA T4 as the first smoke target, GPL-2.0-only project code.

**Spec:** `docs/superpowers/specs/2026-12-13-rust-gpu-ai-runtime-design.md`

## Global Constraints

- The first supported workload is one declared dense decoder-only transformer; arbitrary architectures are rejected explicitly.
- Serving and training are separate modes and never run concurrently on the same process/GPU in this plan.
- CPU reference correctness is required before GPU support is marked usable.
- NVIDIA support is a tested matrix, not a promise covering every NVIDIA GPU.
- No custom GEMM, attention, autograd, collective, sharding, dynamic plugin ABI, quantization or speculative decoding in this plan.
- No hidden CPU fallback from a requested GPU backend.
- All performance claims include model, weights, GPU, driver, runtime, dtype, batch, context, warm-up, repetitions and baseline.
- Project source is `GPL-2.0-only`; dependency and model licenses are audited separately.
- Colab is optional for later smoke tests; a T4 result does not establish universal NVIDIA support.

## Review Focus

- **Malformed tensor metadata:** invalid shapes, strides, dtype, alignment or byte sizes must fail before backend calls; covered by `runtime-core` contract tests.
- **Unsafe asynchronous lifetime:** buffers cannot be released while a device operation may still use them; covered by backend ownership and teardown tests.
- **Numerical drift:** logits and incremental decode must stay within versioned tolerances against the independent reference; covered by model and GPU differential tests.
- **Invalid or untrusted artifacts:** unknown architecture, checksum mismatch and unsupported configuration must be rejected without executing model code; covered by loader tests.
- **Misleading benchmarks:** warm-up, synchronization, environment and baseline must be recorded; covered by benchmark manifest tests and a review-only benchmark gate.

---

### Task 1: Workspace, license and support manifest

**Files:**
- Create: `Cargo.toml`
- Create: `LICENSE`
- Create: `README.md`
- Create: `docs/support-matrix.md`
- Create: `docs/benchmark-methodology.md`
- Create: `crates/runtime-core/Cargo.toml`
- Create: `crates/runtime-core/src/lib.rs`
- Test: `crates/runtime-core/tests/workspace_metadata.rs`

**Interfaces:**
- Produces a Cargo workspace and a support manifest consumed by every later backend and benchmark task.

- [ ] **Step 1: Write the failing metadata tests**

  Assert that the workspace declares the core crate, `LICENSE` contains GPL-2.0-only text, the support matrix distinguishes planned/tested/supported, and the benchmark document requires hardware and baseline fields.

- [ ] **Step 2: Run the metadata tests and verify they fail**

  Run: `cargo test -p runtime-core --test workspace_metadata -v`

  Expected: FAIL because the workspace, license and documents do not exist.

- [ ] **Step 3: Add the workspace and documents**

  Use a virtual Cargo workspace, add the core crate, write the full GPL-2.0-only license text, and document T4 as the first smoke target without claiming universal NVIDIA support.

- [ ] **Step 4: Run the metadata tests and verify they pass**

  Run: `cargo test -p runtime-core --test workspace_metadata -v`

  Expected: PASS.

- [ ] **Step 5: Commit the foundation**

  Run: `git add Cargo.toml LICENSE README.md docs crates/runtime-core && git commit -m "chore: establish runtime workspace and support policy"`

### Task 2: Core device, dtype, layout and error contracts

**Files:**
- Modify: `crates/runtime-core/src/lib.rs`
- Create: `crates/runtime-core/src/error.rs`
- Create: `crates/runtime-core/src/tensor.rs`
- Create: `crates/runtime-core/src/capability.rs`
- Test: `crates/runtime-core/tests/contracts.rs`

**Interfaces:**
- Produces `DType`, `Device`, `Shape`, `Strides`, `Layout`, `TensorSpec`, `BackendCapabilities`, `BackendError` and `validate_tensor_spec(&TensorSpec) -> Result<(), BackendError>`.
- `BackendCapabilities` reports supported dtypes, layouts, operations, memory limits and whether deterministic execution is promised.

- [ ] **Step 1: Write failing contract tests**

  Cover valid contiguous tensors, non-contiguous strides, zero/negative dimensions, checked byte-size overflow, unsupported dtype, invalid device ordinal, aliasing metadata and exact error categories.

- [ ] **Step 2: Run the contract tests to verify failure**

  Run: `cargo test -p runtime-core --test contracts -v`

  Expected: FAIL because the public types and validation function are absent.

- [ ] **Step 3: Implement the value types and validation**

  Use fixed-width integers for serialized dimensions and explicit enums for dtype/device. Check arithmetic with `checked_*`, keep error values structured, and do not expose backend-specific handles.

- [ ] **Step 4: Run the contract tests**

  Run: `cargo test -p runtime-core --test contracts -v`

  Expected: PASS.

- [ ] **Step 5: Commit the contract boundary**

  Run: `git add crates/runtime-core && git commit -m "feat: define tensor and backend contracts"`

### Task 3: Safe model artifact loading

**Files:**
- Create: `crates/runtime-model/Cargo.toml`
- Create: `crates/runtime-model/src/lib.rs`
- Create: `crates/runtime-model/src/config.rs`
- Create: `crates/runtime-model/src/weights.rs`
- Create: `crates/runtime-model/src/manifest.rs`
- Modify: `Cargo.toml`
- Test: `crates/runtime-model/tests/loading.rs`
- Test fixtures: `tests/fixtures/tiny_decoder/`

**Interfaces:**
- Produces `ModelConfig::from_json(&[u8]) -> Result<ModelConfig, ModelLoadError>` and `Weights::from_safetensors(path: &Path, expected: &ModelConfig) -> Result<Weights, ModelLoadError>`.
- Rejects unknown architecture, missing tensors, wrong shapes/dtypes, checksum mismatch, duplicate names and unsupported tokenizer/template metadata.

- [ ] **Step 1: Write failing loader tests**

  Include a valid tiny decoder fixture, wrong tensor shape, missing tensor, unknown architecture, malformed JSON, checksum mismatch and a fixture containing a code-like extra file that must never be executed.

- [ ] **Step 2: Run the loader tests to verify failure**

  Run: `cargo test -p runtime-model --test loading -v`

  Expected: FAIL because the crate and loader types are absent.

- [ ] **Step 3: Implement configuration and safetensors validation**

  Parse only the declared schema, validate names and dimensions before allocating, use the safetensors reader without dynamic model-code execution, and return structured errors.

- [ ] **Step 4: Run the loader tests**

  Run: `cargo test -p runtime-model --test loading -v`

  Expected: PASS.

- [ ] **Step 5: Commit artifact loading**

  Run: `git add Cargo.toml crates/runtime-model tests/fixtures/tiny_decoder && git commit -m "feat: validate decoder model artifacts"`

### Task 4: CPU reference transformer

**Files:**
- Create: `crates/runtime-reference/Cargo.toml`
- Create: `crates/runtime-reference/src/lib.rs`
- Create: `crates/runtime-reference/src/ops.rs`
- Create: `crates/runtime-reference/src/decoder.rs`
- Modify: `Cargo.toml`
- Test: `crates/runtime-reference/tests/ops.rs`
- Test: `crates/runtime-reference/tests/decoder.rs`

**Interfaces:**
- Produces `ReferenceDecoder::new(config, weights)`, `forward(&self, token_ids, positions) -> Result<Logits, ReferenceError>`, and `forward_with_kv_cache(...)` for later differential checks.
- Supports only the declared tiny decoder operators: embedding, linear, RMSNorm, RoPE, causal softmax attention, SwiGLU, residual and logits projection.

- [ ] **Step 1: Write failing operator and model tests**

  Test analytic small matrices, RMSNorm, causal masking, RoPE rotation, repeated embedding IDs, finite logits, future-token isolation for earlier outputs, full-sequence versus incremental decode, and tiny fixture output against a high-precision independent reference.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-reference --tests -v`

  Expected: FAIL because the reference implementation is absent.

- [ ] **Step 3: Implement the smallest clear CPU reference**

  Prefer simple checked loops and FP64 test paths over premature vectorization. Keep causal mask and position semantics explicit. Do not add sampling, quantization or arbitrary architectures.

- [ ] **Step 4: Run the reference tests**

  Run: `cargo test -p runtime-reference --tests -v`

  Expected: PASS with declared absolute/relative tolerances.

- [ ] **Step 5: Run the full CPU gate**

  Run: `cargo test --workspace --all-targets -v`

  Expected: PASS.

- [ ] **Step 6: Commit the CPU correctness path**

  Run: `git add Cargo.toml crates/runtime-reference && git commit -m "feat: add reference decoder execution"`

### Task 5: Backend adapter and capability selection

**Files:**
- Create: `crates/runtime-backend/Cargo.toml`
- Create: `crates/runtime-backend/src/lib.rs`
- Create: `crates/runtime-backend/src/backend.rs`
- Create: `crates/runtime-backend/src/selection.rs`
- Modify: `Cargo.toml`
- Test: `crates/runtime-backend/tests/selection.rs`

**Interfaces:**
- Produces `Backend` trait, `BackendSession`, `BackendSelection::request(device, required_caps)`, and explicit `BackendError::UnsupportedCapability`.
- CPU reference is selectable; no implicit fallback occurs when a GPU backend was requested.

- [ ] **Step 1: Write failing selection tests**

  Assert explicit CPU selection, rejected unsupported dtype/layout/op, rejected unavailable GPU, capability introspection, and no silent fallback.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-backend --test selection -v`

  Expected: FAIL because the backend contract and selector are absent.

- [ ] **Step 3: Implement the source-level backend contract**

  Keep the trait narrow and versionable. Pass `TensorSpec` and opaque internal session data rather than exposing CUDA types. State ownership and synchronization preconditions in Rust docs.

- [ ] **Step 4: Run the selection tests**

  Run: `cargo test -p runtime-backend --test selection -v`

  Expected: PASS.

- [ ] **Step 5: Commit backend selection**

  Run: `git add Cargo.toml crates/runtime-backend && git commit -m "feat: add capability-based backend selection"`

### Task 6: GPU adapter preflight and smoke path

**Files:**
- Create: `crates/backend-nvidia/Cargo.toml`
- Create: `crates/backend-nvidia/src/lib.rs`
- Create: `crates/backend-nvidia/src/preflight.rs`
- Create: `crates/backend-nvidia/src/cuda_adapter.rs`
- Create: `docs/nvidia-install.md`
- Test: `crates/backend-nvidia/tests/preflight.rs`
- Test: `crates/backend-nvidia/tests/gpu_smoke.rs`

**Interfaces:**
- Produces `NvidiaEnvironment::detect() -> Result<NvidiaEnvironment, NvidiaError>`, `NvidiaEnvironment::support_status()`, and a GPU backend implementing the Task 5 contract.
- The first supported smoke environment is the exact NVIDIA T4/driver/runtime/toolchain combination recorded by the preflight manifest; unsupported combinations fail clearly.

- [ ] **Step 1: Write failing preflight tests**

  Test missing driver, mismatched runtime, unavailable library, unsupported compute capability and successful capability reporting using mocked command/library metadata. Keep real GPU tests separately marked.

- [ ] **Step 2: Run preflight tests to verify failure**

  Run: `cargo test -p backend-nvidia --test preflight -v`

  Expected: FAIL because the adapter and detection code are absent.

- [ ] **Step 3: Implement isolated GPU preflight and adapter**

  Use a small optional crate/feature, map foreign errors to structured Rust errors, keep handles and `unsafe` inside the adapter, and record driver/runtime/device/dtype capabilities. Do not add NCCL or custom kernels.

- [ ] **Step 4: Run preflight tests**

  Run: `cargo test -p backend-nvidia --test preflight -v`

  Expected: PASS without requiring a GPU.

- [ ] **Step 5: Run the real GPU smoke test when an approved runner exists**

  Run: `cargo test -p backend-nvidia --test gpu_smoke -- --ignored --nocapture`

  Expected: PASS only on a recorded supported NVIDIA environment; otherwise report PENDING, not PASS.

- [ ] **Step 6: Commit the isolated GPU path**

  Run: `git add crates/backend-nvidia docs/nvidia-install.md && git commit -m "feat: add explicit NVIDIA backend preflight"`

### Task 7: Inference session and local CLI

**Files:**
- Create: `crates/runtime-inference/Cargo.toml`
- Create: `crates/runtime-inference/src/lib.rs`
- Create: `crates/runtime-inference/src/session.rs`
- Create: `crates/runtime-inference/src/generation.rs`
- Create: `crates/runtime-cli/Cargo.toml`
- Create: `crates/runtime-cli/src/main.rs`
- Test: `crates/runtime-inference/tests/session.rs`
- Test: `crates/runtime-cli/tests/cli.rs`

**Interfaces:**
- Produces `InferenceSession::load(model_path, backend_request)`, `prefill(&mut self, token_ids)`, `decode_one(&mut self)`, `logits()`, and `close()` with explicit errors.
- CLI accepts a validated model path and token IDs, reports backend/device and emits deterministic logits or generated token IDs; sampling is not part of the first correctness path.

- [ ] **Step 1: Write failing session tests**

  Cover one request, empty/too-long input, model/backend mismatch, prefill/decode equivalence, deterministic repeated execution and cleanup after an error.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-inference --test session -v`

  Expected: FAIL because the session types are absent.

- [ ] **Step 3: Implement the session over the reference and selected backend**

  Keep one request and static shapes first. Make prefill/decode accounting explicit; avoid continuous batching, prefix sharing, eviction and async scheduling.

- [ ] **Step 4: Run CPU session tests and CLI tests**

  Run: `cargo test -p runtime-inference --test session -v && cargo test -p runtime-cli --test cli -v`

  Expected: PASS.

- [ ] **Step 5: Run GPU differential tests when the recorded runner exists**

  Run: `cargo test -p runtime-inference --test session --features nvidia -- --ignored --nocapture`

  Expected: GPU logits and incremental decode match the CPU/reference envelope; unavailable hardware is PENDING.

- [ ] **Step 6: Commit the first vertical serving path**

  Run: `git add crates/runtime-inference crates/runtime-cli && git commit -m "feat: add single-request inference session"`

### Task 8: Benchmark harness and evidence artifacts

**Files:**
- Create: `crates/runtime-bench/Cargo.toml`
- Create: `crates/runtime-bench/src/main.rs`
- Create: `crates/runtime-bench/src/manifest.rs`
- Create: `benchmarks/README.md`
- Create: `benchmarks/baselines/.gitkeep`
- Test: `crates/runtime-bench/tests/manifest.rs`

**Interfaces:**
- Produces `BenchmarkManifest` containing commit, model/checksum, hardware, driver/runtime, dtype, batch, context, warm-up, repetitions, synchronization method and baseline.
- Produces separate measurements for prefill, decode, memory and queue time; never combines them into an unqualified speed claim.

- [ ] **Step 1: Write failing manifest tests**

  Assert required fields, rejection of missing hardware/baseline, stable JSON serialization and distinction between measured, tested, planned and unsupported.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-bench --test manifest -v`

  Expected: FAIL because the manifest types are absent.

- [ ] **Step 3: Implement the benchmark harness**

  Separate warm-up from measured iterations, synchronize the selected backend correctly, record median and percentile samples, and write a manifest beside results. Do not define a universal winner threshold before collecting noise data.

- [ ] **Step 4: Run manifest tests**

  Run: `cargo test -p runtime-bench --test manifest -v`

  Expected: PASS.

- [ ] **Step 5: Run a CPU benchmark smoke test**

  Run: `cargo run -p runtime-bench -- --backend cpu --fixture tiny_decoder --warmup 2 --repetitions 5`

  Expected: Produce a complete manifest and measurements, clearly labeled CPU smoke rather than GPU evidence.

- [ ] **Step 6: Run the NVIDIA benchmark only on a recorded runner**

  Run: `cargo run -p runtime-bench --features nvidia -- --backend nvidia --fixture tiny_decoder --warmup 10 --repetitions 30`

  Expected: Produce an environment-bound report; no claim of superiority is made unless a matched baseline is present.

- [ ] **Step 7: Commit benchmark evidence tooling**

  Run: `git add crates/runtime-bench benchmarks && git commit -m "feat: add reproducible inference benchmarks"`

### Task 9: Release gate, documentation and license audit

**Files:**
- Modify: `README.md`
- Modify: `docs/support-matrix.md`
- Create: `docs/release-checklist.md`
- Create: `docs/dependency-licenses.md`
- Create: `docs/model-artifacts.md`
- Create: `SECURITY.md`
- Create: `CONTRIBUTING.md`
- Create: `NOTICE`

**Interfaces:**
- Publishes the distinction between measured, tested, supported, planned and unsupported.
- Publishes the exact model artifact provenance, dependency licenses, CUDA redistribution decision and known limitations.

- [ ] **Step 1: Write the release checklist**

  Require workspace tests, CPU correctness, GPU smoke where claimed, differential logits, malformed artifact tests, benchmark manifest, support-matrix update, license audit and independent review.

- [ ] **Step 2: Run every applicable gate**

  Run: `cargo test --workspace --all-targets -v`

  Run GPU-only tests and benchmark commands only on the recorded environment; attach their outputs to the release evidence.

- [ ] **Step 3: Audit dependencies and model artifacts**

  Record crate licenses, CUDA/cuBLAS/cuDNN terms, model/tokenizer terms, checksums and whether redistribution is permitted. Any unresolved license question blocks a public binary release, not necessarily local development.

- [ ] **Step 4: Publish only verified support claims**

  Update README and support matrix so unsupported GPUs, missing runners and unmeasured performance remain explicit.

- [ ] **Step 5: Commit the release gate**

  Run: `git add README.md docs SECURITY.md CONTRIBUTING.md NOTICE && git commit -m "docs: add support and release evidence policy"`

## Final verification

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run `cargo clippy --workspace --all-targets --all-features -- -D warnings` in the declared toolchain.
- [ ] Run `cargo test --workspace --all-targets -v`.
- [ ] Run the GPU smoke and benchmark only on the recorded NVIDIA environment, or mark them pending.
- [ ] Confirm no README claim says “faster than everyone” without a matched benchmark artifact.
- [ ] Confirm the first release does not include training, NCCL, distributed modes or unsupported backends accidentally.
