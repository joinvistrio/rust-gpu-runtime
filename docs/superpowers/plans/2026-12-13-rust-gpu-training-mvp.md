# Rust GPU Training MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a separately executed, correctness-first single-device training mode for the same declared decoder-only transformer after the inference contracts and CPU reference are stable.

**Architecture:** Reuse model artifacts and tensor/backend contracts from the inference plan, but keep training state and scheduling separate from serving. Start with a tiny synthetic next-token task on CPU FP32, compare gradients and updates to an independent reference, then add one recorded NVIDIA GPU backend and only later consider mixed precision or distributed training.

**Tech Stack:** Rust stable, Cargo workspace, the approved inference crates, `safetensors`, versioned JSON manifests, one pinned Rust autograd/optimizer dependency selected during preflight, optional NVIDIA backend, GPL-2.0-only project code.

**Spec:** `docs/superpowers/specs/2026-12-13-rust-gpu-ai-runtime-design.md`

## Global Constraints

- Training is a separate mode and never runs concurrently with serving on the same process/GPU in the MVP.
- CPU FP32 is the correction reference; FP64 finite-difference checks are used for selected small operators.
- The first task is tiny synthetic next-token training, not pretraining a useful language model.
- Fine-tuning, LoRA/QLoRA, mixed precision, quantization, activation checkpointing and distributed training are later milestones.
- Checkpoints include model, optimizer, scheduler, RNG, step and data position; partial checkpoints are rejected.
- No claim of training speed or convergence superiority is made without matched reference measurements.
- Colab may provide a later smoke runner, but a T4 result does not establish all-NVIDIA support.
- Project source is `GPL-2.0-only`; dependency, framework and model licenses are audited separately.

## Review Focus

- **Wrong causal semantics:** future tokens must not affect earlier outputs or the selected next-token loss; covered by causal-mask and gradient-isolation tests.
- **Incorrect optimizer state:** AdamW bias correction, decoupled weight decay, step count and update ordering must match the independent reference; covered by optimizer differential tests.
- **Bad accumulation/scaling:** accumulated gradients must equal the effective token-weighted batch, with unscale before clipping; covered by accumulation tests.
- **Broken resume:** continuous N steps must match K steps plus save/restart for the declared determinism envelope; covered by interruption and corruption tests.
- **Memory and non-finite states:** NaN/Inf, overflow and allocator pressure must become explicit errors or skipped updates according to policy; covered by finiteness and failure tests.

---

### Task 1: Choose and pin the training dependency contract

**Files:**
- Create: `docs/training-dependency-decision.md`
- Modify: `Cargo.toml`
- Modify: `crates/runtime-model/Cargo.toml`
- Test: `tests/training_dependency_metadata.rs`

**Interfaces:**
- Produces a versioned decision naming the autograd, tensor and optimizer dependency, its license, feature flags, supported devices, allocation model and checkpoint limitations.
- Produces an internal adapter boundary so training code does not expose dependency-specific types publicly.

- [ ] **Step 1: Write failing decision tests**

  Require the decision document to name one exact dependency/version, license, CPU behavior, GPU behavior, optimizer API, checkpoint behavior and known unsupported features.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test --test training_dependency_metadata -v`

  Expected: FAIL because no dependency decision exists.

- [ ] **Step 3: Select and pin the dependency after a local API/licence preflight**

  Prefer the smallest mature Rust-compatible path that provides reverse-mode autograd and AdamW semantics needed by the tiny decoder. If no candidate meets the contract, record the blocker rather than creating a universal autograd system in this task.

- [ ] **Step 4: Run the metadata tests**

  Run: `cargo test --test training_dependency_metadata -v`

  Expected: PASS.

- [ ] **Step 5: Commit the dependency decision**

  Run: `git add Cargo.toml crates/runtime-model/Cargo.toml docs/training-dependency-decision.md tests/training_dependency_metadata.rs && git commit -m "docs: pin training backend contract"`

### Task 2: Training state and synthetic data contracts

**Files:**
- Create: `crates/runtime-training/Cargo.toml`
- Create: `crates/runtime-training/src/lib.rs`
- Create: `crates/runtime-training/src/data.rs`
- Create: `crates/runtime-training/src/state.rs`
- Create: `crates/runtime-training/src/errors.rs`
- Modify: `Cargo.toml`
- Test: `crates/runtime-training/tests/data_state.rs`

**Interfaces:**
- Produces `TrainingConfig`, `SyntheticBatch`, `DataCursor`, `TrainingState`, `TrainStepMetrics` and `validate_training_config(&TrainingConfig) -> Result<(), TrainingError>`.
- `TrainingState` records step, epoch, RNG seeds, data cursor, effective token count and finite loss/gradient status.

- [ ] **Step 1: Write failing state/data tests**

  Cover deterministic batch generation, padding/valid-token masks, token-weighted loss count, invalid batch dimensions, cursor advancement and serialization round trip.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-training --test data_state -v`

  Expected: FAIL because the training crate and contracts are absent.

- [ ] **Step 3: Implement deterministic synthetic data and state validation**

  Use fixed seeds supplied by `TrainingConfig`, keep padding excluded from the valid-token count, and reject overflows or invalid sequence lengths before execution.

- [ ] **Step 4: Run the tests**

  Run: `cargo test -p runtime-training --test data_state -v`

  Expected: PASS.

- [ ] **Step 5: Commit the training contracts**

  Run: `git add Cargo.toml crates/runtime-training && git commit -m "feat: define deterministic training state"`

### Task 3: Independent operator and gradient checks

**Files:**
- Create: `crates/runtime-training/src/gradcheck.rs`
- Create: `crates/runtime-training/src/reference_update.rs`
- Test: `crates/runtime-training/tests/gradients.rs`
- Test: `crates/runtime-training/tests/optimizer.rs`

**Interfaces:**
- Produces `finite_difference_directional_check(...) -> Result<GradientReport, TrainingError>` and `reference_adamw_step(...) -> ReferenceUpdate` for tiny FP64/FP32 fixtures.

- [ ] **Step 1: Write failing gradient and optimizer tests**

  Test linear, embedding with repeated IDs, RMSNorm, softmax/logsumexp, causal attention mask, residual and SwiGLU against finite differences or analytic expectations. Test AdamW bias correction, decoupled weight decay, epsilon and step count against a small independent implementation.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-training --test gradients -v && cargo test -p runtime-training --test optimizer -v`

  Expected: FAIL because the checks and reference update are absent.

- [ ] **Step 3: Implement the independent checks**

  Disable dropout and sampling, use central differences only at smooth points, report absolute and relative error, and keep the reference update independent from the production optimizer call.

- [ ] **Step 4: Run the tests**

  Run: `cargo test -p runtime-training --test gradients -v && cargo test -p runtime-training --test optimizer -v`

  Expected: PASS within versioned tolerances.

- [ ] **Step 5: Commit the mathematical gate**

  Run: `git add crates/runtime-training && git commit -m "test: add independent gradient and AdamW checks"`

### Task 4: CPU eager training loop and tiny-overfit

**Files:**
- Create: `crates/runtime-training/src/loop.rs`
- Create: `crates/runtime-training/src/optimizer.rs`
- Test: `crates/runtime-training/tests/tiny_overfit.rs`
- Test: `crates/runtime-training/tests/accumulation.rs`

**Interfaces:**
- Produces `Trainer::new(model, optimizer, config)`, `train_step(&mut self, batch) -> Result<TrainStepMetrics, TrainingError>`, `fit(&mut self, data)`, and `Trainer::state()`.

- [ ] **Step 1: Write failing training loop tests**

  Assert finite forward/backward/update, falling loss on a repeated tiny next-token fixture, no future-token leakage, accumulation over K microbatches matching one effective batch, clipping after accumulation and correct valid-token weighting.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-training --tests tiny_overfit accumulation -v`

  Expected: FAIL because the trainer is absent.

- [ ] **Step 3: Implement the CPU FP32 eager loop through the pinned adapter**

  Keep model, optimizer and scheduler state explicit. Apply unscale-before-clip only when a scaler exists; for the initial FP32 path, reject non-finite gradients and do not silently update corrupted parameters.

- [ ] **Step 4: Run the tiny-overfit and accumulation tests**

  Run: `cargo test -p runtime-training --tests tiny_overfit accumulation -v`

  Expected: PASS with a recorded loss envelope and finite state.

- [ ] **Step 5: Commit the CPU trainer**

  Run: `git add crates/runtime-training && git commit -m "feat: add CPU FP32 training loop"`

### Task 5: Checkpoint, resume and failure injection

**Files:**
- Create: `crates/runtime-training/src/checkpoint.rs`
- Create: `docs/training-checkpoint-schema.md`
- Test: `crates/runtime-training/tests/checkpoint.rs`
- Test: `crates/runtime-training/tests/checkpoint_failures.rs`

**Interfaces:**
- Produces `CheckpointWriter::save_atomic(state, path)`, `CheckpointReader::load(path) -> Result<TrainingState, CheckpointError>` and a versioned manifest compatible with the design spec.

- [ ] **Step 1: Write failing checkpoint tests**

  Compare continuous N-step training with K steps plus save/restart plus remaining steps. Inject interruption before, during and after write; test truncation, checksum mismatch, wrong schema and disk/error simulation.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-training --test checkpoint -v && cargo test -p runtime-training --test checkpoint_failures -v`

  Expected: FAIL because checkpoint code is absent.

- [ ] **Step 3: Implement atomic checkpoint write and strict load**

  Write a temporary snapshot, flush and synchronize as supported by the platform, rename atomically, checksum all declared files, and preserve the last known-good checkpoint if a write fails. Never deserialize executable code.

- [ ] **Step 4: Run checkpoint tests**

  Run: `cargo test -p runtime-training --test checkpoint -v && cargo test -p runtime-training --test checkpoint_failures -v`

  Expected: PASS within the declared determinism/tolerance envelope.

- [ ] **Step 5: Commit recovery support**

  Run: `git add crates/runtime-training docs/training-checkpoint-schema.md && git commit -m "feat: add resumable training checkpoints"`

### Task 6: Single-GPU training adapter

**Files:**
- Modify: `crates/runtime-training/src/lib.rs`
- Create: `crates/runtime-training/src/device.rs`
- Test: `crates/runtime-training/tests/gpu_training.rs`
- Modify: `docs/support-matrix.md`

**Interfaces:**
- Produces `TrainingDevice::from_backend(request)` and a GPU trainer path that uses the same state/checkpoint contracts as CPU without concurrent serving.

- [ ] **Step 1: Write the ignored GPU differential test**

  Compare CPU and GPU forward/loss/gradients/updates on the tiny fixture, verify no NaN/Inf, and record peak memory and environment metadata.

- [ ] **Step 2: Run the test before a GPU implementation**

  Run: `cargo test -p runtime-training --test gpu_training -- --ignored --nocapture`

  Expected: FAIL or PENDING because GPU training is not implemented or the recorded environment is absent.

- [ ] **Step 3: Implement the single-GPU adapter**

  Reuse the validated backend and pinned training dependency. Do not add AMP, activation checkpointing, NCCL or distributed state in this task.

- [ ] **Step 4: Run the GPU differential test on the recorded runner**

  Run: `cargo test -p runtime-training --test gpu_training -- --ignored --nocapture`

  Expected: PASS only when numerical and memory criteria are met; otherwise keep the environment out of the supported matrix.

- [ ] **Step 5: Commit the single-GPU training path**

  Run: `git add crates/runtime-training docs/support-matrix.md && git commit -m "feat: add single-GPU training mode"`

### Task 7: Training evidence and release gate

**Files:**
- Create: `crates/runtime-training/src/bench.rs`
- Create: `docs/training-benchmarks.md`
- Modify: `README.md`
- Modify: `docs/release-checklist.md`
- Test: `crates/runtime-training/tests/benchmark_manifest.rs`

**Interfaces:**
- Produces a training benchmark manifest with commit, model/checksum, hardware, driver/runtime, dtype, batch/microbatch, sequence length, warm-up, steps, loss and baseline.

- [ ] **Step 1: Write failing benchmark manifest tests**

  Reject missing hardware, baseline, loss, step-count or optimizer metadata, and distinguish CPU smoke, GPU tested and GPU supported.

- [ ] **Step 2: Run the tests to verify failure**

  Run: `cargo test -p runtime-training --test benchmark_manifest -v`

  Expected: FAIL because the manifest is absent.

- [ ] **Step 3: Implement evidence collection**

  Measure data wait, forward, backward, optimizer step, tokens/s, memory and loss; write the exact environment and command. Do not compare unlike batch sizes or call a smoke test a leadership result.

- [ ] **Step 4: Run the manifest tests and CPU smoke**

  Run: `cargo test -p runtime-training --test benchmark_manifest -v`

  Run: `cargo run -p runtime-training --bin train -- --backend cpu --fixture tiny_decoder --steps 10`

  Expected: PASS with a complete CPU evidence artifact and a falling-loss report for the fixture.

- [ ] **Step 5: Run GPU evidence only on the recorded runner**

  Run: `cargo run -p runtime-training --bin train --features nvidia -- --backend nvidia --fixture tiny_decoder --steps 50`

  Expected: Environment-bound report; no universal NVIDIA claim.

- [ ] **Step 6: Commit the training release gate**

  Run: `git add crates/runtime-training docs README.md && git commit -m "docs: add training evidence and release gate"`

## Final verification

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run `cargo clippy --workspace --all-targets --all-features -- -D warnings` in the declared toolchain.
- [ ] Run `cargo test --workspace --all-targets -v`.
- [ ] Run CPU tiny-overfit and resume tests.
- [ ] Run GPU tests only on the recorded environment, or mark them pending.
- [ ] Confirm serving is not started by the training binary and training is not started by the serving binary.
- [ ] Confirm no documentation claims universal support or superiority without matched evidence.
