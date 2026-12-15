# Full decoder structural ggml graph integration

Continuation of Task 6 in the approved inference MVP (`docs/nvidia-decoder-options.md`),
expanding the reviewed three-node structural bridge (`GET_ROWS -> RMSNorm -> MUL`)
to the full dense decoder-only transformer forward graph without KV cache or
numerical execution.

## Scope and ruling

- Use the same pinned, hash-verified ggml revision
  `4b326040f9303c302abf1ab9703261be2286b167` with all compute backends,
  dynamic plugins, examples, tests and optional fetches disabled.
- Preserve existing `structural_*` C ABI and `EmbeddingNorm*` / `StructuralGraph`
  Rust APIs unchanged.
- Add full decoder structural graph APIs in `tools/ggml-structural/bridge.c` and
  `crates/backend-nvidia` with zero new Cargo dependencies:
  - Embedding (`GET_ROWS`)
  - Per-layer attention (`RMS_NORM`, weighted `MUL`, Q/K/V `MUL_MAT`, `RESHAPE`,
    `ROPE` in `GGML_ROPE_TYPE_NORMAL`, `PERMUTE`, `QK` `MUL_MAT`, causal masked
    `SOFT_MAX` with scale `1/sqrt(head_dim)` and `max_bias = 0`, `V` permute +
    `CONT`, `PV` `MUL_MAT`, `PERMUTE` + `CONT_2D`, `O` `MUL_MAT`, residual `ADD`)
  - Per-layer SwiGLU FFN (`RMS_NORM`, weighted `MUL`, gate/up `MUL_MAT`,
    `UNARY/SILU`, `MUL`, down `MUL_MAT`, residual `ADD`)
  - Final weighted `RMS_NORM` and `lm_head` `MUL_MAT` logits `[vocab, count]`
  - Explicit `GGML_PREC_F32` accumulator and `src[1]` precision policy on every
    `MUL_MAT` node (verified via `ggml_prec_set_acc`/`ggml_prec_set_src` and
    `ggml_prec_get_acc`/`ggml_prec_get_src`)
  - Metadata-only arena (`no_alloc = true`), every tensor `data == NULL`
  - Numerical `execute()` always returns `ExecutorUnavailable`; no CPU fallback.
- CUDA SDK installation, NVIDIA EULA acceptance, GPU execution, KV-cache
  structural/runtime paths, numerical comparison and publication remain outside
  this increment.

## Verification

1. Observe RED: add standalone Rust harness tests for the new decoder ABI before
   updating `bridge.c`, and Cargo tests in `backend-nvidia` before adding
   `decoder_graph.rs`.
2. Rebuild native `libggml-base.so` + `libstructural.so` in a fresh temporary
   directory with all compute backends disabled; verify standalone harness tests
   PASS.
3. Run workspace `cargo test --offline --locked --workspace --all-targets --all-features`
   without `GGML_STRUCTURAL_DIR`, then native `backend-nvidia` tests with
   `GGML_STRUCTURAL_DIR` set to the fresh build (including `oracle_decoder`
   config `[8, 8, 12, 2, 2, 32]`, single-token `T=1`, single-head `Nh=1`,
   nonzero positions, ownership after input drop, and repeated Drop cycles).
4. Run `tools/ggml-structural/check_downstream.py` verifying both
   `StructuralGraph` and `DecoderStructuralGraph` in an external Cargo consumer,
   plus clean-env exit 127 vs documented `LD_LIBRARY_PATH` exit 0 on the same
   binary.
5. Run `cargo clippy --offline --locked --workspace --all-targets --all-features -- -D warnings`
   (with and without `GGML_STRUCTURAL_DIR`) and `cargo fmt --all -- --check`.
6. Request independent technical review from `OSS Revisão Técnica`.
