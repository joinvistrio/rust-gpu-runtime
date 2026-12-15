# KV-cached decoder structural ggml graph integration

Continuation of Task 6 in the approved inference MVP (`docs/nvidia-decoder-options.md`),
extending the reviewed non-cached decoder structural bridge (`decoder_structural_*`)
with a metadata-only KV-cached decoder structural graph (`decoder_kv_structural_*`)
covering prefill (`past_len == 0`), single-token incremental decode (`past_len > 0, T = 1`),
and chunked continuation (`past_len > 0, T > 1`), still without numerical execution or CUDA SDK.

## Scope and ruling

- Use the same pinned, hash-verified ggml revision
  `4b326040f9303c302abf1ab9703261be2286b167` with all compute backends,
  dynamic plugins, examples, tests and optional fetches disabled.
- Preserve existing `structural_*` and `decoder_structural_*` C ABIs and
  `EmbeddingNorm*` / `StructuralGraph` / `DecoderGraph*` / `DecoderStructuralGraph`
  Rust APIs unchanged (fix only the minor tensor-shape comment nit at
  `crates/backend-nvidia/src/decoder_graph.rs:181` noted during independent review).
- Add KV-cached decoder structural graph APIs in `tools/ggml-structural/bridge.c` and
  `crates/backend-nvidia` (`src/decoder_kv_graph.rs`, re-exported from `src/lib.rs`)
  with zero new Cargo dependencies (`Cargo.lock` unchanged):
  - Pre-validation in both Rust and C:
    - Positive `i32` dimensions (`vocab`, `hidden`, `intermediate`, `num_layers <= 64`,
      `num_heads`, `max_seq`, `token_count`), `hidden % num_heads == 0`,
      `head_dim = hidden / num_heads >= 2` and even.
    - `0 <= past_len < max_seq`, `total_len = past_len + token_count <= max_seq`.
    - Finite positive `rms_norm_eps` and `rope_theta` before and after `f32` cast.
    - `token_ids` in `0..vocab`; `positions` strictly consecutive (`p[i] == p[i-1] + 1`),
      in `0..max_seq`, and `positions[0] >= past_len` (consistent with `ReferenceDecoder::forward_with_kv_cache`).
    - Checked F32/I32 byte arithmetic against `isize::MAX` / `PTRDIFF_MAX`, including
      full KV cache capacity `[hidden, max_seq]`, `[total_len, count]` mask,
      `[total_len, count, num_heads]` attention scores, and `[head_dim, num_heads, total_len]` values.
  - Per-layer KV cache topology in `ggml` (`no_alloc = true`, all `data == NULL`):
    - Persistent per-layer cache leaf tensors `k_cache` and `v_cache` of shape `[hidden, max_seq]` (F32).
    - Write slice views `k_dst = ggml_view_2d(k_cache, hidden, T, nb1, past_len * nb1)` and
      `v_dst = ggml_view_2d(v_cache, hidden, T, nb1, past_len * nb1)`.
    - Side-effect copies `k_cpy = ggml_cpy(k_rope, k_dst)` and `v_cpy = ggml_cpy(v_proj, v_dst)`,
      expanded into the `ggml_cgraph` BEFORE attention reads in each layer so every layer satisfies
      `index(k_cpy) < index(kq)` and `index(v_cpy) < index(v_cont) < index(kqv)`.
    - Read views `k_view = ggml_view_3d(k_cache, head_dim, num_heads, total_len, head_dim * 4, nb1, 0)`
      and `v_view = ggml_view_3d(v_cache, head_dim, num_heads, total_len, head_dim * 4, nb1, 0)`.
    - Attention over `[0..total_len)` keys/values with `causal_mask` of shape `[total_len, T]`,
      `SOFT_MAX` scale `1/sqrt(head_dim)`, `max_bias = 0`, and explicit `GGML_PREC_F32` on
      accumulator and `src[1]` for every `MUL_MAT`.
    - Exact graph node count: `4 + 34 * num_layers` (`72` nodes for 2-layer `oracle_decoder`).
  - Explicit payload accounting (`DecoderKvGraphPayload`): separates `weight_bytes`,
    `kv_cache_bytes`, `input_bytes`, and `activation_bytes` (metadata/allocator overhead excluded).
  - RAII `DecoderKvStructuralGraph` (`NonNull`, `!Send`, `!Sync`, `!Clone`, single `Drop`),
    and `execute()` always returns `Err(DecoderGraphError::ExecutorUnavailable)` with no CPU fallback.
- CUDA SDK download/installation, NVIDIA EULA acceptance, GPU execution, numerical upload/comparison,
  and publication remain outside this increment.

## Verification

1. Observe RED: add standalone Rust harness tests for `decoder_kv_structural_*` before
   updating `bridge.c`, and Cargo tests in `crates/backend-nvidia/tests/decoder_kv_graph_contract.rs`
   and `decoder_kv_structural_graph.rs` before adding `decoder_kv_graph.rs`.
2. Rebuild native `libggml-base.so` + `libstructural.so` in a fresh temporary
   directory (`coordinator-run3`) with all compute backends disabled; verify standalone
   harness tests PASS and `readelf -d` shows no CPU/CUDA backend dependency.
3. Run workspace `cargo test --offline --locked --workspace --all-targets --all-features`
   without `GGML_STRUCTURAL_DIR`, then native `backend-nvidia` tests with
   `GGML_STRUCTURAL_DIR` set to `coordinator-run3` (covering prefill `past_len=0`,
   incremental decode `past_len>0, T=1`, chunked continuation `past_len>0, T>1`,
   boundary `past_len + T == max_seq`, offset start positions, ownership after input drop,
   and repeated Drop cycles), plus `--no-default-features`.
4. Update and run `tools/ggml-structural/check_downstream.py` verifying `StructuralGraph`,
   `DecoderStructuralGraph`, and `DecoderKvStructuralGraph` (prefill + incremental decode)
   in an external Cargo consumer, plus clean-env exit 127 vs documented `LD_LIBRARY_PATH`
   exit 0 on the same binary.
5. Run `cargo clippy --offline --locked --workspace --all-targets --all-features -- -D warnings`
   (with and without `GGML_STRUCTURAL_DIR`), `cargo fmt --all -- --check`, and `git diff --check`.
6. Update `NATIVE.md`, `tools/ggml-structural/README.md`, `docs/implementation-progress.md`,
   and the shared vault note, then request independent technical review from `OSS Revisão Técnica`.
