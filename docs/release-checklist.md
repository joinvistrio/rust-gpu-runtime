# Release checklist

Snapshot: 2026-12-15, `Cargo.lock` SHA-256
`bd71557a3904b8aeb8dec9adf4e3205d6f59baa259fca5a6b762511a6d10586d`.
This is a pre-publication audit, not a release approval. No commit, tag,
package or publication was made by this documentation update.

## Completed (evidence reported by coordinator, accepted by independent technical review)

- [x] `cargo fmt --check`; `clippy -D warnings` with `--all-features` and `--no-default-features` (aarch64, offline/locked).
- [x] Workspace tests: `--all-features` 82 pass / 12 ignored; `--no-default-features` 80 pass / 5 ignored; `GGML_STRUCTURAL_DIR` 44 pass / 10 ignored.
- [x] CPU KV cache reviewed; benchmark provenance regression fixed.
- [x] NVIDIA dependency graph selected: cudarc 0.19.10 optional (`cuda-adapter`), features `std, driver, cublas, cuda-12080, dynamic-loading`; ggml pinned `4b326040...` (MIT).
- [x] GPU executor implemented (`tools/ggml-cuda-exec`, `cuda_decoder.rs`), CUDA-only, no silent CPU fallback.
- [x] Real GPU run (Colab Tesla T4, SM 7.5, driver 580.82.07, CUDA 13.0, Ubuntu 24.04.5 x86_64): preflight, probe, cublas_smoke 1/1, cuda_lifecycle 6/6, cuda_decoder_gpu, runtime-inference parity, CLI `[6, 4]`, benchmark smoke.
- [x] All 24 registry `.crate` archives re-hashed against the current lock (2026-12-15).
- [x] Support matrix limited to CPU + T4 experimental opt-in.
- [x] Raw Colab T4 logs archived and inspected (2026-12-15) in
  `/var/lib/openbot/OpenBot/Shared/JoinVistrio-OSS/vault/projetos/rust-gpu-runtime/evidencias-t4-2026-12-15/`
  (`t4-release-evidence.tar.gz` c908a5b3…e622). Confirmed in the raw logs:
  `cuda_exec_run.log` GPU_DECODER_DIFF_PASS max_kv_err=9.098e-8 generated=[6, 4];
  `t4-preflight-verify.log` cublas_smoke 1/1 and cuda_lifecycle 6/6 ok;
  `e2e_t4.log` gpu_environment_probe, preflight 5/5, lib 6/6,
  nvidia_session_matches_cpu_prefill_decode_and_rollback, nvidia_cli_generates_matching_json_output ok,
  CLI JSON `execution: ggml-cuda-kv-cache`, `generated: [6,4]`.
  `host-env.txt`: Tesla T4, driver 580.82.07, CUDA 13.0, Ubuntu 24.04.5; dpkg
  cuda-libraries-13-0 13.0.3-1, cuda-nvcc-13-0 13.0.88-1, cuda-cudart-13-0 13.0.96-1,
  libcublas-13-0 13.1.1.3-1.
- [x] CUDA 13.0.3 EULA archived (167c8c0c…7216) and compared with 12.8.1 (see dependency-licenses.md): no change in the reviewed clauses.
- [x] Fixture regenerated in a disposable copy: all four files byte-identical (see model-artifacts.md).

## Blockers before asking for publication authorization

- [ ] Freeze one commit and record its hash; re-run fmt/clippy/tests on exactly that revision (current numbers are from a working tree).
- [ ] Decide distribution mode: source-only release (recommended, no CUDA/ggml binaries) vs any binary/container; GPL-2.0-only vs NVIDIA SDK terms remain unresolved for binaries.
- [ ] Assemble full third-party license texts (MIT for 22 crates, ISC libloading, Unicode-3.0 for unicode-ident, MIT ggml) for any binary or vendored release.
- [ ] Fixture authorship/rights acceptance by the project owner (technical reproduction is done).
- [ ] Explain or rerun the T4 failures seen in the raw logs: `t4-rust-tests.log` and
  `t4-ws-full.log` record FAILED `runtime-bench` tests (`cli_emits_manifest_and_rejects_gpu_and_bad_flags`,
  `cpu_run_is_reproducible_metadata_without_claiming_a_comparison`: "git metadata unavailable",
  i.e. the Colab copy had no `.git`). `t4-preflight-verify.log` also has one older
  `gpu_decoder_execution_gate` FAILED run (ExecutionAdapterUnavailable) before the later passes.
  These look environmental, not numerical, but the T4 workspace run is not a clean pass.
- [ ] The T4 bench JSONs record `observed_source_revision b2e228d3…+dirty`: GPU evidence comes from an
  uncommitted tree. Rerun the GPU gates on the frozen commit, or record the dirty-tree diff hash
  against it.
- [ ] Specific user authorization for repository/tag/package publication.

## Residual risks (non-blocking for a source release, must stay documented)

- `tools/ggml-cuda-exec/build.py` trusts the `--source` tree; hash verification happens in `ggml-structural/prepare.py`.
- External consumers must set rpath or `LD_LIBRARY_PATH` for the three ggml library dirs.
- Only one GPU (T4) and one driver/CUDA pair validated; CUDA 12.x driver floors are tested by parser only.
- Benchmark is a smoke run without baseline; no performance claim.
- Build host (aarch64) differs from GPU validation host (x86_64); no byte-reproducible build or binary SBOM.
- Vulnerability scan (`cargo audit`/`deny`) not run in this audit.
