# Release checklist

Snapshot: 2026-12-16, `Cargo.lock` SHA-256
`bd71557a3904b8aeb8dec9adf4e3205d6f59baa259fca5a6b762511a6d10586d`.
Release mode approved by project owner (2026-12-16): **source-only** publication on GitHub (`joinvistrio/rust-gpu-runtime`), with no NVIDIA or ggml binaries bundled.

## Completed

- [x] Frozen code commit `6fc63f9de008bc67b8df13b3813ee0eee92aa9f2` validated cleanly on both hosts (clean git tree, no `+dirty`).
- [x] `cargo fmt --check`; `clippy -D warnings` with `--all-features` and `--no-default-features` (`aarch64` offline/locked and `x86_64` T4 host).
- [x] Workspace tests on `6fc63f9` (`aarch64`): `--all-features` 82 pass / 12 ignored; `--no-default-features` 80 pass / 5 ignored; `GGML_STRUCTURAL_DIR` 41 pass / 10 ignored; CLI CPU `[6, 4]`; bench CPU clean revision without `+dirty`.
- [x] Real GPU run on clean clone of `6fc63f9` (Colab Tesla T4, SM 7.5, driver 580.82.07, CUDA 13.0, Ubuntu 24.04.5 x86_64, with `.git` present): workspace both profiles 165 pass / 0 fail / 17 ignored; all 11 real GPU tests pass (`gpu_environment_probe`, `cublas_smoke` 1/1, `cuda_lifecycle` 6/6, `cuda_decoder_gpu` `GPU_DECODER_DIFF_PASS` `max_kv_err=9.098e-8` `generated=[6, 4]`, `runtime-inference` parity, `runtime-cli` JSON `execution: ggml-cuda-kv-cache`); bench JSONs (`bench-nvidia-t4-6fc63f9.json` and `bench-cpu-t4host-6fc63f9.json`) record `6fc63f9` without `+dirty`. Earlier dirty-tree / missing-`.git` failures did not recur on the clean clone.
- [x] CPU KV cache reviewed; benchmark provenance regression fixed.
- [x] NVIDIA dependency graph selected: `cudarc 0.19.10` optional (`cuda-adapter`), features `std, driver, cublas, cuda-12080, dynamic-loading`; `ggml` pinned `4b326040...` (MIT, built locally by user).
- [x] GPU executor implemented (`tools/ggml-cuda-exec`, `cuda_decoder.rs`), CUDA-only, no silent CPU fallback.
- [x] All 24 registry `.crate` archives re-hashed against `Cargo.lock` (24/24 verified).
- [x] Dependency vulnerability and policy scan on `6fc63f9` (2026-12-16): `cargo-audit 0.23.0` against RustSec DB (`1651` advisories) -> `0` vulnerabilities, `0` warnings across all 32 lockfile entries; `cargo-deny 0.22.3` (`--all-features --locked`) -> `advisories`, `licenses` (`GPL-2.0-only`, `MIT`, `Apache-2.0`, `ISC`, `Unicode-3.0`), and `sources` (`crates.io-index`) OK, `0` duplicate crate versions.
- [x] Raw Colab T4 evidence bundles archived and SHA-256 verified (`t4-release-evidence.tar.gz` `c908a5b3...e622`, `t4-clean-6fc63f9-evidence.tar.gz` `83049aed...a6c4`, `aarch64-commit-6fc63f9-checks.log` `7989f2a3...010e`).
- [x] CUDA 13.0.3 EULA archived (`167c8c0c...7216`) and diffed against 12.8.1 (see `docs/dependency-licenses.md`): no change in the reviewed clauses.
- [x] Fixture regenerated in a disposable copy: all four files byte-identical (see `docs/model-artifacts.md`).
- [x] Support matrix limited to CPU + T4 experimental opt-in.
- [x] Distribution mode decided by project owner (2026-12-16): **source-only release** on GitHub (no CUDA/ggml binaries or vendored third-party code).
- [x] Fixture authorship and rights accepted by project owner (2026-12-16): `tools/reference_oracle.py` and `tests/fixtures/oracle_decoder/*` are project-authored synthetic artifacts under `GPL-2.0-only` (see `docs/model-artifacts.md`).
- [x] Explicit user authorization for public GitHub publication under `joinvistrio` received (2026-12-16).

## Out of scope for this source-only release (required before any binary or crates.io release)

- Binary/container redistribution remains unapproved (`GPL-2.0-only` vs NVIDIA SDK terms require legal review before shipping binaries).
- Full bundled third-party license texts (MIT for 22 crates, ISC `libloading`, Unicode-3.0 `unicode-ident`, MIT `ggml`) must be assembled before any binary or vendored release.
- Workspace crates use internal `path = "../..."` dependencies without `version` or `publish = false`; publishing individual crates to `crates.io` requires explicit versions or `publish = false` declarations.

## Residual risks (non-blocking for a source release, kept documented)

- `tools/ggml-cuda-exec/build.py` trusts the `--source` tree; hash verification happens in `tools/ggml-structural/prepare.py`.
- External consumers must set rpath or `LD_LIBRARY_PATH` for the ggml shared library directories.
- Only one GPU (Tesla T4, SM 7.5, driver 580.82.07, CUDA 13.0) was validated; CUDA 12.x driver floors are tested by parser only.
- Benchmark is a smoke run without external baseline; no performance claim.
- Build host (`aarch64`) differs from GPU validation host (`x86_64`); no byte-reproducible binary build or binary SBOM.
- Test adjustments in `crates/runtime-cli/tests/cli.rs` and `crates/runtime-bench/tests/cli.rs` passed on both `aarch64` and T4 clean runs, and were outside the packaging audit scope.
