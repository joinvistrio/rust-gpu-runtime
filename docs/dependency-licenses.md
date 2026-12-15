# Dependency license audit: locked graph, optional cudarc and pinned ggml

Inspected 2026-12-13; updated 2026-12-15 for the current lock. Project code is GPL-2.0-only. This is a verified inventory
of declared licenses and packaged license texts, with unresolved release gates;
it is not a complete legal, vulnerability or binary audit.

## Scope and method

Root Cargo.lock SHA-256 (2026-12-15):
`bd71557a3904b8aeb8dec9adf4e3205d6f59baa259fca5a6b762511a6d10586d`
(previous audit: `966cd256...a3531`). The lock now contains 24 registry packages:
the 21 below plus cudarc 0.19.10, libloading 0.9.1 and windows-link 0.2.1, all
reachable only through the optional `backend-nvidia/cuda-adapter` feature. On
2026-12-15 every one of the 24 cached `.crate` archives was re-hashed and matched
its Cargo.lock checksum. The internal workspace edge `runtime-inference ->
backend-nvidia` is optional (`ggml-cuda-exec` feature) and adds no registry crate.
All local crate manifests declare GPL-2.0-only. The 2026-12-13 inventory was: `cargo metadata --offline --locked --format-version 1`
and `cargo tree --offline --locked --workspace --all-features --edges normal,build`
completed successfully. The inventory conservatively includes build-time and
target-specific packages, not just objects linked on Linux aarch64.

For each registry package the cached `.crate` SHA-256 matched Cargo.lock's checksum.
Each top-level license/copyright/notice file inspected matched its bytes in that
archive. No `.cargo-checksum.json` was present in the extracted cache, so this
task used archive comparisons rather than assuming extracted-source integrity.
The archive comparison covered license files, not every executable source file.
Machine-readable results, hashes, Cargo output and candidate lock are retained at
`/var/lib/openbot/tmp/opencode/oss-rust-release-task9` on the audit host.

## Locked packages

MIT is the intended choice where an OR alternative exists. The Unicode license
is additional, not an alternative. Preserve original copyright and permission
notices and the complete selected text in distributed copies/substantial portions.
Each version is available at `https://crates.io/crates/NAME/VERSION`; Cargo.lock
records its exact archive checksum. License paths below are relative to that
version's archive root.

| Package | Version | Declared license | Selected terms / inspected files |
| --- | --- | --- | --- |
| block-buffer | 0.10.4 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| cpufeatures | 0.2.17 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| crypto-common | 0.1.7 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| digest | 0.10.7 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| generic-array | 0.14.7 | MIT | MIT; LICENSE |
| itoa | 1.0.19 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| libc | 0.2.191 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| memchr | 2.8.4 | Unlicense OR MIT | MIT; LICENSE-MIT, COPYING inspected |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| quote | 1.0.47 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| serde | 1.0.230 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| serde_core | 1.0.230 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| serde_json | 1.0.157 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| sha2 | 0.10.9 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| syn | 3.0.10 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| typenum | 1.20.1 | MIT OR Apache-2.0 | MIT; LICENSE-MIT |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 | MIT AND Unicode-3.0; LICENSE-MIT, LICENSE-UNICODE |
| version_check | 0.9.5 | MIT/Apache-2.0 | MIT option from packaged dual license; LICENSE-MIT |
| zmij | 1.0.23 | MIT | MIT; LICENSE-MIT |

The chosen MIT terms avoid relying on an Apache-2.0-only grant in GPL-2.0-only
project distribution. This does not relicense third-party source. See the
[GNU license compatibility discussion](https://www.gnu.org/licenses/license-list.html#apache2)
for the GPLv2/Apache distinction; actual component exceptions and choices matter.
The project currently uses its own restricted safetensors-layout reader; the
Apache-only safetensors crate is not in this lock. A format is not a crate license.

## cudarc 0.19.10: optional locked dependency (`cuda-adapter`)

The published [cudarc 0.19.10 archive](https://crates.io/api/v1/crates/cudarc/0.19.10/download)
was downloaded and inspected, rather than treating upstream main as a pin.
Archive hash matched the
[registry version record](https://crates.io/api/v1/crates/cudarc/0.19.10):
`7359bf1de037ddada72729c3acec9b040f3468400c6e9e740b01ba0cd2e89562`.
Packaged license is MIT OR Apache-2.0; proposed choice MIT. LICENSE-MIT SHA-256:
`23f18e03dc49df91622fe2a76176497404e46ced8a715d9d2b67a7446571cca3`.

An isolated temporary Cargo project resolved this declaration, without modifying
the runtime manifest or lockfile and without compiling/loading any CUDA component:

```toml
cudarc = { version = "=0.19.10", default-features = false, features = ["std", "driver", "cublas", "cuda-12080", "dynamic-loading"] }
```

On 2026-12-15 `crates/backend-nvidia/Cargo.toml` declares exactly this line as
`optional = true` behind `cuda-adapter = ["dep:cudarc"]`; default builds do not
compile it. Root lock resolves libloading 0.9.1 (ISC, `LICENSE`) and
windows-link 0.2.1 (MIT OR Apache-2.0, `license-mit`/`license-apache-2.0`).
Local use is accepted for development; distribution approval is still pending.
`cublas` implies `driver`; explicit `driver` documents intent. Defaults would also
enable cublaslt, curand, runtime, nvrtc and fallback-dynamic-loading, so they are
disabled. f16, no-std, cuDNN, NCCL, NVRTC and static-linking are not selected.
Bindings do not implement the missing decoder operations or prove ABI compatibility.

| Resolved candidate package | License declared | Proposed choice / state |
| --- | --- | --- |
| cudarc 0.19.10 | MIT OR Apache-2.0 | MIT text inspected |
| libloading 0.9.1 | ISC | LICENSE inspected; hash b29f8b01452350c20dd1af16ef83b598fea3053578ccc1c7a0ef40e57be2620f |
| cfg-if 1.0.5 | MIT OR Apache-2.0 | MIT, also in current CPU inventory |
| windows-link 0.2.1 | MIT OR Apache-2.0 | MIT declared; target-specific notice-file assembly still pending |

Candidate-only Cargo.lock hash:
`f13825af82ea71691acc63ae0beb759c9238be8d9c7aae58138641240ed816d7`.
This records one resolution; cudarc's libloading requirement is a range, so pinning
cudarc alone does not freeze transitives. Reaudit the actual approved root graph.
Compiler/MSRV, CUDA loading, library versions, transitive source exceptions and
Windows notice coverage remain pending. Candle main observations in
[adapter notes](nvidia-adapter.md) are not pinned-release audit evidence.

## ggml (pinned source, built locally, not vendored)

- Revision `4b326040f9303c302abf1ab9703261be2286b167` (base version 1.2.0), from
  `https://codeload.github.com/ggml-org/ggml/tar.gz/<revision>`.
- Archive SHA-256 `551c1f83c226d1ccd13f9be851f509791a98e81ad9b6f24ff262289dbaa7cdbd`;
  ggml LICENSE is MIT, SHA-256
  `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`
  (recorded in `tools/ggml-structural/README.md`; see `docs/ggml-local-audit.md`).
- `tools/ggml-structural/prepare.py` asserts the archive hash before use.
  `tools/ggml-cuda-exec/build.py` expects an *already verified* tree passed via
  `--source` and does not re-hash it itself: run the structural preparation (or an
  equivalent hash check) first.
- `ggml-cuda-exec` builds with `GGML_CUDA=ON`, `GGML_CPU=OFF`,
  `GGML_BACKEND_DL=OFF`, `GGML_STATIC=OFF` and asserts these in the CMake cache.
  Outputs (`libggml_cuda_exec.so`, `libggml.so`, `libggml-base.so`,
  `libggml-cuda.so`) stay in a user-chosen build directory; none is committed.
- ggml source and binaries are not in the repository. Any release that ships them
  must include the MIT notice and the matching CUDA/NVIDIA terms below.

## CUDA 12 and cuBLAS: local work versus distribution

Concrete research candidate: archived
[CUDA 12.8.1 EULA](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html),
whose page labels itself v12.8, last updated January 7, 2025. Retrieved HTML hash:
`6722d4c310a2ec9ad869ede3371a648fe2cfc2baaf8e1ece2c35e1dccc05752c`.
The binding feature `cuda-12080` does not pin an installed toolkit patch, driver
or cuBLAS binary. None is installed/approved on this host by this task.

- Sections 1.1.1 and 1.1.6 allow installation/use and, subject to the agreement,
  development/testing of OSI-licensed applications. Local development permission
  is distinct from permission to ship a combined GPL binary. This task only reads
  public terms and resolves Rust metadata; it does not install/accept an SDK.
- Sections 1.1.2 and 1.2 impose redistribution conditions, intellectual-property
  restrictions and a restriction against subjecting the SDK to open-source terms
  requiring SDK source/derivative licensing/free redistribution.
- Supplement 2.1 limits SDK applications to NVIDIA systems; 2.2/Attachment A lists
  distributable components, including Linux libcublas.so/libcublasLt.so and static
  counterparts, plus CUDA runtime files. Listing is conditional permission, not
  permission to relicense them GPL-2.0-only or to ship the whole toolkit.
- Attachment B includes cuBLAS third-party notices, including Volkov-derived BSD
  material. Preserve the actual installed package's notices; the binding's MIT
  grant does not replace NVIDIA or third-party library terms. cuDNN is not selected
  and no cuDNN redistribution approval is inferred from this CUDA page.

Next concrete decision: review GPL-2.0-only obligations and the exact proposed
link/load/distribution design against these SDK conditions, record approval or
choose another implementation. Dynamic loading or user-installed CUDA alone is
not a demonstrated compatibility exception. Conversely, this inventory does not
conclude that every CUDA use is incompatible. No GPU distribution is approved.
Archive the actual toolkit/cuBLAS package versions, EULA and notices before any
binary/container build; do not silently substitute the current CUDA 13 EULA.

## Remaining audit gates

Full source/license exception scan, original notice bundle, corresponding source,
Rust std/compiler runtime and system-library obligations, final-target SBOM,
fixture rights signoff, vulnerability scanning, installer/container inventory and
final independent review are audit-pending. The original license texts must be
packaged before distribution; NOTICE is a summary, not their replacement.
This documentation update made no registry publication or vendor operation.

## CUDA 13.0.3 EULA (T4 validation environment)

The T4 run used cuda-libraries-13-0 13.0.3-1 and libcublas-13-0 13.1.1.3-1
(`host-env.txt`). The archived
[CUDA 13.0.3 EULA](https://docs.nvidia.com/cuda/archive/13.0.3/eula/index.html)
(SHA-256 `167c8c0cc86d2c921963aa272bd71b1966555ea50a1326c52bc5c3aff1257216`,
"Last updated on Oct 02, 2025"; 13.0.0 and 13.0.2 copies archived alongside) was
compared line by line, as extracted text, with a fresh fetch of the 12.8.1 EULA
(SHA-256 `6722d4c3...52c`, same as the 2026-12-13 audit). The agreement body is
unchanged ("Last updated: January 7, 2025"), including 1.1.1, 1.1.2, 1.1.6, 1.2,
2.1, 2.2 and the cuBLAS/Volkov material in Attachment B. The 17 differing lines are:
the version label v12.8 -> v13.0; corrected header names in the Attachment A
runtime header list (`cuda_wbarrier.h`, `cuda_pipeline*.h` typo fixes); a new SQLite
public-domain notice for the ctadvisor component in Attachment B; and the page
date. The conclusions above apply unchanged to 13.0.3. Local development is
permitted; binary redistribution under GPL-2.0-only is still undecided. This is a
text comparison, not a legal opinion.
