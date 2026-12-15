# Local NVIDIA memory and cuBLAS adapter — partial Task 6

Recorded 2026-12-13. The optional adapter implements real CUDA context/stream
creation, owned F32 buffers, zero allocation, host/device copies, synchronization
and cuBLAS SGEMM. It is local development code, compiled on a CPU host without
installing a CUDA SDK. **Hardware correctness and performance remain PENDING.**
It is not a complete decoder executor or a `runtime_backend::Backend` integration.

## Library and terms

The exact dependency is `cudarc = "=0.19.10"`, optional with defaults disabled;
features are `std`, `driver`, `cublas`, `cuda-12080`, `dynamic-loading`. The MIT
license option is selected. The source is the published
[cudarc 0.19.10 archive](https://crates.io/crates/cudarc/0.19.10), whose license,
checksum and temporary resolved graph were inspected in
[dependency-licenses.md](dependency-licenses.md). Numerical GEMM uses NVIDIA
[cuBLAS SGEMM](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemm).
No custom kernels, NVRTC, cuDNN, NCCL or CPU fallback are included.

The audited local development scope permits writing and compiling this adapter.
Redistribution approval remains separate and **PENDING**, including the exact
SDK/cuBLAS binary, archived EULA, third-party notices and GPL-2.0-only obligations.
Dynamic loading is not proof of a distribution exception. `cuda-12080` selects
bindings, not an installed driver/toolkit patch or a proven ABI combination.
No SDK was installed or accepted and no paid runner was used.

The crate manifest declares the optional dependency and the coordinator has
integrated the root lockfile. The independent adapter review checked the pinned
resolution; this is not distribution approval. The isolated
verification resolved cudarc 0.19.10, libloading 0.9.1, cfg-if 1.0.5 and
windows-link 0.2.1. Candle remains unsuitable unchanged because of its unconditional
Apache-2.0-only safetensors dependency, as described by the existing audit.

## API and ownership

Enable `cuda-adapter`. Construct `CudaSession::new(cuda_visible_ordinal,
memory_limit_bytes)`, then use `upload`, `allocate_zeros`, `download`, `gemm` and
`synchronize`. The ordinal is CUDA's visible index, including
`CUDA_VISIBLE_DEVICES`; it is not translated from `nvidia-smi`. Context creation
validates the actual CUDA device. The old diagnostic preflight is independent
and still only reports `CandidateUntested`.

`CudaSession` owns a private stream and cuBLAS handle through shared session
state. Opaque `CudaBuffer` values retain that state and the context even if the
public session is dropped. Neither type is Send or Sync; foreign sessions'
buffers are rejected even on the same GPU. No foreign pointers or handles are
public. Transfers and GEMM synchronize before successful return, preserving host
and device lifetimes. cudarc's RAII handles free resources when their owners drop.

`GemmShape::new(m,n,k)` describes contiguous row-major F32 A[m,k], B[k,n], C[m,n].
Only positive dimensions representable by cuBLAS i32 are accepted; element and
byte counts use checked arithmetic. Input lengths must match exactly. The
adapter computes C = A B with alpha=1 and beta=0 into a fresh allocation. cuBLAS
uses column-major storage, so the internal call swaps A/B and m/n to compute
C-transpose = B-transpose A-transpose. This is the adapter's only unsafe numerical
call; its safety comment records length, aliasing, context and lifetime checks.

The byte budget bounds live user F32 allocations retained by a session, including
GEMM output, and is released when buffers drop. It does not bound context,
cuBLAS workspace, library allocations, host copies or other GPU users. Zero-sized
allocations, arithmetic overflow and excessive budgets fail before allocation.

| Failure | Result |
| --- | --- |
| Missing driver/cuBLAS library | `MissingLibrary` |
| Initialization loader panic under unwind | `LibraryLoadFailure` |
| CUDA operation status | `Driver` with operation and detail |
| cuBLAS operation status | `Blas` with operation and detail |
| Invalid shape/length or foreign buffer | Explicit validation error |
| Live buffer byte budget exceeded | `MemoryLimitExceeded` |

cudarc's dynamic loader can panic on missing symbols; initialization catches
unwinding loader failures, while a later lazy symbol failure or panic=abort build
is still an upstream limitation. Its resource destructors also use unwrap and
may panic on teardown errors; callers must use explicit synchronization to
observe operation errors. No claim of panic-free teardown is made.

The legacy `require_execution()` still returns `ExecutionAdapterUnavailable`.
`require_execution_on` rejects absent preflight ordinals first, otherwise returns
`ExecutionFeatureDisabled` or `ExecutionAdapterUnavailable`. It gates full
execution, not the explicitly narrower `CudaSession` API. The historical
`DependencyApprovalPending` variant remains for source compatibility but is no
longer emitted by this gate.

## Tests and isolated verification

The new shape tests first failed with missing `GemmShape` and error variants.
Host tests cover checked shapes, exact lengths, zero memory limits and invalid
ordinals without loading CUDA, plus existing preflight/admission tests.

To avoid modifying the shared root lockfile, the crate source/tests and manifest
were copied to `/var/lib/openbot/tmp/opencode/nvidia-local-adapter-check`, with
an empty `[workspace]` appended only to that temporary manifest. Verification:

```sh
cargo test --offline --manifest-path /var/lib/openbot/tmp/opencode/nvidia-local-adapter-check/Cargo.toml
cargo test --offline --manifest-path /var/lib/openbot/tmp/opencode/nvidia-local-adapter-check/Cargo.toml --features cuda-adapter
cargo clippy --offline --manifest-path /var/lib/openbot/tmp/opencode/nvidia-local-adapter-check/Cargo.toml --all-features --all-targets -- -D warnings
```

The feature-on build compiles the actual cuBLAS call and real ignored smoke test.
Verification passed: nine host tests with the feature off (two GPU tests
ignored), eleven with it on (three GPU tests ignored), Clippy with warnings
denied and rustfmt check. No actual GPU test was run.
The smoke test uses a rectangular 2x4 times 4x3 multiplication with literal expected
values, copy round-trip, explicit synchronization, a budget failure and rejection
of another session's buffers. It also drops the public session before buffers.
It is not a mock and has **not been executed on GPU**.

On an approved local NVIDIA host, after recording actual driver/library/device
versions, run:

```sh
cargo test --locked -p backend-nvidia --features cuda-adapter --test cublas_smoke -- --ignored --nocapture
```

## Remaining work

Actual allocation/copy/GEMM numerical behavior, teardown under device failure,
cross-session context switching and budget reclamation need GPU validation.
Integration with the runtime contract, dtype/layout capability reporting,
embedding, RMSNorm, RoPE, masking/softmax, attention, SiLU, residuals and KV cache
are absent. The ignored decoder gate remains deliberately closed. Decoder
logits, prefill/decode comparisons against CPU/oracle and performance measurements
are all PENDING. The root lockfile is integrated. Next execution gate: run the
numerical smoke test on an approved runner before claiming hardware support.
The current host still lacks NVIDIA devices and the driver/cuBLAS libraries.
