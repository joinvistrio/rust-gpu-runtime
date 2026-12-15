# NVIDIA preflight and pending execution

The `backend-nvidia` crate provides environment diagnostics and an optional local
CUDA adapter for F32 memory, transfers, stream synchronization and cuBLAS SGEMM.
The adapter compiles but has no GPU numerical validation. There is no complete
CUDA decoder executor; inference continues to reject NVIDIA explicitly.
See [nvidia-adapter.md](nvidia-adapter.md) for ownership, limits and exact dependencies.

Run `cargo run -p backend-nvidia --example preflight` on Linux. Detection queries
`nvidia-smi`, `nvcc --version` and `ldconfig -p` without installing or loading code.
The library cache is a heuristic: a missing cache entry may require environment
configuration; a present entry does not prove successful loading or ABI compatibility.

Candidate prerequisites: NVIDIA driver 550 or later, CUDA Toolkit 12.x,
compute capability at least 7.5, and discoverable libcuda, libcudart and
libcublasLt. These are conservative planning filters, not a compatibility matrix.
Passing preflight always reports CandidateUntested; newer GPU capability values
are inventory, not evidence of support. Exact driver/runtime compatibility must
be checked when an adapter and runner are selected. CUDA redistribution and
GPL-2.0-only distribution approval remain pending. The dependency inventory and
local development audit are recorded in [dependency-licenses.md](dependency-licenses.md).
The metadata probe retains its original planning filters (including libcudart
and libcublasLt); the local adapter directly loads libcuda and libcublas instead.
Passing or failing that probe does not replace testing the actual adapter.

## Available checks

- `cargo test -p backend-nvidia --test preflight`: synthetic environment cases,
  no GPU required. Covers missing driver/libraries/toolkit, malformed metadata,
  rejected version envelope and explicit unavailability of GPU execution.
- `cargo test -p backend-nvidia --test gpu_smoke gpu_environment_probe -- --ignored --nocapture`:
  real environment detection only. Does not execute GPU operations.
- `cargo test -p backend-nvidia --test gpu_smoke gpu_decoder_execution_gate -- --ignored --nocapture`:
   deliberately fails until an actual validated execution adapter exists.
- `cargo test --locked -p backend-nvidia --features cuda-adapter --test cublas_smoke -- --ignored --nocapture`:
  real allocation, copy, synchronization and rectangular SGEMM against literal
  expected values. Run on an authorized NVIDIA host with the actual library and
  driver versions recorded; compilation alone is not a hardware result.
- `cargo test --locked -p backend-nvidia --features cuda-adapter --test cuda_lifecycle -- --ignored --nocapture --test-threads=1`:
  six real tests for budget recovery, buffer destruction, same-device session
  alternation, foreign inputs and additional GEMM cases. These remain unexecuted
  on hardware; same-device sessions may share the primary CUDA context.

## Hardware validation still required

Record GPU model/UUID, compute capability, driver, actual CUDA runtime version,
Rust/toolchain, dependency versions, commit, dtype and fixture checksum. Verify
library loading, allocate/copy roundtrip, stream/event completion and teardown,
operator outputs, full decoder logits and decode equivalence against the CPU
reference. Then run matched, synchronized benchmarks separately. Neither ignored
tests nor a successful metadata probe establish GPU correctness or speed.

## Current server evidence

Checked locally on 2026-12-13: no `nvidia-smi`, no `nvcc`, no `/dev/nvidia*`,
and no libcuda/libcudart/libcublasLt entries in the system linker cache.
Real preflight reports MissingDriver. The hardware probe and decoder gate fail
when explicitly invoked here. GPU execution and performance remain PENDING.
On resumption, a fresh host check again found no NVIDIA device nodes, no
/proc/driver/nvidia/version and no discoverable libcuda, libcublas or libnvrtc.
Colab has not been opened and no runtime, GPU quota or paid resource was used.
