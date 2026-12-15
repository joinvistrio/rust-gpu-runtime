# Support matrix

Updated 2026-12-15. "Supported" applies only to the exact scope in its row.
A listed target is not a support claim for unlisted hardware or capabilities.

## Status meanings

- **Planned**: intended work; may not exist yet.
- **Tested**: the exact item passed a recorded test or smoke run.
- **Experimental opt-in**: tested on the recorded environment only, behind a
  non-default feature; no stability, performance or broader hardware promise.
- **Supported**: implemented with a repeatable validation path for the exact scope.

| Scope | Status | Evidence | Limits |
| --- | --- | --- | --- |
| Rust workspace, CPU reference inference with KV cache | Supported (CPU reference scope) | Linux aarch64, offline/locked: fmt, clippy `-D warnings`; `--all-features` 82 pass / 12 ignored; `--no-default-features` 80 pass / 5 ignored | Synthetic tiny decoder, F32 weights, FP64 accumulation; no speed claim |
| NVIDIA preflight / diagnostics | Tested | ELF64 host check, relative `LD_LIBRARY_PATH` refusal, driver floors per CUDA minor, strict parser; PASS on T4 | Diagnostics only |
| `cuda-adapter` (cudarc 0.19.10) | Tested on T4 | `cublas_smoke` 1/1, `cuda_lifecycle` 6/6 PASS | Optional feature; dynamic loading |
| `ggml-cuda-exec` decoder (`--backend nvidia`) | Experimental opt-in | Tesla T4, SM 7.5, driver 580.82.07, CUDA 13.0, Ubuntu 24.04.5 x86_64 (Colab): `cuda_decoder_gpu` PASS (max_abs_err <= 9.098e-8 vs FP64 oracle), `runtime-inference` GPU parity PASS, CLI `generated: [6, 4]` | Requires local ggml build with CUDA Toolkit; no CPU fallback |
| NVIDIA benchmark | Smoke only | T4 prefill p50 486,059 ns / p99 677,111 ns; decode p50 455,880 ns / p99 749,294 ns; warmup 5, 50 reps; status `nvidia-smoke-no-comparison` | No comparative claim |
| Other NVIDIA GPUs, CUDA 12.x drivers, other OS/arch | Not validated | None | No universal NVIDIA support |
| Training, distributed execution | Not implemented | None | — |

The aarch64 development host has no GPU/CUDA; GPU evidence comes only from the
recorded Colab T4 session. See `docs/nvidia-install.md`,
`tools/ggml-cuda-exec/README.md` and the [release checklist](release-checklist.md).
