// SPDX-License-Identifier: GPL-2.0-only
//! Optimized F32 CPU decoder for the `tiny_decoder` architecture.
//!
//! Module ownership (one owner per file while work is in flight):
//! - `pool`, `gemm`: kernels engineer (threading and matrix kernels).
//! - `packed`: lossless 28-bit weight format of the decode path.
//! - `amx`: opt-in AMX-BF16 prefill kernels (reduced precision, never default).
//! - `ops`, `decoder`: decoder engineer (norm, RoPE, attention, KV cache, API).
pub mod amx;
pub mod decoder;
pub mod gemm;
pub mod ops;
pub mod packed;
pub mod pool;

pub use decoder::{FastDecoder, FastError, FastKvCache};
pub use gemm::{matmul_t, PackedWeight};
pub use pool::Pool;
