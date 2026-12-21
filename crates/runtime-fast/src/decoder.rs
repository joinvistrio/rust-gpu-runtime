// SPDX-License-Identifier: GPL-2.0-only
//! FastDecoder (decoder engineer owns this file). Required API, mirroring
//! `runtime_reference::ReferenceDecoder`:
//! - `FastDecoder::new(config, &weights, threads) -> Result<Self, FastError>`
//! - `new_kv_cache(&self) -> FastKvCache`
//! - `forward_with_kv_cache(&self, tokens, positions, &mut cache)
//!    -> Result<Vec<Vec<f32>>, FastError>` returning logits per token
//!   (same validation and transactional semantics as the reference).
//! - `forward_last_with_kv_cache(...) -> Result<Vec<f32>, FastError>` returning
//!   only the last token's logits (avoids the lm_head for prompt tokens).
#[derive(Debug)]
pub struct FastError(pub String);

pub struct FastDecoder;
pub struct FastKvCache;
