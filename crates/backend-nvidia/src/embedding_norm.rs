// SPDX-License-Identifier: GPL-2.0-only
//! Host validation only for F32 GET_ROWS -> RMSNorm -> weighted MUL.
//! No numerical operator, foreign library, CUDA loader or fallback is invoked.
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbeddingNormError {
    InvalidDimensions,
    InvalidEpsilon,
    InvalidBufferLength,
    InvalidTokenId { index: usize, value: i32 },
    SizeOverflow,
    ExecutorUnavailable,
    NativeGraphFailure,
}

impl fmt::Display for EmbeddingNormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for EmbeddingNormError {}

/// Logical tensor payload for the non-in-place three-operator graph.
/// Includes table, weights, IDs, GET_ROWS, RMSNorm and final weighted output.
/// Excludes alignment, graph metadata, allocator overhead and workspace, all
/// unknown until a concrete executor plans the graph. Not a VRAM budget or peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingNormPayload {
    pub table_bytes: usize,
    pub weight_bytes: usize,
    pub id_bytes: usize,
    pub embedding_bytes: usize,
    pub normalized_bytes: usize,
    pub output_bytes: usize,
    pub total_bytes: usize,
}

/// F32 contiguous row-major table[vocab,hidden], weights[hidden], output[tokens,hidden].
/// ggml reverses dimension notation to [hidden,vocab] without transposing bytes.
/// All dimensions are positive I32, also representable by ggml's i64 dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbeddingNormShape {
    vocab: i32,
    hidden: i32,
    token_count: i32,
    epsilon: f32,
    payload: EmbeddingNormPayload,
}

impl EmbeddingNormShape {
    pub fn new(
        vocab: usize,
        hidden: usize,
        token_count: usize,
        epsilon: f64,
    ) -> Result<Self, EmbeddingNormError> {
        use EmbeddingNormError as Error;
        if [vocab, hidden, token_count]
            .iter()
            .any(|&d| d == 0 || d > i32::MAX as usize)
        {
            return Err(Error::InvalidDimensions);
        }
        let epsilon_f32 = epsilon as f32;
        if !epsilon.is_finite() || epsilon <= 0.0 || !epsilon_f32.is_finite() || epsilon_f32 <= 0.0
        {
            return Err(Error::InvalidEpsilon);
        }
        let bytes = |a: usize, b: usize| {
            a.checked_mul(b)
                .and_then(|n| n.checked_mul(4))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or(Error::SizeOverflow)
        };
        let table_bytes = bytes(vocab, hidden)?;
        let weight_bytes = bytes(hidden, 1)?;
        let id_bytes = bytes(token_count, 1)?;
        let output_bytes = bytes(token_count, hidden)?;
        let total_bytes = [
            table_bytes,
            weight_bytes,
            id_bytes,
            output_bytes,
            output_bytes,
            output_bytes,
        ]
        .into_iter()
        .try_fold(0usize, |total, n| {
            total.checked_add(n).ok_or(Error::SizeOverflow)
        })?;
        Ok(Self {
            vocab: vocab as i32,
            hidden: hidden as i32,
            token_count: token_count as i32,
            epsilon: epsilon_f32,
            payload: EmbeddingNormPayload {
                table_bytes,
                weight_bytes,
                id_bytes,
                embedding_bytes: output_bytes,
                normalized_bytes: output_bytes,
                output_bytes,
                total_bytes,
            },
        })
    }

    pub fn dimensions(self) -> (i32, i32, i32) {
        (self.vocab, self.hidden, self.token_count)
    }
    pub fn epsilon(self) -> f32 {
        self.epsilon
    }
    pub fn payload(self) -> EmbeddingNormPayload {
        self.payload
    }

    /// Borrowed typed slices restrict dtype/layout to contiguous F32 and I32.
    /// The immutable borrows preserve the validated lengths/IDs for the request's
    /// lifetime. No copies, allocations or numerical evaluation take place.
    pub fn request<'a>(
        self,
        table: &'a [f32],
        weights: &'a [f32],
        ids: &'a [i32],
    ) -> Result<EmbeddingNormRequest<'a>, EmbeddingNormError> {
        if table.len() != self.payload.table_bytes / 4
            || weights.len() != self.hidden as usize
            || ids.len() != self.token_count as usize
        {
            return Err(EmbeddingNormError::InvalidBufferLength);
        }
        for (index, &value) in ids.iter().enumerate() {
            if value < 0 || value >= self.vocab {
                return Err(EmbeddingNormError::InvalidTokenId { index, value });
            }
        }
        Ok(EmbeddingNormRequest {
            shape: self,
            table,
            weights,
            ids,
        })
    }
}

/// Validated metadata and borrowed input payload; this is not an executor or a
/// capability claim. No public constructor bypasses shape/ID validation.
#[derive(Debug)]
pub struct EmbeddingNormRequest<'a> {
    shape: EmbeddingNormShape,
    table: &'a [f32],
    weights: &'a [f32],
    ids: &'a [i32],
}

impl<'a> EmbeddingNormRequest<'a> {
    /// Build metadata only through the explicitly linked structural bridge.
    pub fn structural_graph(&self) -> Result<crate::StructuralGraph, EmbeddingNormError> {
        crate::StructuralGraph::build(self)
    }
    pub fn shape(&self) -> EmbeddingNormShape {
        self.shape
    }
    pub fn table(&self) -> &'a [f32] {
        self.table
    }
    pub fn weights(&self) -> &'a [f32] {
        self.weights
    }
    pub fn ids(&self) -> &'a [i32] {
        self.ids
    }

    /// Always rejects until an independent approved executor exists, regardless
    /// of cuda-adapter feature state. Never loads CUDA or computes on the CPU.
    pub fn execute(&self) -> Result<Vec<f32>, EmbeddingNormError> {
        Err(EmbeddingNormError::ExecutorUnavailable)
    }
}
