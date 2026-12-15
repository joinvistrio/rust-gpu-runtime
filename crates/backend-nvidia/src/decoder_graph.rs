// SPDX-License-Identifier: GPL-2.0-only
//! Host validation and optional metadata-only structural graph for a dense
//! decoder-only transformer (`tiny_decoder` layout, no KV cache or compute).
use std::fmt;

const MAX_LAYERS: usize = 64;
const FIXED_GRAPH_NODES: usize = 4;
const NODES_PER_LAYER: usize = 29;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecoderGraphError {
    InvalidDimensions,
    InvalidEpsilon,
    InvalidRopeTheta,
    InvalidBufferLength,
    InvalidTokenId {
        index: usize,
        value: i32,
    },
    InvalidPosition {
        index: usize,
        value: i32,
    },
    NonConsecutivePositions {
        index: usize,
        previous: i32,
        current: i32,
    },
    SequenceTooLong,
    SizeOverflow,
    ExecutorUnavailable,
    NativeGraphFailure,
}

impl fmt::Display for DecoderGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for DecoderGraphError {}

/// Logical F32/I32 tensor payload for the non-in-place decoder forward graph
/// without KV cache. Excludes alignment, graph metadata, allocator overhead,
/// view aliasing optimizations and workspace. Not a VRAM budget or peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderGraphPayload {
    pub weight_bytes: usize,
    pub input_bytes: usize,
    pub activation_bytes: usize,
    pub total_bytes: usize,
    pub expected_graph_nodes: usize,
}

/// Validated metadata for a dense decoder-only transformer forward pass.
/// All dimensions fit positive I32, `hidden` is divisible by `num_heads`,
/// and `head_dim = hidden / num_heads` is positive and even (RoPE pairs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecoderGraphShape {
    vocab: i32,
    hidden: i32,
    intermediate: i32,
    num_layers: i32,
    num_heads: i32,
    head_dim: i32,
    max_sequence_length: i32,
    token_count: i32,
    rms_norm_eps: f32,
    rope_theta: f32,
    payload: DecoderGraphPayload,
}

fn checked_bytes_2d(a: usize, b: usize) -> Result<usize, DecoderGraphError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(DecoderGraphError::SizeOverflow)
}

fn checked_bytes_3d(a: usize, b: usize, c: usize) -> Result<usize, DecoderGraphError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(c))
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(DecoderGraphError::SizeOverflow)
}

fn checked_sum(values: &[usize]) -> Result<usize, DecoderGraphError> {
    values.iter().try_fold(0usize, |acc, &v| {
        acc.checked_add(v).ok_or(DecoderGraphError::SizeOverflow)
    })
}

fn checked_scale(bytes: usize, factor: usize) -> Result<usize, DecoderGraphError> {
    bytes
        .checked_mul(factor)
        .ok_or(DecoderGraphError::SizeOverflow)
}

impl DecoderGraphShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab: usize,
        hidden: usize,
        intermediate: usize,
        num_layers: usize,
        num_heads: usize,
        max_sequence_length: usize,
        token_count: usize,
        rms_norm_eps: f64,
        rope_theta: f64,
    ) -> Result<Self, DecoderGraphError> {
        use DecoderGraphError as Error;
        if [
            vocab,
            hidden,
            intermediate,
            num_layers,
            num_heads,
            max_sequence_length,
            token_count,
        ]
        .iter()
        .any(|&d| d == 0 || d > i32::MAX as usize)
        {
            return Err(Error::InvalidDimensions);
        }
        if num_layers > MAX_LAYERS || !hidden.is_multiple_of(num_heads) {
            return Err(Error::InvalidDimensions);
        }
        let head_dim = hidden / num_heads;
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(Error::InvalidDimensions);
        }
        if token_count > max_sequence_length {
            return Err(Error::SequenceTooLong);
        }
        let eps_f32 = rms_norm_eps as f32;
        if !rms_norm_eps.is_finite()
            || rms_norm_eps <= 0.0
            || !eps_f32.is_finite()
            || eps_f32 <= 0.0
        {
            return Err(Error::InvalidEpsilon);
        }
        let theta_f32 = rope_theta as f32;
        if !rope_theta.is_finite()
            || rope_theta <= 0.0
            || !theta_f32.is_finite()
            || theta_f32 <= 0.0
        {
            return Err(Error::InvalidRopeTheta);
        }

        // Validate every tensor shape's byte size before aggregate accounting.
        let vocab_hidden = checked_bytes_2d(vocab, hidden)?;
        let hidden_vec = checked_bytes_2d(hidden, 1)?;
        let hidden_sq = checked_bytes_2d(hidden, hidden)?;
        let inter_hidden = checked_bytes_2d(intermediate, hidden)?;
        let seq_vec = checked_bytes_2d(token_count, 1)?;
        let mask_bytes = checked_bytes_2d(token_count, token_count)?;
        let seq_hidden = checked_bytes_2d(token_count, hidden)?;
        let seq_inter = checked_bytes_2d(token_count, intermediate)?;
        let logits_bytes = checked_bytes_2d(token_count, vocab)?;
        let attn_scores = checked_bytes_3d(token_count, token_count, num_heads)?;
        let _head_3d = checked_bytes_3d(head_dim, num_heads, token_count)?;

        let layer_weight_bytes = checked_sum(&[
            checked_scale(hidden_vec, 2)?,
            checked_scale(hidden_sq, 4)?,
            checked_scale(inter_hidden, 3)?,
        ])?;
        let weight_bytes = checked_sum(&[
            checked_scale(vocab_hidden, 2)?,
            hidden_vec,
            checked_scale(layer_weight_bytes, num_layers)?,
        ])?;

        let input_bytes = checked_sum(&[seq_vec, seq_vec, mask_bytes])?;

        // Materialized non-view op outputs per layer (same hidden * tokens element count for 16 tensors:
        // 12 of [hidden, tokens], 2 of [head_dim, heads, tokens], 1 of [tokens, head_dim, heads],
        // 1 of [head_dim, tokens, heads]), plus 2 of [tokens, tokens, heads] and 4 of [intermediate, tokens].
        let layer_activation_bytes = checked_sum(&[
            checked_scale(seq_hidden, 16)?,
            checked_scale(attn_scores, 2)?,
            checked_scale(seq_inter, 4)?,
        ])?;
        let activation_bytes = checked_sum(&[
            checked_scale(seq_hidden, 3)?, // emb, final_norm_raw, final_norm
            logits_bytes,
            checked_scale(layer_activation_bytes, num_layers)?,
        ])?;

        let total_bytes = checked_sum(&[weight_bytes, input_bytes, activation_bytes])?;
        let expected_graph_nodes = FIXED_GRAPH_NODES + num_layers * NODES_PER_LAYER;

        Ok(Self {
            vocab: vocab as i32,
            hidden: hidden as i32,
            intermediate: intermediate as i32,
            num_layers: num_layers as i32,
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
            max_sequence_length: max_sequence_length as i32,
            token_count: token_count as i32,
            rms_norm_eps: eps_f32,
            rope_theta: theta_f32,
            payload: DecoderGraphPayload {
                weight_bytes,
                input_bytes,
                activation_bytes,
                total_bytes,
                expected_graph_nodes,
            },
        })
    }

    pub fn vocab(self) -> i32 {
        self.vocab
    }
    pub fn hidden(self) -> i32 {
        self.hidden
    }
    pub fn intermediate(self) -> i32 {
        self.intermediate
    }
    pub fn num_layers(self) -> i32 {
        self.num_layers
    }
    pub fn num_heads(self) -> i32 {
        self.num_heads
    }
    pub fn head_dim(self) -> i32 {
        self.head_dim
    }
    pub fn max_sequence_length(self) -> i32 {
        self.max_sequence_length
    }
    pub fn token_count(self) -> i32 {
        self.token_count
    }
    pub fn rms_norm_eps(self) -> f32 {
        self.rms_norm_eps
    }
    pub fn rope_theta(self) -> f32 {
        self.rope_theta
    }
    pub fn payload(self) -> DecoderGraphPayload {
        self.payload
    }

    /// Borrows validated token IDs and strictly consecutive positions.
    /// No tensor payload upload, allocation or numerical evaluation occurs.
    pub fn request<'a>(
        self,
        ids: &'a [i32],
        positions: &'a [i32],
    ) -> Result<DecoderGraphRequest<'a>, DecoderGraphError> {
        let count = self.token_count as usize;
        if ids.len() != count || positions.len() != count {
            return Err(DecoderGraphError::InvalidBufferLength);
        }
        for (index, &value) in ids.iter().enumerate() {
            if value < 0 || value >= self.vocab {
                return Err(DecoderGraphError::InvalidTokenId { index, value });
            }
        }
        for (index, &value) in positions.iter().enumerate() {
            if value < 0 || value >= self.max_sequence_length {
                return Err(DecoderGraphError::InvalidPosition { index, value });
            }
            if index > 0 {
                let previous = positions[index - 1];
                if previous.checked_add(1) != Some(value) {
                    return Err(DecoderGraphError::NonConsecutivePositions {
                        index,
                        previous,
                        current: value,
                    });
                }
            }
        }
        Ok(DecoderGraphRequest {
            shape: self,
            ids,
            positions,
        })
    }
}

/// Validated metadata request for full decoder structural graph construction.
#[derive(Debug)]
pub struct DecoderGraphRequest<'a> {
    shape: DecoderGraphShape,
    ids: &'a [i32],
    positions: &'a [i32],
}

impl<'a> DecoderGraphRequest<'a> {
    pub fn shape(&self) -> DecoderGraphShape {
        self.shape
    }
    pub fn ids(&self) -> &'a [i32] {
        self.ids
    }
    pub fn positions(&self) -> &'a [i32] {
        self.positions
    }
    /// Build metadata only through the explicitly linked structural bridge.
    pub fn structural_graph(&self) -> Result<DecoderStructuralGraph, DecoderGraphError> {
        DecoderStructuralGraph::build(self)
    }
    /// Always rejects until an independent approved CUDA executor exists.
    pub fn execute(&self) -> Result<Vec<f32>, DecoderGraphError> {
        Err(DecoderGraphError::ExecutorUnavailable)
    }
}

#[cfg(ggml_structural_native)]
mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub fn decoder_structural_create(
            vocab: i32,
            hidden: i32,
            intermediate: i32,
            num_layers: i32,
            num_heads: i32,
            max_seq: i32,
            count: i32,
            epsilon: f32,
            rope_theta: f32,
            ids: *const i32,
            positions: *const i32,
        ) -> *mut c_void;
        pub fn decoder_structural_inspect(graph: *mut c_void) -> i32;
        pub fn decoder_structural_node_count(graph: *mut c_void) -> i32;
        pub fn decoder_structural_destroy(graph: *mut c_void);
    }
}

/// Owns native full-decoder graph metadata, never tensor payload or compute.
/// Deliberately not Send/Sync and cannot be cloned.
pub struct DecoderStructuralGraph {
    #[cfg(ggml_structural_native)]
    pointer: std::ptr::NonNull<std::ffi::c_void>,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl DecoderStructuralGraph {
    pub const fn available() -> bool {
        cfg!(ggml_structural_native)
    }

    pub(crate) fn build(request: &DecoderGraphRequest<'_>) -> Result<Self, DecoderGraphError> {
        #[cfg(ggml_structural_native)]
        {
            let s = request.shape();
            // SAFETY: request validated all dimensions, lengths, IDs, consecutive
            // positions, epsilon and rope_theta. The synchronous bridge reads
            // ids/positions only during creation and retains no input pointer.
            let raw = unsafe {
                ffi::decoder_structural_create(
                    s.vocab(),
                    s.hidden(),
                    s.intermediate(),
                    s.num_layers(),
                    s.num_heads(),
                    s.max_sequence_length(),
                    s.token_count(),
                    s.rms_norm_eps(),
                    s.rope_theta(),
                    request.ids().as_ptr(),
                    request.positions().as_ptr(),
                )
            };
            let pointer =
                std::ptr::NonNull::new(raw).ok_or(DecoderGraphError::NativeGraphFailure)?;
            Ok(Self {
                pointer,
                _thread_bound: std::marker::PhantomData,
            })
        }
        #[cfg(not(ggml_structural_native))]
        {
            let _ = request;
            Err(DecoderGraphError::ExecutorUnavailable)
        }
    }

    pub fn inspect(&self) -> bool {
        #[cfg(ggml_structural_native)]
        // SAFETY: private native owner is live for this borrow.
        unsafe {
            ffi::decoder_structural_inspect(self.pointer.as_ptr()) == 1
        }
        #[cfg(not(ggml_structural_native))]
        {
            false
        }
    }

    pub fn node_count(&self) -> Option<usize> {
        #[cfg(ggml_structural_native)]
        {
            // SAFETY: private native owner is live for this borrow.
            let count = unsafe { ffi::decoder_structural_node_count(self.pointer.as_ptr()) };
            usize::try_from(count).ok()
        }
        #[cfg(not(ggml_structural_native))]
        {
            None
        }
    }

    pub fn execute(&self) -> Result<Vec<f32>, DecoderGraphError> {
        Err(DecoderGraphError::ExecutorUnavailable)
    }
}

#[cfg(ggml_structural_native)]
impl Drop for DecoderStructuralGraph {
    fn drop(&mut self) {
        // SAFETY: exclusive handle from create, no Clone or public raw pointer.
        unsafe { ffi::decoder_structural_destroy(self.pointer.as_ptr()) }
    }
}
