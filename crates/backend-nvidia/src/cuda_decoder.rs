// SPDX-License-Identifier: GPL-2.0-only
//! Host validation and optional native `ggml-cuda` numerical decoder executor
//! with persistent per-layer GPU KV cache (`tiny_decoder` layout, no CPU fallback).

use std::fmt;

const MAX_LAYERS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaDecoderError {
    InvalidConfig,
    InvalidWeights(&'static str),
    NonFiniteWeights,
    InvalidDevice(u32),
    InvalidInput(&'static str),
    InvalidTokenId {
        index: usize,
        value: u32,
    },
    InvalidPosition {
        index: usize,
        value: usize,
    },
    NonConsecutivePositions {
        index: usize,
        previous: usize,
        current: usize,
    },
    NonContiguousContinuation {
        expected: usize,
        actual: usize,
    },
    SequenceTooLong,
    ForeignCache,
    UnsupportedOp,
    AllocationFailed,
    ComputeFailed,
    NonFiniteOutput,
    ExecutorUnavailable,
    NativeError(i32),
}

impl fmt::Display for CudaDecoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaDecoderError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaDecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub max_sequence_length: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
}

fn checked_f32_bytes_2d(a: usize, b: usize) -> Result<usize, CudaDecoderError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(CudaDecoderError::InvalidConfig)
}

fn checked_f32_bytes_3d(a: usize, b: usize, c: usize) -> Result<usize, CudaDecoderError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(c))
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(CudaDecoderError::InvalidConfig)
}

impl CudaDecoderConfig {
    pub fn validate(&self) -> Result<(), CudaDecoderError> {
        if [
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_layers,
            self.num_heads,
            self.max_sequence_length,
        ]
        .iter()
        .any(|&d| d == 0 || d > i32::MAX as usize)
        {
            return Err(CudaDecoderError::InvalidConfig);
        }
        if self.num_layers > MAX_LAYERS || !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(CudaDecoderError::InvalidConfig);
        }
        let head_dim = self.hidden_size / self.num_heads;
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(CudaDecoderError::InvalidConfig);
        }
        let eps_f32 = self.rms_norm_eps as f32;
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !eps_f32.is_finite()
            || eps_f32 <= 0.0
        {
            return Err(CudaDecoderError::InvalidConfig);
        }
        let theta_f32 = self.rope_theta as f32;
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !theta_f32.is_finite()
            || theta_f32 <= 0.0
        {
            return Err(CudaDecoderError::InvalidConfig);
        }

        checked_f32_bytes_2d(self.vocab_size, self.hidden_size)?;
        checked_f32_bytes_2d(self.hidden_size, self.hidden_size)?;
        checked_f32_bytes_2d(self.intermediate_size, self.hidden_size)?;
        checked_f32_bytes_2d(self.hidden_size, self.max_sequence_length)?;
        checked_f32_bytes_2d(self.max_sequence_length, self.vocab_size)?;
        checked_f32_bytes_3d(
            self.max_sequence_length,
            self.max_sequence_length,
            self.num_heads,
        )?;
        checked_f32_bytes_3d(head_dim, self.num_heads, self.max_sequence_length)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CudaDecoderLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    pub o_proj: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub gate_proj: &'a [f32],
    pub up_proj: &'a [f32],
    pub down_proj: &'a [f32],
}

#[derive(Clone, Debug)]
pub struct CudaDecoderWeights<'a> {
    pub token_embedding: &'a [f32],
    pub final_norm: &'a [f32],
    pub lm_head: &'a [f32],
    pub layers: Vec<CudaDecoderLayerWeights<'a>>,
}

fn check_slice(
    name: &'static str,
    slice: &[f32],
    expected_len: usize,
) -> Result<(), CudaDecoderError> {
    if slice.len() != expected_len {
        return Err(CudaDecoderError::InvalidWeights(name));
    }
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(CudaDecoderError::NonFiniteWeights);
    }
    Ok(())
}

impl CudaDecoderWeights<'_> {
    pub fn validate(&self, config: &CudaDecoderConfig) -> Result<(), CudaDecoderError> {
        config.validate()?;
        if self.layers.len() != config.num_layers {
            return Err(CudaDecoderError::InvalidWeights("layers"));
        }
        let vh = config.vocab_size * config.hidden_size;
        let h = config.hidden_size;
        let hh = config.hidden_size * config.hidden_size;
        let ih = config.intermediate_size * config.hidden_size;

        check_slice("token_embedding", self.token_embedding, vh)?;
        check_slice("final_norm", self.final_norm, h)?;
        check_slice("lm_head", self.lm_head, vh)?;

        for layer in &self.layers {
            check_slice("attn_norm", layer.attn_norm, h)?;
            check_slice("q_proj", layer.q_proj, hh)?;
            check_slice("k_proj", layer.k_proj, hh)?;
            check_slice("v_proj", layer.v_proj, hh)?;
            check_slice("o_proj", layer.o_proj, hh)?;
            check_slice("ffn_norm", layer.ffn_norm, h)?;
            check_slice("gate_proj", layer.gate_proj, ih)?;
            check_slice("up_proj", layer.up_proj, ih)?;
            check_slice("down_proj", layer.down_proj, ih)?;
        }
        Ok(())
    }
}

/// Validates step tokens and positions against model configuration and cache state.
pub fn validate_step_inputs(
    config: &CudaDecoderConfig,
    past_len: usize,
    last_position: Option<usize>,
    tokens: &[u32],
    positions: &[usize],
) -> Result<(), CudaDecoderError> {
    if tokens.is_empty() {
        return Err(CudaDecoderError::InvalidInput("empty token batch"));
    }
    if tokens.len() != positions.len() {
        return Err(CudaDecoderError::InvalidInput(
            "tokens and positions length mismatch",
        ));
    }
    if past_len >= config.max_sequence_length
        || tokens.len() > config.max_sequence_length - past_len
    {
        return Err(CudaDecoderError::SequenceTooLong);
    }
    for (index, &value) in tokens.iter().enumerate() {
        if value as usize >= config.vocab_size {
            return Err(CudaDecoderError::InvalidTokenId { index, value });
        }
    }
    for (index, &value) in positions.iter().enumerate() {
        if value >= config.max_sequence_length {
            return Err(CudaDecoderError::InvalidPosition { index, value });
        }
        if index == 0 {
            if let Some(last) = last_position {
                if last.checked_add(1) != Some(value) {
                    return Err(CudaDecoderError::NonContiguousContinuation {
                        expected: last.saturating_add(1),
                        actual: value,
                    });
                }
            }
        } else {
            let previous = positions[index - 1];
            if previous.checked_add(1) != Some(value) {
                return Err(CudaDecoderError::NonConsecutivePositions {
                    index,
                    previous,
                    current: value,
                });
            }
        }
    }
    Ok(())
}

#[cfg(ggml_cuda_exec_native)]
mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct RawConfig {
        pub vocab: i32,
        pub hidden: i32,
        pub intermediate: i32,
        pub num_layers: i32,
        pub num_heads: i32,
        pub max_seq: i32,
        pub epsilon: f32,
        pub rope_theta: f32,
    }

    #[repr(C)]
    pub struct RawLayerWeights {
        pub attn_norm: *const f32,
        pub q_proj: *const f32,
        pub k_proj: *const f32,
        pub v_proj: *const f32,
        pub o_proj: *const f32,
        pub ffn_norm: *const f32,
        pub gate_proj: *const f32,
        pub up_proj: *const f32,
        pub down_proj: *const f32,
    }

    #[repr(C)]
    pub struct RawWeights {
        pub token_embedding: *const f32,
        pub final_norm: *const f32,
        pub lm_head: *const f32,
        pub layers: *const RawLayerWeights,
    }

    extern "C" {
        pub fn ggml_cuda_exec_device_count() -> i32;
        pub fn ggml_cuda_exec_create(
            device: i32,
            cfg: *const RawConfig,
            weights: *const RawWeights,
            out_handle: *mut *mut c_void,
        ) -> i32;
        pub fn ggml_cuda_exec_destroy(handle: *mut c_void);
        pub fn ggml_cuda_exec_kv_create(exec: *mut c_void, out_kv: *mut *mut c_void) -> i32;
        pub fn ggml_cuda_exec_kv_destroy(kv: *mut c_void);
        pub fn ggml_cuda_exec_kv_len(kv: *const c_void) -> i32;
        pub fn ggml_cuda_exec_last_graph_nodes(exec: *const c_void) -> i32;
        pub fn ggml_cuda_exec_eval(
            exec: *mut c_void,
            kv: *mut c_void,
            token_ids: *const i32,
            positions: *const i32,
            count: i32,
            out_logits: *mut f32,
            out_logits_len: usize,
        ) -> i32;
        pub fn ggml_cuda_exec_profile_set(exec: *mut c_void, level: i32) -> i32;
        pub fn ggml_cuda_exec_profile_phase(exec: *const c_void, phase: i32) -> f64;
        pub fn ggml_cuda_exec_profile_op(
            exec: *const c_void,
            index: i32,
            ms: *mut f64,
            calls: *mut i64,
        ) -> *const std::ffi::c_char;
    }
}

#[cfg(ggml_cuda_exec_native)]
fn map_status(code: i32, device: u32) -> CudaDecoderError {
    match code {
        1 => CudaDecoderError::InvalidInput("native bridge rejected argument"),
        2 => CudaDecoderError::InvalidDevice(device),
        3 => CudaDecoderError::NonFiniteWeights,
        4 => CudaDecoderError::UnsupportedOp,
        5 => CudaDecoderError::AllocationFailed,
        6 => CudaDecoderError::ComputeFailed,
        7 => CudaDecoderError::NonFiniteOutput,
        8 => CudaDecoderError::ForeignCache,
        9 => CudaDecoderError::SequenceTooLong,
        10 => CudaDecoderError::InvalidInput("invalid positions"),
        other => CudaDecoderError::NativeError(other),
    }
}

#[cfg(ggml_cuda_exec_native)]
struct ExecInner {
    handle: std::ptr::NonNull<std::ffi::c_void>,
    device: u32,
}

#[cfg(ggml_cuda_exec_native)]
impl Drop for ExecInner {
    fn drop(&mut self) {
        // SAFETY: `handle` is exclusively owned by this `ExecInner` and all
        // `CudaDecoderKvCache` instances hold an `Rc<ExecInner>`, so every KV
        // buffer is freed before `ggml_cuda_exec_destroy` frees the CUDA backend.
        unsafe { ffi::ggml_cuda_exec_destroy(self.handle.as_ptr()) }
    }
}

/// Thread-bound (`!Send`, `!Sync`) native `ggml-cuda` numerical decoder executor.
pub struct CudaDecoderExecutor {
    config: CudaDecoderConfig,
    device: u32,
    #[cfg(ggml_cuda_exec_native)]
    inner: std::rc::Rc<ExecInner>,
    #[cfg(not(ggml_cuda_exec_native))]
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

/// Persistent GPU KV cache bound to a single `CudaDecoderExecutor`.
/// Keeps its parent executor alive via `Rc` so GPU KV buffers are always
/// destroyed before the CUDA backend handle.
pub struct CudaDecoderKvCache {
    len: usize,
    last_position: Option<usize>,
    #[cfg(ggml_cuda_exec_native)]
    owner: std::rc::Rc<ExecInner>,
    #[cfg(ggml_cuda_exec_native)]
    handle: std::ptr::NonNull<std::ffi::c_void>,
    #[cfg(not(ggml_cuda_exec_native))]
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(ggml_cuda_exec_native)]
impl Drop for CudaDecoderKvCache {
    fn drop(&mut self) {
        // SAFETY: exclusive native KV handle created by `ggml_cuda_exec_kv_create`;
        // `self.owner` guarantees the CUDA backend is still alive during free.
        unsafe { ffi::ggml_cuda_exec_kv_destroy(self.handle.as_ptr()) }
    }
}

/// What the native bridge measures while a profile is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaProfileLevel {
    /// No timers (the default).
    Off,
    /// Wall time of each phase of an evaluation; the GPU work runs as usual.
    Phases,
    /// Phases, plus every graph node run alone and synchronized. Slower than a
    /// normal evaluation (no overlap, no fusion): good for shares, not for speed.
    Ops,
}

/// Milliseconds accumulated since [`CudaDecoderExecutor::start_profile`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CudaProfile {
    /// `(phase, milliseconds)` in execution order.
    pub phases: Vec<(&'static str, f64)>,
    /// `(op, milliseconds, calls)`; empty below [`CudaProfileLevel::Ops`].
    pub ops: Vec<(String, f64, u64)>,
}

#[cfg(ggml_cuda_exec_native)]
const PROFILE_PHASES: [&str; 6] = [
    "build_graph",
    "alloc_graph",
    "upload_inputs",
    "gpu_compute",
    "download_logits",
    "check_and_copy",
];

impl CudaDecoderKvCache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn last_position(&self) -> Option<usize> {
        self.last_position
    }
}

impl CudaDecoderExecutor {
    pub const fn available() -> bool {
        cfg!(ggml_cuda_exec_native)
    }

    pub fn device_count() -> Result<u32, CudaDecoderError> {
        #[cfg(ggml_cuda_exec_native)]
        {
            // SAFETY: thread-safe CUDA device count query in ggml-cuda.
            let count = unsafe { ffi::ggml_cuda_exec_device_count() };
            u32::try_from(count).map_err(|_| CudaDecoderError::NativeError(count))
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            Err(CudaDecoderError::ExecutorUnavailable)
        }
    }

    pub fn new(
        device: u32,
        config: CudaDecoderConfig,
        weights: &CudaDecoderWeights<'_>,
    ) -> Result<Self, CudaDecoderError> {
        weights.validate(&config)?;
        let device_i32 =
            i32::try_from(device).map_err(|_| CudaDecoderError::InvalidDevice(device))?;

        #[cfg(ggml_cuda_exec_native)]
        {
            let raw_cfg = ffi::RawConfig {
                vocab: config.vocab_size as i32,
                hidden: config.hidden_size as i32,
                intermediate: config.intermediate_size as i32,
                num_layers: config.num_layers as i32,
                num_heads: config.num_heads as i32,
                max_seq: config.max_sequence_length as i32,
                epsilon: config.rms_norm_eps as f32,
                rope_theta: config.rope_theta as f32,
            };
            let raw_layers: Vec<ffi::RawLayerWeights> = weights
                .layers
                .iter()
                .map(|l| ffi::RawLayerWeights {
                    attn_norm: l.attn_norm.as_ptr(),
                    q_proj: l.q_proj.as_ptr(),
                    k_proj: l.k_proj.as_ptr(),
                    v_proj: l.v_proj.as_ptr(),
                    o_proj: l.o_proj.as_ptr(),
                    ffn_norm: l.ffn_norm.as_ptr(),
                    gate_proj: l.gate_proj.as_ptr(),
                    up_proj: l.up_proj.as_ptr(),
                    down_proj: l.down_proj.as_ptr(),
                })
                .collect();
            let raw_weights = ffi::RawWeights {
                token_embedding: weights.token_embedding.as_ptr(),
                final_norm: weights.final_norm.as_ptr(),
                lm_head: weights.lm_head.as_ptr(),
                layers: raw_layers.as_ptr(),
            };
            let mut out_handle: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: all dimensions, slice lengths, and finite weight values were
            // validated above; `ggml_cuda_exec_create` copies weights synchronously
            // onto the GPU and retains no host pointers after returning.
            let status = unsafe {
                ffi::ggml_cuda_exec_create(device_i32, &raw_cfg, &raw_weights, &mut out_handle)
            };
            if status != 0 {
                return Err(map_status(status, device));
            }
            let handle =
                std::ptr::NonNull::new(out_handle).ok_or(CudaDecoderError::AllocationFailed)?;
            Ok(Self {
                config,
                device,
                inner: std::rc::Rc::new(ExecInner { handle, device }),
            })
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            let _ = device_i32;
            Err(CudaDecoderError::ExecutorUnavailable)
        }
    }

    pub fn config(&self) -> &CudaDecoderConfig {
        &self.config
    }

    pub fn device(&self) -> u32 {
        self.device
    }

    pub fn last_graph_nodes(&self) -> Option<usize> {
        #[cfg(ggml_cuda_exec_native)]
        {
            // SAFETY: `self.inner.handle` is live for `&self`.
            let n = unsafe { ffi::ggml_cuda_exec_last_graph_nodes(self.inner.handle.as_ptr()) };
            usize::try_from(n).ok()
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            None
        }
    }

    /// Sets the profile level and clears the accumulated times.
    pub fn start_profile(&self, level: CudaProfileLevel) -> Result<(), CudaDecoderError> {
        #[cfg(ggml_cuda_exec_native)]
        {
            let level = match level {
                CudaProfileLevel::Off => 0,
                CudaProfileLevel::Phases => 1,
                CudaProfileLevel::Ops => 2,
            };
            // SAFETY: `self.inner.handle` is live; the executor is thread-bound (`!Sync`).
            let status =
                unsafe { ffi::ggml_cuda_exec_profile_set(self.inner.handle.as_ptr(), level) };
            if status != 0 {
                return Err(map_status(status, self.inner.device));
            }
            Ok(())
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            let _ = level;
            Err(CudaDecoderError::ExecutorUnavailable)
        }
    }

    /// Reads the accumulated times without clearing them.
    pub fn profile(&self) -> Result<CudaProfile, CudaDecoderError> {
        #[cfg(ggml_cuda_exec_native)]
        {
            let handle = self.inner.handle.as_ptr();
            // SAFETY: live handle; the index is range-checked by the bridge.
            let phases = PROFILE_PHASES
                .iter()
                .enumerate()
                .map(|(i, &name)| {
                    (name, unsafe {
                        ffi::ggml_cuda_exec_profile_phase(handle, i as i32)
                    })
                })
                .collect();
            let mut ops = Vec::new();
            loop {
                let (mut ms, mut calls) = (0.0f64, 0i64);
                // SAFETY: live handle and valid out-pointers; a non-null result is a
                // NUL-terminated string with static lifetime in the native library.
                let label = unsafe {
                    let p = ffi::ggml_cuda_exec_profile_op(
                        handle,
                        ops.len() as i32,
                        &mut ms,
                        &mut calls,
                    );
                    if p.is_null() {
                        break;
                    }
                    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
                };
                ops.push((label, ms, calls.max(0) as u64));
            }
            Ok(CudaProfile { phases, ops })
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            Err(CudaDecoderError::ExecutorUnavailable)
        }
    }

    pub fn new_kv_cache(&self) -> Result<CudaDecoderKvCache, CudaDecoderError> {
        #[cfg(ggml_cuda_exec_native)]
        {
            let mut out_kv: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: `self.inner.handle` is a valid live executor handle.
            let status =
                unsafe { ffi::ggml_cuda_exec_kv_create(self.inner.handle.as_ptr(), &mut out_kv) };
            if status != 0 {
                return Err(map_status(status, self.inner.device));
            }
            let handle =
                std::ptr::NonNull::new(out_kv).ok_or(CudaDecoderError::AllocationFailed)?;
            Ok(CudaDecoderKvCache {
                len: 0,
                last_position: None,
                owner: std::rc::Rc::clone(&self.inner),
                handle,
            })
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            Err(CudaDecoderError::ExecutorUnavailable)
        }
    }

    pub fn forward(
        &self,
        tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<Vec<f32>>, CudaDecoderError> {
        let mut cache = self.new_kv_cache()?;
        self.forward_with_kv_cache(tokens, positions, &mut cache)
    }

    pub fn forward_with_kv_cache(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut CudaDecoderKvCache,
    ) -> Result<Vec<Vec<f32>>, CudaDecoderError> {
        #[cfg(ggml_cuda_exec_native)]
        {
            if !std::rc::Rc::ptr_eq(&self.inner, &cache.owner) {
                return Err(CudaDecoderError::ForeignCache);
            }
            validate_step_inputs(
                &self.config,
                cache.len,
                cache.last_position,
                tokens,
                positions,
            )?;

            let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
            let count = tokens.len();
            let vocab = self.config.vocab_size;
            let total_logits = count
                .checked_mul(vocab)
                .ok_or(CudaDecoderError::InvalidInput("logits overflow"))?;
            let mut flat_logits = vec![0.0f32; total_logits];

            // SAFETY: `self.inner.handle` and `cache.handle` are live and matched;
            // `ids_i32`, `pos_i32`, and `flat_logits` have validated exact lengths.
            let status = unsafe {
                ffi::ggml_cuda_exec_eval(
                    self.inner.handle.as_ptr(),
                    cache.handle.as_ptr(),
                    ids_i32.as_ptr(),
                    pos_i32.as_ptr(),
                    count as i32,
                    flat_logits.as_mut_ptr(),
                    flat_logits.len(),
                )
            };
            if status != 0 {
                return Err(map_status(status, self.inner.device));
            }
            if flat_logits.iter().any(|v| !v.is_finite()) {
                return Err(CudaDecoderError::NonFiniteOutput);
            }
            // SAFETY: `cache.handle` is live; verify Rust cache length mirrors native KV length.
            let native_len = unsafe { ffi::ggml_cuda_exec_kv_len(cache.handle.as_ptr()) };
            if native_len != (cache.len + count) as i32 {
                return Err(CudaDecoderError::ComputeFailed);
            }
            cache.len += count;
            cache.last_position = positions.last().copied();

            Ok(flat_logits
                .chunks_exact(vocab)
                .map(|row| row.to_vec())
                .collect())
        }
        #[cfg(not(ggml_cuda_exec_native))]
        {
            let _ = (tokens, positions, cache);
            Err(CudaDecoderError::ExecutorUnavailable)
        }
    }
}
