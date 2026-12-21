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
//! - `forward_last_into(..., out: &mut [f32])`: same, writing into `out`
//!   (no allocation in the decode loop).
//!
//! Design:
//! - All compute in F32. Weights are packed once: q/k/v fused into one
//!   `[3h, h]` weight, gate/up fused into one `[2i, h]` weight, plus `o`,
//!   `down` and `lm_head`.
//! - Activations live in a preallocated scratch (sized for `CHUNK` tokens) that
//!   is reused across calls; longer inputs are processed in chunks of `CHUNK`
//!   tokens (later chunks attend to the earlier chunks' staged K/V).
//! - KV cache: one 2 MiB-aligned allocation (transparent huge pages advised,
//!   every page touched at creation so no page fault lands in a forward call;
//!   [`FastKvCache::reset`] empties it for reuse without reallocating). Per
//!   layer, keys `[head][..]` in the block-transposed layout of `ops::KB`
//!   (a query's scores for 16 keys come out of one vector FMA chain, and a
//!   head's keys are one sequential stream) and values `[head][max_seq][dim]`,
//!   F32. New K/V are written into slots past the
//!   committed length; the length is committed only after every check passes,
//!   so errors leave the cache unchanged.
//! - RoPE tables precomputed in F64 (exactly the reference's angles) and stored
//!   as F32 in the pairwise-duplicated form of `ops::rope_into`; the
//!   `1/sqrt(head_dim)` softmax scale is folded into q.
//! - Attention: one pool task per head (vectorized RoPE, K/V store, then
//!   causal attention for the chunk's queries in blocks of `QBLOCK`), exact
//!   softmax.
//! - Prefill last-layer pruning (`forward_last_*` only): the last layer
//!   computes K/V for every token (they enter the cache), but q, attention,
//!   o_proj, the residual and the FFN only for the last token, whose logits
//!   are the only output. The cache contents are bit-identical to the
//!   unpruned path; the last token's logits equal it up to F32 summation
//!   order (its o/gate-up/down products use the m = 1 GEMV kernel instead of
//!   the m = 128 GEMM tile). `RGR_FAST_PRUNE=0` disables pruning (A/B).
use crate::{
    gemm::{matmul_t, matmul_t_acc, matmul_t_swiglu, PackedWeight},
    ops,
    pool::Pool,
};
use runtime_model::{ModelConfig, Weights};
use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

#[derive(Debug)]
pub struct FastError(pub String);
impl fmt::Display for FastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for FastError {}

/// Maximum number of tokens evaluated per internal pass.
const CHUNK: usize = 256;
/// Queries per prefill attention block (`ops::attention_block`).
const QBLOCK: usize = 8;
/// Row-parallel elementwise ops use the pool only from this many rows on.
const PAR_ROWS: usize = 4;

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    qkv: PackedWeight,
    o: PackedWeight,
    gate_up: PackedWeight,
    down: PackedWeight,
}

/// Activation scratch for up to `cap` tokens.
struct Scratch {
    cap: usize,
    x: Vec<f32>,
    delta: Vec<f32>,
    xn: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    gu: Vec<f32>,
    act: Vec<f32>,
    /// `[head][QBLOCK][max_seq]` softmax scratch.
    scores: Vec<f32>,
    /// `[head][dim]` rotated key of a decode token before the cache store.
    kbuf: Vec<f32>,
}

pub struct FastDecoder {
    config: ModelConfig,
    pool: Pool,
    embedding: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    lm_head: PackedWeight,
    /// `[max_seq][head_dim]`, pairwise form (see `ops::rope_into`).
    cos2: Vec<f32>,
    sin2: Vec<f32>,
    /// `[head_dim / 2][max_seq]`, transposed form (see
    /// `ops::rope_store_keys`); same F32 values as `cos2`/`sin2`.
    cos_t: Vec<f32>,
    sin_t: Vec<f32>,
    /// Floats per head in a layer's K plane (`ops::keys_len(max_seq, dim)`).
    khead: usize,
    /// Last-layer pruning for `forward_last_*` (see the module docs).
    prune: bool,
    /// GEMM epilogues: residual adds into `x` (`matmul_t_acc`) and fused
    /// SwiGLU (`matmul_t_swiglu`) instead of separate passes.
    fused: bool,
    scratch: Mutex<Scratch>,
    prof: Profiler,
    identity: Arc<()>,
}

const TOTAL: usize = 0;
const GEMM: usize = 1;
const ATTENTION: usize = 2;
const LM_HEAD: usize = 3;
const NORM: usize = 4;
const SILU: usize = 5;
const ROPE_CPU: usize = 6;
const ATTN_CPU: usize = 7;
const SLOTS: usize = 8;

/// Wall-clock time per decoder phase, accumulated while profiling is on.
/// `total - gemm - attention - lm_head - norm - silu` is spent in residual
/// adds, embedding copies, finiteness checks and dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub struct Profile {
    pub total_ns: u64,
    /// Layer projections (fused qkv, o, fused gate/up, down).
    pub gemm_ns: u64,
    /// RoPE, K/V cache writes and attention (one parallel region per layer).
    pub attention_ns: u64,
    /// Final norm and lm_head.
    pub lm_head_ns: u64,
    /// (Residual add +) RMSNorm regions, including the embedding gather.
    pub norm_ns: u64,
    /// SiLU(gate) * up.
    pub silu_ns: u64,
    /// CPU time (summed over threads) of the RoPE + K/V store part of the
    /// attention regions.
    pub rope_kv_cpu_ns: u64,
    /// CPU time (summed over threads) of the attention part.
    pub attention_cpu_ns: u64,
}

#[derive(Default)]
struct Profiler {
    on: AtomicBool,
    ns: [AtomicU64; SLOTS],
}

impl Profiler {
    #[inline]
    fn time<R>(&self, slot: usize, f: impl FnOnce() -> R) -> R {
        if !self.on.load(Ordering::Relaxed) {
            return f();
        }
        let start = Instant::now();
        let r = f();
        self.add(slot, start);
        r
    }
    #[inline]
    fn add(&self, slot: usize, start: Instant) {
        self.ns[slot].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    #[inline]
    fn start(&self) -> Option<Instant> {
        self.on.load(Ordering::Relaxed).then(Instant::now)
    }
}

/// 2 MiB-aligned, zeroed `f32` buffer whose pages are all committed at
/// creation (transparent huge pages advised on Linux unless `RGR_NO_THP=1`).
struct KvBuf {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: `KvBuf` owns its allocation exclusively (like a `Vec<f32>`).
unsafe impl Send for KvBuf {}
unsafe impl Sync for KvBuf {}

const KV_ALIGN: usize = 2 << 20;

impl KvBuf {
    fn new(len: usize) -> Self {
        let len = len.max(1);
        let bytes = (len * 4).next_multiple_of(KV_ALIGN);
        let layout = std::alloc::Layout::from_size_align(bytes, KV_ALIGN).expect("kv layout");
        // SAFETY: nonzero size.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        advise_huge(raw, bytes);
        // Commit every page now (a zeroed allocation is mapped lazily), so
        // page faults never land inside a forward call. Volatile so the
        // stores of the (already zero) values are kept.
        for off in (0..bytes).step_by(4096) {
            // SAFETY: `off < bytes`.
            unsafe { std::ptr::write_volatile(raw.add(off), 0u8) };
        }
        Self {
            ptr: raw.cast(),
            len,
        }
    }
    fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr
    }
    fn as_slice(&self) -> &[f32] {
        // SAFETY: `len` floats were allocated (and zeroed) in `new`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for KvBuf {
    fn drop(&mut self) {
        let bytes = (self.len * 4).next_multiple_of(KV_ALIGN);
        // SAFETY: allocated in `new` with this layout.
        unsafe {
            std::alloc::dealloc(
                self.ptr.cast(),
                std::alloc::Layout::from_size_align_unchecked(bytes, KV_ALIGN),
            )
        };
    }
}

#[cfg(target_os = "linux")]
fn advise_huge(ptr: *mut u8, bytes: usize) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    if std::env::var_os("RGR_NO_THP").is_some_and(|v| v != "0") {
        return;
    }
    // SAFETY: `ptr..ptr + bytes` is a live allocation owned by the caller;
    // the advice is only a hint (failure is ignored).
    unsafe {
        madvise(ptr.cast(), bytes, MADV_HUGEPAGE);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_huge(_ptr: *mut u8, _bytes: usize) {}

/// `RGR_FAST_EPILOGUE=0` replaces the fused GEMM epilogues by separate
/// SiLU and residual-add passes (read once; for A/B comparisons).
fn fused_epilogues() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RGR_FAST_EPILOGUE").is_none_or(|v| v != "0"))
}

/// `RGR_FAST_PRUNE=0` turns last-layer pruning off (read once).
fn prune_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RGR_FAST_PRUNE").is_none_or(|v| v != "0"))
}

/// Rotated keys (transposed) and values for every layer, bound to one decoder.
pub struct FastKvCache {
    identity: Arc<()>,
    /// Per layer: K plane (`heads * khead`) then V plane
    /// (`max_seq * hidden`).
    buf: KvBuf,
    layer_len: usize,
    k_len: usize,
    /// (heads, head_dim, max_seq, layers).
    shape: (usize, usize, usize, usize),
    len: usize,
    next_position: usize,
}

impl FastKvCache {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Empties the cache for a new sequence, keeping (and reusing) its
    /// allocation: no reallocation, no page faults, no zeroing (stale slots
    /// are never read, every slot is written before it becomes visible).
    pub fn reset(&mut self) {
        self.len = 0;
        self.next_position = 0;
    }
    /// Same as [`FastKvCache::reset`].
    pub fn clear(&mut self) {
        self.reset();
    }
    /// True when both caches hold the same committed length, next position
    /// and bit-identical K/V entries for every committed slot (stale slots
    /// past the length are ignored). For tests.
    #[doc(hidden)]
    pub fn same_contents(&self, other: &FastKvCache) -> bool {
        if self.len != other.len
            || self.next_position != other.next_position
            || self.layer_len != other.layer_len
            || self.k_len != other.k_len
            || self.shape != other.shape
        {
            return false;
        }
        let (heads, dim, seq, layers) = self.shape;
        let khead = self.k_len / heads;
        let (a, b) = (self.buf.as_slice(), other.buf.as_slice());
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        (0..layers).all(|l| {
            let base = l * self.layer_len;
            (0..heads).all(|hd| {
                let k0 = base + hd * khead;
                let v0 = base + self.k_len + hd * seq * dim;
                (0..self.len).all(|t| {
                    let keys = |buf: &[f32]| {
                        (0..dim)
                            .map(|d| buf[k0 + ops::key_index(t, d, dim)].to_bits())
                            .collect::<Vec<_>>()
                    };
                    let vals = |buf: &[f32]| bits(&buf[v0 + t * dim..v0 + (t + 1) * dim]);
                    keys(a) == keys(b) && vals(a) == vals(b)
                })
            })
        })
    }

    /// (K plane, V plane) pointers of layer `l`.
    fn planes(&mut self, l: usize) -> (Ptr, Ptr) {
        // SAFETY: `l < layers`, so both planes lie inside the buffer.
        let base = unsafe { self.buf.as_mut_ptr().add(l * self.layer_len) };
        (Ptr(base), Ptr(unsafe { base.add(self.k_len) }))
    }
}

/// Raw shared pointer for disjoint parallel writes.
#[derive(Clone, Copy)]
struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    /// SAFETY: caller guarantees `[off, off + len)` is in bounds and not
    /// accessed concurrently through another slice.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, off: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
    /// SAFETY: caller guarantees `[off, off + len)` is in bounds and not
    /// written concurrently.
    unsafe fn slice_ref(&self, off: usize, len: usize) -> &[f32] {
        std::slice::from_raw_parts(self.0.add(off), len)
    }
}

fn err(s: &str) -> FastError {
    FastError(s.into())
}

impl FastDecoder {
    pub fn new(config: ModelConfig, weights: &Weights, threads: usize) -> Result<Self, FastError> {
        config.validate().map_err(|e| FastError(e.to_string()))?;
        for (name, shape) in config.tensor_shapes() {
            let w = weights.get(&name).ok_or_else(|| err("missing tensor"))?;
            if w.shape != shape
                || w.data.len() != shape.iter().product::<usize>()
                || w.data.iter().any(|v| !v.is_finite())
            {
                return Err(err("invalid weights"));
            }
        }
        let c = &config;
        let (h, i) = (c.hidden_size, c.intermediate_size);
        let get = |n: &str| &weights.get(n).expect("validated").data;
        let cat = |names: &[String]| -> Vec<f32> {
            names.iter().flat_map(|n| get(n).iter().copied()).collect()
        };
        let layers = (0..c.num_layers)
            .map(|l| {
                let name = |n: &str| format!("layers.{l}.{n}.weight");
                let qkv = cat(&[name("q_proj"), name("k_proj"), name("v_proj")]);
                let gate_up = cat(&[name("gate_proj"), name("up_proj")]);
                Layer {
                    attn_norm: get(&name("attention_norm")).clone(),
                    ffn_norm: get(&name("ffn_norm")).clone(),
                    qkv: PackedWeight::new(&qkv, 3 * h, h),
                    o: PackedWeight::new(get(&name("o_proj")), h, h),
                    gate_up: PackedWeight::new(&gate_up, 2 * i, h),
                    down: PackedWeight::new(get(&name("down_proj")), h, i),
                }
            })
            .collect();
        let dim = h / c.num_heads;
        let seq = c.max_sequence_length;
        let mut cos2 = Vec::with_capacity(seq * dim);
        let mut sin2 = Vec::with_capacity(seq * dim);
        for p in 0..seq {
            for j in (0..dim).step_by(2) {
                let angle = p as f64 * c.rope_theta.powf(-(j as f64) / dim as f64);
                let (s, co) = angle.sin_cos();
                cos2.extend([co as f32, co as f32]);
                sin2.extend([-s as f32, s as f32]);
            }
        }
        let half = dim / 2;
        let mut cos_t = vec![0.0f32; half * seq];
        let mut sin_t = vec![0.0f32; half * seq];
        for p in 0..seq {
            for j in 0..half {
                cos_t[j * seq + p] = cos2[p * dim + 2 * j];
                sin_t[j * seq + p] = sin2[p * dim + 2 * j + 1];
            }
        }
        let khead = ops::keys_len(seq, dim);
        let cap = CHUNK.min(seq);
        let scratch = Scratch {
            cap,
            x: vec![0.0; cap * h],
            delta: vec![0.0; cap * h],
            xn: vec![0.0; cap * h],
            qkv: vec![0.0; cap * 3 * h],
            attn: vec![0.0; cap * h],
            gu: vec![0.0; cap * 2 * i],
            act: vec![0.0; cap * i],
            scores: vec![0.0; c.num_heads * QBLOCK * seq],
            kbuf: vec![0.0; h],
        };
        Ok(Self {
            pool: Pool::new(threads),
            embedding: get("token_embedding.weight").clone(),
            layers,
            final_norm: get("final_norm.weight").clone(),
            lm_head: PackedWeight::new(get("lm_head.weight"), c.vocab_size, h),
            cos2,
            sin2,
            cos_t,
            sin_t,
            khead,
            prune: prune_enabled(),
            fused: fused_epilogues(),
            scratch: Mutex::new(scratch),
            prof: Profiler::default(),
            identity: Arc::new(()),
            config,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// True when `forward_last_*` prunes the last layer (see the module docs).
    pub fn prunes_last_layer(&self) -> bool {
        self.prune
    }

    /// True when the fused GEMM epilogues (residual add, SwiGLU) are used.
    pub fn uses_fused_epilogues(&self) -> bool {
        self.fused
    }

    /// Overrides the variant switches read from the environment at
    /// construction (`RGR_FAST_PRUNE`, `RGR_FAST_EPILOGUE`), for A/B
    /// benchmarks in one process. Both variants compute the same function.
    #[doc(hidden)]
    pub fn set_variant(&mut self, prune: bool, fused: bool) {
        self.prune = prune;
        self.fused = fused;
    }

    /// A new, empty cache for this decoder. The allocation (all layers, the
    /// full context) is committed here, outside any forward call; reuse it
    /// across sequences with [`FastKvCache::reset`].
    pub fn new_kv_cache(&self) -> FastKvCache {
        let c = &self.config;
        let k_len = c.num_heads * self.khead;
        let layer_len = k_len + c.max_sequence_length * c.hidden_size;
        FastKvCache {
            identity: self.identity.clone(),
            buf: KvBuf::new(c.num_layers * layer_len),
            layer_len,
            k_len,
            shape: (
                c.num_heads,
                c.hidden_size / c.num_heads,
                c.max_sequence_length,
                c.num_layers,
            ),
            len: 0,
            next_position: 0,
        }
    }

    /// Evaluates the appended tokens and returns logits for every one of them.
    /// Errors leave the cache unchanged.
    pub fn forward_with_kv_cache(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut FastKvCache,
    ) -> Result<Vec<Vec<f32>>, FastError> {
        let mut out = Vec::with_capacity(tokens.len());
        self.evaluate(tokens, positions, cache, Output::All(&mut out))?;
        Ok(out)
    }

    /// Evaluates the appended tokens and returns only the last token's logits.
    pub fn forward_last_with_kv_cache(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut FastKvCache,
    ) -> Result<Vec<f32>, FastError> {
        let mut out = vec![0.0; self.config.vocab_size];
        self.forward_last_into(tokens, positions, cache, &mut out)?;
        Ok(out)
    }

    /// Like `forward_last_with_kv_cache`, writing the logits into `out`
    /// (`vocab_size` values). On error `out` contents are unspecified.
    pub fn forward_last_into(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut FastKvCache,
        out: &mut [f32],
    ) -> Result<(), FastError> {
        if out.len() != self.config.vocab_size {
            return Err(err("output length must equal vocab_size"));
        }
        self.evaluate(tokens, positions, cache, Output::Last(out))
    }

    fn validate(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &FastKvCache,
    ) -> Result<(), FastError> {
        let c = &self.config;
        if !Arc::ptr_eq(&self.identity, &cache.identity) {
            return Err(err("cache belongs to another decoder"));
        }
        if cache.len > 0 && positions.first() != Some(&cache.next_position) {
            return Err(err("cache positions must be contiguous"));
        }
        let n = tokens.len();
        if n == 0
            || n > c.max_sequence_length.saturating_sub(cache.len)
            || n != positions.len()
            || tokens.iter().any(|&t| t as usize >= c.vocab_size)
            || positions.iter().any(|&p| p >= c.max_sequence_length)
            || positions.windows(2).any(|p| p[1] != p[0] + 1)
        {
            return Err(err("invalid tokens or positions"));
        }
        Ok(())
    }

    fn evaluate(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut FastKvCache,
        output: Output<'_>,
    ) -> Result<(), FastError> {
        self.validate(tokens, positions, cache)?;
        self.prof.time(TOTAL, || {
            self.evaluate_valid(tokens, positions, cache, output)
        })
    }

    /// Checks (for `forward_last_*`): the last token's logits, and every
    /// token's final hidden state, except that under last-layer pruning the
    /// earlier tokens' state is checked where it enters the last layer and the
    /// last layer's K/V entries are checked directly (the only part of those
    /// tokens' last-layer computation that is kept). Either way every value
    /// that enters the cache is checked, so a failed call leaves no trace.
    fn evaluate_valid(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut FastKvCache,
        mut output: Output<'_>,
    ) -> Result<(), FastError> {
        let c = &self.config;
        let (h, v) = (c.hidden_size, c.vocab_size);
        let n = tokens.len();
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *guard;
        let mut finite = true;
        let mut start = 0;
        while start < n {
            let m = s.cap.min(n - start);
            let last_chunk = start + m == n;
            // Rows whose final hidden state is needed.
            let keep = match output {
                Output::Last(_) if last_chunk && self.prune => 1,
                _ => m,
            };
            finite &= self.forward_chunk(
                s,
                &tokens[start..start + m],
                positions[start],
                cache.len + start,
                cache,
                keep,
            );
            let x = &s.x[..m * h];
            match &mut output {
                Output::All(out) => {
                    let start_t = self.prof.start();
                    self.rows(m, Ptr(s.xn.as_mut_ptr()), h, |t, xn| {
                        ops::rmsnorm(&x[t * h..(t + 1) * h], &self.final_norm, c.rms_norm_eps, xn)
                    });
                    let mut logits = vec![0.0; m * v];
                    matmul_t(&s.xn[..m * h], m, h, &self.lm_head, &mut logits, &self.pool);
                    if let Some(t0) = start_t {
                        self.prof.add(LM_HEAD, t0);
                    }
                    finite &= ops::all_finite(&logits);
                    out.extend(logits.chunks_exact(v).map(<[f32]>::to_vec));
                }
                Output::Last(out) => {
                    finite &= ops::all_finite(x);
                    if last_chunk {
                        let start_t = self.prof.start();
                        let xn = &mut s.xn[..h];
                        ops::rmsnorm(&x[(m - 1) * h..], &self.final_norm, c.rms_norm_eps, xn);
                        matmul_t(xn, 1, h, &self.lm_head, out, &self.pool);
                        if let Some(t0) = start_t {
                            self.prof.add(LM_HEAD, t0);
                        }
                        finite &= ops::all_finite(out);
                    }
                }
            }
            start += m;
        }
        if !finite {
            if let Output::All(out) = output {
                out.clear();
            }
            return Err(err("nonfinite output"));
        }
        cache.len += n;
        cache.next_position = positions[n - 1] + 1;
        Ok(())
    }

    fn mm(&self, a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32]) {
        self.prof
            .time(GEMM, || matmul_t(a, m, k, w, out, &self.pool));
    }

    /// `out += a * w^T` (fused residual add).
    fn mm_acc(&self, a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32]) {
        self.prof
            .time(GEMM, || matmul_t_acc(a, m, k, w, out, &self.pool));
    }

    /// Enables or disables the (cheap, wall-clock) phase profiler.
    pub fn set_profiling(&self, on: bool) {
        self.prof.on.store(on, Ordering::Relaxed);
    }

    /// Returns the profile accumulated since the last call and resets it.
    pub fn take_profile(&self) -> Profile {
        let t = |i: usize| self.prof.ns[i].swap(0, Ordering::Relaxed);
        Profile {
            total_ns: t(TOTAL),
            gemm_ns: t(GEMM),
            attention_ns: t(ATTENTION),
            lm_head_ns: t(LM_HEAD),
            norm_ns: t(NORM),
            silu_ns: t(SILU),
            rope_kv_cpu_ns: t(ROPE_CPU),
            attention_cpu_ns: t(ATTN_CPU),
        }
    }

    /// Runs `f(row, out_row)` for `m` rows of width `w` of `out`, in parallel
    /// (contiguous chunks of rows) when worthwhile.
    fn rows<F: Fn(usize, &mut [f32]) + Sync>(&self, m: usize, out: Ptr, w: usize, f: F) {
        let run = |t: usize| {
            // SAFETY: each row is a disjoint `w`-wide slice of the buffer.
            f(t, unsafe { out.slice(t * w, w) })
        };
        let threads = self.pool.threads();
        if m >= PAR_ROWS && threads > 1 {
            let chunk = m.div_ceil(2 * threads);
            self.pool.parallel_for_chunks(m, chunk, |r| r.for_each(run));
        } else {
            (0..m).for_each(run);
        }
    }

    /// One decode token (`m == 1`): per head (one pool task each) RoPE, K/V
    /// store at `slot0` and attention over `slot0 + 1` positions.
    fn decode_attention(&self, s: &mut Scratch, pos0: usize, slot0: usize, kc: Ptr, vc: Ptr) {
        let c = &self.config;
        let (h, heads) = (c.hidden_size, c.num_heads);
        let dim = h / heads;
        let seq = c.max_sequence_length;
        let khead = self.khead;
        let scale = (1.0 / (dim as f64).sqrt()) as f32;
        let qkv = Ptr(s.qkv.as_mut_ptr());
        let attn = Ptr(s.attn.as_mut_ptr());
        let scores = Ptr(s.scores.as_mut_ptr());
        let kbuf = Ptr(s.kbuf.as_mut_ptr());
        let (cs, sn) = (
            &self.cos2[pos0 * dim..(pos0 + 1) * dim],
            &self.sin2[pos0 * dim..(pos0 + 1) * dim],
        );
        let prof = &self.prof;
        let task = |hd: usize| {
            let t0 = prof.start();
            // SAFETY: head `hd` owns columns `hd*dim..` of q/k/v/attn, its own
            // K/V cache planes, scores and kbuf rows; `slot0 < seq`.
            let kt = unsafe { kc.slice(hd * khead, khead) };
            let vh = unsafe { vc.slice(hd * seq * dim, seq * dim) };
            let sc = unsafe { scores.slice(hd * QBLOCK * seq, seq) };
            let kb = unsafe { kbuf.slice(hd * dim, dim) };
            let q = unsafe { qkv.slice(hd * dim, dim) };
            ops::rope_inplace(q, cs, sn, scale);
            ops::rope_into(unsafe { qkv.slice_ref(h + hd * dim, dim) }, cs, sn, 1.0, kb);
            ops::store_keys(kb, 1, dim, kt, slot0);
            vh[slot0 * dim..(slot0 + 1) * dim]
                .copy_from_slice(unsafe { qkv.slice_ref(2 * h + hd * dim, dim) });
            let t1 = prof.start();
            let out = unsafe { attn.slice(hd * dim, dim) };
            ops::attention_row(q, kt, vh, slot0 + 1, sc, out);
            if let (Some(a), Some(b)) = (t0, t1) {
                prof.ns[ROPE_CPU].fetch_add((b - a).as_nanos() as u64, Ordering::Relaxed);
                prof.add(ATTN_CPU, b);
            }
        };
        if self.pool.threads() > 1 && heads > 1 {
            self.pool.parallel_for(heads, task);
        } else {
            (0..heads).for_each(task);
        }
    }

    /// Prefill attention for `m > 1` tokens at positions `pos0..` (cache
    /// slots `slot0..`), queries `r0..m` only (outputs compact at the start of
    /// `s.attn`). One pool task per head, which keeps that head's data in one
    /// core's caches: RoPE + K store and V store for every token, then q RoPE
    /// and causal attention in blocks of `QBLOCK` queries. Returns false if
    /// `check_kv` and a K/V entry is not finite.
    #[allow(clippy::too_many_arguments)]
    fn prefill_attention(
        &self,
        s: &mut Scratch,
        m: usize,
        r0: usize,
        pos0: usize,
        slot0: usize,
        kc: Ptr,
        vc: Ptr,
        check_kv: bool,
    ) -> bool {
        let c = &self.config;
        let (h, heads) = (c.hidden_size, c.num_heads);
        let dim = h / heads;
        let seq = c.max_sequence_length;
        let khead = self.khead;
        let scale = (1.0 / (dim as f64).sqrt()) as f32;
        let prof = &self.prof;
        let kv_ok = AtomicBool::new(true);
        let qkv = Ptr(s.qkv.as_mut_ptr());
        let attn = Ptr(s.attn.as_mut_ptr());
        let scores = Ptr(s.scores.as_mut_ptr());
        let (cos2, sin2) = (&self.cos2, &self.sin2);
        let (cos_t, sin_t) = (&self.cos_t, &self.sin_t);
        let kv_ok_ref = &kv_ok;
        let task = |hd: usize| {
            let t0 = prof.start();
            // SAFETY: head `hd` owns columns `hd*dim..(hd+1)*dim` of every
            // q/k/v/attn row (q rotated in place), its own K/V cache planes
            // and scores rows; validation bounds `slot0 + m <= seq`. The k/v
            // columns are only read, so the strided view of this head's k
            // columns (`ks`) only overlaps other heads' q columns that it
            // never reads.
            let kt = unsafe { kc.slice(hd * khead, khead) };
            let vh = unsafe { vc.slice(hd * seq * dim, seq * dim) };
            let sc = unsafe { scores.slice(hd * QBLOCK * seq, QBLOCK * seq) };
            let ks = unsafe { qkv.slice_ref(h + hd * dim, (m - 1) * 3 * h + dim) };
            ops::rope_store_keys(ks, 3 * h, m, dim, cos_t, sin_t, seq, pos0, kt, slot0);
            for t in 0..m {
                let v = unsafe { qkv.slice_ref(t * 3 * h + 2 * h + hd * dim, dim) };
                vh[(slot0 + t) * dim..(slot0 + t + 1) * dim].copy_from_slice(v);
            }
            if check_kv {
                let keys = (0..m)
                    .all(|t| (0..dim).all(|d| kt[ops::key_index(slot0 + t, d, dim)].is_finite()));
                if !(keys && ops::all_finite(&vh[slot0 * dim..(slot0 + m) * dim])) {
                    kv_ok_ref.store(false, Ordering::Relaxed);
                }
            }
            let t1 = prof.start();
            // Query blocks are aligned to the chunk start, so the last query
            // of a block (the only one when pruned) gets exactly the
            // computation it has in the unpruned path.
            let mut t = r0 - r0 % QBLOCK;
            while t < m {
                let lo = t.max(r0);
                let nq = (t + QBLOCK).min(m) - lo;
                for j in 0..nq {
                    let p = pos0 + lo + j;
                    let q = unsafe { qkv.slice((lo + j) * 3 * h + hd * dim, dim) };
                    let (cs, sn) = (&cos2[p * dim..(p + 1) * dim], &sin2[p * dim..(p + 1) * dim]);
                    ops::rope_inplace(q, cs, sn, scale);
                }
                let qs: [&[f32]; QBLOCK] = std::array::from_fn(|j| {
                    let row = (lo + j.min(nq - 1)) * 3 * h + hd * dim;
                    unsafe { qkv.slice_ref(row, dim) }
                });
                let mut outs: [&mut [f32]; QBLOCK] = std::array::from_fn(|j| {
                    // Unused entries (j >= nq) get empty slices.
                    let (o, len) = if j < nq {
                        ((lo - r0 + j) * h + hd * dim, dim)
                    } else {
                        (0, 0)
                    };
                    unsafe { attn.slice(o, len) }
                });
                ops::attention_block(&qs[..nq], kt, vh, slot0 + lo + 1, sc, seq, &mut outs[..nq]);
                t += QBLOCK;
            }
            if let (Some(a), Some(b)) = (t0, t1) {
                prof.ns[ROPE_CPU].fetch_add((b - a).as_nanos() as u64, Ordering::Relaxed);
                prof.add(ATTN_CPU, b);
            }
        };
        if self.pool.threads() > 1 && heads > 1 {
            self.pool.parallel_for(heads, task);
        } else {
            (0..heads).for_each(task);
        }
        kv_ok.into_inner()
    }

    /// Evaluates `toks` (at positions `pos0..`) through every layer, writing
    /// K/V into cache slots `slot0..` for every token. Only the last `keep`
    /// tokens go through the last layer's attention and FFN (`keep < m` is
    /// last-layer pruning); on return, rows `m - keep..m` of `s.x` hold those
    /// tokens' final residual stream and the other rows hold the residual
    /// stream entering the last layer (all rows are final when `keep == m`).
    /// Returns false if a pruned last layer produced a nonfinite K/V entry.
    fn forward_chunk(
        &self,
        s: &mut Scratch,
        toks: &[u32],
        pos0: usize,
        slot0: usize,
        cache: &mut FastKvCache,
        keep: usize,
    ) -> bool {
        let c = &self.config;
        let (h, i) = (c.hidden_size, c.intermediate_size);
        let eps = c.rms_norm_eps;
        let m = toks.len();
        let pool = &self.pool;
        let nl = self.layers.len();
        debug_assert!((1..=m).contains(&keep));
        let kv_ok = AtomicBool::new(true);
        let fused = self.fused;

        let x = Ptr(s.x.as_mut_ptr());
        let delta = Ptr(s.delta.as_mut_ptr());
        let xn = Ptr(s.xn.as_mut_ptr());
        let emb = &self.embedding;

        for (l, layer) in self.layers.iter().enumerate() {
            let last = l + 1 == nl;
            // Rows that go through this layer's attention output and FFN; they
            // are stored compactly at the start of attn/delta/xn/gu/act.
            let r = if last { keep } else { m };
            let r0 = m - r;

            // Attention block: (embedding gather | residual add) + RMSNorm,
            // for all rows (K/V of every token are needed).
            let t0 = self.prof.start();
            self.rows(m, xn, h, |t, out| {
                // SAFETY: row `t` of x/delta is touched only by this task.
                let xr = unsafe { x.slice(t * h, h) };
                if l == 0 {
                    let tok = toks[t] as usize;
                    xr.copy_from_slice(&emb[tok * h..(tok + 1) * h]);
                    ops::rmsnorm(xr, &layer.attn_norm, eps, out);
                } else if fused {
                    ops::rmsnorm(xr, &layer.attn_norm, eps, out);
                } else {
                    let dr = unsafe { delta.slice(t * h, h) };
                    ops::add_rmsnorm(xr, dr, &layer.attn_norm, eps, out);
                }
            });
            if let Some(t0) = t0 {
                self.prof.add(NORM, t0);
            }
            self.mm(&s.xn[..m * h], m, h, &layer.qkv, &mut s.qkv[..m * 3 * h]);

            let (kc, vc) = cache.planes(l);
            let t_att = self.prof.start();
            if m == 1 {
                self.decode_attention(s, pos0, slot0, kc, vc);
            } else {
                let ok = self.prefill_attention(s, m, r0, pos0, slot0, kc, vc, last && r < m);
                if !ok {
                    kv_ok.store(false, Ordering::Relaxed);
                }
            }
            if let Some(t0) = t_att {
                self.prof.add(ATTENTION, t0);
            }
            if fused {
                self.mm_acc(&s.attn[..r * h], r, h, &layer.o, &mut s.x[r0 * h..m * h]);
            } else {
                self.mm(&s.attn[..r * h], r, h, &layer.o, &mut s.delta[..r * h]);
            }

            // FFN block (rows r0..m, stored compactly).
            let t0 = self.prof.start();
            self.rows(r, xn, h, |t, out| {
                // SAFETY: row `r0 + t` of x and row `t` of delta are touched
                // only by this task.
                let xr = unsafe { x.slice((r0 + t) * h, h) };
                if fused {
                    ops::rmsnorm(xr, &layer.ffn_norm, eps, out);
                } else {
                    let dr = unsafe { delta.slice(t * h, h) };
                    ops::add_rmsnorm(xr, dr, &layer.ffn_norm, eps, out);
                }
            });
            if let Some(t0) = t0 {
                self.prof.add(NORM, t0);
            }
            if fused {
                let (a, out) = (&s.xn[..r * h], &mut s.act[..r * i]);
                self.prof
                    .time(GEMM, || matmul_t_swiglu(a, r, h, &layer.gate_up, out, pool));
                self.mm_acc(&s.act[..r * i], r, i, &layer.down, &mut s.x[r0 * h..m * h]);
            } else {
                self.mm(&s.xn[..r * h], r, h, &layer.gate_up, &mut s.gu[..r * 2 * i]);
                let t0 = self.prof.start();
                let gu = &s.gu;
                self.rows(r, Ptr(s.act.as_mut_ptr()), i, |t, out| {
                    let g = &gu[t * 2 * i..(t * 2 + 1) * i];
                    let u = &gu[(t * 2 + 1) * i..(t + 1) * 2 * i];
                    ops::silu_mul(g, u, out);
                });
                if let Some(t0) = t0 {
                    self.prof.add(SILU, t0);
                }
                self.mm(&s.act[..r * i], r, i, &layer.down, &mut s.delta[..r * h]);
            }
        }
        // Final residual add for the kept rows (done by the epilogue when
        // fused).
        if !fused {
            let r0 = m - keep;
            let d = &s.delta;
            self.rows(
                keep,
                Ptr(unsafe { s.x.as_mut_ptr().add(r0 * h) }),
                h,
                |t, xr| ops::add_assign(xr, &d[t * h..(t + 1) * h]),
            );
        }
        kv_ok.into_inner()
    }
}

enum Output<'a> {
    All(&'a mut Vec<Vec<f32>>),
    Last(&'a mut [f32]),
}
