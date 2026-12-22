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
//!   `[3h, h]` weight with its outputs interleaved per head (the thread that
//!   computes a head's q, k and v then runs its attention from its own L2;
//!   the last layer keeps q apart, see pruning), gate/up fused into one
//!   `[2i, h]` weight, plus `o`, `down` and `lm_head`.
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
//! - Decode steps (one token per call) run as a single gang job per token
//!   (`Pool::gang`, see `decode_step`): the threads go through every layer
//!   and the lm_head together, phase by phase with barriers, each with a
//!   stable home slice of every weight plus work stealing, each normalizing
//!   the residual stream itself, prefetching its next slice while it waits
//!   at a barrier. Same kernels and per-column summation order as the per-op
//!   path, hence bit-identical results; `RGR_FAST_DECODE=0` selects the
//!   per-op path (A/B), `RGR_DECODE_PF_KB` the barrier prefetch (default
//!   512 KiB).
//! - On AVX-512, the decode step of large models streams a lossless 28-bit
//!   copy of the linear weights (`packed`: 12.5 % less DRAM traffic) instead
//!   of the F32 panels, which prefill keeps using: extra memory of 7/8 of
//!   the linear weights. Logits then equal the per-op path's up to F32
//!   summation order. `RGR_FAST_PACKED=0` turns it off, `=1` forces it on.
//! - Prefill last-layer pruning (`forward_last_*` only): the last layer
//!   computes K/V for every token (they enter the cache), but q, attention,
//!   o_proj, the residual and the FFN only for the last token, whose logits
//!   are the only output. From q on this is one token's work, so it runs as
//!   the decode step's gang job (`gang_step`; per-op dispatches with
//!   `RGR_FAST_DECODE=0`, same results bit for bit). The cache contents are
//!   bit-identical to the unpruned path; the last token's logits equal it up
//!   to F32 summation order (its q/o/gate-up/down products use the m = 1
//!   GEMV kernel instead of
//!   the m = 128 GEMM tile). `RGR_FAST_PRUNE=0` disables pruning (A/B).
use crate::{
    gemm::{matmul_t, matmul_t_acc, matmul_t_swiglu, PackedWeight},
    ops,
    packed::{DecodeWeight, Packed28},
    pool::{Pool, Team},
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
    /// q/k/v projections, outputs interleaved per head: row columns
    /// `[q_0 k_0 v_0 | q_1 k_1 v_1 | ...]` (each `head_dim` wide), so the
    /// thread that computes a contiguous range of columns has whole heads in
    /// its cache for the attention that follows. In the last layer q is
    /// separate (`q`) and this holds `[k_0 v_0 | k_1 v_1 | ...]`.
    qkv: PackedWeight,
    /// The last layer's q projection (pruning needs it for one token only,
    /// its K and V for every token).
    q: Option<PackedWeight>,
    o: PackedWeight,
    gate_up: PackedWeight,
    down: PackedWeight,
}

/// Where one of q, k or v lives in the `qkv` scratch: row `t`, head `hd` is
/// the `head_dim` floats from `off + t * stride + hd * pitch`.
#[derive(Clone, Copy)]
struct View {
    off: usize,
    stride: usize,
    pitch: usize,
}

impl View {
    #[inline]
    fn at(&self, t: usize, hd: usize) -> usize {
        self.off + t * self.stride + hd * self.pitch
    }
}

impl Layer {
    /// Views of q, k and v in the `qkv` scratch holding `m` rows.
    fn views(&self, m: usize, h: usize, dim: usize) -> [View; 3] {
        let view = |off, stride, pitch| View { off, stride, pitch };
        if self.q.is_some() {
            [
                view(0, h, dim),
                view(m * h, 2 * h, 2 * dim),
                view(m * h + dim, 2 * h, 2 * dim),
            ]
        } else {
            [0, dim, 2 * dim].map(|off| view(off, 3 * h, 3 * dim))
        }
    }
}

/// 28-bit copies of the linear weights for the decode step; `None` where a
/// weight does not suit the format (the F32 panels are used then).
struct PackedLayer {
    q: Option<Packed28>,
    qkv: Option<Packed28>,
    o: Option<Packed28>,
    gate_up: Option<Packed28>,
    down: Option<Packed28>,
}

struct PackedModel {
    layers: Vec<PackedLayer>,
    lm_head: Option<Packed28>,
}

impl PackedModel {
    /// Every linear weight with its 28-bit copy, if any.
    fn weights(&self) -> impl Iterator<Item = &Packed28> {
        self.layers
            .iter()
            .flat_map(|l| [&l.q, &l.qkv, &l.o, &l.gate_up, &l.down])
            .chain([&self.lm_head])
            .flatten()
    }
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
    /// Decode step: one normalized-activation row per pool thread (each
    /// thread normalizes the residual stream itself instead of waiting for
    /// one thread to do it), rows `xn_stride` floats apart.
    xn_team: Vec<f32>,
    xn_stride: usize,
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
    /// Decode steps (`n == 1`) run as one gang job per token (see
    /// `decode_step`); `RGR_FAST_DECODE=0` uses the per-op dispatches of
    /// `forward_chunk` instead (A/B; same results bit for bit).
    gang_decode: bool,
    /// Bytes of its next home range a decode thread prefetches while it
    /// waits at a barrier (`RGR_DECODE_PF_KB`, default 512).
    decode_pf: usize,
    /// 28-bit weights of the decode step (see `packed`), and whether to use
    /// them (`RGR_FAST_PACKED`).
    packed: Option<PackedModel>,
    use_packed: bool,
    /// Work-stealing ranges of the decode step's phases.
    work: WorkRanges,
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
const TAIL: usize = 8;
const SLOTS: usize = 9;

/// Wall-clock time per decoder phase, accumulated while profiling is on.
/// `total - gemm - attention - lm_head - norm - silu - tail` is spent in residual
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
    /// Prefill tail (gang job): the last layer's q, K/V store, attention, o
    /// and FFN for the last token, final norm and lm_head.
    pub tail_ns: u64,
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
/// creation (transparent huge pages advised on Linux unless `RGR_NO_THP`
/// disables them, see `gemm::thp_disabled`).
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
        let raw = unsafe { std::alloc::alloc(layout) };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // Advise huge pages before the first touch, then zero (and thereby
        // commit) every page now, so page faults never land inside a forward
        // call. (`alloc_zeroed` would fault the pages in as 4 KiB pages
        // before the advice, unless THP is in `always` mode.)
        crate::gemm::advise_huge(raw, bytes);
        // SAFETY: `raw` is valid for `bytes` bytes; zero bits are valid f32s.
        unsafe { std::ptr::write_bytes(raw, 0, bytes) };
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

/// `RGR_FAST_DECODE=0` turns the gang decode step off (read once).
fn gang_decode_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RGR_FAST_DECODE").is_none_or(|v| v != "0"))
}

/// Default of [`FastDecoder`]'s barrier prefetch (`RGR_DECODE_PF_KB`).
const DECODE_PF_DEFAULT: usize = 512 << 10;
/// Bytes prefetched per step while waiting at a decode barrier.
const PF_STEP: usize = 4096;

/// `RGR_DECODE_PF_KB`: see `FastDecoder::decode_pf` (read once).
fn decode_prefetch_bytes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("RGR_DECODE_PF_KB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map_or(DECODE_PF_DEFAULT, |kb| kb * 1024)
    })
}

/// Linear weights of at least this many bytes are also kept in the 28-bit
/// format by default: smaller models stream from cache, where the F32
/// kernel is as fast and the copy only costs memory.
const PACKED_MIN_BYTES: usize = 64 << 20;

/// `RGR_FAST_PACKED`: `0` never keeps 28-bit decode weights, `1` always
/// does (if the CPU supports them); by default only for models of at least
/// [`PACKED_MIN_BYTES`] (read once).
fn packed_enabled(linear_bytes: usize) -> bool {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    V.get_or_init(|| std::env::var_os("RGR_FAST_PACKED").map(|v| v != "0"))
        .unwrap_or(linear_bytes >= PACKED_MIN_BYTES)
}

/// Work items of the decode step's phases: per phase parity (`0`/`1`), one
/// range `front | back << 32` per thread. A thread takes items from the
/// front of its own range (its home slice, the same every token), and when
/// it is empty steals from the back of the others' (so a slow or preempted
/// core does not hold the phase up). Phases alternate parities: a thread
/// publishes its range of phase `p + 1` just before the barrier that ends
/// phase `p`, when no thread can still be taking items of phase `p - 1`.
struct WorkRanges {
    slots: Vec<Padded<AtomicU64>>,
}

/// One value per cache-line pair (no false sharing between thread ranges).
#[repr(align(128))]
struct Padded<T>(T);

impl WorkRanges {
    fn new() -> Self {
        Self {
            slots: (0..2 * crate::pool::MAX_THREADS)
                .map(|_| Padded(AtomicU64::new(0)))
                .collect(),
        }
    }

    fn set(&self, parity: usize, t: usize, r: std::ops::Range<usize>) {
        debug_assert!(r.end < 1 << 31);
        self.slots[parity * crate::pool::MAX_THREADS + t]
            .0
            .store(r.start as u64 | (r.end as u64) << 32, Ordering::Relaxed);
    }

    /// Home ranges of `n` items for `nt` threads (before a job starts).
    fn reset(&self, parity: usize, nt: usize, n: usize) {
        for t in 0..nt {
            self.set(parity, t, split(n, nt, t));
        }
    }

    /// The next item for thread `t` of `nt`: the front of its own range,
    /// else the back of another one.
    fn next(&self, parity: usize, t: usize, nt: usize) -> Option<usize> {
        let base = parity * crate::pool::MAX_THREADS;
        let unpack = |s: u64| ((s & 0xffff_ffff) as usize, (s >> 32) as usize);
        let own = &self.slots[base + t].0;
        let mut s = own.load(Ordering::Relaxed);
        loop {
            let (f, b) = unpack(s);
            if f >= b {
                break;
            }
            match own.compare_exchange_weak(s, s + 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(f),
                Err(x) => s = x,
            }
        }
        for d in 1..nt {
            let r = &self.slots[base + (t + d) % nt].0;
            let mut s = r.load(Ordering::Relaxed);
            loop {
                let (f, b) = unpack(s);
                if f >= b {
                    break;
                }
                match r.compare_exchange_weak(
                    s,
                    s - (1 << 32),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Some(b - 1),
                    Err(x) => s = x,
                }
            }
        }
        None
    }
}

/// What a decode thread prefetches while it waits at a barrier: nothing, or
/// the start of its next home range of weight panels (`true`: (gate, up)
/// panel pairs). (Prefetching the next home heads' K/V entries the same way
/// measured +0.3 %, within noise, so attention is not prefetched.)
#[derive(Clone, Copy)]
enum Next<'a> {
    Nothing,
    Weight(DecodeWeight<'a>, bool),
    /// The q/k/v projections of a layer.
    Proj(StepWeights<'a>),
}

/// One layer's weights as the decode step reads them.
#[derive(Clone, Copy)]
struct StepWeights<'a> {
    /// The last layer's separate q weight (then `qkv` holds k and v).
    q: Option<DecodeWeight<'a>>,
    qkv: DecodeWeight<'a>,
    o: DecodeWeight<'a>,
    gate_up: DecodeWeight<'a>,
    down: DecodeWeight<'a>,
}

impl<'a> StepWeights<'a> {
    /// Work items of the q/k/v projections.
    fn proj_items(&self) -> usize {
        self.q.map_or(0, |q| q.items()) + self.qkv.items()
    }

    /// The weight, its item and the output column offset of projection item
    /// `j` for one token whose outputs are laid out as `Layer::views(1, ..)`.
    fn proj_item(&self, j: usize) -> (DecodeWeight<'a>, usize, usize) {
        match self.q {
            Some(q) if j < q.items() => (q, j, 0),
            Some(q) => (self.qkv, j - q.items(), q.n()),
            None => (self.qkv, j, 0),
        }
    }
}

/// The `t`-th of `parts` contiguous, balanced subranges of `0..n`.
#[inline]
fn split(n: usize, parts: usize, t: usize) -> std::ops::Range<usize> {
    n * t / parts..n * (t + 1) / parts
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
    /// The raw pointer (a method, so closures capture the `Send + Sync`
    /// wrapper rather than the bare pointer field).
    #[inline]
    fn p(&self) -> *mut f32 {
        self.0
    }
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
        let dim = h / c.num_heads;
        // Per-head interleaving of row-major `[h, h]` projections.
        let interleave = |names: &[String]| -> Vec<f32> {
            let parts: Vec<&Vec<f32>> = names.iter().map(|n| get(n)).collect();
            (0..c.num_heads)
                .flat_map(|hd| {
                    parts
                        .iter()
                        .map(move |p| &p[hd * dim * h..(hd + 1) * dim * h])
                })
                .flatten()
                .copied()
                .collect()
        };
        let layers: Vec<Layer> = (0..c.num_layers)
            .map(|l| {
                let name = |n: &str| format!("layers.{l}.{n}.weight");
                let [q, k, v] = ["q_proj", "k_proj", "v_proj"].map(name);
                let (q, qkv) = if l + 1 == c.num_layers {
                    (
                        Some(PackedWeight::new(get(&q), h, h)),
                        PackedWeight::new(&interleave(&[k, v]), 2 * h, h),
                    )
                } else {
                    (None, PackedWeight::new(&interleave(&[q, k, v]), 3 * h, h))
                };
                let gate_up = cat(&[name("gate_proj"), name("up_proj")]);
                Layer {
                    attn_norm: get(&name("attention_norm")).clone(),
                    ffn_norm: get(&name("ffn_norm")).clone(),
                    qkv,
                    q,
                    o: PackedWeight::new(get(&name("o_proj")), h, h),
                    gate_up: PackedWeight::new(&gate_up, 2 * i, h),
                    down: PackedWeight::new(get(&name("down_proj")), h, i),
                }
            })
            .collect();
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
            xn_team: vec![0.0; threads.max(1) * h.next_multiple_of(16)],
            xn_stride: h.next_multiple_of(16),
        };
        let mut d = Self {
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
            gang_decode: gang_decode_enabled(),
            decode_pf: decode_prefetch_bytes(),
            packed: None,
            use_packed: false,
            work: WorkRanges::new(),
            scratch: Mutex::new(scratch),
            prof: Profiler::default(),
            identity: Arc::new(()),
            config,
        };
        let linear: usize = d
            .layers
            .iter()
            .flat_map(|l| l.q.iter().chain([&l.qkv, &l.o, &l.gate_up, &l.down]))
            .chain([&d.lm_head])
            .map(|w| w.n() * w.k() * 4)
            .sum();
        d.set_packed(packed_enabled(linear));
        Ok(d)
    }

    /// Turns the 28-bit decode weights on or off, building them if needed
    /// (they stay in memory when turned off); overrides `RGR_FAST_PACKED`,
    /// for A/B benchmarks and tests. No effect without AVX-512.
    #[doc(hidden)]
    pub fn set_packed(&mut self, on: bool) {
        self.use_packed = on && Packed28::is_supported();
        if self.use_packed && self.packed.is_none() {
            let pack = |w: &PackedWeight| Packed28::new(w, &self.pool);
            self.packed = Some(PackedModel {
                layers: self
                    .layers
                    .iter()
                    .map(|l| PackedLayer {
                        q: l.q.as_ref().and_then(pack),
                        qkv: pack(&l.qkv),
                        o: pack(&l.o),
                        gate_up: pack(&l.gate_up),
                        down: pack(&l.down),
                    })
                    .collect(),
                lm_head: pack(&self.lm_head),
            });
        }
    }

    /// The 28-bit decode weights in use: (weights in the format, bytes,
    /// exceptions); zeros when off.
    #[doc(hidden)]
    pub fn packed_stats(&self) -> (usize, usize, usize) {
        let model = self.packed.as_ref().filter(|_| self.use_packed);
        model
            .iter()
            .flat_map(|m| m.weights())
            .fold((0, 0, 0), |(n, b, e), w| {
                (n + 1, b + w.bytes(), e + w.exceptions())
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

    /// Name of the prefill path a pruned `forward_last_*` call of several
    /// tokens takes for the last layer's one-token tail: `gang` (one job,
    /// see `gang_step`), `per-op`, or `none` when pruning is off.
    pub fn prefill_tail_path(&self) -> &'static str {
        match (self.prune, self.fused && self.gang_decode) {
            (false, _) => "none",
            (true, true) => "gang",
            (true, false) => "per-op",
        }
    }

    /// Name of the decode-step path: `gang` (one job per token) or `per-op`.
    pub fn decode_path(&self) -> &'static str {
        if self.gang_decode {
            "gang"
        } else {
            "per-op"
        }
    }

    /// Bytes a decode thread prefetches while waiting at a barrier.
    pub fn decode_prefetch_bytes(&self) -> usize {
        self.decode_pf
    }

    /// Overrides the decode-step switches read from the environment
    /// (`RGR_FAST_DECODE`, `RGR_DECODE_PF_KB`), for A/B benchmarks and tests.
    /// Both decode paths compute the same function bit for bit.
    #[doc(hidden)]
    pub fn set_decode_variant(&mut self, gang: bool, prefetch_bytes: usize) {
        self.gang_decode = gang;
        self.decode_pf = prefetch_bytes;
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
        if n == 1 && self.gang_decode {
            let slot = cache.len;
            let finite = match output {
                Output::Last(out) => self.decode_step(s, tokens[0], positions[0], slot, cache, out),
                Output::All(out) => {
                    let mut logits = vec![0.0; v];
                    let ok = self.decode_step(s, tokens[0], positions[0], slot, cache, &mut logits);
                    if ok {
                        out.push(logits);
                    }
                    ok
                }
            };
            if !finite {
                return Err(err("nonfinite output"));
            }
            cache.len += 1;
            cache.next_position = positions[0] + 1;
            return Ok(());
        }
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
            let toks = &tokens[start..start + m];
            let (pos, slot) = (positions[start], cache.len + start);
            finite &= self.forward_chunk(s, toks, pos, slot, cache, keep);
            if self.gang_tail(m, keep) {
                if let Output::Last(out) = &mut output {
                    // `forward_chunk` stopped after the last layer's K/V
                    // projections: finish the last token as one gang job.
                    finite &= self.prof.time(TAIL, || {
                        self.gang_step(s, Start::Tail(m), pos, slot, cache, out)
                    });
                }
                break;
            }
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

    /// True when `forward_chunk(m tokens, keep)` leaves the last layer from
    /// its q projection on (one token's work, all of it GEMVs bound by
    /// memory bandwidth) to a gang job (`gang_step` with `Start::Tail`).
    fn gang_tail(&self, m: usize, keep: usize) -> bool {
        m > 1 && keep < m && self.fused && self.gang_decode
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
            tail_ns: t(TAIL),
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
    fn decode_attention(
        &self,
        s: &mut Scratch,
        views: [View; 3],
        pos0: usize,
        slot0: usize,
        kc: Ptr,
        vc: Ptr,
    ) {
        let c = &self.config;
        let heads = c.num_heads;
        let dim = c.hidden_size / heads;
        let seq = c.max_sequence_length;
        let khead = self.khead;
        let sc_len = QBLOCK * seq;
        let qkv = Ptr(s.qkv.as_mut_ptr());
        let attn = Ptr(s.attn.as_mut_ptr());
        let scores = Ptr(s.scores.as_mut_ptr());
        let kbuf = Ptr(s.kbuf.as_mut_ptr());
        // (Nonfinite K/V entries are found by the caller's checks of the
        // final hidden state and logits on this path.)
        self.pool.parallel_for(heads, |hd| {
            // SAFETY: head `hd` owns its q/k/v/attn columns, its K/V cache
            // planes, scores and kbuf rows; `slot0 < seq`.
            unsafe {
                self.last_token_head(
                    hd,
                    1,
                    views,
                    pos0,
                    slot0,
                    qkv,
                    kc.slice(hd * khead, khead),
                    vc.slice(hd * seq * dim, seq * dim),
                    scores.slice(hd * sc_len, sc_len),
                    kbuf.slice(hd * dim, dim),
                    attn.slice(hd * dim, dim),
                );
            }
        });
    }

    /// Stores head `hd`'s keys (rotated) and values of `m` tokens at
    /// positions `pos0..`, cache slots `slot0..`; with `check`, returns
    /// false if one of the stored entries is not finite.
    ///
    /// # Safety
    /// The k and v columns of head `hd` (see `views`) in the `m` rows at
    /// `qkv` are initialized and written by no thread meanwhile; `kt` / `vh`
    /// are the head's K/V planes; `slot0 + m <= max_seq`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn store_head(
        &self,
        hd: usize,
        m: usize,
        views: [View; 3],
        pos0: usize,
        slot0: usize,
        qkv: Ptr,
        kt: &mut [f32],
        vh: &mut [f32],
        check: bool,
    ) -> bool {
        let c = &self.config;
        let dim = c.hidden_size / c.num_heads;
        let [_, kv, vv] = views;
        // SAFETY: only head `hd`'s k columns are read, row by row through a
        // raw pointer, so no reference spans other heads' q columns, which
        // their tasks may rotate in place meanwhile (caller contract).
        unsafe {
            ops::rope_store_keys_raw(
                qkv.p().add(kv.at(0, hd)),
                kv.stride,
                m,
                dim,
                &self.cos_t,
                &self.sin_t,
                c.max_sequence_length,
                pos0,
                kt,
                slot0,
            )
        };
        let vals = &mut vh[slot0 * dim..(slot0 + m) * dim];
        for (t, o) in vals.chunks_exact_mut(dim).enumerate() {
            // SAFETY: head `hd`'s v columns of row `t` (caller contract).
            o.copy_from_slice(unsafe { qkv.slice_ref(vv.at(t, hd), dim) });
        }
        !check
            || (ops::all_finite(vals)
                && (0..m)
                    .all(|t| (0..dim).all(|d| kt[ops::key_index(slot0 + t, d, dim)].is_finite())))
    }

    /// One head of the last of `m` new tokens (`m == 1`: a decode token) at
    /// positions `pos0..`, cache slots `slot0..`: RoPE and K/V store of all
    /// `m`, then q RoPE (in place, scaled) and attention of the last one over
    /// `slot0 + m` positions into `out`. `kb` is a scratch row. Returns false
    /// if a new K or V entry is not finite.
    ///
    /// # Safety
    /// `qkv` holds the `m` rows' q/k/v laid out as `views`; head `hd`'s
    /// columns of them, `out` (`dim` floats), `kb` (`dim`), `sc`
    /// (`>= slot0 + m`) and the head's K/V planes `kt` / `vh` are accessed
    /// by no other thread meanwhile; `slot0 + m <= max_seq`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn last_token_head(
        &self,
        hd: usize,
        m: usize,
        views: [View; 3],
        pos0: usize,
        slot0: usize,
        qkv: Ptr,
        kt: &mut [f32],
        vh: &mut [f32],
        sc: &mut [f32],
        kb: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        let c = &self.config;
        let dim = c.hidden_size / c.num_heads;
        let scale = (1.0 / (dim as f64).sqrt()) as f32;
        let (pos, slot) = (pos0 + m - 1, slot0 + m - 1);
        let (cs, sn) = (
            &self.cos2[pos * dim..(pos + 1) * dim],
            &self.sin2[pos * dim..(pos + 1) * dim],
        );
        // SAFETY: head `hd`'s columns (caller contract).
        let q = unsafe { qkv.slice(views[0].at(m - 1, hd), dim) };
        ops::rope_inplace(q, cs, sn, scale);
        let ok = if m == 1 {
            // SAFETY: as above.
            let (k, v) = unsafe {
                (
                    qkv.slice_ref(views[1].at(0, hd), dim),
                    qkv.slice_ref(views[2].at(0, hd), dim),
                )
            };
            ops::rope_into(k, cs, sn, 1.0, kb);
            ops::store_keys(kb, 1, dim, kt, slot);
            vh[slot * dim..(slot + 1) * dim].copy_from_slice(v);
            ops::all_finite(kb) && ops::all_finite(v)
        } else {
            // SAFETY: forwarded caller contract.
            unsafe { self.store_head(hd, m, views, pos0, slot0, qkv, kt, vh, true) }
        };
        if m == 1 {
            ops::attention_row(q, kt, vh, slot + 1, sc, out);
        } else {
            // The kernel (and so the summation order) this query has in
            // `prefill_attention`.
            ops::attention_block(&[q], kt, vh, slot + 1, sc, slot + 1, &mut [out]);
        }
        ok
    }

    /// A decode token (`n == 1`) as one gang job: the pool's threads run
    /// every layer together, phase by phase, separated by barriers:
    /// - q/k/v projections (each thread first RMS-normalizes the residual
    ///   stream into its own row: no serial step and no barrier for it);
    /// - per head: RoPE, K/V store and attention;
    /// - o projection + residual;
    /// - norm (per thread), gate/up projection + SwiGLU;
    /// - down projection + residual;
    ///
    /// then the final norm (per thread) and the lm_head. The work items of
    /// a phase (weight panels, panel pairs or heads) are split into one
    /// contiguous home range per thread, the same every token, so a thread
    /// streams the same weight bytes each token; a thread that runs out
    /// steals from the back of the others' ranges ([`WorkRanges`]), so a
    /// slower core does not hold the phase up. While it waits at a barrier
    /// a thread prefetches the start of its next home range (up to
    /// `decode_pf` bytes), using its otherwise idle memory bandwidth.
    ///
    /// Kernels and per-column summation order are those of the per-op path
    /// (`forward_chunk` with `m = 1`), so results are bit-identical to it
    /// (up to summation order with 28-bit weights, see `packed`) and
    /// independent of the thread count. Returns false if the token's
    /// new K/V entries, its final hidden state or its logits are not finite.
    fn decode_step(
        &self,
        s: &mut Scratch,
        tok: u32,
        pos: usize,
        slot: usize,
        cache: &mut FastKvCache,
        logits: &mut [f32],
    ) -> bool {
        let (tok, h) = (tok as usize, self.config.hidden_size);
        let emb = &self.embedding[tok * h..(tok + 1) * h];
        self.gang_step(s, Start::Token(emb), pos, slot, cache, logits)
    }

    /// The gang job of `decode_step` (`Start::Token`), or of the end of a
    /// pruned prefill (`Start::Tail(m)`): the last layer from its q
    /// projection on for the last of `m` tokens at positions `pos0..`, cache
    /// slots `slot0..`. For the tail, `s.x` holds the residual stream
    /// entering the last layer (`m` rows) and `s.qkv` the `m` rows' K and V
    /// projections; all `m` K/V entries are stored and checked here.
    fn gang_step(
        &self,
        s: &mut Scratch,
        start: Start<'_>,
        pos0: usize,
        slot0: usize,
        cache: &mut FastKvCache,
        logits: &mut [f32],
    ) -> bool {
        let c = &self.config;
        let (h, i, heads, v) = (
            c.hidden_size,
            c.intermediate_size,
            c.num_heads,
            c.vocab_size,
        );
        let dim = h / heads;
        let seq = c.max_sequence_length;
        let eps = c.rms_norm_eps;
        let khead = self.khead;
        let sc_len = QBLOCK * seq;
        let (m, emb, l0) = match start {
            Start::Token(emb) => (1, Some(emb), 0),
            Start::Tail(m) => (m, None, self.layers.len() - 1),
        };
        assert!(m <= s.cap && slot0 + m <= seq && pos0 + m <= seq);
        // The token's row of the residual stream.
        let x = Ptr(s.x[(m - 1) * h..m * h].as_mut_ptr());
        let qkv = Ptr(s.qkv.as_mut_ptr());
        let attn = Ptr(s.attn.as_mut_ptr());
        let gu = Ptr(s.gu.as_mut_ptr());
        let act = Ptr(s.act.as_mut_ptr());
        let scores = Ptr(s.scores.as_mut_ptr());
        let kbuf = Ptr(s.kbuf.as_mut_ptr());
        let xn_team = Ptr(s.xn_team.as_mut_ptr());
        let xn_stride = s.xn_stride;
        assert!(s.xn_team.len() >= self.pool.threads() * xn_stride);
        let kv_base = Ptr(cache.buf.as_mut_ptr());
        let (layer_len, k_len) = (cache.layer_len, cache.k_len);
        assert_eq!(logits.len(), v);
        let logits_p = Ptr(logits.as_mut_ptr());
        let finite = AtomicBool::new(true);
        let prof = &self.prof;
        let pf = self.decode_pf;
        let work = &self.work;
        // The weights as this step reads them (F32 panels or 28-bit form).
        let packed = self.packed.as_ref().filter(|_| self.use_packed);
        let weights = |l: usize| {
            let (f, p) = (&self.layers[l], packed.map(|m| &m.layers[l]));
            StepWeights {
                q: f.q
                    .as_ref()
                    .map(|q| DecodeWeight::new(q, p.and_then(|p| p.q.as_ref()))),
                qkv: DecodeWeight::new(&f.qkv, p.and_then(|p| p.qkv.as_ref())),
                o: DecodeWeight::new(&f.o, p.and_then(|p| p.o.as_ref())),
                gate_up: DecodeWeight::new(&f.gate_up, p.and_then(|p| p.gate_up.as_ref())),
                down: DecodeWeight::new(&f.down, p.and_then(|p| p.down.as_ref())),
            }
        };
        let lm_head = DecodeWeight::new(&self.lm_head, packed.and_then(|m| m.lm_head.as_ref()));
        let first_items = match (emb, weights(l0).q) {
            // The tail's K/V projections are done.
            (None, Some(q)) => q.items(),
            _ => weights(l0).proj_items(),
        };
        let nt0 = self.pool.threads();
        // Home ranges of the first phase, before the job starts.
        work.reset(0, nt0, first_items);

        let body = |t: usize, team: &Team| {
            let nt = team.size();
            if nt != nt0 {
                // Serial (nested) call: this thread owns every item.
                work.set(0, 0, 0..first_items);
            }
            let mut stamp =
                (t == 0 && emb.is_some() && prof.on.load(Ordering::Relaxed)).then(Instant::now);
            // Thread 0's wall time since the last lap goes to `slot`.
            let mut lap = |slot: usize| {
                if let Some(st) = stamp.as_mut() {
                    let now = Instant::now();
                    prof.ns[slot].fetch_add((now - *st).as_nanos() as u64, Ordering::Relaxed);
                    *st = now;
                }
            };
            // SAFETY: row `t` of the team rows is this thread's alone.
            let xn = unsafe { xn_team.slice(t * xn_stride, h) };
            // Phase `ph` takes its items from work ranges `ph % 2`.
            let ph = std::cell::Cell::new(0usize);
            let next = || work.next(ph.get() % 2, t, nt);
            // Ends the phase: publishes this thread's home range of the next
            // phase (`n` items of `w`; pairs if `pairs`), then waits at the
            // barrier, prefetching that range's start meanwhile.
            let end_phase = |n: usize, next_data: Next<'_>| {
                let r = split(n, nt, t);
                work.set((ph.get() + 1) % 2, t, r.clone());
                // Memory regions of this thread's next home items.
                let region = |j: usize| match next_data {
                    Next::Nothing => None,
                    Next::Weight(w, pairs) => w.region(&r, pairs, j),
                    Next::Proj(w) => {
                        let item = r.start + j;
                        (item < r.end)
                            .then(|| {
                                let (w, jp, _) = w.proj_item(item);
                                w.region(&(jp..jp + 1), false, 0)
                            })
                            .flatten()
                    }
                };
                // While waiting, prefetch those regions in order, `PF_STEP`
                // bytes per step, up to `pf` bytes in all.
                let (mut j, mut off, mut done) = (0usize, 0usize, 0usize);
                team.barrier_while(|| {
                    while done < pf {
                        let Some((p, len)) = region(j) else {
                            return false;
                        };
                        if off >= len {
                            (j, off) = (j + 1, 0);
                            continue;
                        }
                        let step = PF_STEP.min(len - off);
                        ops::prefetch_bytes(p.wrapping_add(off), step);
                        off += step;
                        done += step;
                        return true;
                    }
                    false
                });
                ph.set(ph.get() + 1);
            };
            let mut ok = true;
            for (l, layer) in self.layers.iter().enumerate().skip(l0) {
                let views = layer.views(m, h, dim);
                let w = weights(l);
                // Gate/up items: (gate, up) panel pairs with the fused
                // SwiGLU, else panels (then a separate SiLU phase).
                let swiglu_items = w.gate_up.swiglu_items();
                let gu_items = swiglu_items.unwrap_or_else(|| w.gate_up.items());
                // SAFETY: layer `l`'s K and V planes lie inside the cache.
                let kc = Ptr(unsafe { kv_base.p().add(l * layer_len) });
                let vc = Ptr(unsafe { kc.p().add(k_len) });
                // SAFETY: `x` is complete (previous barrier) and is not
                // written before the barrier after the attention (layer 0 of
                // a decode token reads the embedding row instead).
                let src: &[f32] = match emb {
                    Some(emb) if l == 0 => emb,
                    _ => unsafe { x.slice_ref(0, h) },
                };
                ops::rmsnorm(src, &layer.attn_norm, eps, xn);
                lap(NORM);
                while let Some(jp) = next() {
                    // SAFETY: every panel's columns of the qkv row are
                    // written by one item (the tail computes q only, into
                    // the last of the `m` rows).
                    let (pw, jp, col) = w.proj_item(jp);
                    unsafe {
                        let out = qkv.p().add(views[0].at(m - 1, 0) + col);
                        pw.item(xn.as_ptr(), jp, out, false)
                    };
                }
                lap(GEMM);
                end_phase(heads, Next::Nothing);
                while let Some(hd) = next() {
                    // SAFETY: head `hd` is one item: its q/k/v/attn columns,
                    // K/V planes, scores and kbuf rows are touched by this
                    // thread only; the qkv row is complete (barrier).
                    ok &= unsafe {
                        self.last_token_head(
                            hd,
                            m,
                            views,
                            pos0,
                            slot0,
                            qkv,
                            kc.slice(hd * khead, khead),
                            vc.slice(hd * seq * dim, seq * dim),
                            scores.slice(hd * sc_len, sc_len),
                            kbuf.slice(hd * dim, dim),
                            attn.slice(hd * dim, dim),
                        )
                    };
                }
                if let (0, 0, Some(emb)) = (l, t, emb) {
                    // SAFETY: nobody reads `x` in layer 0 before the barrier.
                    unsafe { x.slice(0, h) }.copy_from_slice(emb);
                }
                lap(ATTENTION);
                end_phase(w.o.items(), Next::Weight(w.o, false));
                lap(ATTENTION);
                while let Some(jp) = next() {
                    // SAFETY: the attn row is complete (barrier); every x
                    // column block is updated by one item.
                    unsafe { w.o.item(attn.p(), jp, x.p(), true) };
                }
                end_phase(gu_items, Next::Weight(w.gate_up, swiglu_items.is_some()));
                lap(GEMM);
                // SAFETY: `x` is complete (barrier) and not written before
                // the next barrier.
                ops::rmsnorm(unsafe { x.slice_ref(0, h) }, &layer.ffn_norm, eps, xn);
                lap(NORM);
                if swiglu_items.is_some() {
                    while let Some(jp) = next() {
                        // SAFETY: every act column block is written by one item.
                        unsafe { w.gate_up.swiglu_item(xn.as_ptr(), jp, act.p()) };
                    }
                } else {
                    while let Some(jp) = next() {
                        // SAFETY: every panel of the gu row is written once.
                        unsafe { w.gate_up.item(xn.as_ptr(), jp, gu.p(), false) };
                    }
                    end_phase(nt, Next::Nothing);
                    // Item `j`: SiLU of the `j`-th slice of the columns.
                    while let Some(j) = next() {
                        let r = split(i, nt, j);
                        // SAFETY: gu is complete (barrier); disjoint act slices.
                        let (g, u, o) = unsafe {
                            (
                                gu.slice_ref(r.start, r.len()),
                                gu.slice_ref(i + r.start, r.len()),
                                act.slice(r.start, r.len()),
                            )
                        };
                        ops::silu_mul(g, u, o);
                    }
                }
                end_phase(w.down.items(), Next::Weight(w.down, false));
                while let Some(jp) = next() {
                    // SAFETY: act is complete (barrier); every x column block
                    // is updated by one item.
                    unsafe { w.down.item(act.p(), jp, x.p(), true) };
                }
                if l + 1 < self.layers.len() {
                    let nw = weights(l + 1);
                    end_phase(nw.proj_items(), Next::Proj(nw));
                } else {
                    end_phase(lm_head.items(), Next::Weight(lm_head, false));
                }
                lap(GEMM);
            }
            // SAFETY: `x` is complete and no longer written.
            let xf = unsafe { x.slice_ref(0, h) };
            ops::rmsnorm(xf, &self.final_norm, eps, xn);
            while let Some(jp) = next() {
                // SAFETY: every logits column block is written by one item.
                unsafe { lm_head.item(xn.as_ptr(), jp, logits_p.p(), false) };
                let cols = lm_head.columns(jp);
                // SAFETY: the columns just written by this thread.
                ok &= ops::all_finite(unsafe { logits_p.slice_ref(cols.start, cols.len()) });
            }
            if t == 0 {
                ok &= ops::all_finite(xf);
            }
            lap(LM_HEAD);
            if !ok {
                finite.store(false, Ordering::Relaxed);
            }
        };
        self.pool.gang(body);
        finite.into_inner()
    }

    /// Prefill attention for `m > 1` tokens at positions `pos0..` (cache
    /// slots `slot0..`), queries `r0..m` only (outputs compact at the start of
    /// `s.attn`). One work item per head, which keeps that head's data in one
    /// core's caches: RoPE + K store and V store for every token, then q RoPE
    /// and causal attention in blocks of `QBLOCK` queries. Each thread starts
    /// with its home heads: those whose q/k/v columns the projection GEMM's
    /// (equally split) home range made it compute. Returns false if
    /// `check_kv` and a K/V entry is not finite.
    #[allow(clippy::too_many_arguments)]
    fn prefill_attention(
        &self,
        s: &mut Scratch,
        views: [View; 3],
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
        let sc_len = QBLOCK * seq;
        let scale = (1.0 / (dim as f64).sqrt()) as f32;
        let prof = &self.prof;
        let kv_ok = AtomicBool::new(true);
        let qkv = Ptr(s.qkv.as_mut_ptr());
        let attn = Ptr(s.attn.as_mut_ptr());
        let scores = Ptr(s.scores.as_mut_ptr());
        let (cos2, sin2) = (&self.cos2, &self.sin2);
        let task = |hd: usize, next: Option<usize>| {
            let t0 = prof.start();
            // SAFETY: head `hd` owns its columns of every q/k/v/attn row (q
            // rotated in place), its own K/V cache planes and scores rows;
            // validation bounds `slot0 + m <= seq`.
            let (kt, vh, sc) = unsafe {
                (
                    kc.slice(hd * khead, khead),
                    vc.slice(hd * seq * dim, seq * dim),
                    scores.slice(hd * sc_len, sc_len),
                )
            };
            // SAFETY: as above; the k/v columns are only read.
            if !unsafe { self.store_head(hd, m, views, pos0, slot0, qkv, kt, vh, check_kv) } {
                kv_ok.store(false, Ordering::Relaxed);
            }
            let t1 = prof.start();
            // Query blocks are aligned to the chunk start, so the last query
            // of a block (the only one when pruned) gets exactly the
            // computation it has in the unpruned path.
            let mut t = r0 - r0 % QBLOCK;
            while t < m {
                let lo = t.max(r0);
                let nq = (t + QBLOCK).min(m) - lo;
                // The next head's K/V slots were last touched long ago:
                // fetch them for writing during this compute-bound loop.
                if let Some(nh) = next {
                    let (a, b) = (t * dim, (t + QBLOCK).min(m) * dim);
                    let k = kc
                        .p()
                        .wrapping_add(nh * khead + slot0 / ops::KB * ops::KB * dim);
                    let v = vc.p().wrapping_add((nh * seq + slot0) * dim);
                    ops::prefetch_write(k.wrapping_add(a), b - a);
                    ops::prefetch_write(v.wrapping_add(a), b - a);
                }
                for j in 0..nq {
                    let p = pos0 + lo + j;
                    // SAFETY: head `hd`'s q columns of one row.
                    let q = unsafe { qkv.slice(views[0].at(lo + j, hd), dim) };
                    let (cs, sn) = (&cos2[p * dim..(p + 1) * dim], &sin2[p * dim..(p + 1) * dim]);
                    ops::rope_inplace(q, cs, sn, scale);
                }
                let qs: [&[f32]; QBLOCK] = std::array::from_fn(|j| {
                    // SAFETY: as above (no longer written).
                    unsafe { qkv.slice_ref(views[0].at(lo + j.min(nq - 1), hd), dim) }
                });
                let mut outs: [&mut [f32]; QBLOCK] = std::array::from_fn(|j| {
                    // Unused entries (j >= nq) get empty slices.
                    let (o, len) = if j < nq {
                        ((lo - r0 + j) * h + hd * dim, dim)
                    } else {
                        (0, 0)
                    };
                    // SAFETY: head `hd`'s columns of one attn row each.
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
        let nt = self.pool.threads();
        self.work.reset(0, nt, heads);
        self.pool.broadcast(|t| {
            let home = split(heads, nt, t);
            while let Some(hd) = self.work.next(0, t, nt) {
                let next = (home.contains(&hd) && hd + 1 < home.end).then_some(hd + 1);
                task(hd, next);
            }
        });
        kv_ok.into_inner()
    }

    /// Evaluates `toks` (at positions `pos0..`) through every layer, writing
    /// K/V into cache slots `slot0..` for every token. Only the last `keep`
    /// tokens go through the last layer's attention and FFN (`keep < m` is
    /// last-layer pruning); on return, rows `m - keep..m` of `s.x` hold those
    /// tokens' final residual stream and the other rows hold the residual
    /// stream entering the last layer (all rows are final when `keep == m`).
    /// Returns false if a pruned last layer produced a nonfinite K/V entry.
    ///
    /// When `gang_tail(m, keep)`, stops after the last layer's K/V
    /// projections (see `gang_step`), and returns false if the residual
    /// stream entering the last layer is not finite.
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
        let dim = h / c.num_heads;
        debug_assert!((1..=m).contains(&keep));
        let gang_tail = self.gang_tail(m, keep);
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
                if last && gang_tail && !ops::all_finite(xr) {
                    kv_ok.store(false, Ordering::Relaxed);
                }
            });
            if let Some(t0) = t0 {
                self.prof.add(NORM, t0);
            }
            let views = layer.views(m, h, dim);
            {
                let (qs, kvs) =
                    s.qkv[..m * 3 * h].split_at_mut(layer.q.as_ref().map_or(0, |_| m * h));
                self.mm(&s.xn[..m * h], m, h, &layer.qkv, kvs);
                if last && gang_tail {
                    break;
                }
                if let Some(q) = &layer.q {
                    // q of the rows this layer keeps.
                    self.mm(&s.xn[r0 * h..m * h], r, h, q, &mut qs[r0 * h..]);
                }
            }

            let (kc, vc) = cache.planes(l);
            let t_att = self.prof.start();
            if m == 1 {
                self.decode_attention(s, views, pos0, slot0, kc, vc);
            } else {
                let ok =
                    self.prefill_attention(s, views, m, r0, pos0, slot0, kc, vc, last && r < m);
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

/// Where a gang step starts (see `FastDecoder::gang_step`).
#[derive(Clone, Copy)]
enum Start<'a> {
    /// A decode token, from its embedding row.
    Token(&'a [f32]),
    /// The last layer of a pruned prefill chunk of this many tokens.
    Tail(usize),
}

enum Output<'a> {
    All(&'a mut Vec<Vec<f32>>),
    Last(&'a mut [f32]),
}
