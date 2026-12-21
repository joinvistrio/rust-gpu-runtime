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
//! - KV cache: per layer, keys transposed `[head][dim][max_seq]` (so a query's
//!   scores for 16 keys come out of one vector FMA chain) and values
//!   `[head][max_seq][dim]`, F32. New K/V are written into slots past the
//!   committed length; the length is committed only after every check passes,
//!   so errors leave the cache unchanged.
//! - RoPE cos/sin tables precomputed in F64 (exactly the reference's angles)
//!   and stored as F32; the `1/sqrt(head_dim)` softmax scale is folded into q.
//! - Attention: one pool task per head (RoPE + K/V store + causal attention for
//!   all queries of the chunk), exact softmax.
use crate::{
    gemm::{matmul_t, PackedWeight},
    ops,
    pool::Pool,
};
use runtime_model::{ModelConfig, Weights};
use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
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
const QBLOCK: usize = 4;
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
}

pub struct FastDecoder {
    config: ModelConfig,
    pool: Pool,
    embedding: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    lm_head: PackedWeight,
    /// `[max_seq][head_dim / 2]`.
    cos: Vec<f32>,
    sin: Vec<f32>,
    scratch: Mutex<Scratch>,
    prof: Profiler,
    identity: Arc<()>,
}

const TOTAL: usize = 0;
const GEMM: usize = 1;
const ATTENTION: usize = 2;
const LM_HEAD: usize = 3;

/// Wall-clock time per decoder phase, accumulated while profiling is on.
/// `total - gemm - attention - lm_head` is spent in elementwise ops
/// (embedding, norms, SiLU, residuals), finiteness checks and dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub struct Profile {
    pub total_ns: u64,
    /// Layer projections (fused qkv, o, fused gate/up, down).
    pub gemm_ns: u64,
    /// RoPE, K/V cache writes and attention.
    pub attention_ns: u64,
    /// Final norm and lm_head.
    pub lm_head_ns: u64,
}

#[derive(Default)]
struct Profiler {
    on: AtomicBool,
    ns: [AtomicU64; 4],
}

impl Profiler {
    #[inline]
    fn time<R>(&self, slot: usize, f: impl FnOnce() -> R) -> R {
        if !self.on.load(Ordering::Relaxed) {
            return f();
        }
        let start = Instant::now();
        let r = f();
        self.ns[slot].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }
}

/// Per-layer rotated keys (transposed) and values, bound to one decoder.
pub struct FastKvCache {
    identity: Arc<()>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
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
    /// Forgets every cached position (keeps the allocation).
    pub fn clear(&mut self) {
        self.len = 0;
        self.next_position = 0;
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
        let half = dim / 2;
        let mut cos = Vec::with_capacity(c.max_sequence_length * half);
        let mut sin = Vec::with_capacity(c.max_sequence_length * half);
        for p in 0..c.max_sequence_length {
            for j in (0..dim).step_by(2) {
                let angle = p as f64 * c.rope_theta.powf(-(j as f64) / dim as f64);
                let (s, co) = angle.sin_cos();
                cos.push(co as f32);
                sin.push(s as f32);
            }
        }
        let cap = CHUNK.min(c.max_sequence_length);
        let scratch = Scratch {
            cap,
            x: vec![0.0; cap * h],
            delta: vec![0.0; cap * h],
            xn: vec![0.0; cap * h],
            qkv: vec![0.0; cap * 3 * h],
            attn: vec![0.0; cap * h],
            gu: vec![0.0; cap * 2 * i],
            act: vec![0.0; cap * i],
            scores: vec![0.0; c.num_heads * QBLOCK * c.max_sequence_length],
        };
        Ok(Self {
            pool: Pool::new(threads),
            embedding: get("token_embedding.weight").clone(),
            layers,
            final_norm: get("final_norm.weight").clone(),
            lm_head: PackedWeight::new(get("lm_head.weight"), c.vocab_size, h),
            cos,
            sin,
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

    pub fn new_kv_cache(&self) -> FastKvCache {
        let c = &self.config;
        // Zeroed allocations are lazily committed by the OS.
        let size = c.max_sequence_length * c.hidden_size;
        FastKvCache {
            identity: self.identity.clone(),
            keys: (0..c.num_layers).map(|_| vec![0.0; size]).collect(),
            values: (0..c.num_layers).map(|_| vec![0.0; size]).collect(),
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
            self.forward_chunk(
                s,
                &tokens[start..start + m],
                positions[start],
                cache.len + start,
                cache,
            );
            let x = &s.x[..m * h];
            match &mut output {
                Output::All(out) => {
                    self.rows(m, Ptr(s.xn.as_mut_ptr()), h, |t, xn| {
                        ops::rmsnorm(&x[t * h..(t + 1) * h], &self.final_norm, c.rms_norm_eps, xn)
                    });
                    let mut logits = vec![0.0; m * v];
                    self.mm(&s.xn[..m * h], m, h, &self.lm_head, &mut logits, LM_HEAD);
                    finite &= ops::all_finite(&logits);
                    out.extend(logits.chunks_exact(v).map(<[f32]>::to_vec));
                }
                Output::Last(out) => {
                    finite &= ops::all_finite(x);
                    if start + m == n {
                        let xn = &mut s.xn[..h];
                        ops::rmsnorm(&x[(m - 1) * h..], &self.final_norm, c.rms_norm_eps, xn);
                        self.mm(xn, 1, h, &self.lm_head, out, LM_HEAD);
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

    fn mm(&self, a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32], slot: usize) {
        self.prof
            .time(slot, || matmul_t(a, m, k, w, out, &self.pool));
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
        }
    }

    /// Runs `f(row, out_row)` for `m` rows of width `w` of `out`, in parallel
    /// when worthwhile.
    fn rows<F: Fn(usize, &mut [f32]) + Sync>(&self, m: usize, out: Ptr, w: usize, f: F) {
        let run = |t: usize| {
            // SAFETY: each row is a disjoint `w`-wide slice of the buffer.
            f(t, unsafe { out.slice(t * w, w) })
        };
        if m >= PAR_ROWS && self.pool.threads() > 1 {
            self.pool.parallel_for(m, run);
        } else {
            (0..m).for_each(run);
        }
    }

    /// Evaluates `toks` (at positions `pos0..`) through every layer, writing
    /// K/V into cache slots `slot0..` and leaving the final residual in `s.x`.
    fn forward_chunk(
        &self,
        s: &mut Scratch,
        toks: &[u32],
        pos0: usize,
        slot0: usize,
        cache: &mut FastKvCache,
    ) {
        let c = &self.config;
        let (h, i, heads) = (c.hidden_size, c.intermediate_size, c.num_heads);
        let dim = h / heads;
        let half = dim / 2;
        let seq = c.max_sequence_length;
        let eps = c.rms_norm_eps;
        let scale = (1.0 / (dim as f64).sqrt()) as f32;
        let m = toks.len();
        let pool = &self.pool;

        for (t, &tok) in toks.iter().enumerate() {
            let tok = tok as usize;
            s.x[t * h..(t + 1) * h].copy_from_slice(&self.embedding[tok * h..(tok + 1) * h]);
        }
        let x = Ptr(s.x.as_mut_ptr());
        let delta = Ptr(s.delta.as_mut_ptr());
        let xn = Ptr(s.xn.as_mut_ptr());

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block: (residual add +) RMSNorm.
            self.rows(m, xn, h, |t, out| {
                // SAFETY: row `t` of x/delta is touched only by this task.
                let xr = unsafe { x.slice(t * h, h) };
                if l == 0 {
                    ops::rmsnorm(xr, &layer.attn_norm, eps, out);
                } else {
                    let dr = unsafe { delta.slice(t * h, h) };
                    ops::add_rmsnorm(xr, dr, &layer.attn_norm, eps, out);
                }
            });
            self.mm(
                &s.xn[..m * h],
                m,
                h,
                &layer.qkv,
                &mut s.qkv[..m * 3 * h],
                GEMM,
            );

            // Per head: RoPE, K/V store, causal attention for every query.
            let qkv = Ptr(s.qkv.as_mut_ptr());
            let attn = Ptr(s.attn.as_mut_ptr());
            let scores = Ptr(s.scores.as_mut_ptr());
            let kc = Ptr(cache.keys[l].as_mut_ptr());
            let vc = Ptr(cache.values[l].as_mut_ptr());
            let (cos, sin) = (&self.cos, &self.sin);
            let head_task = |hd: usize| {
                // SAFETY: head `hd` owns columns `hd*dim..` of q/k/v/attn, its
                // own K/V cache planes and its own scores row; slots are in
                // bounds because validation bounds `slot0 + m <= seq`.
                let kt = unsafe { kc.slice(hd * dim * seq, dim * seq) };
                let vh = unsafe { vc.slice(hd * seq * dim, seq * dim) };
                let sc = unsafe { scores.slice(hd * QBLOCK * seq, QBLOCK * seq) };
                for t in 0..m {
                    let row = t * 3 * h + hd * dim;
                    let p = pos0 + t;
                    let (cs, sn) = (
                        &cos[p * half..(p + 1) * half],
                        &sin[p * half..(p + 1) * half],
                    );
                    let q = unsafe { qkv.slice(row, dim) };
                    ops::rope(q, cs, sn, scale);
                    let k = unsafe { qkv.slice(row + h, dim) };
                    ops::rope(k, cs, sn, 1.0);
                    let slot = slot0 + t;
                    for (d, &kd) in k.iter().enumerate() {
                        kt[d * seq + slot] = kd;
                    }
                    let vv = unsafe { qkv.slice(row + 2 * h, dim) };
                    vh[slot * dim..(slot + 1) * dim].copy_from_slice(vv);
                }
                if m == 1 {
                    let q = unsafe { qkv.slice(hd * dim, dim) };
                    let out = unsafe { attn.slice(hd * dim, dim) };
                    ops::attention_row(q, kt, seq, vh, slot0 + 1, sc, out);
                    return;
                }
                // Prefill: blocks of up to QBLOCK queries share K/V loads.
                let mut t = 0;
                while t < m {
                    let nq = QBLOCK.min(m - t);
                    let qs: [&[f32]; QBLOCK] = std::array::from_fn(|j| {
                        let r = (t + j.min(nq - 1)) * 3 * h + hd * dim;
                        unsafe { qkv.slice_ref(r, dim) }
                    });
                    let mut outs: [&mut [f32]; QBLOCK] = std::array::from_fn(|j| {
                        // Unused entries (j >= nq) get empty slices.
                        let (r, len) = if j < nq {
                            ((t + j) * h + hd * dim, dim)
                        } else {
                            (0, 0)
                        };
                        unsafe { attn.slice(r, len) }
                    });
                    ops::attention_block(
                        &qs[..nq],
                        kt,
                        seq,
                        vh,
                        slot0 + t + 1,
                        sc,
                        &mut outs[..nq],
                    );
                    t += nq;
                }
            };
            self.prof.time(ATTENTION, || {
                if pool.threads() > 1 && heads > 1 {
                    pool.parallel_for(heads, head_task);
                } else {
                    (0..heads).for_each(head_task);
                }
            });
            self.mm(
                &s.attn[..m * h],
                m,
                h,
                &layer.o,
                &mut s.delta[..m * h],
                GEMM,
            );

            // FFN block.
            self.rows(m, xn, h, |t, out| {
                // SAFETY: row `t` of x/delta is touched only by this task.
                let (xr, dr) = unsafe { (x.slice(t * h, h), delta.slice(t * h, h)) };
                ops::add_rmsnorm(xr, dr, &layer.ffn_norm, eps, out);
            });
            self.mm(
                &s.xn[..m * h],
                m,
                h,
                &layer.gate_up,
                &mut s.gu[..m * 2 * i],
                GEMM,
            );
            let gu = &s.gu;
            self.rows(m, Ptr(s.act.as_mut_ptr()), i, |t, out| {
                let g = &gu[t * 2 * i..(t * 2 + 1) * i];
                let u = &gu[(t * 2 + 1) * i..(t + 1) * 2 * i];
                ops::silu_mul(g, u, out);
            });
            self.mm(
                &s.act[..m * i],
                m,
                i,
                &layer.down,
                &mut s.delta[..m * h],
                GEMM,
            );
        }
        // Final residual add.
        let d = &s.delta;
        self.rows(m, x, h, |t, xr| ops::add_assign(xr, &d[t * h..(t + 1) * h]));
    }
}

enum Output<'a> {
    All(&'a mut Vec<Vec<f32>>),
    Last(&'a mut [f32]),
}
