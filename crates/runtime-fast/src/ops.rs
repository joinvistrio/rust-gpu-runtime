// SPDX-License-Identifier: GPL-2.0-only
//! Elementwise, normalization and attention ops (decoder engineer owns this file).
//!
//! Every public op dispatches at runtime to an AVX-512F implementation when the
//! CPU supports it and to a portable scalar implementation otherwise (also used
//! when `RUNTIME_FAST_SCALAR=1` is set, for testing). Both compute in F32.

use std::sync::OnceLock;

/// True when the AVX-512F kernels are used.
pub fn simd_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let forced_scalar = std::env::var_os("RUNTIME_FAST_SCALAR").is_some_and(|v| v != "0");
        !forced_scalar && detect_avx512()
    })
}

fn detect_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `1 / sqrt(mean(x^2) + eps)`, accumulated in F32 lanes and finished in F64.
fn inv_rms(sum_sq: f32, len: usize, eps: f64) -> f32 {
    (1.0 / (f64::from(sum_sq) / len as f64 + eps).sqrt()) as f32
}

/// `out = x / rms(x) * w`.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f64, out: &mut [f32]) {
    assert!(
        x.len() == w.len() && x.len() == out.len(),
        "rmsnorm lengths"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; lengths checked above.
        unsafe {
            let inv = inv_rms(avx::sum_sq(x), x.len(), eps);
            avx::scale_mul(x, w, inv, out);
        }
        return;
    }
    scalar::rmsnorm(x, w, eps, out);
}

/// `x += d; out = x / rms(x) * w` (fused residual add and RMSNorm).
pub fn add_rmsnorm(x: &mut [f32], d: &[f32], w: &[f32], eps: f64, out: &mut [f32]) {
    assert!(
        x.len() == d.len() && x.len() == w.len() && x.len() == out.len(),
        "add_rmsnorm lengths"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; lengths checked above.
        unsafe {
            let ss = avx::add_sum_sq(x, d);
            avx::scale_mul(x, w, inv_rms(ss, x.len(), eps), out);
        }
        return;
    }
    add_assign(x, d);
    scalar::rmsnorm(x, w, eps, out);
}

/// `x += d`.
pub fn add_assign(x: &mut [f32], d: &[f32]) {
    assert_eq!(x.len(), d.len(), "add_assign lengths");
    for (a, b) in x.iter_mut().zip(d) {
        *a += b;
    }
}

/// `out[j] = silu(gate[j]) * up[j]`, `silu(g) = g / (1 + exp(-g))`.
pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert!(
        gate.len() == up.len() && gate.len() == out.len(),
        "silu_mul lengths"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; lengths checked above.
        unsafe { avx::silu_mul(gate, up, out) };
        return;
    }
    scalar::silu_mul(gate, up, out);
}

/// Rotates adjacent pairs `(2j, 2j+1)` of one head by the angles whose cosines
/// and sines are given (`cos.len() == x.len() / 2`), then multiplies by `scale`.
pub fn rope(x: &mut [f32], cos: &[f32], sin: &[f32], scale: f32) {
    assert!(
        x.len() == 2 * cos.len() && cos.len() == sin.len(),
        "rope lengths"
    );
    for ((pair, &c), &s) in x.chunks_exact_mut(2).zip(cos).zip(sin) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = (a * c - b * s) * scale;
        pair[1] = (a * s + b * c) * scale;
    }
}

/// RoPE tables for [`rope_into`] / [`rope_inplace`] at one position: for pair
/// `j` (angle `a_j`), `cos2[2j] = cos2[2j+1] = cos(a_j)`,
/// `sin2[2j] = -sin(a_j)`, `sin2[2j+1] = sin(a_j)`.
///
/// `out = rot(x) * scale` where each pair `(a, b)` becomes
/// `(a cos - b sin, a sin + b cos)`, i.e. `out = x * cos2 + swap(x) * sin2`
/// (`swap` exchanges the two values of every pair).
pub fn rope_into(x: &[f32], cos2: &[f32], sin2: &[f32], scale: f32, out: &mut [f32]) {
    assert!(
        x.len().is_multiple_of(2)
            && x.len() == cos2.len()
            && x.len() == sin2.len()
            && x.len() == out.len(),
        "rope_into lengths"
    );
    // SAFETY: lengths checked; `x` and `out` are distinct borrows.
    unsafe { rope_raw(x.as_ptr(), cos2, sin2, scale, out.as_mut_ptr(), x.len()) }
}

/// In-place [`rope_into`].
pub fn rope_inplace(x: &mut [f32], cos2: &[f32], sin2: &[f32], scale: f32) {
    assert!(
        x.len().is_multiple_of(2) && x.len() == cos2.len() && x.len() == sin2.len(),
        "rope_inplace lengths"
    );
    let p = x.as_mut_ptr();
    // SAFETY: lengths checked; every element is read before it is written
    // (pairwise, within one vector / one pair).
    unsafe { rope_raw(p, cos2, sin2, scale, p, x.len()) }
}

/// # Safety
/// `x` readable and `out` writable for `n` floats (they may be equal, but must
/// not otherwise overlap); `cos2`/`sin2` hold `n` values; `n` is even.
unsafe fn rope_raw(x: *const f32, cos2: &[f32], sin2: &[f32], scale: f32, out: *mut f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; forwarded contract.
        unsafe { avx::rope(x, cos2.as_ptr(), sin2.as_ptr(), scale, out, n) };
        return;
    }
    for j in (0..n).step_by(2) {
        // SAFETY: `j + 1 < n`; both values are read before either is written.
        unsafe {
            let (a, b) = (*x.add(j), *x.add(j + 1));
            let r0 = a * cos2[j] + b * sin2[j];
            let r1 = b * cos2[j + 1] + a * sin2[j + 1];
            *out.add(j) = r0 * scale;
            *out.add(j + 1) = r1 * scale;
        }
    }
}

/// Hints that the `n` floats from `p` will soon be read (prefetch into L1).
/// Never faults and never dereferences `p` (any address is allowed).
#[inline]
pub fn prefetch(p: *const f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    for off in (0..n).step_by(16) {
        // SAFETY: a prefetch is a hint; it cannot fault.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                p.wrapping_add(off) as *const i8,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, n);
}

/// Hints that the `n` bytes from `p` will soon be read (prefetch into L1,
/// one hint per 64-byte line). Never faults and never dereferences `p`.
#[inline]
pub fn prefetch_bytes(p: *const u8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    for off in (0..n).step_by(64) {
        // SAFETY: a prefetch is a hint; it cannot fault.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                p.wrapping_add(off) as *const i8,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, n);
}

/// Hints that the `n` floats from `p` will soon be written (prefetch for
/// ownership). Never faults and never dereferences `p`.
#[inline]
pub fn prefetch_write(p: *const f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    for off in (0..n).step_by(16) {
        // SAFETY: a prefetch is a hint; it cannot fault.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_ET0 }>(
                p.wrapping_add(off) as *const i8,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, n);
}

/// Positions per key block of the K cache layout.
///
/// Keys of one head are stored "block-transposed": positions are grouped in
/// blocks of `KB`, and inside a block each dimension's `KB` values are
/// contiguous: key `t`, dimension `d` lives at
/// `kt[(t / KB * dim + d) * KB + t % KB]` (see [`key_index`]). A query's
/// scores for 16 keys then come out of one vector FMA chain (no horizontal
/// sums), and reading the keys of `ctx` positions is one sequential stream of
/// `ceil(ctx / KB)` blocks of `dim * KB` floats.
pub const KB: usize = 16;

/// Index of key `t`, dimension `d` in a head's K block layout (see [`KB`]).
#[inline]
pub fn key_index(t: usize, d: usize, dim: usize) -> usize {
    (t / KB * dim + d) * KB + t % KB
}

/// Length a head's K storage needs for `ctx` positions.
pub fn keys_len(ctx: usize, dim: usize) -> usize {
    ctx.div_ceil(KB) * KB * dim
}

/// Appends keys: for every row `r < rows` of `k` (row-major, `dim` floats
/// per row) writes key position `slot0 + r` of `kt` (block layout, see
/// [`KB`]). Upcoming destination blocks are prefetched for writing.
pub fn store_keys(k: &[f32], rows: usize, dim: usize, kt: &mut [f32], slot0: usize) {
    if rows == 0 || dim == 0 {
        return;
    }
    assert!(
        k.len() >= rows * dim && kt.len() >= keys_len(slot0 + rows, dim) && dim * KB < (1 << 28),
        "store_keys shapes"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() && rows >= 4 {
        // SAFETY: AVX-512F detected; every access is bounded by the checks
        // above (partial blocks use masked gathers/stores).
        unsafe { avx::store_keys(k, rows, dim, kt, slot0) };
        return;
    }
    for r in 0..rows {
        for d in 0..dim {
            kt[key_index(slot0 + r, d, dim)] = k[r * dim + d];
        }
    }
}

/// Rotates and appends keys: row `r < rows` of `src` (row `r` starts at
/// `r * src_stride`, `dim` values) is rotated for position `pos0 + r` and
/// stored as key position `slot0 + r` of `kt` (block layout, see [`KB`]).
///
/// `cos_t` / `sin_t` are transposed RoPE tables: for pair `j` and position
/// `p`, `cos_t[j * tstride + p] = cos(angle(p, j))`, likewise `sin_t`. The
/// stored values are bit-identical to `rope_into` (with the pairwise tables
/// of the same angles, scale 1) followed by [`store_keys`].
#[allow(clippy::too_many_arguments)]
pub fn rope_store_keys(
    src: &[f32],
    src_stride: usize,
    rows: usize,
    dim: usize,
    cos_t: &[f32],
    sin_t: &[f32],
    tstride: usize,
    pos0: usize,
    kt: &mut [f32],
    slot0: usize,
) {
    if rows == 0 || dim == 0 {
        return;
    }
    assert!(
        src_stride >= dim && src.len() >= (rows - 1) * src_stride + dim,
        "rope_store_keys source"
    );
    // SAFETY: the rows read lie inside `src` (checked above), which is
    // borrowed for the whole call.
    unsafe {
        rope_store_keys_raw(
            src.as_ptr(),
            src_stride,
            rows,
            dim,
            cos_t,
            sin_t,
            tstride,
            pos0,
            kt,
            slot0,
        )
    }
}

/// [`rope_store_keys`] reading the source rows through a raw pointer, for
/// callers whose rows are interleaved with memory that other threads write
/// meanwhile (e.g. one head's k columns of a `[q | k | v]` row block whose
/// q columns other heads' tasks rotate in place): only the `dim` values of
/// each row are read, and no reference to the gaps between rows is formed.
///
/// # Safety
/// For every `r < rows`, `src + r * src_stride .. + dim` must be readable
/// and not written by anyone during the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rope_store_keys_raw(
    src: *const f32,
    src_stride: usize,
    rows: usize,
    dim: usize,
    cos_t: &[f32],
    sin_t: &[f32],
    tstride: usize,
    pos0: usize,
    kt: &mut [f32],
    slot0: usize,
) {
    if rows == 0 || dim == 0 {
        return;
    }
    let half = dim / 2;
    assert!(
        dim.is_multiple_of(2)
            && src_stride >= dim
            && pos0 + rows <= tstride
            && cos_t.len() >= half * tstride
            && sin_t.len() >= half * tstride
            && kt.len() >= keys_len(slot0 + rows, dim)
            && src_stride * KB < (1 << 28),
        "rope_store_keys shapes"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; every access is bounded by the checks
        // above and the caller's contract (partial blocks use masked
        // gathers/loads/stores, masked-off lanes are never dereferenced).
        unsafe {
            avx::rope_store_keys(
                src, src_stride, rows, dim, cos_t, sin_t, tstride, pos0, kt, slot0,
            )
        };
        return;
    }
    let mut tmp = vec![0.0f32; dim];
    let (mut c2, mut s2) = (vec![0.0f32; dim], vec![0.0f32; dim]);
    for r in 0..rows {
        let p = pos0 + r;
        for j in 0..half {
            let (c, sn) = (cos_t[j * tstride + p], sin_t[j * tstride + p]);
            c2[2 * j] = c;
            c2[2 * j + 1] = c;
            s2[2 * j] = -sn;
            s2[2 * j + 1] = sn;
        }
        // SAFETY: row `r`'s `dim` values (caller contract).
        let row = unsafe { std::slice::from_raw_parts(src.add(r * src_stride), dim) };
        rope_into(row, &c2, &s2, 1.0, &mut tmp);
        store_keys(&tmp, 1, dim, kt, slot0 + r);
    }
}

/// Single-query attention for one head over `ctx` cached positions.
///
/// - `q`: the (already scaled) query, `dim = q.len()`.
/// - `kt`: keys in the block layout of [`KB`] (length >= `keys_len(ctx, dim)`).
/// - `v`: values, `v[t * dim + d]` (length >= `ctx * dim`).
/// - `scores`: scratch of length >= `ctx`.
/// - `out`: `sum_t softmax(q . k_t)_t * v_t`, length `dim`.
pub fn attention_row(
    q: &[f32],
    kt: &[f32],
    v: &[f32],
    ctx: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let dim = q.len();
    assert!(
        ctx >= 1
            && out.len() == dim
            && kt.len() >= keys_len(ctx, dim)
            && v.len() >= ctx * dim
            && scores.len() >= ctx,
        "attention_row shapes"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; every access is bounded by the shape
        // checks above (tails use masked loads/stores).
        unsafe { avx::attention_row(q, kt, v, ctx, scores, out) };
        return;
    }
    scalar::attention_row(q, kt, v, ctx, scores, out);
}

/// Causal attention for `qs.len()` (1..=8) consecutive queries of one head,
/// sharing the K/V loads. Query `j` (`qs[j]`, length `dim`) attends to the
/// first `ctx0 + j` positions and writes `outs[j]`. `kt`/`v` are as in
/// [`attention_row`]; `scores` holds one row of `stride >= ctx0 + nq - 1`
/// values per query (`(nq - 1) * stride + ctx0 + nq - 1` in total).
///
/// Each query's result does not depend on how many queries share the call
/// (the per-query operation sequence is the same), except through the
/// zero-probability tail positions a non-last query skips, which add `+0`.
pub fn attention_block(
    qs: &[&[f32]],
    kt: &[f32],
    v: &[f32],
    ctx0: usize,
    scores: &mut [f32],
    stride: usize,
    outs: &mut [&mut [f32]],
) {
    let nq = qs.len();
    assert!((1..=8).contains(&nq), "attention_block: 1..=8 queries");
    let dim = qs[0].len();
    let ctx = ctx0 + nq - 1;
    assert!(
        dim >= 1
            && ctx0 >= 1
            && ctx <= stride
            && outs.len() == nq
            && qs.iter().all(|q| q.len() == dim)
            && outs.iter().all(|o| o.len() == dim)
            && kt.len() >= keys_len(ctx, dim)
            && v.len() >= ctx * dim
            && scores.len() >= (nq - 1) * stride + ctx,
        "attention_block shapes"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; accesses bounded by the checks above.
        unsafe {
            match nq {
                1 => avx::attention_block::<1, 4>(qs, kt, v, ctx0, scores, stride, outs),
                2 => avx::attention_block::<2, 4>(qs, kt, v, ctx0, scores, stride, outs),
                3 => avx::attention_block::<3, 4>(qs, kt, v, ctx0, scores, stride, outs),
                4 => avx::attention_block::<4, 4>(qs, kt, v, ctx0, scores, stride, outs),
                5 => avx::attention_block::<5, 2>(qs, kt, v, ctx0, scores, stride, outs),
                6 => avx::attention_block::<6, 2>(qs, kt, v, ctx0, scores, stride, outs),
                7 => avx::attention_block::<7, 2>(qs, kt, v, ctx0, scores, stride, outs),
                _ => avx::attention_block::<8, 2>(qs, kt, v, ctx0, scores, stride, outs),
            }
        }
        return;
    }
    for (j, (q, out)) in qs.iter().zip(outs.iter_mut()).enumerate() {
        scalar::attention_row(q, kt, v, ctx0 + j, scores, out);
    }
}

/// Index of the largest value; ties break to the lowest index. NaNs are skipped.
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_value {
            best = i;
            best_value = v;
        }
    }
    best
}

/// True when every value is finite.
pub fn all_finite(x: &[f32]) -> bool {
    // Branch-free per chunk so the inner loop vectorizes.
    x.chunks(256)
        .all(|c| c.iter().fold(true, |acc, v| acc & v.is_finite()))
}

/// Portable implementations (also the reference for the SIMD unit tests).
pub mod scalar {
    pub fn rmsnorm(x: &[f32], w: &[f32], eps: f64, out: &mut [f32]) {
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let inv = super::inv_rms(ss, x.len(), eps);
        for ((o, &a), &b) in out.iter_mut().zip(x).zip(w) {
            *o = a * inv * b;
        }
    }

    pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
        for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
            *o = g / (1.0 + (-g).exp()) * u;
        }
    }

    pub fn attention_row(
        q: &[f32],
        kt: &[f32],
        v: &[f32],
        ctx: usize,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let dim = q.len();
        let scores = &mut scores[..ctx];
        scores.fill(0.0);
        for (d, &qd) in q.iter().enumerate() {
            for (t, s) in scores.iter_mut().enumerate() {
                *s += qd * kt[super::key_index(t, d, dim)];
            }
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        out.fill(0.0);
        for (t, &p) in scores.iter().enumerate() {
            for (o, &x) in out.iter_mut().zip(&v[t * dim..(t + 1) * dim]) {
                *o += p * x;
            }
        }
        for o in out.iter_mut() {
            *o *= inv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn mask(rem: usize) -> __mmask16 {
        if rem >= 16 {
            0xffff
        } else {
            ((1u32 << rem) - 1) as __mmask16
        }
    }

    /// Vector `exp` (Cephes `expf` polynomial, ~1 ulp on the clamped range).
    /// NaN inputs propagate. Arguments above ln(f32::MAX) ~ 88.72 overflow to
    /// `+inf` (the upper clamp, 89, still gives `n = 128`, and `scalef`
    /// overflows), so `silu(g) = g / (1 + exp(-g))` is `-0` for
    /// `g < -88.72` and NaN for `g = -inf`, like the scalar path.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn exp(x: __m512) -> __m512 {
        // `max(lo, x)` / `min(hi, x)` return `x` when it is NaN.
        let x = _mm512_min_ps(
            _mm512_set1_ps(89.0),
            _mm512_max_ps(_mm512_set1_ps(-103.9), x),
        );
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_359_4), x);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm512_set1_ps(1.987_569_1e-4);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.398_199_9e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_452e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166_579_6e-2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666_666_5e-1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
        let r2 = _mm512_mul_ps(r, r);
        let y = _mm512_add_ps(_mm512_fmadd_ps(p, r2, r), _mm512_set1_ps(1.0));
        _mm512_scalef_ps(y, n)
    }

    /// See `super::rope_raw`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn rope(
        x: *const f32,
        cos2: *const f32,
        sin2: *const f32,
        scale: f32,
        out: *mut f32,
        n: usize,
    ) {
        let vs = _mm512_set1_ps(scale);
        let mut i = 0;
        while i < n {
            // Tails are even, so pairs never straddle the mask edge.
            let m = mask(n - i);
            let v = _mm512_maskz_loadu_ps(m, x.add(i));
            let sw = _mm512_permute_ps::<0b1011_0001>(v);
            let r = _mm512_fmadd_ps(
                v,
                _mm512_maskz_loadu_ps(m, cos2.add(i)),
                _mm512_mul_ps(sw, _mm512_maskz_loadu_ps(m, sin2.add(i))),
            );
            let r = if scale == 1.0 {
                r
            } else {
                _mm512_mul_ps(r, vs)
            };
            _mm512_mask_storeu_ps(out.add(i), m, r);
            i += 16;
        }
    }

    /// See `super::rope_store_keys`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_store_keys(
        src: *const f32,
        src_stride: usize,
        rows: usize,
        dim: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        tstride: usize,
        pos0: usize,
        kt: &mut [f32],
        slot0: usize,
    ) {
        use super::KB;
        let (ps, pd, pc, pn) = (src, kt.as_mut_ptr(), cos_t.as_ptr(), sin_t.as_ptr());
        let lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let end = slot0 + rows;
        let mut b = slot0 / KB;
        while b * KB < end {
            let (lo, hi) = (slot0.max(b * KB) - b * KB, end.min((b + 1) * KB) - b * KB);
            let m: __mmask16 = (((1u32 << hi) - 1) & !((1u32 << lo) - 1)) as __mmask16;
            // Row (and position offset) of lane 0; lanes below `lo` are masked
            // off, so their (possibly out-of-range) addresses are never used.
            let r_lane0 = (b * KB) as isize - slot0 as isize;
            let idx = _mm512_mullo_epi32(lanes, _mm512_set1_epi32(src_stride as i32));
            let src0 = ps.wrapping_offset(r_lane0 * src_stride as isize);
            let p_lane0 = pos0 as isize + r_lane0;
            let blk = pd.add(b * dim * KB);
            for j in 0..dim / 2 {
                let a = _mm512_mask_i32gather_ps::<4>(
                    _mm512_setzero_ps(),
                    m,
                    idx,
                    src0.wrapping_add(2 * j) as _,
                );
                let bb = _mm512_mask_i32gather_ps::<4>(
                    _mm512_setzero_ps(),
                    m,
                    idx,
                    src0.wrapping_add(2 * j + 1) as _,
                );
                let toff = (j * tstride) as isize + p_lane0;
                let c = _mm512_maskz_loadu_ps(m, pc.wrapping_offset(toff));
                let sn = _mm512_maskz_loadu_ps(m, pn.wrapping_offset(toff));
                // Same roundings as `rope`: (a c - round(b s), b c + round(a s)).
                let o0 = _mm512_fmsub_ps(a, c, _mm512_mul_ps(bb, sn));
                let o1 = _mm512_fmadd_ps(bb, c, _mm512_mul_ps(a, sn));
                _mm512_mask_storeu_ps(blk.add(2 * j * KB), m, o0);
                _mm512_mask_storeu_ps(blk.add((2 * j + 1) * KB), m, o1);
            }
            b += 1;
        }
    }

    /// See `super::store_keys`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn store_keys(k: &[f32], rows: usize, dim: usize, kt: &mut [f32], slot0: usize) {
        use super::KB;
        let (pk, pd) = (k.as_ptr(), kt.as_mut_ptr());
        let lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let end = slot0 + rows;
        let mut b = slot0 / KB;
        while b * KB < end {
            let (lo, hi) = (slot0.max(b * KB) - b * KB, end.min((b + 1) * KB) - b * KB);
            // Lanes lo..hi of block b hold rows r0..r0 + (hi - lo).
            let m: __mmask16 = (((1u32 << hi) - 1) & !((1u32 << lo) - 1)) as __mmask16;
            let r0 = b * KB + lo - slot0;
            // Gather offsets relative to row r0 (masked-off lanes unused).
            let idx = _mm512_mullo_epi32(
                _mm512_sub_epi32(lanes, _mm512_set1_epi32(lo as i32)),
                _mm512_set1_epi32(dim as i32),
            );
            let blk = pd.add(b * dim * KB);
            let next = blk.wrapping_add(dim * KB);
            if (b + 1) * KB < end {
                for l in (0..dim * KB).step_by(16) {
                    _mm_prefetch::<_MM_HINT_ET0>(next.wrapping_add(l) as *const i8);
                }
            }
            let src = pk.add(r0 * dim);
            for d in 0..dim {
                let v = _mm512_mask_i32gather_ps::<4>(_mm512_setzero_ps(), m, idx, src.add(d) as _);
                _mm512_mask_storeu_ps(blk.add(d * KB), m, v);
            }
            b += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn sum_sq(x: &[f32]) -> f32 {
        let n = x.len();
        let p = x.as_ptr();
        let mut acc = [_mm512_setzero_ps(); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (j, a) in acc.iter_mut().enumerate() {
                let v = _mm512_loadu_ps(p.add(i + 16 * j));
                *a = _mm512_fmadd_ps(v, v, *a);
            }
            i += 64;
        }
        while i < n {
            let v = _mm512_maskz_loadu_ps(mask(n - i), p.add(i));
            acc[0] = _mm512_fmadd_ps(v, v, acc[0]);
            i += 16;
        }
        let s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        _mm512_reduce_add_ps(s)
    }

    /// `x += d`, returning `sum(x^2)` of the updated `x`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn add_sum_sq(x: &mut [f32], d: &[f32]) -> f32 {
        let n = x.len();
        let px = x.as_mut_ptr();
        let pd = d.as_ptr();
        let mut acc = [_mm512_setzero_ps(); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (j, a) in acc.iter_mut().enumerate() {
                let o = i + 16 * j;
                let v = _mm512_add_ps(_mm512_loadu_ps(px.add(o)), _mm512_loadu_ps(pd.add(o)));
                _mm512_storeu_ps(px.add(o), v);
                *a = _mm512_fmadd_ps(v, v, *a);
            }
            i += 64;
        }
        while i < n {
            let m = mask(n - i);
            let v = _mm512_add_ps(
                _mm512_maskz_loadu_ps(m, px.add(i)),
                _mm512_maskz_loadu_ps(m, pd.add(i)),
            );
            _mm512_mask_storeu_ps(px.add(i), m, v);
            acc[0] = _mm512_fmadd_ps(v, v, acc[0]);
            i += 16;
        }
        let s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        _mm512_reduce_add_ps(s)
    }

    /// `out = x * s * w`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn scale_mul(x: &[f32], w: &[f32], s: f32, out: &mut [f32]) {
        let n = x.len();
        let (px, pw, po) = (x.as_ptr(), w.as_ptr(), out.as_mut_ptr());
        let vs = _mm512_set1_ps(s);
        let mut i = 0;
        while i < n {
            let m = mask(n - i);
            let v = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_maskz_loadu_ps(m, px.add(i)), vs),
                _mm512_maskz_loadu_ps(m, pw.add(i)),
            );
            _mm512_mask_storeu_ps(po.add(i), m, v);
            i += 16;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len();
        let (pg, pu, po) = (gate.as_ptr(), up.as_ptr(), out.as_mut_ptr());
        let one = _mm512_set1_ps(1.0);
        let mut i = 0;
        while i < n {
            let m = mask(n - i);
            let g = _mm512_maskz_loadu_ps(m, pg.add(i));
            let u = _mm512_maskz_loadu_ps(m, pu.add(i));
            let e = exp(_mm512_sub_ps(_mm512_setzero_ps(), g));
            let s = _mm512_div_ps(g, _mm512_add_ps(one, e));
            _mm512_mask_storeu_ps(po.add(i), m, _mm512_mul_ps(s, u));
            i += 16;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn attention_row(
        q: &[f32],
        kt: &[f32],
        v: &[f32],
        ctx: usize,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        use super::KB;
        let dim = q.len();
        let (pk, pv, ps, po) = (
            kt.as_ptr(),
            v.as_ptr(),
            scores.as_mut_ptr(),
            out.as_mut_ptr(),
        );
        let blk = |t: usize| pk.add(t / KB * dim * KB);

        // Scores: 16 keys per vector (one key block); 4 blocks per step.
        let mut t = 0;
        while t + 64 <= ctx {
            let mut acc = [_mm512_setzero_ps(); 4];
            let b: [*const f32; 4] = std::array::from_fn(|j| blk(t + 16 * j));
            for (d, &qd) in q.iter().enumerate() {
                let qv = _mm512_set1_ps(qd);
                for (j, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(qv, _mm512_loadu_ps(b[j].add(d * KB)), *a);
                }
            }
            for (j, a) in acc.iter().enumerate() {
                _mm512_storeu_ps(ps.add(t + 16 * j), *a);
            }
            t += 64;
        }
        while t < ctx {
            let m = mask(ctx - t);
            let b = blk(t);
            let mut acc = _mm512_setzero_ps();
            for (d, &qd) in q.iter().enumerate() {
                acc = _mm512_fmadd_ps(
                    _mm512_set1_ps(qd),
                    _mm512_maskz_loadu_ps(m, b.add(d * KB)),
                    acc,
                );
            }
            _mm512_mask_storeu_ps(ps.add(t), m, acc);
            t += 16;
        }

        let inv = _mm512_set1_ps(softmax(ps, ctx));

        // Weighted sum of values, 64 output lanes at a time; two interleaved
        // position streams (8 independent FMA chains).
        let mut d0 = 0;
        while d0 < dim {
            let m = dmasks(dim, d0);
            let mut acc = [[_mm512_setzero_ps(); 4]; 2];
            let mut t = 0;
            while t + 2 <= ctx {
                for (s, a) in acc.iter_mut().enumerate() {
                    let p = _mm512_set1_ps(*ps.add(t + s));
                    let row = pv.add((t + s) * dim + d0);
                    for (j, x) in a.iter_mut().enumerate() {
                        *x = _mm512_fmadd_ps(p, _mm512_maskz_loadu_ps(m[j], row.add(16 * j)), *x);
                    }
                }
                t += 2;
            }
            if t < ctx {
                let p = _mm512_set1_ps(*ps.add(t));
                let row = pv.add(t * dim + d0);
                for (j, x) in acc[0].iter_mut().enumerate() {
                    *x = _mm512_fmadd_ps(p, _mm512_maskz_loadu_ps(m[j], row.add(16 * j)), *x);
                }
            }
            for j in 0..4 {
                let r = _mm512_mul_ps(_mm512_add_ps(acc[0][j], acc[1][j]), inv);
                _mm512_mask_storeu_ps(po.add(d0 + 16 * j), m[j], r);
            }
            d0 += 64;
        }
    }

    /// Masks for the four 16-lane chunks of `[d0, d0 + 64)` within `dim`.
    #[inline(always)]
    fn dmasks(dim: usize, d0: usize) -> [__mmask16; 4] {
        [
            mask(dim.saturating_sub(d0)),
            mask(dim.saturating_sub(d0 + 16)),
            mask(dim.saturating_sub(d0 + 32)),
            mask(dim.saturating_sub(d0 + 48)),
        ]
    }

    /// In-place `exp(s - max(s))` over `ctx` scores; returns `1 / sum`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn softmax(ps: *mut f32, ctx: usize) -> f32 {
        let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut t = 0;
        while t < ctx {
            let m = mask(ctx - t);
            vmax = _mm512_mask_max_ps(vmax, m, vmax, _mm512_maskz_loadu_ps(m, ps.add(t)));
            t += 16;
        }
        let vmax = _mm512_set1_ps(_mm512_reduce_max_ps(vmax));
        let mut vsum = _mm512_setzero_ps();
        let mut t = 0;
        while t < ctx {
            let m = mask(ctx - t);
            let e = exp(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, ps.add(t)), vmax));
            let e = _mm512_maskz_mov_ps(m, e);
            _mm512_mask_storeu_ps(ps.add(t), m, e);
            vsum = _mm512_add_ps(vsum, e);
            t += 16;
        }
        1.0 / _mm512_reduce_add_ps(vsum)
    }

    /// `NQ` consecutive causal queries; see `ops::attention_block`. The value
    /// pass covers `16 * DV` output lanes per step (`NQ * DV <= 16`
    /// accumulators).
    #[target_feature(enable = "avx512f")]
    pub unsafe fn attention_block<const NQ: usize, const DV: usize>(
        qs: &[&[f32]],
        kt: &[f32],
        v: &[f32],
        ctx0: usize,
        scores: &mut [f32],
        stride: usize,
        outs: &mut [&mut [f32]],
    ) {
        use super::KB;
        let dim = qs[0].len();
        let ctx = ctx0 + NQ - 1;
        let pq: [*const f32; NQ] = std::array::from_fn(|j| qs[j].as_ptr());
        let po: [*mut f32; NQ] = std::array::from_fn(|j| outs[j].as_mut_ptr());
        let (pk, pv, ps) = (kt.as_ptr(), v.as_ptr(), scores.as_mut_ptr());

        // Scores: 32 keys x NQ queries per step (2 * NQ independent chains);
        // a last partial chunk of at most 16 keys uses one vector per query.
        let mut t = 0;
        while t < ctx {
            let rem = ctx - t;
            if rem > 16 {
                let m1 = mask(rem - 16);
                let mut acc = [[_mm512_setzero_ps(); 2]; NQ];
                // `t` is a multiple of KB: keys t.. and t + 16.. are blocks.
                let (b0, b1) = (pk.add(t / KB * dim * KB), pk.add((t / KB + 1) * dim * KB));
                for d in 0..dim {
                    let k0 = _mm512_loadu_ps(b0.add(d * KB));
                    let k1 = _mm512_maskz_loadu_ps(m1, b1.add(d * KB));
                    for (j, a) in acc.iter_mut().enumerate() {
                        let qv = _mm512_set1_ps(*pq[j].add(d));
                        a[0] = _mm512_fmadd_ps(qv, k0, a[0]);
                        a[1] = _mm512_fmadd_ps(qv, k1, a[1]);
                    }
                }
                for (j, a) in acc.iter().enumerate() {
                    let row = ps.add(j * stride + t);
                    _mm512_storeu_ps(row, a[0]);
                    _mm512_mask_storeu_ps(row.add(16), m1, a[1]);
                }
                t += 32;
            } else {
                let m0 = mask(rem);
                let mut acc = [_mm512_setzero_ps(); NQ];
                let b0 = pk.add(t / KB * dim * KB);
                for d in 0..dim {
                    let k0 = _mm512_maskz_loadu_ps(m0, b0.add(d * KB));
                    for (j, a) in acc.iter_mut().enumerate() {
                        *a = _mm512_fmadd_ps(_mm512_set1_ps(*pq[j].add(d)), k0, *a);
                    }
                }
                for (j, a) in acc.iter().enumerate() {
                    _mm512_mask_storeu_ps(ps.add(j * stride + t), m0, *a);
                }
                t += 16;
            }
        }

        // Softmax per query over its own causal prefix; positions past it get
        // probability 0 so the shared value loop can run to `ctx`.
        let mut inv = [_mm512_setzero_ps(); NQ];
        for (j, iv) in inv.iter_mut().enumerate() {
            let row = ps.add(j * stride);
            *iv = _mm512_set1_ps(softmax(row, ctx0 + j));
            for t in ctx0 + j..ctx {
                *row.add(t) = 0.0;
            }
        }

        // Values: 16 * DV lanes x NQ queries per step (NQ * DV chains), each
        // value row loaded once for all queries.
        let width = 16 * DV;
        let mut d0 = 0;
        while d0 < dim {
            let m: [__mmask16; DV] = std::array::from_fn(|c| mask(dim.saturating_sub(d0 + 16 * c)));
            let mut acc = [[_mm512_setzero_ps(); DV]; NQ];
            for t in 0..ctx {
                let row = pv.add(t * dim + d0);
                let vr: [__m512; DV] =
                    std::array::from_fn(|c| _mm512_maskz_loadu_ps(m[c], row.add(16 * c)));
                for (j, a) in acc.iter_mut().enumerate() {
                    let p = _mm512_set1_ps(*ps.add(j * stride + t));
                    for (x, &vv) in a.iter_mut().zip(&vr) {
                        *x = _mm512_fmadd_ps(p, vv, *x);
                    }
                }
            }
            for (j, a) in acc.iter().enumerate() {
                for (c, x) in a.iter().enumerate() {
                    let r = _mm512_mul_ps(*x, inv[j]);
                    _mm512_mask_storeu_ps(po[j].add(d0 + 16 * c), m[c], r);
                }
            }
            d0 += width;
        }
    }

    #[cfg(test)]
    pub unsafe fn exp_slice(x: &[f32], out: &mut [f32]) {
        for (i, o) in x.chunks(16).zip(out.chunks_mut(16)) {
            let m = mask(i.len());
            let r = exp(_mm512_maskz_loadu_ps(m, i.as_ptr()));
            _mm512_mask_storeu_ps(o.as_mut_ptr(), m, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{i}: {x} vs {y}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vector_exp_is_accurate() {
        if !detect_avx512() {
            return;
        }
        let x: Vec<f32> = (0..20001).map(|i| -100.0 + i as f32 * 0.0094).collect();
        let mut out = vec![0.0; x.len()];
        unsafe { avx::exp_slice(&x, &mut out) };
        for (&a, &e) in x.iter().zip(&out) {
            let want = f64::from(a).exp();
            let rel = ((f64::from(e) - want) / want).abs();
            assert!(rel < 4e-7 || want < 1e-37, "exp({a}) = {e}, want {want}");
        }
        let mut nan = [0.0f32];
        unsafe { avx::exp_slice(&[f32::NAN], &mut nan) };
        assert!(nan[0].is_nan());
    }

    #[test]
    fn exp_overflow_and_silu_extremes() {
        let gates = [
            -1000.0f32,
            -104.0,
            -89.0,
            -88.8,
            -88.7,
            -50.0,
            0.0,
            50.0,
            89.0,
            1000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let up = vec![1.5f32; gates.len()];
        let (mut a, mut b) = (vec![0.0; gates.len()], vec![0.0; gates.len()]);
        silu_mul(&gates, &up, &mut a);
        scalar::silu_mul(&gates, &up, &mut b);
        for ((&g, &x), &y) in gates.iter().zip(&a).zip(&b) {
            if g.is_nan() || g == f32::NEG_INFINITY {
                // -inf / (1 + inf) = NaN, as in IEEE scalar arithmetic.
                assert!(x.is_nan() && y.is_nan(), "silu({g}): {x} {y}");
            } else if g < -88.73 {
                // exp(-g) overflows: g / inf = -0 (no saturated denominator).
                assert!(x == 0.0 && x.is_sign_negative(), "silu({g}) = {x}");
                assert_eq!(x.to_bits(), y.to_bits());
            } else if g.is_infinite() {
                assert_eq!(x, f32::INFINITY);
                assert_eq!(y, f32::INFINITY);
            } else {
                let want = f64::from(g) / (1.0 + (-f64::from(g)).exp()) * 1.5;
                let tol = 1e-6 * want.abs().max(1e-30);
                assert!(
                    (f64::from(x) - want).abs() <= tol,
                    "silu({g}) = {x}, want {want}"
                );
            }
        }
        if detect_avx512() {
            let x = [88.7f32, 88.72, 88.73, 89.0, 100.0];
            let mut e = [0.0f32; 5];
            unsafe { avx::exp_slice(&x, &mut e) };
            assert!(e[0].is_finite() && e[1].is_finite(), "{e:?}");
            assert!(e[2..].iter().all(|v| *v == f32::INFINITY), "{e:?}");
        }
    }

    #[test]
    fn simd_matches_scalar() {
        for n in [1, 3, 15, 16, 17, 63, 64, 65, 200, 1024] {
            let x = data(n, 1);
            let w = data(n, 2);
            let d = data(n, 3);
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            rmsnorm(&x, &w, 1e-5, &mut a);
            scalar::rmsnorm(&x, &w, 1e-5, &mut b);
            close(&a, &b, 1e-6);

            let mut x1 = x.clone();
            add_rmsnorm(&mut x1, &d, &w, 1e-5, &mut a);
            let mut x2 = x.clone();
            add_assign(&mut x2, &d);
            scalar::rmsnorm(&x2, &w, 1e-5, &mut b);
            close(&x1, &x2, 0.0);
            close(&a, &b, 1e-6);

            let g: Vec<f32> = x.iter().map(|v| v * 30.0).collect();
            silu_mul(&g, &w, &mut a);
            scalar::silu_mul(&g, &w, &mut b);
            close(&a, &b, 1e-6);
        }
    }

    #[test]
    fn attention_simd_matches_scalar() {
        for (dim, stride, ctx) in [
            (4, 7, 5),
            (64, 512, 1),
            (64, 512, 129),
            (80, 100, 64),
            (2, 3, 3),
        ] {
            let q: Vec<f32> = data(dim, 4).iter().map(|v| v * 3.0).collect();
            let kt = data(keys_len(stride, dim), 5);
            let v = data(stride * dim, 6);
            let mut s = vec![0.0; stride];
            let (mut a, mut b) = (vec![0.0; dim], vec![0.0; dim]);
            attention_row(&q, &kt, &v, ctx, &mut s, &mut a);
            scalar::attention_row(&q, &kt, &v, ctx, &mut s, &mut b);
            close(&a, &b, 2e-6);
            // Against an F64 evaluation.
            let sc: Vec<f64> = (0..ctx)
                .map(|t| {
                    (0..dim)
                        .map(|d| f64::from(q[d]) * f64::from(kt[key_index(t, d, dim)]))
                        .sum()
                })
                .collect();
            let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
            let sum: f64 = e.iter().sum();
            for d in 0..dim {
                let want: f64 = (0..ctx)
                    .map(|t| e[t] / sum * f64::from(v[t * dim + d]))
                    .sum();
                assert!(
                    (f64::from(a[d]) - want).abs() < 1e-5,
                    "{d}: {} vs {want}",
                    a[d]
                );
            }
        }
    }

    #[test]
    fn attention_block_matches_rows() {
        for (dim, stride, ctx0) in [
            (64, 512, 1),
            (64, 512, 70),
            (4, 9, 2),
            (80, 40, 30),
            (2, 6, 3),
        ] {
            for nq in 1..=8 {
                if ctx0 + nq - 1 > stride {
                    continue;
                }
                let q: Vec<Vec<f32>> = (0..nq)
                    .map(|j| data(dim, 10 + j as u32).iter().map(|v| v * 2.0).collect())
                    .collect();
                let kt = data(keys_len(stride, dim), 5);
                let v = data(stride * dim, 6);
                let mut s = vec![0.0; 8 * stride];
                let mut outs = vec![vec![0.0f32; dim]; nq];
                let qs: Vec<&[f32]> = q.iter().map(|x| &x[..]).collect();
                let mut os: Vec<&mut [f32]> = outs.iter_mut().map(|x| &mut x[..]).collect();
                attention_block(&qs, &kt, &v, ctx0, &mut s, stride, &mut os);
                for j in 0..nq {
                    let mut want = vec![0.0; dim];
                    scalar::attention_row(&q[j], &kt, &v, ctx0 + j, &mut s, &mut want);
                    close(&outs[j], &want, 2e-6);
                }
            }
        }
    }

    #[test]
    fn store_keys_matches_scalar() {
        for (dim, slot0, rows) in [
            (64, 0, 128),
            (64, 5, 1),
            (64, 3, 40),
            (4, 15, 17),
            (80, 30, 2),
            (2, 0, 16),
        ] {
            let k = data(rows * dim, 9);
            let len = keys_len(slot0 + rows + 20, dim);
            let mut a = vec![-1.0f32; len];
            store_keys(&k, rows, dim, &mut a, slot0);
            let mut b = vec![-1.0f32; len];
            for r in 0..rows {
                for d in 0..dim {
                    b[key_index(slot0 + r, d, dim)] = k[r * dim + d];
                }
            }
            assert_eq!(a, b, "dim {dim} slot0 {slot0} rows {rows}");
        }
    }

    #[test]
    fn rope_store_keys_matches_rope_then_store() {
        for (dim, tstride, pos0, slot0, rows, src_stride) in [
            (64, 512, 0, 0, 128, 192),
            (64, 512, 7, 3, 40, 64),
            (64, 512, 100, 0, 1, 64),
            (6, 40, 2, 15, 17, 9),
            (2, 20, 0, 5, 3, 2),
        ] {
            let half = dim / 2;
            let src = data((rows - 1) * src_stride + dim, 21);
            let cos_t = data(half * tstride, 22);
            let sin_t = data(half * tstride, 23);
            let len = keys_len(slot0 + rows + 5, dim);
            let mut a = vec![-1.0f32; len];
            rope_store_keys(
                &src, src_stride, rows, dim, &cos_t, &sin_t, tstride, pos0, &mut a, slot0,
            );
            let mut b = vec![-1.0f32; len];
            let mut tmp = vec![0.0f32; dim];
            for r in 0..rows {
                let p = pos0 + r;
                let c2: Vec<f32> = (0..dim).map(|i| cos_t[(i / 2) * tstride + p]).collect();
                let s2: Vec<f32> = (0..dim)
                    .map(|i| {
                        let v = sin_t[(i / 2) * tstride + p];
                        if i % 2 == 0 {
                            -v
                        } else {
                            v
                        }
                    })
                    .collect();
                rope_into(
                    &src[r * src_stride..r * src_stride + dim],
                    &c2,
                    &s2,
                    1.0,
                    &mut tmp,
                );
                store_keys(&tmp, 1, dim, &mut b, slot0 + r);
            }
            assert_eq!(a, b, "dim {dim} pos0 {pos0} slot0 {slot0} rows {rows}");
        }
    }

    #[test]
    fn rope_simd_matches_scalar() {
        for dim in [2, 6, 16, 64, 66] {
            let x = data(dim, 11);
            let c = data(dim, 12);
            let sn = data(dim, 13);
            // Pairwise tables: cos2[2j] == cos2[2j+1], sin2[2j] == -sin2[2j+1].
            let cos2: Vec<f32> = (0..dim).map(|i| c[i & !1]).collect();
            let sin2: Vec<f32> = (0..dim)
                .map(|i| if i % 2 == 0 { -sn[i] } else { sn[i - 1] })
                .collect();
            for scale in [1.0f32, 0.125, 0.3] {
                let mut a = vec![0.0; dim];
                rope_into(&x, &cos2, &sin2, scale, &mut a);
                let mut b = x.clone();
                rope_inplace(&mut b, &cos2, &sin2, scale);
                assert_eq!(a, b);
                let half_c: Vec<f32> = (0..dim / 2).map(|j| cos2[2 * j]).collect();
                let half_s: Vec<f32> = (0..dim / 2).map(|j| sin2[2 * j + 1]).collect();
                let mut want = x.clone();
                rope(&mut want, &half_c, &half_s, scale);
                close(&a, &want, 1e-6);
            }
        }
    }

    #[test]
    fn helpers() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, -1.0]), 1);
        assert!(all_finite(&data(1000, 7)));
        let mut x = data(1000, 7);
        x[999] = f32::INFINITY;
        assert!(!all_finite(&x));
        x[999] = f32::NAN;
        assert!(!all_finite(&x));
    }
}
