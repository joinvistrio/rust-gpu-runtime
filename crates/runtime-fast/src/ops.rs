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

/// Single-query attention for one head over `ctx` cached positions.
///
/// - `q`: the (already scaled) query, `dim = q.len()`.
/// - `kt`: keys transposed, `kt[d * stride + t]` (length >= `dim * stride`).
/// - `v`: values, `v[t * dim + d]` (length >= `ctx * dim`).
/// - `scores`: scratch of length >= `ctx`.
/// - `out`: `sum_t softmax(q . k_t)_t * v_t`, length `dim`.
pub fn attention_row(
    q: &[f32],
    kt: &[f32],
    stride: usize,
    v: &[f32],
    ctx: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let dim = q.len();
    assert!(
        ctx >= 1
            && ctx <= stride
            && out.len() == dim
            && kt.len() >= dim * stride
            && v.len() >= ctx * dim
            && scores.len() >= ctx,
        "attention_row shapes"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; every access is bounded by the shape
        // checks above (tails use masked loads/stores).
        unsafe { avx::attention_row(q, kt, stride, v, ctx, scores, out) };
        return;
    }
    scalar::attention_row(q, kt, stride, v, ctx, scores, out);
}

/// Causal attention for `qs.len()` (1..=4) consecutive queries of one head,
/// sharing the K/V loads. Query `j` (`qs[j]`, length `dim`) attends to the
/// first `ctx0 + j` positions and writes `outs[j]`. `kt`/`v`/`stride` are as in
/// [`attention_row`]; `scores` must hold `(nq - 1) * stride + ctx0 + nq - 1`
/// values.
pub fn attention_block(
    qs: &[&[f32]],
    kt: &[f32],
    stride: usize,
    v: &[f32],
    ctx0: usize,
    scores: &mut [f32],
    outs: &mut [&mut [f32]],
) {
    let nq = qs.len();
    assert!((1..=4).contains(&nq), "attention_block: 1..=4 queries");
    let dim = qs[0].len();
    let ctx = ctx0 + nq - 1;
    assert!(
        dim >= 1
            && ctx0 >= 1
            && ctx <= stride
            && outs.len() == nq
            && qs.iter().all(|q| q.len() == dim)
            && outs.iter().all(|o| o.len() == dim)
            && kt.len() >= dim * stride
            && v.len() >= ctx * dim
            && scores.len() >= (nq - 1) * stride + ctx,
        "attention_block shapes"
    );
    #[cfg(target_arch = "x86_64")]
    if simd_enabled() {
        // SAFETY: AVX-512F detected; accesses bounded by the checks above.
        unsafe {
            match nq {
                1 => avx::attention_block::<1>(qs, kt, stride, v, ctx0, scores, outs),
                2 => avx::attention_block::<2>(qs, kt, stride, v, ctx0, scores, outs),
                3 => avx::attention_block::<3>(qs, kt, stride, v, ctx0, scores, outs),
                _ => avx::attention_block::<4>(qs, kt, stride, v, ctx0, scores, outs),
            }
        }
        return;
    }
    for (j, (q, out)) in qs.iter().zip(outs.iter_mut()).enumerate() {
        scalar::attention_row(q, kt, stride, v, ctx0 + j, scores, out);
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
        stride: usize,
        v: &[f32],
        ctx: usize,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let dim = q.len();
        let scores = &mut scores[..ctx];
        scores.fill(0.0);
        for (d, &qd) in q.iter().enumerate() {
            let row = &kt[d * stride..d * stride + ctx];
            for (s, &k) in scores.iter_mut().zip(row) {
                *s += qd * k;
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
    /// NaN inputs propagate.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn exp(x: __m512) -> __m512 {
        // `max(lo, x)` / `min(hi, x)` return `x` when it is NaN.
        let x = _mm512_min_ps(
            _mm512_set1_ps(88.72),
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
        stride: usize,
        v: &[f32],
        ctx: usize,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let dim = q.len();
        let (pk, pv, ps, po) = (
            kt.as_ptr(),
            v.as_ptr(),
            scores.as_mut_ptr(),
            out.as_mut_ptr(),
        );

        // Scores: 16 keys per vector, keys transposed so no horizontal sums.
        let mut t = 0;
        while t + 64 <= ctx {
            let mut acc = [_mm512_setzero_ps(); 4];
            for (d, &qd) in q.iter().enumerate() {
                let qv = _mm512_set1_ps(qd);
                let row = pk.add(d * stride + t);
                for (j, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(qv, _mm512_loadu_ps(row.add(16 * j)), *a);
                }
            }
            for (j, a) in acc.iter().enumerate() {
                _mm512_storeu_ps(ps.add(t + 16 * j), *a);
            }
            t += 64;
        }
        while t < ctx {
            let m = mask(ctx - t);
            let mut acc = _mm512_setzero_ps();
            for (d, &qd) in q.iter().enumerate() {
                let row = pk.add(d * stride + t);
                acc = _mm512_fmadd_ps(_mm512_set1_ps(qd), _mm512_maskz_loadu_ps(m, row), acc);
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

    /// `NQ` consecutive causal queries; see `ops::attention_block`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn attention_block<const NQ: usize>(
        qs: &[&[f32]],
        kt: &[f32],
        stride: usize,
        v: &[f32],
        ctx0: usize,
        scores: &mut [f32],
        outs: &mut [&mut [f32]],
    ) {
        let dim = qs[0].len();
        let ctx = ctx0 + NQ - 1;
        let pq: [*const f32; NQ] = std::array::from_fn(|j| qs[j].as_ptr());
        let po: [*mut f32; NQ] = std::array::from_fn(|j| outs[j].as_mut_ptr());
        let (pk, pv, ps) = (kt.as_ptr(), v.as_ptr(), scores.as_mut_ptr());

        // Scores: 32 keys x NQ queries per step (2 * NQ independent chains).
        let mut t = 0;
        while t < ctx {
            let m0 = mask(ctx - t);
            let m1 = mask(ctx.saturating_sub(t + 16));
            let mut acc = [[_mm512_setzero_ps(); 2]; NQ];
            for d in 0..dim {
                let row = pk.add(d * stride + t);
                let k0 = _mm512_maskz_loadu_ps(m0, row);
                let k1 = _mm512_maskz_loadu_ps(m1, row.add(16));
                for (j, a) in acc.iter_mut().enumerate() {
                    let qv = _mm512_set1_ps(*pq[j].add(d));
                    a[0] = _mm512_fmadd_ps(qv, k0, a[0]);
                    a[1] = _mm512_fmadd_ps(qv, k1, a[1]);
                }
            }
            for (j, a) in acc.iter().enumerate() {
                let row = ps.add(j * stride + t);
                _mm512_mask_storeu_ps(row, m0, a[0]);
                _mm512_mask_storeu_ps(row.add(16), m1, a[1]);
            }
            t += 32;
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

        // Values: 64 lanes x NQ queries per step (4 * NQ chains), each value
        // row loaded once for all queries.
        let mut d0 = 0;
        while d0 < dim {
            let m = dmasks(dim, d0);
            let mut acc = [[_mm512_setzero_ps(); 4]; NQ];
            for t in 0..ctx {
                let row = pv.add(t * dim + d0);
                let vr = [
                    _mm512_maskz_loadu_ps(m[0], row),
                    _mm512_maskz_loadu_ps(m[1], row.add(16)),
                    _mm512_maskz_loadu_ps(m[2], row.add(32)),
                    _mm512_maskz_loadu_ps(m[3], row.add(48)),
                ];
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
            d0 += 64;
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
            let kt = data(dim * stride, 5);
            let v = data(stride * dim, 6);
            let mut s = vec![0.0; stride];
            let (mut a, mut b) = (vec![0.0; dim], vec![0.0; dim]);
            attention_row(&q, &kt, stride, &v, ctx, &mut s, &mut a);
            scalar::attention_row(&q, &kt, stride, &v, ctx, &mut s, &mut b);
            close(&a, &b, 2e-6);
            // Against an F64 evaluation.
            let sc: Vec<f64> = (0..ctx)
                .map(|t| {
                    (0..dim)
                        .map(|d| f64::from(q[d]) * f64::from(kt[d * stride + t]))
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
            for nq in 1..=4 {
                if ctx0 + nq - 1 > stride {
                    continue;
                }
                let q: Vec<Vec<f32>> = (0..nq)
                    .map(|j| data(dim, 10 + j as u32).iter().map(|v| v * 2.0).collect())
                    .collect();
                let kt = data(dim * stride, 5);
                let v = data(stride * dim, 6);
                let mut s = vec![0.0; 4 * stride];
                let mut outs = vec![vec![0.0f32; dim]; nq];
                let qs: Vec<&[f32]> = q.iter().map(|x| &x[..]).collect();
                let mut os: Vec<&mut [f32]> = outs.iter_mut().map(|x| &mut x[..]).collect();
                attention_block(&qs, &kt, stride, &v, ctx0, &mut s, &mut os);
                for j in 0..nq {
                    let mut want = vec![0.0; dim];
                    scalar::attention_row(&q[j], &kt, stride, &v, ctx0 + j, &mut s, &mut want);
                    close(&outs[j], &want, 2e-6);
                }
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
