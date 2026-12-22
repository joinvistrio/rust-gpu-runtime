// SPDX-License-Identifier: GPL-2.0-only
//! Opt-in AMX path against an F64 product, plus its fallbacks. Every test
//! passes trivially on machines without AMX-BF16 (the F32 path runs).
use runtime_fast::amx::{is_supported, Products};
use runtime_fast::gemm::{matmul_t_acc_isa, matmul_t_isa, matmul_t_swiglu_isa, Isa, PackedWeight};
use runtime_fast::Pool;

const ALL: [Products; 3] = [Products::Three, Products::Four, Products::Six];

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// Full 24-bit significands, signs mixed, exponents spread over
    /// `2^-spread ..= 1`.
    fn vec(&mut self, len: usize, spread: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let r = self.next();
                let e = 127 - self.next() % (spread + 1);
                f32::from_bits((r & 0x807f_ffff) | e << 23)
            })
            .collect()
    }
}

/// `(a * w^T, |a| * |w|^T)` in F64.
fn reference(a: &[f32], w: &[f32], k: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for ar in a.chunks_exact(k) {
        for wr in w.chunks_exact(k) {
            out.push(ar.iter().zip(wr).fold((0.0, 0.0), |(s, t), (&x, &y)| {
                let p = x as f64 * y as f64;
                (s + p, t + p.abs())
            }));
        }
    }
    out
}

/// Truncation bound plus F32 accumulation: 16 FMAs and one add per tile
/// product, one add per tile product into the output, at most 3 slices.
fn bound(p: Products, k: usize) -> f64 {
    let count = match p {
        Products::Three => 3,
        Products::Four => 4,
        Products::Six => 6,
    };
    let depth = 20 + count * k.div_ceil(32);
    p.relative_bound() + depth as f64 / (1u32 << 24) as f64
}

fn packed(w: &[f32], n: usize, k: usize, p: Products, pool: &Pool) -> PackedWeight {
    let mut pw = PackedWeight::new(w, n, k);
    assert_eq!(pw.amx_bytes(), 0, "must be opt-in");
    // `Six` keeps the F32 path for k > 1024.
    let used = is_supported() && (p != Products::Six || k <= 1024);
    assert_eq!(pw.enable_amx(p, pool), used);
    if used {
        let values = n.next_multiple_of(32) * k.next_multiple_of(32);
        assert_eq!(pw.amx_bytes(), values * 2 * p.components());
    }
    pw
}

const SHAPES: [(usize, usize, usize); 9] = [
    (32, 32, 32),
    (128, 96, 1024),
    (128, 64, 2816),
    (43, 33, 65),
    (64, 1, 1),
    (127, 100, 1023),
    (160, 31, 1057),
    (256, 130, 40),
    (600, 40, 70),
];

#[test]
fn store_and_acc_match_f64_within_bound() {
    if !Isa::Avx512.is_supported() {
        return;
    }
    let pool = Pool::new(4);
    let mut rng = Rng(7);
    for (m, n, k) in SHAPES {
        for spread in [0, 30] {
            let mut a = rng.vec(m * k, spread);
            a[..k].fill(0.0); // a zero row is in range
            let w = rng.vec(n * k, spread);
            let init = rng.vec(m * n, 4);
            let want = reference(&a, &w, k);
            let mut plain = vec![0.0; m * n];
            let pw = PackedWeight::new(&w, n, k);
            matmul_t_isa(&a, m, k, &pw, &mut plain, &pool, Isa::Avx512);
            for p in ALL {
                let pw = packed(&w, n, k, p, &pool);
                let b = bound(p, k);
                let mut got = vec![f32::NAN; m * n];
                matmul_t_isa(&a, m, k, &pw, &mut got, &pool, Isa::Avx512);
                let mut acc = init.clone();
                matmul_t_acc_isa(&a, m, k, &pw, &mut acc, &pool, Isa::Avx512);
                for (i, &(s, t)) in want.iter().enumerate() {
                    let e = (got[i] as f64 - s).abs();
                    assert!(e <= b * t, "{p:?} {m}x{n}x{k} [{i}]: {e:e} > {:e}", b * t);
                    let s = s + init[i] as f64;
                    let e = (acc[i] as f64 - s).abs();
                    let lim = b * t + 1.2e-7 * (s.abs() + t);
                    assert!(e <= lim, "acc {p:?} {m}x{n}x{k} [{i}]: {e:e} > {lim:e}");
                }
                // (Under RGR_FAST_AMX=1 the plain weight uses AMX too.)
                let plain_is_f32 = std::env::var_os("RGR_FAST_AMX").is_none();
                if plain_is_f32 && is_supported() && p == Products::Three && k >= 32 {
                    assert_ne!(got, plain, "AMX path did not run");
                }
            }
        }
    }
}

#[test]
fn swiglu_matches_f64_within_bound() {
    if !Isa::Avx512.is_supported() {
        return;
    }
    let pool = Pool::new(3);
    let mut rng = Rng(99);
    // Fused (half a multiple of 32) and unfused.
    for (m, half, k) in [(128, 64, 1024), (45, 32, 100), (64, 40, 64)] {
        let scale = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x * 0.25).collect() };
        let a = scale(rng.vec(m * k, 6));
        let w = scale(rng.vec(2 * half * k, 6));
        let want = reference(&a, &w, k);
        for p in ALL {
            let pw = packed(&w, 2 * half, k, p, &pool);
            let b = bound(p, k);
            let mut got = vec![0.0; m * half];
            matmul_t_swiglu_isa(&a, m, k, &pw, &mut got, &pool, Isa::Avx512);
            for r in 0..m {
                for j in 0..half {
                    let (g, tg) = want[r * 2 * half + j];
                    let (u, tu) = want[r * 2 * half + half + j];
                    let silu = g / (1.0 + (-g).exp());
                    let e = (got[r * half + j] as f64 - silu * u).abs();
                    // |silu'| <= 1.1; silu_mul itself is good to ~1e-6.
                    let lim = 1.1 * b * tg * (u.abs() + b * tu)
                        + (silu.abs() + 1e-6) * b * tu
                        + 1e-6 * (silu * u).abs()
                        + 1e-9;
                    assert!(e <= lim, "{p:?} m={m} half={half} k={k}: {e:e} > {lim:e}");
                }
            }
        }
    }
}

#[test]
fn independent_of_thread_count() {
    if !Isa::Avx512.is_supported() {
        return;
    }
    let mut rng = Rng(3);
    let (m, n, k) = (128, 192, 2816);
    let (a, w) = (rng.vec(m * k, 8), rng.vec(n * k, 8));
    let one = Pool::new(1);
    for p in ALL {
        let pw = packed(&w, n, k, p, &one);
        let mut base = vec![0.0; m * n];
        matmul_t_isa(&a, m, k, &pw, &mut base, &one, Isa::Avx512);
        for t in [2, 3, 4] {
            let pool = Pool::new(t);
            let mut got = vec![0.0; m * n];
            matmul_t_isa(&a, m, k, &pw, &mut got, &pool, Isa::Avx512);
            assert_eq!(got, base, "{p:?} threads={t}");
        }
    }
}

/// Bits, so that NaNs compare.
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn unsupported_values_and_small_m_run_the_f32_path() {
    if !Isa::Avx512.is_supported() {
        return;
    }
    let pool = Pool::new(4);
    let mut rng = Rng(5);
    let (m, n, k) = (64, 64, 100);
    let (a0, w0) = (rng.vec(m * k, 3), rng.vec(n * k, 3));
    let run = |a: &[f32], m: usize, pw: &PackedWeight| {
        let mut out = vec![1.5; m * n];
        matmul_t_acc_isa(a, m, k, pw, &mut out, &pool, Isa::Avx512);
        bits(&out)
    };
    let plain = PackedWeight::new(&w0, n, k);
    let amx = packed(&w0, n, k, Products::Three, &pool);
    // Too few rows, or mostly padding.
    for m in [1, 8, 31, 33] {
        assert_eq!(run(&a0[..m * k], m, &amx), run(&a0[..m * k], m, &plain));
    }
    // One bad value (or one tiny row) in the activations.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, 3e13] {
        let mut a = a0.clone();
        a[41 * k + 99] = bad;
        assert_eq!(run(&a, m, &amx), run(&a, m, &plain), "{bad}");
    }
    for scale in [1e-14f32, 1e-30, 1e-42] {
        let mut a = a0.clone();
        a[63 * k..].iter_mut().for_each(|x| *x *= scale);
        assert_eq!(run(&a, m, &amx), run(&a, m, &plain), "{scale}");
    }
    // The same in the weight: no copy is kept.
    for (bad, whole_row) in [(f32::NAN, false), (1e20, false), (1e-20, true)] {
        let mut w = w0.clone();
        w[37 * k + 50] = bad;
        if whole_row {
            w[37 * k..38 * k].fill(bad);
        }
        let mut pw = PackedWeight::new(&w, n, k);
        let before = run(&a0, m, &pw);
        assert!(!pw.enable_amx(Products::Three, &pool));
        assert_eq!(pw.amx_bytes(), 0);
        assert_eq!(run(&a0, m, &pw), before);
    }
}
