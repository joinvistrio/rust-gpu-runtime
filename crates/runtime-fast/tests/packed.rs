// SPDX-License-Identifier: GPL-2.0-only
//! The 28-bit weight format: losslessness, products and decode logits
//! against the F32 path.
use runtime_fast::{gemm::matmul_t, packed::Packed28, FastDecoder, PackedWeight, Pool};
use runtime_model::{ModelConfig, WeightTensor, Weights};
use std::path::{Path, PathBuf};

/// xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Roughly normal with standard deviation `sd`.
    fn normal(&mut self, sd: f32) -> f32 {
        ((0..12).map(|_| self.unit()).sum::<f32>() - 6.0) * sd
    }
}

fn weight(n: usize, k: usize, mut f: impl FnMut(usize) -> f32) -> Vec<f32> {
    (0..n * k).map(&mut f).collect()
}

fn assert_lossless(w: &[f32], n: usize, k: usize, pool: &Pool, what: &str) -> Packed28 {
    let p = Packed28::new(&PackedWeight::new(w, n, k), pool)
        .unwrap_or_else(|| panic!("{what}: rejected"));
    let back = p.unpack();
    assert_eq!(back.len(), w.len());
    for (i, (a, b)) in back.iter().zip(w).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: weight {i}: {a:e} vs {b:e}"
        );
    }
    p
}

const SHAPES: [(usize, usize); 6] = [(1, 4), (31, 12), (32, 64), (96, 68), (161, 128), (320, 256)];

#[test]
fn lossless_for_every_kind_of_weight() {
    let pool = Pool::new(3);
    let mut r = Rng(1);
    for (n, k) in SHAPES {
        let normal = weight(n, k, |_| r.normal(0.03));
        // Small shapes hold too few weights for the exception limit.
        if n * k >= 10_000 {
            assert_lossless(&normal, n, k, &pool, "normal");
            // Rare outliers of every kind among ordinary weights.
            let odd = [
                0.0,
                -0.0,
                f32::MIN_POSITIVE,
                -f32::from_bits(1),
                f32::MAX,
                f32::MIN,
                f32::from_bits(0x007f_ffff),
                1e30,
                -1e-30,
            ];
            let step = 1201;
            let mixed = weight(n, k, |i| match i % step {
                0 => odd[i / step % odd.len()],
                _ => (0.01 + 0.1 * r.unit()) * if r.next() & 1 == 0 { 1.0 } else { -1.0 },
            });
            let p = assert_lossless(&mixed, n, k, &pool, "outliers");
            assert_eq!(p.exceptions(), (n * k).div_ceil(step));
        }
        // Whole tensors inside one window, at both ends of the range.
        for (what, bits) in [
            ("subnormal and zero", 0u32),
            ("smallest normals", 1 << 23),
            ("largest finite", 239 << 23),
            ("around one", 120 << 23),
        ] {
            let w = weight(n, k, |_| {
                let u = r.next() as u32;
                f32::from_bits(bits + (u & 0x87ff_ffff))
            });
            let p = assert_lossless(&w, n, k, &pool, what);
            assert_eq!(p.exceptions(), 0, "{what}");
        }
        let zeros = weight(n, k, |i| if i % 2 == 0 { 0.0 } else { -0.0 });
        assert_eq!(
            assert_lossless(&zeros, n, k, &pool, "zeros").exceptions(),
            0
        );
        // A different scale per panel (each panel has its own base).
        let scaled = weight(n, k, |i| {
            let e = (i / k / 32) as i32 * 12 - 60;
            (1.0 + r.unit()) * 2f32.powi(e)
        });
        assert_lossless(&scaled, n, k, &pool, "scale per panel");
    }
}

#[test]
fn non_finite_weights_survive() {
    let (n, k) = (64, 256);
    let mut w = vec![0.25f32; n * k];
    w[5] = f32::INFINITY;
    w[700] = f32::from_bits(0xffc1_2345);
    assert_lossless(&w, n, k, &Pool::new(1), "non-finite");
}

#[test]
fn unsuitable_weights_are_rejected() {
    let pool = Pool::new(2);
    let mut r = Rng(2);
    // Scales spread over the whole exponent range.
    let wide = weight(64, 64, |_| {
        (1.0 + r.unit()) * 2f32.powi((r.next() % 200) as i32 - 100)
    });
    assert!(Packed28::new(&PackedWeight::new(&wide, 64, 64), &pool).is_none());
    // Half zeros, half ordinary.
    let sparse = weight(64, 64, |i| if i % 2 == 0 { 0.0 } else { 0.5 });
    assert!(Packed28::new(&PackedWeight::new(&sparse, 64, 64), &pool).is_none());
    let odd_k = vec![0.5; 64 * 63];
    assert!(Packed28::new(&PackedWeight::new(&odd_k, 64, 63), &pool).is_none());
    assert!(Packed28::new(&PackedWeight::new(&[], 0, 64), &pool).is_none());
}

#[test]
fn products_match_f32() {
    if !Packed28::is_supported() {
        return;
    }
    let mut r = Rng(3);
    for threads in [1, 4] {
        let pool = Pool::new(threads);
        for (n, k) in SHAPES.into_iter().chain([(1000, 1020)]) {
            let a: Vec<f32> = (0..k).map(|_| r.normal(1.0)).collect();
            let init: Vec<f32> = (0..n).map(|_| r.normal(1.0)).collect();
            // No exceptions: bit-identical to the F32 GEMV.
            let w = weight(n, k, |_| 0.01 + 0.2 * r.unit());
            let f = PackedWeight::new(&w, n, k);
            let p = Packed28::new(&f, &pool).unwrap();
            assert_eq!(p.exceptions(), 0);
            let (mut want, mut got) = (vec![0.0; n], vec![0.0; n]);
            matmul_t(&a, 1, k, &f, &mut want, &pool);
            p.matvec(&a, &mut got, false, &pool);
            assert_eq!(want, got, "n {n} k {k}");
            let mut acc = init.clone();
            p.matvec(&a, &mut acc, true, &pool);
            for j in 0..n {
                assert_eq!(acc[j], init[j] + want[j]);
            }
            // With exceptions, small and dominating ones: within the F32
            // summation error of each column.
            if n * k < 10_000 {
                continue;
            }
            let w = weight(n, k, |i| match i % 1031 {
                0 => 1e-9,
                500 if i % 2 == 0 => 300.0,
                _ => (0.01 + 0.2 * r.unit()) * if r.next() & 1 == 0 { 1.0 } else { -1.0 },
            });
            let p = Packed28::new(&PackedWeight::new(&w, n, k), &pool).unwrap();
            assert!(p.exceptions() > 0);
            p.matvec(&a, &mut got, false, &pool);
            for j in 0..n {
                let terms = a.iter().zip(&w[j * k..]);
                let (sum, mag) = terms.fold((0.0f64, 0.0f64), |(s, m), (&x, &w)| {
                    let t = f64::from(x) * f64::from(w);
                    (s + t, m + t.abs())
                });
                let err = (f64::from(got[j]) - sum).abs();
                let tol = (k / 4 + 8) as f64 * f64::from(f32::EPSILON) / 2.0 * mag;
                assert!(err <= tol, "n {n} k {k} col {j}: {err:e} > {tol:e}");
            }
        }
    }
}

/// Input features with all-zero weights (exceptions) and a huge activation:
/// the placeholders' terms must not swamp the other terms' digits, nor
/// overflow.
#[test]
fn huge_activation_on_excepted_weights() {
    if !Packed28::is_supported() {
        return;
    }
    let (n, k) = (96, 1024);
    let mut r = Rng(4);
    let sign = |r: &mut Rng| if r.next() & 1 == 0 { 1.0 } else { -1.0 };
    for scale in [1.0f32, 1e20] {
        let w = weight(n, k, |i| match i % k {
            100 => 0.0,
            _ => scale * (0.01 + r.unit()) * sign(&mut r),
        });
        let f32_weight = PackedWeight::new(&w, n, k);
        let pool = Pool::new(2);
        let p = Packed28::new(&f32_weight, &pool).unwrap();
        assert_eq!(p.exceptions(), n);
        let mut a: Vec<f32> = (0..k).map(|_| r.normal(1.0)).collect();
        for big in [1e4, 1e7, 1e30] {
            a[100] = big;
            let (mut want, mut got) = (vec![0.0; n], vec![0.0; n]);
            matmul_t(&a, 1, k, &f32_weight, &mut want, &pool);
            p.matvec(&a, &mut got, false, &pool);
            for j in 0..n {
                let err = (got[j] - want[j]).abs();
                assert!(
                    err <= 1e-4 * scale,
                    "{scale:e} {big:e} col {j}: {} vs {}",
                    got[j],
                    want[j]
                );
            }
            if big == 1e30 {
                assert_eq!(got, want);
            }
        }
    }
}

/// A dead output (all-zero weights, all excepted) stays exactly 0.
#[test]
fn all_zero_output_is_zero() {
    if !Packed28::is_supported() {
        return;
    }
    let (n, k) = (640, 1024);
    let mut r = Rng(5);
    let w = weight(n, k, |i| if i / k == 333 { 0.0 } else { 1.0 + r.unit() });
    let pool = Pool::new(1);
    let p = Packed28::new(&PackedWeight::new(&w, n, k), &pool).unwrap();
    assert_eq!(p.exceptions(), k);
    let a: Vec<f32> = (0..k).map(|_| r.normal(1.0)).collect();
    let mut out = vec![1.0; n];
    p.matvec(&a, &mut out, false, &pool);
    assert_eq!(out[333], 0.0);
}

/// The size from which the format is on by default (64 MiB) counts every
/// linear weight, the last layer's separate q included.
#[test]
fn default_counts_all_linear_weights() {
    if !Packed28::is_supported() || std::env::var_os("RGR_FAST_PACKED").is_some() {
        return;
    }
    for (h, on) in [(2048, true), (1984, false)] {
        let config = ModelConfig {
            schema_version: 1,
            architecture: "tiny_decoder".into(),
            vocab_size: 4,
            hidden_size: h,
            intermediate_size: 32,
            num_layers: 1,
            num_heads: 16,
            max_sequence_length: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let tensors = config.tensor_shapes().into_iter().map(|(name, shape)| {
            let data = vec![0.01; shape.iter().product()];
            (name, WeightTensor { shape, data })
        });
        let weights = Weights::from_tensors(tensors.collect(), &config).unwrap();
        let d = FastDecoder::new(config, &weights, 2).unwrap();
        assert_eq!(d.packed_stats().0 > 0, on, "hidden size {h}");
    }
}

/// Decodes greedily with 28-bit and F32 weights from the same state and
/// compares the logits of every step.
fn check_decode(dir: &Path, prompt: usize, steps: usize, threads: usize) {
    let config = ModelConfig::from_json(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    let weights = Weights::from_safetensors(&dir.join("model.safetensors"), &config).unwrap();
    let mut d = FastDecoder::new(config.clone(), &weights, threads).unwrap();
    d.set_packed(true);
    if Packed28::is_supported() {
        assert!(d.packed_stats().0 > 0, "no weight packed");
    }
    let v = config.vocab_size;
    let tokens: Vec<u32> = (0..prompt).map(|i| ((i * 7 + 1) % v) as u32).collect();
    let positions: Vec<usize> = (0..prompt).collect();
    let (mut c0, mut c1) = (d.new_kv_cache(), d.new_kv_cache());
    let first = d
        .forward_last_with_kv_cache(&tokens, &positions, &mut c0)
        .unwrap();
    d.forward_last_with_kv_cache(&tokens, &positions, &mut c1)
        .unwrap();
    let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    let mut next = argmax(&first);
    for s in 0..steps {
        d.set_packed(false);
        let want = d
            .forward_last_with_kv_cache(&[next], &[prompt + s], &mut c0)
            .unwrap();
        d.set_packed(true);
        let got = d
            .forward_last_with_kv_cache(&[next], &[prompt + s], &mut c1)
            .unwrap();
        let scale = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
        let err = want
            .iter()
            .zip(&got)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err <= 1e-4 * scale, "step {s}: {err:e} (scale {scale})");
        next = argmax(&want);
    }
}

#[test]
fn decode_logits_match_f32_fixture() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/oracle_decoder");
    for threads in [1, 3] {
        check_decode(&dir, 2, 2, threads);
    }
}

#[test]
fn decode_logits_match_f32_model_s() {
    let dir = std::env::var_os("RUNTIME_FAST_MODEL_S")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/claude/bench-models/s"));
    if dir.join("model.safetensors").exists() {
        check_decode(&dir, 16, 24, 4);
    }
}
