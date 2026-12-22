// SPDX-License-Identifier: GPL-2.0-only
//! Correctness of `matmul_t` (every supported kernel family, thread counts
//! 1..=4, odd shapes) against a naive f64 reference, plus pool semantics.
use runtime_fast::gemm::{
    matmul_t, matmul_t_acc, matmul_t_acc_isa, matmul_t_isa, matmul_t_round1, matmul_t_swiglu,
    matmul_t_swiglu_isa, Isa, PackedWeight,
};
use runtime_fast::Pool;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Deterministic values in [-1, 1).
fn data(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Returns (reference, sum of |a||w| per element) for the error bound.
fn reference(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut r = vec![0.0; m * n];
    let mut mag = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let (mut s, mut g) = (0.0f64, 0.0f64);
            for p in 0..k {
                let x = a[i * k + p] as f64 * w[j * k + p] as f64;
                s += x;
                g += x.abs();
            }
            r[i * n + j] = s;
            mag[i * n + j] = g;
        }
    }
    (r, mag)
}

fn check(out: &[f32], r: &[f64], mag: &[f64], k: usize, what: &str) {
    // F32 accumulation over k terms: |err| <= ~k * eps * sum|a_p w_p| worst
    // case; blocked/tree orders behave like ~sqrt(k). Use a generous but
    // still meaningful bound: 4 * eps * sqrt(k) * sum|.| + tiny absolute.
    let eps = f32::EPSILON as f64;
    for (idx, ((&o, &rv), &g)) in out.iter().zip(r).zip(mag).enumerate() {
        let tol = 4.0 * eps * (k as f64).sqrt().max(1.0) * g + 1e-30;
        let err = (o as f64 - rv).abs();
        assert!(
            err <= tol,
            "{what}: idx {idx}: got {o}, want {rv}, err {err:e} > tol {tol:e}"
        );
    }
}

const SHAPES: &[(usize, usize, usize)] = &[
    (1, 1, 1),
    (1, 32, 1),
    (1, 1, 7),
    (1, 33, 5),
    (1, 100, 257),
    (1, 1024, 1024),
    (2, 31, 17),
    (3, 65, 64),
    (4, 96, 300),
    (5, 47, 513),
    (6, 32, 9),
    (7, 129, 255),
    (8, 64, 1000),
    (9, 33, 1),
    (9, 70, 257),
    (13, 100, 33),
    (16, 128, 512),
    (17, 63, 600),
    (31, 95, 259),
    (64, 32, 256),
    (100, 200, 77),
    (128, 160, 1024),
    (130, 50, 520),
    // AVX-512 prefill path: one 12-row block, a 1-row tail block, several
    // k slices (packed and unpacked activations), partial panel groups.
    (12, 40, 64),
    (25, 33, 1024),
    (13, 96, 2048),
    (20, 70, 2100),
];

#[test]
fn matches_f64_reference_all_isas_threads_shapes() {
    let pools: Vec<Pool> = (1..=4).map(Pool::new).collect();
    for &(m, n, k) in SHAPES {
        let a = data(m * k, (m * 1000 + n * 10 + k) as u64);
        let w = data(n * k, (n * 7 + k * 3 + 11) as u64);
        let (r, mag) = reference(&a, &w, m, n, k);
        let pw = PackedWeight::new(&w, n, k);
        assert_eq!((pw.n(), pw.k()), (n, k));
        for isa in Isa::supported() {
            for pool in &pools {
                let mut out = vec![f32::NAN; m * n];
                matmul_t_isa(&a, m, k, &pw, &mut out, pool, isa);
                check(
                    &out,
                    &r,
                    &mag,
                    k,
                    &format!("m={m} n={n} k={k} isa={isa:?} threads={}", pool.threads()),
                );
            }
        }
        // Default entry point too.
        let mut out = vec![f32::NAN; m * n];
        matmul_t(&a, m, k, &pw, &mut out, &pools[3]);
        check(&out, &r, &mag, k, &format!("default m={m} n={n} k={k}"));
    }
}

#[test]
fn workload_shapes() {
    // The real prefill/decode shapes (subsampled reference check for speed).
    let pool = Pool::new(4);
    for &(m, n, k) in &[
        (128usize, 1024usize, 1024usize),
        (128, 2816, 1024),
        (128, 1024, 2816),
        (1, 16384, 1024),
        (1, 2816, 1024),
        (1, 1024, 2816),
    ] {
        let a = data(m * k, 1 + m as u64);
        let w = data(n * k, 2 + n as u64);
        let pw = PackedWeight::new(&w, n, k);
        for isa in Isa::supported() {
            let mut out = vec![f32::NAN; m * n];
            matmul_t_isa(&a, m, k, &pw, &mut out, &pool, isa);
            for i in (0..m).step_by(13) {
                for j in (0..n).step_by(37).chain([n - 1]) {
                    let (mut s, mut g) = (0.0f64, 0.0f64);
                    for p in 0..k {
                        let x = a[i * k + p] as f64 * w[j * k + p] as f64;
                        s += x;
                        g += x.abs();
                    }
                    let tol = 4.0 * f32::EPSILON as f64 * (k as f64).sqrt() * g;
                    let o = out[i * n + j] as f64;
                    assert!(
                        (o - s).abs() <= tol,
                        "{isa:?} m={m} n={n} k={k} ({i},{j}): {o} vs {s}"
                    );
                }
            }
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn overwrites_output_and_handles_degenerate() {
    let pool = Pool::new(3);
    // k = 0: output must be zeroed.
    let pw = PackedWeight::new(&[], 5, 0);
    let mut out = vec![7.0f32; 2 * 5];
    matmul_t(&[], 2, 0, &pw, &mut out, &pool);
    assert!(out.iter().all(|&v| v == 0.0));
    // m = 0 and n = 0 are no-ops.
    let pw = PackedWeight::new(&[1.0; 6], 2, 3);
    matmul_t(&[], 0, 3, &pw, &mut [], &pool);
    let pw0 = PackedWeight::new(&[], 0, 3);
    matmul_t(&[1.0; 6], 2, 3, &pw0, &mut [], &pool);
    // Repeated calls overwrite (no accumulation into stale output).
    let a = data(20 * 40, 5);
    let w = data(33 * 40, 6);
    let pw = PackedWeight::new(&w, 33, 40);
    let mut o1 = vec![123.0f32; 20 * 33];
    matmul_t(&a, 20, 40, &pw, &mut o1, &pool);
    let mut o2 = o1.clone();
    matmul_t(&a, 20, 40, &pw, &mut o2, &pool);
    assert_eq!(o1, o2);
}

#[test]
fn parallel_packing_and_parts_match() {
    let pool = Pool::new(4);
    let k = 70;
    let (w1, w2, w3) = (data(40 * k, 1), data(33 * k, 2), data(k, 3));
    let all: Vec<f32> = [w1.clone(), w2.clone(), w3.clone()].concat();
    let p_seq = PackedWeight::new(&all, 74, k);
    let p_par = PackedWeight::new_parallel(&all, 74, k, &pool);
    let p_parts = PackedWeight::from_parts(&[&w1, &w2, &w3], k);
    assert_eq!(p_parts.n(), 74);
    let a = data(9 * k, 4);
    let mut o = [vec![0.0; 9 * 74], vec![0.0; 9 * 74], vec![0.0; 9 * 74]];
    matmul_t(&a, 9, k, &p_seq, &mut o[0], &pool);
    matmul_t(&a, 9, k, &p_par, &mut o[1], &pool);
    matmul_t(&a, 9, k, &p_parts, &mut o[2], &pool);
    assert_eq!(o[0], o[1]);
    assert_eq!(o[0], o[2]);
}

#[test]
fn deterministic_across_thread_counts() {
    // Each output element is computed by exactly one tile with a fixed order,
    // so results must be bitwise identical for any thread count.
    let a = data(77 * 300, 8);
    let w = data(150 * 300, 9);
    let pw = PackedWeight::new(&w, 150, 300);
    for isa in Isa::supported() {
        let mut first: Option<Vec<f32>> = None;
        for t in 1..=4 {
            let pool = Pool::new(t);
            let mut out = vec![0.0; 77 * 150];
            matmul_t_isa(&a, 77, 300, &pw, &mut out, &pool, isa);
            match &first {
                None => first = Some(out),
                Some(f) => assert_eq!(f, &out, "{isa:?} threads={t}"),
            }
        }
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[test]
fn acc_epilogue_matches_reference() {
    let pools: Vec<Pool> = [1usize, 3, 4].into_iter().map(Pool::new).collect();
    for &(m, n, k) in SHAPES.iter().chain(&[(128usize, 1024usize, 2816usize)]) {
        let a = data(m * k, (m * 31 + n * 7 + k) as u64);
        let w = data(n * k, (n * 5 + k * 13 + 3) as u64);
        let base = data(m * n, 77);
        let (r, mag) = reference(&a, &w, m, n, k);
        let pw = PackedWeight::new(&w, n, k);
        let want: Vec<f64> = r.iter().zip(&base).map(|(&x, &b)| x + b as f64).collect();
        let mag2: Vec<f64> = mag
            .iter()
            .zip(&base)
            .map(|(&g, &b)| g + b.abs() as f64)
            .collect();
        for isa in Isa::supported() {
            for pool in &pools {
                let mut out = base.clone();
                matmul_t_acc_isa(&a, m, k, &pw, &mut out, pool, isa);
                check(
                    &out,
                    &want,
                    &mag2,
                    k + 1,
                    &format!(
                        "acc m={m} n={n} k={k} isa={isa:?} threads={}",
                        pool.threads()
                    ),
                );
            }
        }
        let mut out = base.clone();
        matmul_t_acc(&a, m, k, &pw, &mut out, &pools[2]);
        check(
            &out,
            &want,
            &mag2,
            k + 1,
            &format!("acc default m={m} n={n} k={k}"),
        );
    }
    // k = 0 leaves the output untouched.
    let pw = PackedWeight::new(&[], 4, 0);
    let mut out = vec![3.0f32; 8];
    matmul_t_acc(&[], 2, 0, &pw, &mut out, &pools[0]);
    assert!(out.iter().all(|&v| v == 3.0));
}

#[test]
fn swiglu_epilogue_matches_reference() {
    let pools: Vec<Pool> = [1usize, 2, 4].into_iter().map(Pool::new).collect();
    // (m, i, k): i multiple of 32 takes the fused path, others the fallback.
    for &(m, i, k) in &[
        (1usize, 64usize, 100usize),
        (1, 40, 33),
        (3, 96, 257),
        (8, 32, 64),
        (9, 64, 1024),
        (13, 40, 70),
        (25, 96, 300),
        (40, 64, 2100),
        (128, 128, 1024),
        (128, 2816, 64),
        (1, 2816, 1024),
    ] {
        let n = 2 * i;
        let a = data(m * k, (m * 3 + i + k * 11) as u64);
        let wg = data(i * k, (i * 7 + k) as u64);
        let wu = data(i * k, (i * 9 + k + 1) as u64);
        let wall: Vec<f32> = [wg.clone(), wu.clone()].concat();
        let (r, mag) = reference(&a, &wall, m, n, k);
        let pw = PackedWeight::from_parts(&[&wg, &wu], k);
        let pw2 = PackedWeight::new(&wall, n, k);
        let eps = f32::EPSILON as f64;
        let check_sw = |out: &[f32], what: &str| {
            for row in 0..m {
                for j in 0..i {
                    let (g, u) = (r[row * n + j], r[row * n + i + j]);
                    let tg = 4.0 * eps * (k as f64).sqrt() * mag[row * n + j];
                    let tu = 4.0 * eps * (k as f64).sqrt() * mag[row * n + i + j];
                    let want = silu(g) * u;
                    let tol = 1.1 * u.abs() * tg + (g.abs() + tg) * tu + 1e-5 * want.abs() + 1e-30;
                    let o = out[row * i + j] as f64;
                    assert!(
                        (o - want).abs() <= tol,
                        "{what}: ({row},{j}): got {o}, want {want}, tol {tol:e}"
                    );
                }
            }
        };
        for isa in Isa::supported() {
            for pool in &pools {
                let mut out = vec![f32::NAN; m * i];
                matmul_t_swiglu_isa(&a, m, k, &pw, &mut out, pool, isa);
                check_sw(
                    &out,
                    &format!(
                        "swiglu m={m} i={i} k={k} isa={isa:?} threads={}",
                        pool.threads()
                    ),
                );
            }
        }
        let mut o1 = vec![f32::NAN; m * i];
        matmul_t_swiglu(&a, m, k, &pw, &mut o1, &pools[2]);
        check_sw(&o1, &format!("swiglu default m={m} i={i} k={k}"));
        let mut o2 = vec![f32::NAN; m * i];
        matmul_t_swiglu(&a, m, k, &pw2, &mut o2, &pools[1]);
        assert_eq!(o1, o2, "from_parts vs new, thread counts");
    }
}

#[test]
#[should_panic(expected = "even n")]
fn swiglu_rejects_odd_n() {
    let pw = PackedWeight::new(&[0.0; 6], 3, 2);
    let mut out = vec![0.0; 1];
    matmul_t_swiglu(&[0.0; 2], 1, 2, &pw, &mut out, &Pool::new(1));
}

#[test]
fn epilogues_deterministic_across_thread_counts() {
    // One `k` slice, several slices (k > 1024), and a row count
    // that does not split into equal tiles.
    for (m, i, k) in [(50, 96, 1024), (128, 64, 2816), (17, 32, 2100)] {
        let a = data(m * k, 21);
        let w = data(2 * i * k, 22);
        let pw = PackedWeight::new(&w, 2 * i, k);
        let base = data(m * 2 * i, 23);
        for isa in Isa::supported() {
            let mut first: Option<(Vec<f32>, Vec<f32>)> = None;
            for t in 1..=4 {
                let pool = Pool::new(t);
                let mut sw = vec![0.0; m * i];
                matmul_t_swiglu_isa(&a, m, k, &pw, &mut sw, &pool, isa);
                let mut acc = base.clone();
                matmul_t_acc_isa(&a, m, k, &pw, &mut acc, &pool, isa);
                match &first {
                    None => first = Some((sw, acc)),
                    Some(f) => {
                        assert_eq!(f.0, sw, "swiglu {isa:?} threads={t}");
                        assert_eq!(f.1, acc, "acc {isa:?} threads={t}");
                    }
                }
            }
        }
    }
}

#[test]
fn round1_kernels_match_reference() {
    let pool = Pool::new(4);
    for &(m, n, k) in &[(128usize, 96usize, 1024usize), (20, 70, 600), (1, 64, 300)] {
        let a = data(m * k, 31);
        let w = data(n * k, 32);
        let (r, mag) = reference(&a, &w, m, n, k);
        let pw = PackedWeight::new(&w, n, k);
        for isa in Isa::supported() {
            let mut out = vec![f32::NAN; m * n];
            matmul_t_round1(&a, m, k, &pw, &mut out, &pool, isa);
            check(
                &out,
                &r,
                &mag,
                k,
                &format!("round1 m={m} n={n} k={k} {isa:?}"),
            );
        }
    }
}

#[test]
fn pool_parallel_for_covers_each_index_once() {
    for t in 1..=5 {
        let pool = Pool::new(t);
        assert_eq!(pool.threads(), t);
        for n in [0usize, 1, 2, 3, 4, 5, 17, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for(n, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "t={t} n={n}"
            );
            for chunk in [1usize, 3, 64] {
                let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.parallel_for_chunks(n, chunk, |r| {
                    assert!(r.len() <= chunk && !r.is_empty());
                    for i in r {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            }
        }
        let seen: Vec<AtomicUsize> = (0..t).map(|_| AtomicUsize::new(0)).collect();
        pool.broadcast(|tid| {
            seen[tid].fetch_add(1, Ordering::Relaxed);
        });
        assert!(seen.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }
}

#[test]
fn pool_many_dispatches_nested_and_parked() {
    let pool = Pool::new(4);
    let total = AtomicUsize::new(0);
    for _ in 0..20_000 {
        pool.parallel_for(4, |_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
    }
    assert_eq!(total.load(Ordering::Relaxed), 80_000);
    // Nested calls run serially instead of deadlocking.
    let total = AtomicUsize::new(0);
    pool.parallel_for(8, |_| {
        pool.parallel_for(8, |_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(total.load(Ordering::Relaxed), 64);
    // Workers park after the spin window and are woken correctly.
    let pool = Pool::with_spin(4, std::time::Duration::ZERO);
    let total = AtomicUsize::new(0);
    for i in 0..300 {
        if i % 50 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        pool.parallel_for(16, |_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
    }
    assert_eq!(total.load(Ordering::Relaxed), 300 * 16);
}

#[test]
fn pool_broadcast_exactly_once_with_parked_or_late_workers() {
    // Parked workers are often late; the caller then runs their shares. Every
    // share must still run exactly once, and shares must see distinct `t`.
    let pool = Pool::with_spin(4, std::time::Duration::ZERO);
    for round in 0..2000 {
        if round % 100 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let seen: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        pool.broadcast(|t| {
            if t == round % 4 {
                std::thread::yield_now();
            }
            seen[t].fetch_add(1, Ordering::Relaxed);
        });
        assert!(
            seen.iter().all(|h| h.load(Ordering::Relaxed) == 1),
            "round {round}"
        );
    }
}

#[test]
fn pool_concurrent_dispatchers() {
    let pool = Pool::new(4);
    let total = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| {
                for _ in 0..2000 {
                    pool.parallel_for(10, |_| {
                        total.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        }
    });
    assert_eq!(total.load(Ordering::Relaxed), 3 * 2000 * 10);
}

#[test]
fn pool_propagates_panics_and_survives() {
    let pool = Pool::new(4);
    for bad in [0usize, 5] {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(16, |i| {
                if i == bad {
                    panic!("boom");
                }
            });
        }));
        assert!(r.is_err());
    }
    let total = AtomicUsize::new(0);
    pool.parallel_for(100, |_| {
        total.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(total.load(Ordering::Relaxed), 100);
}

#[test]
fn pool_gang_runs_all_shares_together_with_barriers() {
    // Parked workers (spin 0) must be woken and joined, never skipped.
    for spin in [
        std::time::Duration::ZERO,
        std::time::Duration::from_micros(300),
    ] {
        for threads in 1..=4 {
            let pool = Pool::with_spin(threads, spin);
            for round in 0..300 {
                if round % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let slots: Vec<AtomicUsize> = (0..threads).map(|_| AtomicUsize::new(0)).collect();
                let sizes = AtomicUsize::new(0);
                pool.gang(|t, team| {
                    assert_eq!(team.size(), threads);
                    sizes.fetch_add(1, Ordering::Relaxed);
                    for phase in 1..=5 {
                        slots[t].store(phase * 10 + t, Ordering::Relaxed);
                        team.barrier();
                        // Every share's write of this phase is visible.
                        for (u, s) in slots.iter().enumerate() {
                            assert_eq!(s.load(Ordering::Relaxed), phase * 10 + u);
                        }
                        team.barrier();
                    }
                });
                assert_eq!(sizes.load(Ordering::Relaxed), threads, "round {round}");
            }
        }
    }
}

#[test]
fn pool_gang_nested_is_serial_and_panics_propagate() {
    let pool = Pool::new(4);
    let inner = Pool::new(3);
    let calls = AtomicUsize::new(0);
    pool.gang(|_, _| {
        inner.gang(|t, team| {
            assert_eq!((t, team.size()), (0, 1));
            team.barrier();
            calls.fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    for bad in 0..4 {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.gang(|t, team| {
                team.barrier();
                if t == bad {
                    panic!("boom");
                }
                // The other shares unwind out of this barrier.
                team.barrier();
            });
        }));
        assert!(r.is_err(), "share {bad} panicked");
    }
    let total = AtomicUsize::new(0);
    pool.gang(|_, team| {
        team.barrier_while(|| false);
        total.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(total.load(Ordering::Relaxed), 4);
}
