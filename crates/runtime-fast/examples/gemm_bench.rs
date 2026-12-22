// SPDX-License-Identifier: GPL-2.0-only
//! Kernel microbenchmarks for `runtime-fast` (threads = 4 unless overridden):
//!
//! ```text
//! cargo run -p runtime-fast --release --example gemm_bench [-- --threads N --isa avx512|avx2|scalar --quick]
//! cargo run -p runtime-fast --release --example gemm_bench -- --ab [--rounds R]
//! cargo run -p runtime-fast --release --example gemm_bench -- --amx [--rounds R]
//! ```
//!
//! `--amx`: the opt-in split-BF16 AMX path (3, 4 and 6 products) against the
//! F32 AVX-512 path on the prefill shapes (m = 128, cold weights, the
//! decoder's epilogue for each shape), interleaved with rotating order;
//! medians and quartiles of the per-round ratios, the relative L2 distance to
//! the F32 result, and the time of an F32 call right after an AMX call
//! relative to one right after an F32 call.
//!
//! `--ab`: interleaved same-window A/B of the round-1 kernels
//! (`matmul_t_round1`) against the current ones on the decoder's prefill
//! shapes (m = 128, cold weights) and decode GEMV shapes (m = 1, cold), plus
//! the fused SwiGLU and residual-add epilogues against their unfused
//! equivalents. Calls alternate old/new; medians and p25..p75 are reported.
//!
//! `--model-seq [--rounds R]`: the decoder's prefill GEMM sequence for model
//! `m` (7 layers, m = 128): RMSNorm (pool rows) -> fused QKV -> attention
//! stand-in (per-head pool tasks reading Q/V, writing the attention output and
//! a 1 MiB K/V block) -> o_proj + residual -> RMSNorm -> fused gate/up SwiGLU
//! -> down + residual, with each layer's own (cold) weights and the real
//! activation buffers between calls. Each round runs the sequence once, then
//! every GEMM shape "isolated" (7 back-to-back calls of the same shape over the
//! 7 layers' weights, same input buffer). Prints per-call medians [p25..p75]
//! for both and their ratio. With `--glue-off`, the non-GEMM steps are skipped.
//!
//! `--scaling` / `--hotcold [--rounds R]`: per prefill shape, interleaved
//! 1-thread vs N-thread calls (cold weights), or N-thread calls on the same
//! weight (hot, L2/L3 resident) vs rotating weights (cold, from DRAM).
//!
//! `--dispatch [--rounds R]`: per-thread start delay of back-to-back
//! `Pool::broadcast` jobs of 0, 50 and 500 us of compute.
//!
//! Prints pool dispatch latency, a rough peak read bandwidth (parallel sum of a
//! 512 MiB buffer), GFLOP/s for the prefill shapes (m = 128), GB/s for the
//! decode GEMV shapes (m = 1, hot = same weight repeated, cold = a rotating
//! set larger than the caches), and a whole-model decode GEMV emulation (the
//! weights of the `m` benchmark model, ~470 MB per token).
use runtime_fast::amx::{self, Products};
use runtime_fast::gemm::{
    matmul_t_acc_isa, matmul_t_isa, matmul_t_round1, matmul_t_swiglu_isa, Isa, PackedWeight,
};
use runtime_fast::Pool;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn data(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

/// Median seconds of the runs of `f` that fit in `budget` (at least 3, after
/// one warmup). With `RGR_BENCH_MIN=1`, the minimum instead (best case, useful
/// to judge kernel efficiency on a machine shared with other jobs).
fn time<F: FnMut()>(mut f: F, budget: Duration) -> f64 {
    f();
    let mut v = Vec::new();
    let start = Instant::now();
    while v.len() < 3 || (start.elapsed() < budget && v.len() < 200) {
        let t = Instant::now();
        f();
        v.push(t.elapsed().as_secs_f64());
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if std::env::var("RGR_BENCH_MIN").is_ok_and(|s| s == "1") {
        v[0]
    } else {
        v[v.len() / 2]
    }
}

#[cfg(target_arch = "x86_64")]
fn sum_slice(x: &[f32]) -> f32 {
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: feature checked above.
        unsafe { sum_avx512(x) }
    } else {
        sum_portable(x)
    }
}
#[cfg(not(target_arch = "x86_64"))]
fn sum_slice(x: &[f32]) -> f32 {
    sum_portable(x)
}

fn sum_portable(x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 32];
    let mut it = x.chunks_exact(32);
    for c in &mut it {
        for j in 0..32 {
            acc[j] += c[j];
        }
    }
    acc.iter().sum::<f32>() + it.remainder().iter().sum::<f32>()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn sum_avx512(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_ps(); 8];
    let mut it = x.chunks_exact(128);
    for c in &mut it {
        // Same 2 KiB-ahead software prefetch as the GEMV kernel (the hint
        // never faults, even past the end).
        let ahead = c.as_ptr().wrapping_add(512) as *const i8;
        _mm_prefetch::<_MM_HINT_T0>(ahead);
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(64));
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(128));
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(192));
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(256));
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(320));
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(384));
        _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(448));
        for (u, a) in acc.iter_mut().enumerate() {
            // SAFETY: `c` has 128 floats; lane block `u` is in bounds.
            *a = _mm512_add_ps(*a, unsafe { _mm512_loadu_ps(c.as_ptr().add(16 * u)) });
        }
    }
    let mut v = acc[0];
    for a in &acc[1..] {
        v = _mm512_add_ps(v, *a);
    }
    _mm512_reduce_add_ps(v) + it.remainder().iter().sum::<f32>()
}

/// (median, p25, p75) of `v` (sorted in place).
fn quart(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| v[((v.len() - 1) as f64 * f).round() as usize];
    (q(0.5), q(0.25), q(0.75))
}

/// Interleaved A/B: runs `fa` and `fb` alternately (`rounds` pairs, after a
/// warmup) and returns their per-call seconds.
fn ab<A: FnMut(), B: FnMut()>(mut fa: A, mut fb: B, rounds: usize) -> (Vec<f64>, Vec<f64>) {
    fa();
    fb();
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for r in 0..rounds {
        // Alternate which goes first, so neither always follows the other.
        let mut one = |first: bool, ta: &mut Vec<f64>, tb: &mut Vec<f64>| {
            let t = Instant::now();
            if first {
                fa();
                ta.push(t.elapsed().as_secs_f64());
            } else {
                fb();
                tb.push(t.elapsed().as_secs_f64());
            }
        };
        one(r % 2 == 0, &mut ta, &mut tb);
        one(r % 2 == 1, &mut ta, &mut tb);
    }
    (ta, tb)
}

fn run_ab(pool: &Pool, rounds: usize) {
    let isa = Isa::Avx512;
    if !isa.is_supported() {
        println!("--ab needs AVX-512");
        return;
    }
    let report = |what: &str, unit: &str, work: f64, ta: &mut [f64], tb: &mut [f64]| {
        let (ma, la, ha) = quart(ta);
        let (mb, lb, hb) = quart(tb);
        println!(
            "{what}: old {:6.1} {unit} [{:6.1}..{:6.1}]  new {:6.1} {unit} [{:6.1}..{:6.1}]  speedup {:.2}x",
            work / ma,
            work / ha,
            work / la,
            work / mb,
            work / hb,
            work / lb,
            ma / mb
        );
    };
    println!("interleaved A/B, {rounds} pairs per line, median [p25..p75]");
    for &(m, n, k) in &[
        (128usize, 3072usize, 1024usize),
        (128, 1024, 1024),
        (128, 5632, 1024),
        (128, 1024, 2816),
    ] {
        let a = data(m * k, 1);
        let copies = (600usize << 20).div_ceil(n * k * 4);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new(&data(n * k, 2 + c as u32), n, k))
            .collect();
        let mut out = vec![0.0; m * n];
        let (mut i, mut j) = (0, 0);
        let out_p = std::cell::RefCell::new(&mut out);
        let (mut ta, mut tb) = ab(
            || {
                i = (i + 1) % copies;
                matmul_t_round1(&a, m, k, &ws[i], &mut out_p.borrow_mut(), pool, isa)
            },
            || {
                j = (j + 1) % copies;
                matmul_t_isa(&a, m, k, &ws[j], &mut out_p.borrow_mut(), pool, isa)
            },
            rounds,
        );
        let fl = 2.0 * (m * n * k) as f64 / 1e9;
        report(
            &format!("prefill m={m} n={n:<5} k={k:<4} cold"),
            "GFLOP/s",
            fl,
            &mut ta,
            &mut tb,
        );
    }
    for &(n, k) in &[
        (3072usize, 1024usize),
        (1024, 1024),
        (5632, 1024),
        (1024, 2816),
        (16384, 1024),
    ] {
        let bytes = n * k * 4;
        let copies = (600usize << 20).div_ceil(bytes).max(1);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new(&data(n * k, 3 + c as u32), n, k))
            .collect();
        let a = data(k, 4);
        let out = std::cell::RefCell::new(vec![0.0; n]);
        let (mut i, mut j) = (0, 0);
        let (mut ta, mut tb) = ab(
            || {
                i = (i + 1) % copies;
                matmul_t_round1(&a, 1, k, &ws[i], &mut out.borrow_mut(), pool, isa)
            },
            || {
                j = (j + 1) % copies;
                matmul_t_isa(&a, 1, k, &ws[j], &mut out.borrow_mut(), pool, isa)
            },
            rounds * 4,
        );
        report(
            &format!("gemv    m=1   n={n:<5} k={k:<4} cold"),
            "GB/s",
            bytes as f64 / 1e9,
            &mut ta,
            &mut tb,
        );
    }
    // Epilogues: fused vs unfused (both with the current kernels).
    for &m in &[128usize, 1] {
        let (i_dim, k) = (2816usize, 1024usize);
        let n = 2 * i_dim;
        let a = data(m * k, 5);
        let copies = (600usize << 20).div_ceil(n * k * 4);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new(&data(n * k, 50 + c as u32), n, k))
            .collect();
        let tmp = std::cell::RefCell::new(vec![0.0; m * n]);
        let act = std::cell::RefCell::new(vec![0.0; m * i_dim]);
        let (mut x, mut y) = (0, 0);
        let (mut ta, mut tb) = ab(
            || {
                x = (x + 1) % copies;
                let mut t = tmp.borrow_mut();
                matmul_t_isa(&a, m, k, &ws[x], &mut t, pool, isa);
                let mut o = act.borrow_mut();
                for r in 0..m {
                    let row = &t[r * n..(r + 1) * n];
                    runtime_fast::ops::silu_mul(
                        &row[..i_dim],
                        &row[i_dim..],
                        &mut o[r * i_dim..(r + 1) * i_dim],
                    );
                }
            },
            || {
                y = (y + 1) % copies;
                matmul_t_swiglu_isa(&a, m, k, &ws[y], &mut act.borrow_mut(), pool, isa)
            },
            if m == 1 { rounds * 4 } else { rounds },
        );
        let work = if m == 1 {
            (n * k * 4) as f64 / 1e9
        } else {
            2.0 * (m * n * k) as f64 / 1e9
        };
        report(
            &format!("swiglu  m={m:<3} gate/up (unfused=old, fused=new)"),
            if m == 1 { "GB/s" } else { "GFLOP/s" },
            work,
            &mut ta,
            &mut tb,
        );
    }
    for &m in &[128usize, 1] {
        let (n, k) = (1024usize, 2816usize);
        let a = data(m * k, 6);
        let copies = (600usize << 20).div_ceil(n * k * 4);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new(&data(n * k, 80 + c as u32), n, k))
            .collect();
        let res = std::cell::RefCell::new(vec![0.0; m * n]);
        let tmp = std::cell::RefCell::new(vec![0.0; m * n]);
        let (mut x, mut y) = (0, 0);
        let (mut ta, mut tb) = ab(
            || {
                x = (x + 1) % copies;
                let mut t = tmp.borrow_mut();
                matmul_t_isa(&a, m, k, &ws[x], &mut t, pool, isa);
                for (r, v) in res.borrow_mut().iter_mut().zip(t.iter()) {
                    *r += *v;
                }
            },
            || {
                y = (y + 1) % copies;
                matmul_t_acc_isa(&a, m, k, &ws[y], &mut res.borrow_mut(), pool, isa)
            },
            if m == 1 { rounds * 4 } else { rounds },
        );
        let work = if m == 1 {
            (n * k * 4) as f64 / 1e9
        } else {
            2.0 * (m * n * k) as f64 / 1e9
        };
        report(
            &format!("acc     m={m:<3} down (matmul+add=old, fused=new)"),
            if m == 1 { "GB/s" } else { "GFLOP/s" },
            work,
            &mut ta,
            &mut tb,
        );
    }
}

/// One `--model-seq` GEMM kind.
#[derive(Clone, Copy)]
enum Kind {
    Qkv,
    O,
    GateUp,
    Down,
}

fn run_model_seq(pool: &Pool, rounds: usize, glue: bool) {
    let (m, h, f, layers, heads) = (128usize, 1024usize, 2816usize, 7usize, 16usize);
    let dim = h / heads;
    let mut seed = 500;
    let mut mk = |n: usize, k: usize| {
        seed += 1;
        PackedWeight::new_parallel(&data(n * k, seed), n, k, pool)
    };
    // Per layer: qkv [3h, h], o [h, h], gate_up [2f, h], down [h, f].
    let ws: Vec<[PackedWeight; 4]> = (0..layers)
        .map(|_| [mk(3 * h, h), mk(h, h), mk(2 * f, h), mk(h, f)])
        .collect();
    let norm_w: Vec<f32> = data(h, 900).iter().map(|v| 1.0 + 0.1 * v).collect();
    let x0 = data(m * h, 901);
    let mut x = x0.clone();
    let mut xn = vec![0.0f32; m * h];
    let mut qkv = vec![0.0f32; m * 3 * h];
    let mut attn = vec![0.0f32; m * h];
    let mut act = vec![0.0f32; m * f];
    let mut kv = vec![0.0f32; layers * 2 * m * h];
    let kinds = [Kind::Qkv, Kind::O, Kind::GateUp, Kind::Down];
    let names = [
        "qkv  128x3072x1024",
        "o    128x1024x1024",
        "gu   128x5632x1024",
        "down 128x1024x2816",
    ];
    let flops = |kd: Kind| {
        2.0 * (m as f64)
            * match kd {
                Kind::Qkv => (3 * h * h) as f64,
                Kind::O => (h * h) as f64,
                Kind::GateUp => (2 * f * h) as f64,
                Kind::Down => (h * f) as f64,
            }
    };
    #[derive(Clone, Copy)]
    struct P(*mut f32);
    // SAFETY: every task writes disjoint elements through the pointer.
    unsafe impl Send for P {}
    unsafe impl Sync for P {}
    // Seq per-call times per kind, isolated per-call times per kind, and
    // whole-sequence wall times.
    let mut seq_t: Vec<Vec<f64>> = vec![Vec::new(); 4];
    let mut iso_t: Vec<Vec<f64>> = vec![Vec::new(); 4];
    let mut wall: Vec<f64> = Vec::new();
    let mut gemm_sum: Vec<f64> = Vec::new();
    let norm = |src: &[f32], dst: &mut [f32]| {
        let d = P(dst.as_mut_ptr());
        let d = &d;
        pool.parallel_for_chunks(m, m.div_ceil(2 * pool.threads()), |r| {
            for t in r {
                // SAFETY: row `t` of `dst` is written by this task only.
                let o = unsafe { std::slice::from_raw_parts_mut(d.0.add(t * h), h) };
                runtime_fast::ops::rmsnorm(&src[t * h..(t + 1) * h], &norm_w, 1e-5, o);
            }
        });
    };
    let run_gemm = |kd: Kind,
                    l: usize,
                    x: &mut [f32],
                    xn: &[f32],
                    qkv: &mut [f32],
                    attn: &[f32],
                    act: &mut [f32]| {
        let w = &ws[l];
        let t = Instant::now();
        match kd {
            Kind::Qkv => matmul_t_isa(xn, m, h, &w[0], qkv, pool, Isa::active()),
            Kind::O => matmul_t_acc_isa(attn, m, h, &w[1], x, pool, Isa::active()),
            Kind::GateUp => matmul_t_swiglu_isa(xn, m, h, &w[2], act, pool, Isa::active()),
            Kind::Down => matmul_t_acc_isa(act, m, f, &w[3], x, pool, Isa::active()),
        }
        t.elapsed().as_secs_f64()
    };
    for round in 0..rounds + 1 {
        // Sequence.
        x.copy_from_slice(&x0);
        let t_all = Instant::now();
        let mut gs = 0.0;
        let mut times = [[0.0f64; 4]; 7];
        for (l, tl) in times.iter_mut().enumerate() {
            if glue {
                norm(&x, &mut xn);
            }
            tl[0] = run_gemm(Kind::Qkv, l, &mut x, &xn, &mut qkv, &attn, &mut act);
            if glue {
                // Attention stand-in: per head, read q and v, write the
                // head's output columns and its K/V block.
                let (ap, kp) = (
                    P(attn.as_mut_ptr()),
                    P(kv.as_mut_ptr().wrapping_add(l * 2 * m * h)),
                );
                let (ap, kp, q) = (&ap, &kp, &qkv);
                pool.parallel_for(heads, |hd| {
                    for t in 0..m {
                        let row = &q[t * 3 * h..(t + 1) * 3 * h];
                        for d in 0..dim {
                            let c = hd * dim + d;
                            // SAFETY: head `hd` owns these columns / blocks.
                            unsafe {
                                *ap.0.add(t * h + c) = 0.5 * (row[c] + row[2 * h + c]);
                                *kp.0.add(hd * m * 2 * dim + t * 2 * dim + d) = row[h + c];
                                *kp.0.add(hd * m * 2 * dim + t * 2 * dim + dim + d) =
                                    row[2 * h + c];
                            }
                        }
                    }
                });
            }
            tl[1] = run_gemm(Kind::O, l, &mut x, &xn, &mut qkv, &attn, &mut act);
            if glue {
                norm(&x, &mut xn);
            }
            tl[2] = run_gemm(Kind::GateUp, l, &mut x, &xn, &mut qkv, &attn, &mut act);
            tl[3] = run_gemm(Kind::Down, l, &mut x, &xn, &mut qkv, &attn, &mut act);
            gs += tl.iter().sum::<f64>();
        }
        let w_all = t_all.elapsed().as_secs_f64();
        // Isolated: 7 back-to-back calls per kind over the 7 layers' weights.
        let mut iso = [[0.0f64; 4]; 7];
        for (ki, &kd) in kinds.iter().enumerate() {
            for (l, it) in iso.iter_mut().enumerate() {
                it[ki] = run_gemm(kd, l, &mut x, &xn, &mut qkv, &attn, &mut act);
            }
            if matches!(kd, Kind::O | Kind::Down) {
                x.copy_from_slice(&x0);
            }
        }
        black_box(&x);
        if round == 0 {
            continue; // warmup
        }
        wall.push(w_all);
        gemm_sum.push(gs);
        for l in 0..layers {
            for ki in 0..4 {
                seq_t[ki].push(times[l][ki]);
                iso_t[ki].push(iso[l][ki]);
            }
        }
    }
    println!(
        "model-seq: {rounds} rounds x {layers} layers, m={m}, glue {}, per-call median [p25..p75]",
        if glue { "on" } else { "off" }
    );
    let (mut seq_tot, mut iso_tot) = (0.0, 0.0);
    for (ki, &kd) in kinds.iter().enumerate() {
        let fl = flops(kd) / 1e9;
        let (ms, ls, hs) = quart(&mut seq_t[ki]);
        let (mi, li, hi) = quart(&mut iso_t[ki]);
        seq_tot += ms * 7.0;
        iso_tot += mi * 7.0;
        println!(
            "  {}: seq {:6.1} us {:5.0} GF/s [{:5.0}..{:5.0}]   iso {:6.1} us {:5.0} GF/s [{:5.0}..{:5.0}]   seq/iso time {:.3}",
            names[ki],
            ms * 1e6,
            fl / ms,
            fl / hs,
            fl / ls,
            mi * 1e6,
            fl / mi,
            fl / hi,
            fl / li,
            ms / mi
        );
    }
    let total_fl: f64 = kinds.iter().map(|&k| flops(k)).sum::<f64>() * 7.0 / 1e9;
    let (mw, lw, hw) = quart(&mut wall);
    let (mg, _, _) = quart(&mut gemm_sum);
    println!(
        "  sum of per-kind medians x7: seq {:.2} ms ({:.0} GF/s), iso {:.2} ms ({:.0} GF/s); seq GEMM time per round (median) {:.2} ms",
        seq_tot * 1e3,
        total_fl / seq_tot,
        iso_tot * 1e3,
        total_fl / iso_tot,
        mg * 1e3
    );
    println!(
        "  whole sequence wall (GEMM + glue): {:.2} ms [{:.2}..{:.2}] = {:.0} tok/s-equivalent",
        mw * 1e3,
        lw * 1e3,
        hw * 1e3,
        m as f64 / mw
    );
}

/// `--scaling`: per prefill shape, interleaves calls on a 1-thread pool and
/// on a `threads` pool (cold weights) and prints per-core efficiency.
fn run_scaling(threads: usize, rounds: usize, hotcold: bool) {
    let pn = Pool::new(threads);
    let p1o = (!hotcold).then(|| Pool::new(1));
    let p1 = p1o.as_ref().unwrap_or(&pn);
    for &(m, n, k) in &[
        (128usize, 3072usize, 1024usize),
        (128, 1024, 1024),
        (128, 5632, 1024),
        (128, 1024, 2816),
    ] {
        let a = data(m * k, 1);
        let copies = (600usize << 20).div_ceil(n * k * 4);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new_parallel(&data(n * k, 2 + c as u32), n, k, &pn))
            .collect();
        let out = std::cell::RefCell::new(vec![0.0; m * n]);
        let (mut i, mut j) = (0, 0);
        let isa = Isa::active();
        let (mut t1, mut tn) = ab(
            || {
                if !hotcold {
                    i = (i + 1) % copies;
                }
                matmul_t_isa(&a, m, k, &ws[i], &mut out.borrow_mut(), p1, isa)
            },
            || {
                j = (j + 1) % copies;
                matmul_t_isa(&a, m, k, &ws[j], &mut out.borrow_mut(), &pn, isa)
            },
            rounds,
        );
        let fl = 2.0 * (m * n * k) as f64 / 1e9;
        let (m1, _, _) = quart(&mut t1);
        let (mn, ln, hn) = quart(&mut tn);
        if hotcold {
            println!(
                "m={m} n={n:<5} k={k:<4}: {threads} threads hot {:6.1} GF/s   cold {:6.1} GF/s [{:5.1}..{:5.1}]   cold/hot time {:.3}",
                fl / m1, fl / mn, fl / hn, fl / ln, mn / m1
            );
        } else {
            println!(
                "m={m} n={n:<5} k={k:<4}: 1 thread {:6.1} GF/s   {threads} threads {:6.1} GF/s [{:5.1}..{:5.1}]   scaling {:.2} / {threads}",
                fl / m1, fl / mn, fl / hn, fl / ln, m1 / mn
            );
        }
    }
}

/// `--dispatch [--rounds R]`: per-thread start delay of `broadcast` jobs
/// that each burn ~`work_us` of compute, back to back (like GEMM calls).
fn run_dispatch(threads: usize, rounds: usize) {
    let pool = Pool::new(threads);
    for &work_us in &[0u64, 50, 500] {
        let mut starts: Vec<Vec<f64>> = vec![Vec::new(); threads];
        let mut totals = Vec::new();
        for _ in 0..rounds {
            let st: Vec<std::sync::atomic::AtomicU64> = (0..threads)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect();
            let t0 = Instant::now();
            pool.broadcast(|t| {
                st[t].store(
                    t0.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                let end = Duration::from_micros(work_us);
                let s = Instant::now();
                let mut x = 1.0f32;
                while s.elapsed() < end {
                    for _ in 0..100 {
                        x = black_box(x * 1.000001 + 0.5);
                    }
                }
                black_box(x);
            });
            totals.push(t0.elapsed().as_secs_f64());
            for t in 0..threads {
                starts[t].push(st[t].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3);
            }
        }
        let mut line = format!(
            "work {work_us:4} us: call median {:.1} us; start median [p75] per thread:",
            quart(&mut totals).0 * 1e6
        );
        for s in starts.iter_mut() {
            let (m, _, h) = quart(s);
            line += &format!(" {m:.1} [{h:.1}]");
        }
        println!("{line}");
    }
}

/// `--amx [--rounds R]`: F32 GEMM vs the AMX split-BF16 variants on the
/// decoder's prefill shapes, interleaved, cold weights.
fn run_amx(pool: &Pool, rounds: usize) {
    if !amx::is_supported() {
        println!("--amx needs AMX-BF16 and AVX-512");
        return;
    }
    let isa = Isa::Avx512;
    println!("interleaved, {rounds} rounds, median [p25..p75]; ratio = F32 time / AMX time");
    for &(m, n, k, epi) in &[
        (128usize, 3072usize, 1024usize, "store"),
        (128, 1024, 1024, "acc"),
        (128, 5632, 1024, "swiglu"),
        (128, 1024, 2816, "acc"),
    ] {
        let a = data(m * k, 1);
        // Four variants of each weight; ~600 MB of F32 weights in total.
        let copies = (600usize << 20).div_ceil(4 * n * k * 4).max(2);
        let variants = [
            None,
            Some(Products::Three),
            Some(Products::Four),
            Some(Products::Six),
        ];
        let ws: Vec<Vec<PackedWeight>> = variants
            .iter()
            .map(|p| {
                (0..copies)
                    .map(|c| {
                        let mut w = PackedWeight::new(&data(n * k, 2 + c as u32), n, k);
                        if let Some(p) = p {
                            // `Six` stays on the F32 path for k > 1024.
                            assert!(w.enable_amx(*p, pool) || *p == Products::Six);
                        }
                        w
                    })
                    .collect()
            })
            .collect();
        let n_out = if epi == "swiglu" { n / 2 } else { n };
        let call = |w: &PackedWeight, out: &mut [f32]| {
            let t = Instant::now();
            match epi {
                "store" => matmul_t_isa(&a, m, k, w, out, pool, isa),
                "acc" => matmul_t_acc_isa(&a, m, k, w, out, pool, isa),
                _ => matmul_t_swiglu_isa(&a, m, k, w, out, pool, isa),
            }
            t.elapsed().as_secs_f64()
        };
        let run = |v: usize| {
            let mut out = vec![0.0f32; m * n_out];
            call(&ws[v][0], &mut out);
            out
        };
        let base = run(0);
        let dist = |v: usize| {
            let (mut e, mut s) = (0.0f64, 0.0f64);
            for (x, y) in run(v).iter().zip(&base) {
                e += (*x as f64 - *y as f64).powi(2);
                s += (*y as f64).powi(2);
            }
            (e / s).sqrt()
        };
        let mut out = vec![0.0f32; m * n_out];
        let mut secs = vec![Vec::new(); 4];
        let mut after = Vec::new();
        for r in 0..rounds + 1 {
            let i = r % copies;
            let mut t = [0.0; 4];
            for d in 0..4 {
                let v = (r + d) % 4;
                t[v] = call(&ws[v][i], &mut out);
            }
            // F32 after AMX, against F32 after F32 (order alternates).
            let next = (i + 1) % copies;
            let mut pair = [0.0; 2];
            for x in [r % 2, 1 - r % 2] {
                call(&ws[x][i], &mut out);
                pair[x] = call(&ws[0][next], &mut out);
            }
            if r > 0 {
                (0..4).for_each(|v| secs[v].push(t[v]));
                after.push(pair[1] / pair[0]);
            }
        }
        let fl = 2.0 * (m * n * k) as f64 / 1e9;
        let (f, _, _) = quart(&mut secs[0].clone());
        println!("m={m} n={n} k={k} {epi}: F32 {:.0} GFLOP/s", fl / f);
        for v in 1..4 {
            let mut ratio: Vec<f64> = secs[0].iter().zip(&secs[v]).map(|(f, x)| f / x).collect();
            let (rm, rl, rh) = quart(&mut ratio);
            let (x, _, _) = quart(&mut secs[v].clone());
            println!(
                "  {:?}: {:.0} GFLOP/s  ratio {rm:.2} [{rl:.2}..{rh:.2}]  rel. L2 distance {:.1e}",
                variants[v].unwrap(),
                fl / x,
                dist(v)
            );
        }
        let (am, al, ah) = quart(&mut after);
        println!("  F32 call time after AMX / after F32: {am:.3} [{al:.3}..{ah:.3}]");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let threads: usize = arg("--threads").and_then(|s| s.parse().ok()).unwrap_or(4);
    let quick = args.iter().any(|a| a == "--quick");
    let isa = match arg("--isa").as_deref() {
        Some("scalar") => Isa::Scalar,
        Some("avx2") => Isa::Avx2,
        Some("avx512") => Isa::Avx512,
        _ => Isa::best(),
    };
    assert!(isa.is_supported(), "{isa:?} unsupported here");
    if args.iter().any(|a| a == "--dispatch") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(200);
        run_dispatch(threads, rounds);
        return;
    }
    if args.iter().any(|a| a == "--scaling") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(20);
        run_scaling(threads, rounds, false);
        return;
    }
    if args.iter().any(|a| a == "--hotcold") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(20);
        run_scaling(threads, rounds, true);
        return;
    }
    if args.iter().any(|a| a == "--model-seq") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(20);
        let glue = !args.iter().any(|a| a == "--glue-off");
        run_model_seq(&Pool::new(threads), rounds, glue);
        return;
    }
    if args.iter().any(|a| a == "--ab") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(40);
        run_ab(&Pool::new(threads), rounds);
        return;
    }
    if args.iter().any(|a| a == "--amx") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(40);
        run_amx(&Pool::new(threads), rounds);
        return;
    }
    let budget = Duration::from_millis(if quick { 300 } else { 1500 });
    let pool = Pool::new(threads);
    println!(
        "runtime-fast gemm_bench: threads={threads} isa={isa:?} (supported {:?})",
        Isa::supported()
    );
    println!("NOTE: preliminary numbers; the machine is shared with other jobs.\n");

    // Pool dispatch latency.
    let iters = 20_000;
    let t = Instant::now();
    for _ in 0..iters {
        pool.parallel_for(threads, |i| {
            black_box(i);
        });
    }
    println!(
        "pool dispatch (parallel_for(threads), hot): {:.2} us/call",
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    );
    let mut lat = Vec::new();
    let parked = Pool::with_spin(threads, Duration::ZERO);
    for _ in 0..200 {
        std::thread::sleep(Duration::from_micros(500));
        let s = Instant::now();
        parked.parallel_for(threads, |i| {
            black_box(i);
        });
        lat.push(s.elapsed().as_secs_f64());
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "pool dispatch (workers parked, wake via condvar): {:.1} us median\n",
        lat[lat.len() / 2] * 1e6
    );
    drop(parked);

    // Peak read bandwidth.
    for mib in [512usize, 64] {
        let len = mib << 18;
        let buf = data(len, 7);
        let chunk = 1 << 18; // 1 MiB tasks, dynamically balanced
        let secs = time(
            || {
                let total = std::sync::Mutex::new(0.0f32);
                pool.parallel_for_chunks(len, chunk, |r| {
                    let s = sum_slice(&buf[r]);
                    *total.lock().unwrap() += s;
                });
                black_box(total.into_inner().unwrap());
            },
            budget,
        );
        println!(
            "read bandwidth, {mib:>3} MiB buffer: {:.1} GB/s",
            (len * 4) as f64 / secs / 1e9
        );
    }
    println!();

    // Prefill shapes: hot = same weight (L2/L3 resident), cold = rotating
    // over > 512 MB of weights, as in a real prefill where every layer's
    // weights come from DRAM.
    for &(m, n, k) in &[
        (128usize, 1024usize, 1024usize),
        (128, 2816, 1024),
        (128, 1024, 2816),
        (32, 1024, 1024),
    ] {
        let a = data(m * k, 1);
        let copies = (600usize << 20).div_ceil(n * k * 4);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new(&data(n * k, 2 + c as u32), n, k))
            .collect();
        let mut out = vec![0.0; m * n];
        let hot = time(
            || matmul_t_isa(&a, m, k, &ws[0], &mut out, &pool, isa),
            budget,
        );
        let mut idx = 0;
        let cold = time(
            || {
                idx = (idx + 1) % copies;
                matmul_t_isa(&a, m, k, &ws[idx], &mut out, &pool, isa)
            },
            budget,
        );
        let fl = 2.0 * (m * n * k) as f64;
        println!(
            "prefill m={m:<3} n={n:<5} k={k:<4}: hot {:6.1} GFLOP/s ({:7.1} us)   cold {:6.1} GFLOP/s ({:7.1} us)",
            fl / hot / 1e9,
            hot * 1e6,
            fl / cold / 1e9,
            cold * 1e6
        );
    }
    println!();

    // Decode GEMV shapes.
    for &(n, k) in &[
        (1024usize, 1024usize),
        (2816, 1024),
        (1024, 2816),
        (16384, 1024),
    ] {
        let bytes = n * k * 4;
        let copies = (600usize << 20).div_ceil(bytes).max(1);
        let ws: Vec<PackedWeight> = (0..copies)
            .map(|c| PackedWeight::new(&data(n * k, 3 + c as u32), n, k))
            .collect();
        let a = data(k, 4);
        let mut out = vec![0.0; n];
        let hot = time(
            || matmul_t_isa(&a, 1, k, &ws[0], &mut out, &pool, isa),
            budget,
        );
        let mut idx = 0;
        let cold = time(
            || {
                idx = (idx + 1) % copies;
                matmul_t_isa(&a, 1, k, &ws[idx], &mut out, &pool, isa)
            },
            budget,
        );
        println!(
            "gemv    m=1   n={n:<5} k={k:<4}: hot {:6.1} GB/s ({:7.1} us)   cold {:6.1} GB/s ({:7.1} us)",
            bytes as f64 / hot / 1e9,
            hot * 1e6,
            bytes as f64 / cold / 1e9,
            cold * 1e6
        );
    }
    println!();

    // Whole-model decode emulation (8 layers of the `m` model + lm_head),
    // separate matmuls as a straightforward decoder would issue them.
    let (h, f, v, layers) = (1024usize, 2816usize, 16384usize, 8usize);
    let mut ws = Vec::new();
    let mut seed = 100;
    let mut mk = |n: usize, k: usize| {
        seed += 1;
        PackedWeight::new(&data(n * k, seed), n, k)
    };
    for _ in 0..layers {
        ws.push(mk(h, h)); // q
        ws.push(mk(h, h)); // k
        ws.push(mk(h, h)); // v
        ws.push(mk(h, h)); // o
        ws.push(mk(f, h)); // gate
        ws.push(mk(f, h)); // up
        ws.push(mk(h, f)); // down
    }
    ws.push(mk(v, h)); // lm_head
    let total_bytes: usize = ws.iter().map(|w| w.n() * w.k() * 4).sum();
    if let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        for l in s
            .lines()
            .filter(|l| l.starts_with("AnonHugePages") || l.starts_with("Rss"))
        {
            println!("  {l}");
        }
    }
    let x = data(f, 9);
    let mut out = vec![0.0; v];
    let token = || {
        for w in &ws {
            let (n, k) = (w.n(), w.k());
            matmul_t_isa(&x[..k], 1, k, w, &mut out[..n], &pool, isa);
        }
    };
    let mut token = token;
    let secs = time(&mut token, budget * 2);
    println!(
        "decode GEMV emulation: {} matmuls, {:.0} MB/token: {:.2} ms/token = {:.1} tok/s, {:.1} GB/s",
        ws.len(),
        total_bytes as f64 / 1e6,
        secs * 1e3,
        1.0 / secs,
        total_bytes as f64 / secs / 1e9
    );
    // Prefill emulation (128 tokens through the same weights, no attention).
    let m = 128;
    let xa = data(m * f, 10);
    let mut oa = vec![0.0; m * v];
    let secs = time(
        || {
            for w in ws.iter().take(ws.len() - 1) {
                let (n, k) = (w.n(), w.k());
                matmul_t_isa(&xa[..m * k], m, k, w, &mut oa[..m * n], &pool, isa);
            }
            let w = ws.last().unwrap();
            matmul_t_isa(&xa[..w.k()], 1, w.k(), w, &mut oa[..w.n()], &pool, isa);
        },
        budget * 2,
    );
    let flops: f64 = ws
        .iter()
        .take(ws.len() - 1)
        .map(|w| 2.0 * (m * w.n() * w.k()) as f64)
        .sum();
    println!(
        "prefill GEMM emulation (m=128, all layer matmuls + last-row lm_head): {:.2} ms = {:.0} tok/s, {:.1} GFLOP/s",
        secs * 1e3,
        m as f64 / secs,
        flops / secs / 1e9
    );
}
