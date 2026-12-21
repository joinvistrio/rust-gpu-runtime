// SPDX-License-Identifier: GPL-2.0-only
//! Kernel microbenchmarks for `runtime-fast` (threads = 4 unless overridden):
//!
//! ```text
//! cargo run -p runtime-fast --release --example gemm_bench [-- --threads N --isa avx512|avx2|scalar --quick]
//! cargo run -p runtime-fast --release --example gemm_bench -- --ab [--rounds R]
//! ```
//!
//! `--ab`: interleaved same-window A/B of the round-1 kernels
//! (`matmul_t_round1`) against the current ones on the decoder's prefill
//! shapes (m = 128, cold weights) and decode GEMV shapes (m = 1, cold), plus
//! the fused SwiGLU and residual-add epilogues against their unfused
//! equivalents. Calls alternate old/new; medians and p25..p75 are reported.
//!
//! Prints pool dispatch latency, a rough peak read bandwidth (parallel sum of a
//! 512 MiB buffer), GFLOP/s for the prefill shapes (m = 128), GB/s for the
//! decode GEMV shapes (m = 1, hot = same weight repeated, cold = a rotating
//! set larger than the caches), and a whole-model decode GEMV emulation (the
//! weights of the `m` benchmark model, ~470 MB per token).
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
    for &(n, k) in &[(3072usize, 1024usize), (1024, 1024), (5632, 1024), (1024, 2816), (16384, 1024)] {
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
                    runtime_fast::ops::silu_mul(&row[..i_dim], &row[i_dim..], &mut o[r * i_dim..(r + 1) * i_dim]);
                }
            },
            || {
                y = (y + 1) % copies;
                matmul_t_swiglu_isa(&a, m, k, &ws[y], &mut act.borrow_mut(), pool, isa)
            },
            if m == 1 { rounds * 4 } else { rounds },
        );
        let work = if m == 1 { (n * k * 4) as f64 / 1e9 } else { 2.0 * (m * n * k) as f64 / 1e9 };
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
        let work = if m == 1 { (n * k * 4) as f64 / 1e9 } else { 2.0 * (m * n * k) as f64 / 1e9 };
        report(
            &format!("acc     m={m:<3} down (matmul+add=old, fused=new)"),
            if m == 1 { "GB/s" } else { "GFLOP/s" },
            work,
            &mut ta,
            &mut tb,
        );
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
    if args.iter().any(|a| a == "--ab") {
        let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(40);
        run_ab(&Pool::new(threads), rounds);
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
