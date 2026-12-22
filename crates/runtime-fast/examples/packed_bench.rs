// SPDX-License-Identifier: GPL-2.0-only
//! Paired, interleaved GEMV benchmark: F32 panels against the lossless
//! 28-bit format, streaming a weight that does not fit in cache.
//!
//! cargo run -p runtime-fast --release --example packed_bench -- \
//!     [--mb 400] [--k 1024] [--threads 4] [--pairs 60]
use runtime_fast::{matmul_t, packed::Packed28, PackedWeight, Pool};
use std::time::Instant;

fn main() {
    let (mut mb, mut k, mut threads, mut pairs) = (400usize, 1024usize, 4usize, 60usize);
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let v = it.next().and_then(|v| v.parse().ok()).expect("--flag N");
        match a.as_str() {
            "--mb" => mb = v,
            "--k" => k = v,
            "--threads" => threads = v,
            "--pairs" => pairs = v,
            _ => panic!("unknown flag {a}"),
        }
    }
    let pool = Pool::new(threads);
    let n = ((mb << 20) / (k * 4)).next_multiple_of(32);
    // Roughly normal weights (sd 1/32), as in a trained or random model.
    let mut s = 1u32;
    let mut unit = || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 8) as f32 / (1 << 24) as f32
    };
    let pattern: Vec<f32> = (0..1 << 20)
        .map(|_| ((0..12).map(|_| unit()).sum::<f32>() - 6.0) / 32.0)
        .collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| pattern[(i * 7 + i / k) & 0xf_ffff])
        .collect();
    let f = PackedWeight::new_parallel(&w, n, k, &pool);
    drop(w);
    let p = Packed28::new(&f, &pool).expect("weight suits the format");
    println!(
        "n {n} k {k}: f32 {:.0} MB, packed {:.0} MB, exceptions {:.1e} per weight",
        (n * k * 4) as f64 / 1e6,
        p.bytes() as f64 / 1e6,
        p.exceptions() as f64 / (n * k) as f64
    );
    let a: Vec<f32> = (0..k).map(|_| unit() - 0.5).collect();
    let (mut y0, mut y1) = (vec![0.0; n], vec![0.0; n]);
    let mut ratios = Vec::new();
    let mut ms = [Vec::new(), Vec::new()];
    for r in 0..pairs + 3 {
        let mut t = [0.0; 2];
        for j in 0..2 {
            let v = (r + j) % 2;
            let t0 = Instant::now();
            if v == 0 {
                matmul_t(&a, 1, k, &f, &mut y0, &pool);
            } else {
                p.matvec(&a, &mut y1, false, &pool);
            }
            t[v] = t0.elapsed().as_secs_f64() * 1e3;
        }
        if r >= 3 {
            ratios.push(t[0] / t[1]);
            ms[0].push(t[0]);
            ms[1].push(t[1]);
        }
    }
    let q = |v: &[f64], f: f64| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * f).round() as usize]
    };
    let diff = y0
        .iter()
        .zip(&y1)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "f32 {:.2} ms, packed {:.2} ms; speedup over {pairs} pairs: median {:.3} [{:.3}, {:.3}]; max |diff| {diff:e}",
        q(&ms[0], 0.5),
        q(&ms[1], 0.5),
        q(&ratios, 0.5),
        q(&ratios, 0.25),
        q(&ratios, 0.75)
    );
}
