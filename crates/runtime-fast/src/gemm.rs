// SPDX-License-Identifier: GPL-2.0-only
//! Matrix kernels. Contract:
//! - `PackedWeight::new(w, n, k)` takes a row-major `[n, k]` linear weight
//!   (PyTorch layout, output features first) and may repack it freely.
//! - `matmul_t(a, m, k, &w, out, &pool)` writes `out[m, n] = a[m, k] * w^T`
//!   (row-major `a` and `out`), overwriting `out`. F32 accumulation.
//!   Placeholder implementation: naive, parallel over output rows of `w`.
use crate::pool::Pool;

pub struct PackedWeight {
    n: usize,
    k: usize,
    data: Vec<f32>,
}

impl PackedWeight {
    pub fn new(w: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(w.len(), n * k, "weight length");
        Self {
            n,
            k,
            data: w.to_vec(),
        }
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
}

struct SyncPtr(*mut f32);
unsafe impl Sync for SyncPtr {}

pub fn matmul_t(a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32], pool: &Pool) {
    assert_eq!(k, w.k, "inner dimension");
    assert_eq!(a.len(), m * k, "input length");
    assert_eq!(out.len(), m * w.n, "output length");
    let n = w.n;
    let ptr = SyncPtr(out.as_mut_ptr());
    let ptr = &ptr;
    pool.parallel_for(n, |j| {
        let row = &w.data[j * k..(j + 1) * k];
        for i in 0..m {
            let x = &a[i * k..(i + 1) * k];
            let v: f32 = row.iter().zip(x).map(|(p, q)| p * q).sum();
            // SAFETY: each (i, j) is written by exactly one call.
            unsafe { *ptr.0.add(i * n + j) = v };
        }
    });
}
