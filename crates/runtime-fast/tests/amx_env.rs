// SPDX-License-Identifier: GPL-2.0-only
//! `RGR_FAST_AMX=1` (its own process: the variable is read once). Passes
//! trivially on machines without AMX-BF16.
use runtime_fast::{
    amx,
    gemm::{matmul_t_isa, Isa},
    PackedWeight, Pool,
};
use std::{sync::mpsc, time::Duration};

/// The first uses of one weight come at the same time from inside a job of
/// the pool and from another thread: whichever makes the BF16 copy must not
/// keep the other one waiting while it needs the pool itself.
#[test]
fn concurrent_first_use_does_not_deadlock() {
    std::env::set_var("RGR_FAST_AMX", "1");
    if !amx::is_supported() {
        return;
    }
    // (`RGR_FAST_ISA` can keep `matmul_t` off the AVX-512 and AMX paths.)
    assert_eq!(amx::env_mode() == "f32", Isa::active() != Isa::Avx512);
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let (m, n, k) = (32, 64, 64);
        let a = vec![0.5f32; m * k];
        let w = PackedWeight::new(&vec![0.25; n * k], n, k);
        let pool = Pool::new(2);
        let product = || {
            let mut out = vec![0.0; m * n];
            matmul_t_isa(&a, m, k, &w, &mut out, &pool, Isa::Avx512);
            assert!(out.iter().all(|&x| x == 8.0));
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                pool.broadcast(|_| {
                    std::thread::sleep(Duration::from_millis(200));
                    product();
                })
            });
            // Asks for the copy while the job above holds the pool.
            std::thread::sleep(Duration::from_millis(50));
            product();
        });
        assert!(w.amx_bytes() > 0);
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(Duration::from_secs(20))
        .expect("deadlock (or a panic) in the first AMX use of a weight");
}
