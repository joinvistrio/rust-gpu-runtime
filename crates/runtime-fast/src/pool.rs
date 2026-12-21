// SPDX-License-Identifier: GPL-2.0-only
//! Thread pool. Contract: `Pool::new(threads)`, `pool.threads()`, and
//! `pool.parallel_for(n, f)` which calls `f(i)` exactly once for every
//! `i in 0..n` across the pool's threads and returns after all calls finish.
//! Placeholder implementation: spawns scoped threads per call.
pub struct Pool {
    threads: usize,
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn parallel_for<F: Fn(usize) + Sync>(&self, n: usize, f: F) {
        let t = self.threads.min(n);
        if t <= 1 {
            (0..n).for_each(&f);
            return;
        }
        std::thread::scope(|s| {
            for w in 0..t {
                let f = &f;
                s.spawn(move || (w..n).step_by(t).for_each(f));
            }
        });
    }
}
