// SPDX-License-Identifier: GPL-2.0-only
//! Persistent thread pool (pure std).
//!
//! Contract (relied on by `decoder`/`ops`/`gemm`):
//! - `Pool::new(threads)`: `threads.max(1)` logical threads. The calling thread
//!   is thread 0 and participates in every job, so `threads - 1` worker threads
//!   are spawned once, at construction, and live until the pool is dropped.
//! - `pool.threads()`: number of logical threads (workers + caller).
//! - `pool.parallel_for(n, f)`: calls `f(i)` exactly once for every `i in 0..n`
//!   across the pool's threads (dynamic scheduling, one index at a time) and
//!   returns after all calls finish.
//! - `pool.parallel_for_chunks(n, chunk, f)`: like `parallel_for` but hands out
//!   contiguous ranges of at most `chunk` indices: `f(start..end)`.
//! - `pool.broadcast(f)`: calls `f(t)` exactly once for every thread index
//!   `t in 0..threads()` (use it for static partitioning). Normally each call
//!   runs on its own worker; if a worker has not picked the job up by the time
//!   the caller finishes its own share (e.g. it was descheduled by the OS),
//!   the caller runs that share itself instead of waiting for the worker.
//!   Returns after all calls finish.
//! - `pool.gang(f)`: calls `f(t, &team)` exactly once for every thread index
//!   `t in 0..team.size()`, each on its own thread, all running at the same
//!   time, so `f` may synchronize with [`Team::barrier`]. Unlike `broadcast`
//!   the caller never runs a missing worker's share: it waits until every
//!   worker has joined (waking parked ones). `team.size()` is `threads()`,
//!   or 1 when the call is serial (nested, or a 1-thread pool), so `f` must
//!   partition its work by `team.size()`. A panic in any share poisons the
//!   team's barrier (the other shares unwind out of their next barrier) and
//!   is propagated to the caller.
//!
//! Semantics shared by all entry points:
//! - A call made from inside a job of any pool (nested parallelism) runs
//!   serially on the current thread, so nesting never deadlocks.
//! - Concurrent dispatches from several threads onto one pool are serialized.
//! - A panic in `f` (on any thread) is propagated to the caller after every
//!   thread has stopped touching the job; the pool stays usable.
//! - At most [`MAX_THREADS`] logical threads (larger requests are capped).
//!
//! Wake-up strategy: after a job, workers spin (with `spin_loop` hints) waiting
//! for the next job for a short time (default 300 us; override with the env var
//! `RGR_POOL_SPIN_US` or [`Pool::with_spin`]), then park on a condvar. Decode
//! issues dozens of dispatches per token a few microseconds apart, so they are
//! almost always picked up by spinning workers (sub-microsecond latency), while
//! an idle pool costs no CPU.
//!
//! Protocol: one `AtomicU64` holds `(job sequence << 48) | claim bits`. The
//! dispatcher publishes a job by storing a new sequence with no claims; a
//! worker joins by atomically setting its bit (only if the sequence is the one
//! it woke for and the bit is clear); the dispatcher closes the job by setting
//! every bit, which tells it exactly which workers joined (it waits for those
//! to finish) and which shares it must run itself.
use std::cell::Cell;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Default spin time before an idle worker parks.
const DEFAULT_SPIN: Duration = Duration::from_micros(300);

/// Maximum logical threads per pool (one claim bit per worker).
pub const MAX_THREADS: usize = 48;
const SEQ_SHIFT: u32 = 48;
const BITS_MASK: u64 = (1 << SEQ_SHIFT) - 1;

/// Pads (and aligns) a value to its own pair of cache lines to avoid false
/// sharing between the hot atomics (adjacent-line prefetch pulls 128 bytes).
#[repr(align(128))]
struct Padded<T>(T);

/// Type-erased job entry point: `call(data, thread_index)`.
type Call = unsafe fn(*const (), usize);

struct Shared {
    /// `(sequence << SEQ_SHIFT) | claim bits` (bit `t` = worker `t` joined).
    state: Padded<AtomicU64>,
    /// Number of joined workers that finished the current job.
    finished: Padded<AtomicUsize>,
    /// Job closure pointer; valid while the current job is open or has
    /// joined workers that have not finished.
    job_data: AtomicPtr<()>,
    /// Job trampoline (a `Call` stored as a data pointer).
    job_call: AtomicPtr<()>,
    panicked: AtomicBool,
    shutdown: AtomicBool,
    /// Workers currently parked (or about to park) on `cv`.
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    spin: Duration,
}

fn seq_of(state: u64) -> u64 {
    state >> SEQ_SHIFT
}

thread_local! {
    /// True while the current thread is executing a pool job.
    static IN_JOB: Cell<bool> = const { Cell::new(false) };
}

/// Sets `IN_JOB` and restores the previous value on drop (even on panic).
struct InJobGuard(bool);
impl InJobGuard {
    fn enter() -> Self {
        Self(IN_JOB.with(|c| c.replace(true)))
    }
}
impl Drop for InJobGuard {
    fn drop(&mut self) {
        let prev = self.0;
        IN_JOB.with(|c| c.set(prev));
    }
}

/// Persistent pool of `threads - 1` workers plus the calling thread.
pub struct Pool {
    threads: usize,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes dispatchers (a pool runs one job at a time).
    dispatch: Mutex<()>,
}

impl Pool {
    /// Creates a pool with `threads.clamp(1, MAX_THREADS)` logical threads
    /// (spawns `threads - 1` persistent workers).
    pub fn new(threads: usize) -> Self {
        let spin = std::env::var("RGR_POOL_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(Duration::from_micros)
            .unwrap_or(DEFAULT_SPIN);
        Self::with_spin(threads, spin)
    }

    /// Like [`Pool::new`] with an explicit spin time before idle workers park
    /// (`Duration::ZERO` parks immediately).
    pub fn with_spin(threads: usize, spin: Duration) -> Self {
        let threads = threads.clamp(1, MAX_THREADS);
        let shared = Arc::new(Shared {
            state: Padded(AtomicU64::new(0)),
            finished: Padded(AtomicUsize::new(0)),
            job_data: AtomicPtr::new(std::ptr::null_mut()),
            job_call: AtomicPtr::new(std::ptr::null_mut()),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            spin,
        });
        let workers = (1..threads)
            .map(|tid| {
                let shared = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("rgr-fast-{tid}"))
                    .spawn(move || worker_main(&shared, tid))
                    .expect("failed to spawn pool worker")
            })
            .collect();
        Self {
            threads,
            shared,
            workers,
            dispatch: Mutex::new(()),
        }
    }

    /// Number of logical threads (the caller counts as thread 0).
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Calls `f(i)` exactly once for every `i in 0..n` (dynamic scheduling).
    pub fn parallel_for<F: Fn(usize) + Sync>(&self, n: usize, f: F) {
        if n == 0 {
            return;
        }
        if n == 1 || self.serial() {
            (0..n).for_each(f);
            return;
        }
        let next = AtomicUsize::new(0);
        self.broadcast(|_| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        });
    }

    /// Calls `f(range)` for disjoint contiguous ranges of at most `chunk`
    /// (`chunk.max(1)`) indices that together cover `0..n` exactly once.
    pub fn parallel_for_chunks<F: Fn(Range<usize>) + Sync>(&self, n: usize, chunk: usize, f: F) {
        let chunk = chunk.max(1);
        let chunks = n.div_ceil(chunk);
        self.parallel_for(chunks, |c| {
            let s = c * chunk;
            f(s..(s + chunk).min(n));
        });
    }

    /// Calls `f(t)` exactly once for each thread index `t in 0..threads()`
    /// (see the module docs for which thread runs which share).
    pub fn broadcast<F: Fn(usize) + Sync>(&self, f: F) {
        if self.serial() {
            (0..self.threads).for_each(f);
            return;
        }
        let _dispatch = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &*self.shared;
        let all: u64 = ((1u64 << self.threads) - 1) & !1;

        // (A worker panic during an earlier job whose caller share panicked
        // too was never reported; `publish` clears the flag so it is not
        // attributed to this job.)
        self.publish(&f);

        /// Closes the job (claims every remaining share) and waits for the
        /// workers that joined. Runs on drop too, so `f` outlives every use
        /// by a worker even if the caller's share panics.
        struct Close<'a> {
            sh: &'a Shared,
            all: u64,
            closed: Option<u64>,
        }
        impl Close<'_> {
            /// Returns the claim bits set by workers before closing.
            fn close(&mut self) -> u64 {
                *self.closed.get_or_insert_with(|| {
                    // AcqRel: acquire pairs with the workers' claim CAS.
                    self.sh.state.0.fetch_or(self.all, Ordering::AcqRel) & BITS_MASK
                })
            }
            fn wait(&mut self) {
                let joined = self.close().count_ones() as usize;
                let mut spins = 0u32;
                while self.sh.finished.0.load(Ordering::Acquire) != joined {
                    spins = spins.saturating_add(1);
                    if spins < 1 << 14 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.wait();
            }
        }
        let mut close = Close {
            sh,
            all,
            closed: None,
        };
        {
            let _in = InJobGuard::enter();
            f(0);
            // Shares no worker picked up yet are ours now.
            let missed = all & !close.close();
            for t in 1..self.threads {
                if missed & (1 << t) != 0 {
                    f(t);
                }
            }
        }
        close.wait();
        drop(close);
        if sh.panicked.swap(false, Ordering::Relaxed) {
            panic!("a runtime-fast pool worker panicked");
        }
    }

    /// Runs `f(t, &team)` once on every thread at the same time (see the
    /// module docs); `f` may call [`Team::barrier`].
    pub fn gang<F: Fn(usize, &Team) + Sync>(&self, f: F) {
        if self.serial() {
            let team = Team::new(1);
            f(0, &team);
            return;
        }
        let team = Team::new(self.threads);
        let team_ref = &team;
        let f = &f;
        let share = move |t: usize| {
            let r = catch_unwind(AssertUnwindSafe(|| f(t, team_ref)));
            if let Err(e) = r {
                team_ref.poisoned.store(true, Ordering::Release);
                std::panic::resume_unwind(e);
            }
        };
        let _dispatch = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &*self.shared;
        let all: u64 = ((1u64 << self.threads) - 1) & !1;
        let share_ref = &share;
        self.publish(share_ref);
        /// Waits for every worker to join, then for every worker to finish
        /// (also when the caller's share panics).
        struct Join<'a> {
            sh: &'a Shared,
            all: u64,
            workers: usize,
        }
        impl Drop for Join<'_> {
            fn drop(&mut self) {
                let mut spins = 0u32;
                while self.sh.state.0.load(Ordering::Acquire) & self.all != self.all {
                    spins = spins.saturating_add(1);
                    if spins < 1 << 14 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                let mut spins = 0u32;
                while self.sh.finished.0.load(Ordering::Acquire) != self.workers {
                    spins = spins.saturating_add(1);
                    if spins < 1 << 14 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
        let join = Join {
            sh,
            all,
            workers: self.threads - 1,
        };
        {
            let _in = InJobGuard::enter();
            share(0);
        }
        drop(join);
        if sh.panicked.swap(false, Ordering::Relaxed) {
            panic!("a runtime-fast pool worker panicked");
        }
    }

    /// Publishes `f` as the current job (the caller holds `dispatch`) and
    /// wakes parked workers.
    fn publish<F: Fn(usize) + Sync>(&self, f: &F) {
        let sh = &*self.shared;
        /// # Safety
        /// `data` must point to a live `F`.
        unsafe fn trampoline<F: Fn(usize)>(data: *const (), tid: usize) {
            // SAFETY: guaranteed by the caller (see `worker_main`).
            unsafe { (*(data as *const F))(tid) }
        }
        let call: Call = trampoline::<F>;
        sh.panicked.store(false, Ordering::Relaxed);
        sh.finished.0.store(0, Ordering::Relaxed);
        sh.job_data
            .store(f as *const F as *const () as *mut (), Ordering::Relaxed);
        sh.job_call
            .store(call as *const () as *mut (), Ordering::Relaxed);
        let seq = (seq_of(sh.state.0.load(Ordering::Relaxed)) + 1) & (u64::MAX >> SEQ_SHIFT);
        // See `broadcast` for the ordering argument.
        sh.state.0.store(seq << SEQ_SHIFT, Ordering::SeqCst);
        if sh.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            sh.cv.notify_all();
        }
    }

    fn serial(&self) -> bool {
        self.threads == 1 || IN_JOB.with(|c| c.get())
    }
}

/// The threads of one [`Pool::gang`] call: its size and a reusable barrier.
pub struct Team {
    size: usize,
    /// Threads arrived at the current barrier.
    count: Padded<AtomicUsize>,
    /// Barrier generation (bumped by the last thread to arrive).
    generation: Padded<AtomicUsize>,
    poisoned: AtomicBool,
}

impl Team {
    fn new(size: usize) -> Self {
        Self {
            size,
            count: Padded(AtomicUsize::new(0)),
            generation: Padded(AtomicUsize::new(0)),
            poisoned: AtomicBool::new(false),
        }
    }

    /// Number of threads in the team (shares are `0..size()`).
    pub fn size(&self) -> usize {
        self.size
    }

    /// Waits until every thread of the team has called `barrier` (the n-th
    /// call of each thread pairs with the n-th call of the others). Writes
    /// made by any thread before its call are visible to every thread after
    /// the call returns. Panics if another share of the team panicked.
    pub fn barrier(&self) {
        self.barrier_while(|| false);
    }

    /// [`Team::barrier`] that calls `work()` repeatedly while it waits, until
    /// `work` returns false or the barrier opens (e.g. to prefetch data for
    /// after the barrier). `work` must not wait for other threads.
    pub fn barrier_while(&self, mut work: impl FnMut() -> bool) {
        if self.size == 1 {
            return;
        }
        let gen = self.generation.0.load(Ordering::Acquire);
        if self.count.0.fetch_add(1, Ordering::AcqRel) + 1 == self.size {
            self.count.0.store(0, Ordering::Relaxed);
            // Release publishes every arrival's writes (acquired through the
            // `count` RMW chain) to the waiters.
            self.generation
                .0
                .store(gen.wrapping_add(1), Ordering::Release);
            return;
        }
        let mut more = true;
        let mut spins = 0u32;
        while self.generation.0.load(Ordering::Acquire) == gen {
            if more {
                more = work();
                continue;
            }
            spins = spins.wrapping_add(1);
            if spins & 1023 == 0 && self.poisoned.load(Ordering::Acquire) {
                panic!("another share of this gang panicked");
            }
            if spins < 1 << 15 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let sh = &*self.shared;
        sh.shutdown.store(true, Ordering::SeqCst);
        let seq = (seq_of(sh.state.0.load(Ordering::Relaxed)) + 1) & (u64::MAX >> SEQ_SHIFT);
        // All bits set: nobody can claim this "job".
        sh.state
            .0
            .store((seq << SEQ_SHIFT) | BITS_MASK, Ordering::SeqCst);
        {
            let _g = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            sh.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Waits until the job sequence differs from `seen` or shutdown was
/// requested (spin, then park); returns the state observed.
fn wait_for_job(sh: &Shared, seen: u64) -> u64 {
    let start = Instant::now();
    let mut iter = 0u32;
    loop {
        let s = sh.state.0.load(Ordering::Acquire);
        if seq_of(s) != seen || sh.shutdown.load(Ordering::Relaxed) {
            return s;
        }
        std::hint::spin_loop();
        iter = iter.wrapping_add(1);
        if iter.is_multiple_of(64) && start.elapsed() >= sh.spin {
            break;
        }
    }
    let mut g = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
    sh.sleepers.fetch_add(1, Ordering::SeqCst);
    let s = loop {
        let s = sh.state.0.load(Ordering::SeqCst);
        if seq_of(s) != seen || sh.shutdown.load(Ordering::SeqCst) {
            break s;
        }
        g = sh.cv.wait(g).unwrap_or_else(|e| e.into_inner());
    };
    sh.sleepers.fetch_sub(1, Ordering::SeqCst);
    drop(g);
    s
}

/// `RGR_POOL_PIN=1`: pin worker `t` to the `t`-th CPU of the process's
/// affinity mask (the calling thread, which is thread 0, is not pinned, so
/// the scheduler leaves it the remaining CPU). Off by default.
fn pin_workers() -> bool {
    std::env::var_os("RGR_POOL_PIN").is_some_and(|v| v == "1")
}

#[cfg(target_os = "linux")]
fn pin_current_thread(index: usize) {
    extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut mask = [0u64; 16];
    // SAFETY: `mask` is a valid 1024-bit CPU set; pid 0 = calling thread.
    if unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) } != 0 {
        return;
    }
    let cpus: Vec<usize> = (0..1024)
        .filter(|&c| mask[c / 64] >> (c % 64) & 1 == 1)
        .collect();
    if cpus.len() < 2 {
        return;
    }
    let cpu = cpus[index % cpus.len()];
    let mut one = [0u64; 16];
    one[cpu / 64] = 1 << (cpu % 64);
    // SAFETY: as above; failure leaves the thread unpinned.
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&one), one.as_ptr()) };
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread(_index: usize) {}

fn worker_main(sh: &Shared, tid: usize) {
    if pin_workers() {
        pin_current_thread(tid);
    }
    let _in = InJobGuard::enter();
    let bit = 1u64 << tid;
    let mut seen = 0u64;
    loop {
        let mut cur = wait_for_job(sh, seen);
        if sh.shutdown.load(Ordering::Relaxed) {
            return;
        }
        seen = seq_of(cur);
        // Join the job we woke for, unless it is closed, already ours, or
        // superseded. A successful CAS on this exact sequence keeps the job
        // alive (the dispatcher waits for every joined worker).
        let joined = loop {
            if seq_of(cur) != seen || cur & bit != 0 {
                break false;
            }
            match sh.state.0.compare_exchange_weak(
                cur,
                cur | bit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break true,
                Err(x) => cur = x,
            }
        };
        if !joined {
            continue;
        }
        // Acquire on the CAS (reading the dispatcher's Release store of this
        // sequence) makes the job fields below visible.
        let data = sh.job_data.load(Ordering::Relaxed) as *const ();
        let call_ptr = sh.job_call.load(Ordering::Relaxed) as *const ();
        // SAFETY: `job_call` was stored from a `Call` fn pointer before the
        // sequence we joined was published; fn pointers and data pointers have
        // the same size and representation on all targets Rust supports with
        // threads.
        let call: Call = unsafe { std::mem::transmute::<*const (), Call>(call_ptr) };
        // SAFETY: we joined this job, so the dispatcher keeps the closure
        // behind `data` alive until `finished` counts our increment below.
        let r = catch_unwind(AssertUnwindSafe(|| unsafe { call(data, tid) }));
        if r.is_err() {
            sh.panicked.store(true, Ordering::Relaxed);
        }
        // Release: our writes (and the `panicked` flag) happen-before the
        // dispatcher's Acquire load that observes the final count.
        sh.finished.0.fetch_add(1, Ordering::Release);
    }
}
