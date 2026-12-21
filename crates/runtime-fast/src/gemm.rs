// SPDX-License-Identifier: GPL-2.0-only
//! Matrix kernels.
//!
//! Contract (relied on by `decoder`):
//! - `PackedWeight::new(w, n, k)` takes a row-major `[n, k]` linear weight
//!   (PyTorch layout, output features first) and repacks it (see "Layout").
//! - `matmul_t(a, m, k, &w, out, &pool)` writes `out[m, n] = a[m, k] * w^T`
//!   (row-major `a` and `out`), overwriting `out`. F32 inputs, F32
//!   accumulation (summation order differs from a naive dot product).
//!
//! Additions:
//! - [`PackedWeight::new_parallel`]: same result as `new`, packs on a pool.
//! - [`PackedWeight::from_parts`]: concatenates several `[n_i, k]` weights
//!   along `n` (e.g. Wq|Wk|Wv or Wgate|Wup) so one `matmul_t` call (one pool
//!   dispatch, one pass over the activations) computes all of them; output
//!   columns are `[part0 | part1 | ...]` in each row.
//! - [`matmul_t_isa`] / [`Isa`]: force a kernel family (tests, benchmarks).
//!   `matmul_t` uses [`Isa::active`]: the best supported family, or the one named
//!   by the env var `RGR_FAST_ISA=scalar|avx2|avx512` (capped to what the CPU
//!   supports), read once.
//! - Fused epilogues (same kernels, same summation order):
//!   [`matmul_t_acc`] (`out += a * w^T`, e.g. residual add) and
//!   [`matmul_t_swiglu`] (`out = silu(a * gate^T) * (a * up^T)` from a
//!   `[gate; up]` weight such as the decoder's fused gate/up), plus `_isa`
//!   variants. Results are bitwise independent of the thread count.
//!
//! # Layout
//! `w^T` (a `k x n` matrix) is cut into panels of [`NR`] = 32 columns; panel
//! `j` stores, for each `p in 0..k`, the 32 values `w[32j..32j+32][p]`
//! contiguously (`[n/32][k][32]`, last panel zero-padded, 64-byte aligned).
//! One `p` row of a panel is exactly two AVX-512 vectors (or four AVX2 ones),
//! and a whole panel is one sequential stream, which is what the GEMV path wants.
//!
//! # Algorithm
//! - Small `m` (`m <= mr`, decode; `mr` = 8 / 6 / 4 for AVX-512 / AVX2 /
//!   scalar): panels are split dynamically across threads in chunks; each
//!   panel is streamed once from memory against all `m` rows (the rows stay
//!   in L1). `m == 1` on AVX-512 uses a dedicated GEMV kernel with 8
//!   accumulators and software prefetch of every line. The crate-internal
//!   `gemv` module exposes the same `m = 1` kernels over a range of panels
//!   for callers that partition the work themselves (the decoder's gang
//!   decode step).
//! - Larger `m` on AVX-512 (prefill, see `prefill_avx512`): one dispatch;
//!   threads own contiguous panel ranges (work stealing at the end); `k` in
//!   slices of at most 1024; activations broadcast either straight from `a`
//!   or from a per-thread packed copy (chosen by the row stride's L1 set
//!   aliasing); `12 x 32` register tile (24 zmm accumulators, ~90% of FMA
//!   peak per core); the next weight micro-panel is prefetched into L2.
//!   Tuning knobs (read once): `RGR_GEMM_KC` (max `k` slice, default 1024),
//!   `RGR_GEMM_APACK=auto|private|none`.
//! - Larger `m` on AVX2 / scalar, and on AVX-512 with `RGR_GEMM_R1=1` (the
//!   round-1 kernels, kept for A/B): dynamic chunks of panels; for each
//!   `KC = 256` slice of `k`, each panel's `KC x 32` micro-panel is
//!   multiplied against every `mr x KC` block of rows of `a`; AVX-512F
//!   `8 x 32` tile, AVX2+FMA `6 x 16` per half panel, portable scalar
//!   `4 x 32` (auto-vectorized).
use crate::pool::Pool;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Panel width (columns of `w^T`, i.e. output features, per panel).
pub const NR: usize = 32;
/// `k` slice length of the prefill path (B micro-panel = KC * NR * 4 bytes).
const KC: usize = 256;
/// Rows per micro-tile.
const MR_AVX512: usize = 8;
const MR_AVX2: usize = 6;
const MR_SCALAR: usize = 4;
/// Largest `m` of the streaming (small-`m`) path over all families.
const SMALL_M_MAX: usize = MR_AVX512;

/// Kernel family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Isa {
    /// Portable Rust (auto-vectorized for the compile target).
    Scalar,
    /// x86-64 AVX2 + FMA.
    Avx2,
    /// x86-64 AVX-512F.
    Avx512,
}

impl Isa {
    /// Whether this CPU can run the family.
    pub fn is_supported(self) -> bool {
        match self {
            Isa::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => std::arch::is_x86_feature_detected!("avx512f"),
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }

    /// Every family this CPU supports, slowest first.
    pub fn supported() -> Vec<Isa> {
        [Isa::Scalar, Isa::Avx2, Isa::Avx512]
            .into_iter()
            .filter(|i| i.is_supported())
            .collect()
    }

    /// Best supported family.
    pub fn best() -> Isa {
        *Isa::supported().last().unwrap_or(&Isa::Scalar)
    }

    /// The family `matmul_t` uses: [`Isa::best`], or `RGR_FAST_ISA` if set and
    /// supported (an unsupported request falls back to the best below it).
    pub fn active() -> Isa {
        static ACTIVE: AtomicU8 = AtomicU8::new(0);
        let code = |i: Isa| match i {
            Isa::Scalar => 1,
            Isa::Avx2 => 2,
            Isa::Avx512 => 3,
        };
        match ACTIVE.load(Ordering::Relaxed) {
            1 => return Isa::Scalar,
            2 => return Isa::Avx2,
            3 => return Isa::Avx512,
            _ => {}
        }
        let want = std::env::var("RGR_FAST_ISA")
            .ok()
            .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                "scalar" => Some(Isa::Scalar),
                "avx2" => Some(Isa::Avx2),
                "avx512" => Some(Isa::Avx512),
                _ => None,
            })
            .unwrap_or(Isa::Avx512);
        let isa = Isa::supported()
            .into_iter()
            .rfind(|&i| code(i) <= code(want))
            .unwrap_or(Isa::Scalar);
        ACTIVE.store(code(isa), Ordering::Relaxed);
        isa
    }

    /// Largest `m` handled by the streaming (decode) path.
    fn small_m(self) -> usize {
        self.mr()
    }

    /// Rows per register tile of the streaming and round-1 kernels.
    fn mr(self) -> usize {
        match self {
            Isa::Scalar => MR_SCALAR,
            Isa::Avx2 => MR_AVX2,
            Isa::Avx512 => MR_AVX512,
        }
    }
}

/// Zero-initialized `f32` buffer aligned to 64 bytes; buffers of at least
/// [`HUGE_MIN`] bytes are aligned to 2 MiB and, on Linux, advised to use
/// transparent huge pages (fewer TLB misses while streaming weights; a no-op
/// when THP is disabled). Set `RGR_NO_THP=1` to skip the advice.
struct AlignedVec {
    ptr: std::ptr::NonNull<f32>,
    len: usize,
    layout: std::alloc::Layout,
}

/// Size from which buffers get 2 MiB alignment and the THP advice.
const HUGE_MIN: usize = 4 << 20;

// SAFETY: `AlignedVec` uniquely owns its allocation (like `Vec<f32>`).
unsafe impl Send for AlignedVec {}
unsafe impl Sync for AlignedVec {}

/// `RGR_NO_THP` set to anything but `0` (or empty): no transparent huge
/// page advice for the weight, scratch and KV buffers (read once; the one
/// parse used by every allocation site).
pub(crate) fn thp_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("RGR_NO_THP").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Advises transparent huge pages for `ptr..ptr + bytes` (call before the
/// first touch, so the first faults already map huge pages) unless
/// [`thp_disabled`].
#[cfg(target_os = "linux")]
pub(crate) fn advise_huge(ptr: *mut u8, bytes: usize) {
    extern "C" {
        // libc, which std already links on Linux.
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    if thp_disabled() {
        return;
    }
    // SAFETY: `ptr..ptr+bytes` is a live allocation we own; MADV_HUGEPAGE
    // only changes the kernel's paging policy, never the contents. Failure
    // (e.g. THP compiled out) is harmless and ignored.
    unsafe {
        madvise(ptr as *mut std::ffi::c_void, bytes, MADV_HUGEPAGE);
    }
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn advise_huge(_ptr: *mut u8, _bytes: usize) {}

impl AlignedVec {
    fn zeroed(len: usize) -> Self {
        let bytes = (len * 4).max(64);
        let (align, size) = if bytes >= HUGE_MIN {
            (2 << 20, bytes.next_multiple_of(2 << 20))
        } else {
            (64, bytes.next_multiple_of(64))
        };
        let layout = std::alloc::Layout::from_size_align(size, align).expect("buffer layout");
        // SAFETY: `layout` has non-zero size.
        let raw = unsafe { std::alloc::alloc(layout) };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        if align > 64 {
            // Before the first touch, so the zeroing below faults in huge pages.
            advise_huge(raw, size);
        }
        // SAFETY: `raw` is valid for `size` bytes; zero bits are valid f32s.
        unsafe { std::ptr::write_bytes(raw, 0, size) };
        Self {
            ptr: std::ptr::NonNull::new(raw as *mut f32).expect("non-null"),
            len,
            layout,
        }
    }
    fn as_slice(&self) -> &[f32] {
        // SAFETY: the allocation holds `>= len` initialized f32s.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: as in `as_slice`, and we hold `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedVec {
    fn drop(&mut self) {
        // SAFETY: allocated in `zeroed` with exactly this layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, self.layout) }
    }
}

/// Linear weight repacked into 32-column panels (see the module docs).
pub struct PackedWeight {
    n: usize,
    k: usize,
    data: AlignedVec,
}

impl PackedWeight {
    /// Packs a row-major `[n, k]` weight.
    pub fn new(w: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(w.len(), n * k, "weight length");
        let mut data = AlignedVec::zeroed(n.div_ceil(NR) * NR * k);
        let dst = data.as_mut_slice();
        if k > 0 {
            for (jp, panel) in dst.chunks_exact_mut(NR * k).enumerate() {
                pack_panel(w, n, k, jp, panel);
            }
        }
        Self { n, k, data }
    }

    /// Same result as [`PackedWeight::new`], packing panels in parallel.
    pub fn new_parallel(w: &[f32], n: usize, k: usize, pool: &Pool) -> Self {
        assert_eq!(w.len(), n * k, "weight length");
        let panels = n.div_ceil(NR);
        let mut data = AlignedVec::zeroed(panels * NR * k);
        if k > 0 {
            let dst = SyncPtr(data.as_mut_slice().as_mut_ptr());
            let dst = &dst;
            pool.parallel_for(panels, |jp| {
                // SAFETY: panel `jp` owns the disjoint range
                // `[jp*NR*k, (jp+1)*NR*k)` of the buffer.
                let panel =
                    unsafe { std::slice::from_raw_parts_mut(dst.0.add(jp * NR * k), NR * k) };
                pack_panel(w, n, k, jp, panel);
            });
        }
        Self { n, k, data }
    }

    /// Concatenates row-major `[n_i, k]` weights along `n` and packs them:
    /// the result behaves like one `[sum n_i, k]` weight.
    pub fn from_parts(parts: &[&[f32]], k: usize) -> Self {
        let mut all = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
        for p in parts {
            assert!(
                k > 0 && p.len() % k == 0,
                "part length must be a multiple of k"
            );
            all.extend_from_slice(p);
        }
        let n = all.len().checked_div(k).unwrap_or(0);
        Self::new(&all, n, k)
    }

    /// Output features.
    pub fn n(&self) -> usize {
        self.n
    }
    /// Input features.
    pub fn k(&self) -> usize {
        self.k
    }
}

/// Writes panel `jp` (`NR * k` floats, zero-initialized) from row-major `w`.
fn pack_panel(w: &[f32], n: usize, k: usize, jp: usize, panel: &mut [f32]) {
    for c in 0..NR {
        let j = jp * NR + c;
        if j >= n {
            break;
        }
        let src = &w[j * k..(j + 1) * k];
        for (p, &v) in src.iter().enumerate() {
            panel[p * NR + c] = v;
        }
    }
}

/// Raw pointer that may be shared across pool threads; every use documents why
/// the accesses through it are disjoint.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
// SAFETY: only used to hand disjoint output regions to pool threads.
unsafe impl Sync for SyncPtr {}
unsafe impl Send for SyncPtr {}

/// What a matmul call does with the product `P = a * w^T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Epi {
    /// `out = P`.
    Store,
    /// `out += P`.
    Acc,
    /// `out[:, j] = silu(P[:, j]) * P[:, n/2 + j]`.
    SwiGlu,
}

/// `out[m, n] = a[m, k] * w^T` with the active kernel family.
pub fn matmul_t(a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32], pool: &Pool) {
    matmul_impl(a, m, k, w, out, pool, Isa::active(), Epi::Store, false);
}

/// `matmul_t` with an explicit kernel family. Panics if `isa` is not
/// supported by this CPU.
pub fn matmul_t_isa(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
) {
    matmul_impl(a, m, k, w, out, pool, isa, Epi::Store, false);
}

/// Residual-add epilogue: `out[m, n] += a[m, k] * w^T` (same kernels and
/// summation order as [`matmul_t`]; the product is added to `out` once per
/// `k` slice, so the result equals `out + matmul_t(..)` up to rounding).
pub fn matmul_t_acc(a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32], pool: &Pool) {
    matmul_impl(a, m, k, w, out, pool, Isa::active(), Epi::Acc, false);
}

/// [`matmul_t_acc`] with an explicit kernel family.
pub fn matmul_t_acc_isa(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
) {
    matmul_impl(a, m, k, w, out, pool, isa, Epi::Acc, false);
}

/// Fused SwiGLU: with `w` holding `[gate; up]` (`n = 2 * i` rows, e.g.
/// `PackedWeight::from_parts(&[w_gate, w_up], k)` or `PackedWeight::new` on
/// the row-wise concatenation, gate rows first), writes
/// `out[m, i] = silu(a * gate^T) * (a * up^T)` with
/// `silu(g) = g / (1 + exp(-g))` (computed by `ops::silu_mul`).
///
/// No special packing is needed. When `i` is a multiple of [`NR`] (e.g.
/// 2816) the gate and up tiles of one panel pair are computed together and
/// combined in cache, so the `[m, 2i]` intermediate is never written;
/// otherwise this falls back to `matmul_t` into a temporary plus `silu_mul`.
/// Panics if `w.n()` is odd.
pub fn matmul_t_swiglu(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
) {
    matmul_impl(a, m, k, w, out, pool, Isa::active(), Epi::SwiGlu, false);
}

/// [`matmul_t_swiglu`] with an explicit kernel family.
pub fn matmul_t_swiglu_isa(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
) {
    matmul_impl(a, m, k, w, out, pool, isa, Epi::SwiGlu, false);
}

/// Round-1 kernels (AVX-512 `8 x 32` tile, dynamic panel chunks, unpacked
/// activations) kept for A/B benchmarking only: same contract as
/// [`matmul_t_isa`]. `RGR_GEMM_R1=1` makes every call use them.
#[doc(hidden)]
pub fn matmul_t_round1(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
) {
    matmul_impl(a, m, k, w, out, pool, isa, Epi::Store, true);
}

/// `RGR_GEMM_R1=1`: route every call through the round-1 kernels.
fn force_round1() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RGR_GEMM_R1").is_ok_and(|s| s.trim() == "1"))
}

#[allow(clippy::too_many_arguments)]
fn matmul_impl(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
    epi: Epi,
    round1: bool,
) {
    assert_eq!(k, w.k, "inner dimension");
    assert_eq!(a.len(), m * k, "input length");
    assert!(
        isa.is_supported(),
        "kernel family {isa:?} not supported by this CPU"
    );
    let n = w.n;
    let n_out = if epi == Epi::SwiGlu {
        assert!(
            n.is_multiple_of(2),
            "swiglu weight must hold [gate; up] (even n)"
        );
        n / 2
    } else {
        n
    };
    assert_eq!(out.len(), m * n_out, "output length");
    let round1 = round1 || force_round1();
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        // P = 0; silu(0) * 0 = 0.
        if epi != Epi::Acc {
            out.fill(0.0);
        }
        return;
    }
    let small = m <= isa.small_m();
    if epi == Epi::SwiGlu
        && (!n_out.is_multiple_of(NR) || !(small || (isa == Isa::Avx512 && !round1)))
    {
        // Unfused fallback: full product (into a reused per-thread buffer,
        // so repeated calls do not page-fault a fresh allocation), then the
        // activation per row.
        thread_local! {
            static TMP: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let mut tmp = TMP.with(|t| t.take());
        tmp.resize(m * n, 0.0);
        matmul_impl(a, m, k, w, &mut tmp, pool, isa, Epi::Store, round1);
        for (r, o) in out.chunks_exact_mut(n_out).enumerate() {
            let row = &tmp[r * n..(r + 1) * n];
            crate::ops::silu_mul(&row[..n_out], &row[n_out..], o);
        }
        TMP.with(|t| t.set(tmp));
        return;
    }
    if small {
        streaming(a, m, k, w, out, pool, isa, epi);
    } else if isa == Isa::Avx512 && !round1 {
        #[cfg(target_arch = "x86_64")]
        prefill_avx512(a, m, k, w, out, pool, epi);
    } else {
        prefill_r1(a, m, k, w, out, pool, isa, epi == Epi::Acc);
    }
}

/// Small-`m` path (decode): each panel is streamed once from memory against
/// all `m` rows (the rows stay in L1); panels are split dynamically across
/// threads in chunks. For `SwiGlu`, one work item is a (gate, up) panel pair.
#[allow(clippy::too_many_arguments)]
fn streaming(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
    epi: Epi,
) {
    let n = w.n;
    let panels = n.div_ceil(NR);
    let items = if epi == Epi::SwiGlu {
        panels / 2
    } else {
        panels
    };
    let threads = pool.threads();
    let wp = w.data.as_slice().as_ptr() as usize;
    let ap = a.as_ptr() as usize;
    let outp = SyncPtr(out.as_mut_ptr());
    let outp = &outp;
    // Small chunks (a panel takes ~10 to 30 us to stream on one core): the
    // tail where some threads idle is at most one chunk; claims are cheap.
    let chunk = items.div_ceil(threads * 8).clamp(1, 4);
    pool.parallel_for_chunks(items, chunk, |range| {
        for jp in range {
            // SAFETY: panel `jp` (and `jp + items` for SwiGlu) lies within
            // `w.data` (`panels*NR*k` floats); rows of `a` are `k` long; the
            // item writes columns `[jp*NR, jp*NR+ncols)` of `m` rows of
            // `out` (row stride `n`, or `n/2` for SwiGlu), disjoint across
            // items; `isa` is supported (checked by the caller).
            unsafe {
                let b = (wp as *const f32).add(jp * NR * k);
                let a = ap as *const f32;
                if epi == Epi::SwiGlu {
                    debug_assert!(m <= SMALL_M_MAX);
                    let half = n / 2;
                    let mut tmp = [0.0f32; SMALL_M_MAX * 2 * NR];
                    let t = tmp.as_mut_ptr();
                    let bu = b.add(items * NR * k);
                    tile(isa, m, k, a, k, b, t, 2 * NR, NR, false, b, 0);
                    tile(isa, m, k, a, k, bu, t.add(NR), 2 * NR, NR, false, b, 0);
                    for r in 0..m {
                        let g = &tmp[r * 2 * NR..r * 2 * NR + NR];
                        let u = &tmp[r * 2 * NR + NR..(r + 1) * 2 * NR];
                        let o = std::slice::from_raw_parts_mut(outp.0.add(r * half + jp * NR), NR);
                        crate::ops::silu_mul(g, u, o);
                    }
                } else {
                    let ncols = NR.min(n - jp * NR);
                    let c = outp.0.add(jp * NR);
                    tile(isa, m, k, a, k, b, c, n, ncols, epi == Epi::Acc, b, 0);
                }
            }
        }
    });
}

/// Single-thread `m = 1` products over a range of work items, for callers
/// that partition a GEMV across a [`Pool::gang`] themselves (the decoder's
/// decode step). Same kernels, same per-column summation order as
/// [`matmul_t`] / [`matmul_t_acc`] / [`matmul_t_swiglu`] with `m = 1`, so
/// results are bit-identical whatever the partition.
pub(crate) mod gemv {
    use super::*;

    /// Work items of `w` for [`range`] (32-column panels).
    pub(crate) fn items(w: &PackedWeight) -> usize {
        w.n.div_ceil(NR)
    }

    /// Work items of `w` for [`swiglu_range`] ((gate, up) panel pairs), or
    /// `None` when the fused epilogue does not apply (`n / 2` not a multiple
    /// of [`NR`]).
    pub(crate) fn swiglu_items(w: &PackedWeight) -> Option<usize> {
        (w.n.is_multiple_of(2) && (w.n / 2).is_multiple_of(NR)).then_some(w.n / 2 / NR)
    }

    /// `out[j] (+)= a . w[j]` for the columns `j` of panels `items`.
    ///
    /// # Safety
    /// `a` readable for `w.k()` floats; `out` writable for `w.n()` floats;
    /// `items.end <= items(w)`; no other thread accesses the written columns
    /// concurrently.
    pub(crate) unsafe fn range(
        a: *const f32,
        w: &PackedWeight,
        items: std::ops::Range<usize>,
        out: *mut f32,
        acc: bool,
    ) {
        let (n, k) = (w.n, w.k);
        let isa = Isa::active();
        let wp = w.data.as_slice().as_ptr();
        for jp in items {
            let ncols = NR.min(n - jp * NR);
            // SAFETY: panel `jp` lies within `w.data`; caller contract.
            unsafe {
                let b = wp.add(jp * NR * k);
                tile(isa, 1, k, a, k, b, out.add(jp * NR), n, ncols, acc, b, 0);
            }
        }
    }

    /// `out[j] = silu(a . gate[j]) * (a . up[j])` for the columns of gate
    /// panels `items` (see [`swiglu_items`]).
    ///
    /// # Safety
    /// As in [`range`], with `out` writable for `w.n() / 2` floats and
    /// `items.end <= swiglu_items(w)`.
    pub(crate) unsafe fn swiglu_range(
        a: *const f32,
        w: &PackedWeight,
        items: std::ops::Range<usize>,
        out: *mut f32,
    ) {
        let k = w.k;
        let half_items = w.n / 2 / NR;
        let isa = Isa::active();
        let wp = w.data.as_slice().as_ptr();
        let mut tmp = [0.0f32; 2 * NR];
        let t = tmp.as_mut_ptr();
        for jp in items {
            // SAFETY: gate panel `jp` and up panel `jp + half_items` lie
            // within `w.data`; caller contract for `a` and `out`.
            unsafe {
                let b = wp.add(jp * NR * k);
                let bu = wp.add((jp + half_items) * NR * k);
                tile(isa, 1, k, a, k, b, t, 2 * NR, NR, false, b, 0);
                tile(isa, 1, k, a, k, bu, t.add(NR), 2 * NR, NR, false, b, 0);
                let o = std::slice::from_raw_parts_mut(out.add(jp * NR), NR);
                crate::ops::silu_mul(&tmp[..NR], &tmp[NR..], o);
            }
        }
    }

    /// Start of panel `item` of `w` (for prefetching; never dereferenced
    /// here).
    pub(crate) fn panel_ptr(w: &PackedWeight, item: usize) -> *const u8 {
        (w.data.as_slice().as_ptr() as *const u8).wrapping_add(item * panel_bytes(w))
    }

    /// Bytes per panel of `w`.
    pub(crate) fn panel_bytes(w: &PackedWeight) -> usize {
        NR * w.k * 4
    }
}

/// Round-1 prefill path (used for AVX2 / scalar, and for AVX-512 under
/// `RGR_GEMM_R1=1`): one dispatch; chunks of panels are processed in
/// parallel. Inside a chunk, for each `KC = 256` slice of `k`, each panel's
/// `KC x 32` micro-panel is multiplied against every `mr x KC` block of
/// rows of `a`, accumulating into the output tile; the next micro-panel is
/// software-prefetched into L2 meanwhile. With `acc`, the product is added
/// to `out`.
#[allow(clippy::too_many_arguments)]
fn prefill_r1(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    isa: Isa,
    acc: bool,
) {
    let n = w.n;
    let panels = n.div_ceil(NR);
    let threads = pool.threads();
    let mr = isa.mr();
    let wp = w.data.as_slice().as_ptr() as usize;
    let ap = a.as_ptr() as usize;
    let outp = SyncPtr(out.as_mut_ptr());
    let outp = &outp;
    let nib = m.div_ceil(mr);
    let nq = k.div_ceil(KC);
    let chunk = panels.div_ceil(threads * 4).clamp(1, 8);
    pool.parallel_for_chunks(panels, chunk, |range| {
        for q in 0..nq {
            let pc = q * KC;
            let kc = KC.min(k - pc);
            for jp in range.clone() {
                let ncols = NR.min(n - jp * NR);
                // Next B micro-panel this task will touch (weights are
                // usually cold in DRAM): prefetch it into L2 while the
                // current one is used, spread over the row blocks.
                let next = if jp + 1 < range.end {
                    Some((jp + 1, pc, kc))
                } else if q + 1 < nq {
                    Some((range.start, pc + KC, KC.min(k - pc - KC)))
                } else {
                    None
                };
                let (pf_base, pf_total) = match next {
                    Some((njp, npc, nkc)) => (
                        (wp as *const f32).wrapping_add(njp * NR * k + npc * NR),
                        nkc * NR / 16,
                    ),
                    None => ((wp as *const f32), 0),
                };
                let pf_per = pf_total.div_ceil(nib);
                for ib in 0..nib {
                    let r0 = ib * mr;
                    let mrb = mr.min(m - r0);
                    let pf_from = (ib * pf_per).min(pf_total);
                    let pf_lines = pf_per.min(pf_total - pf_from);
                    let pf = pf_base.wrapping_add(pf_from * 16);
                    // SAFETY: rows `r0..r0+mrb`, columns `pc..pc+kc` of `a` and
                    // the `kc x NR` micro-panel are in bounds; the output tile
                    // (rows r0.., columns of panel jp) is written only by the
                    // task owning panel jp; `isa` is supported.
                    unsafe {
                        let a_blk = (ap as *const f32).add(r0 * k + pc);
                        let b = (wp as *const f32).add(jp * NR * k + pc * NR);
                        let c = outp.0.add(r0 * n + jp * NR);
                        tile(
                            isa,
                            mrb,
                            kc,
                            a_blk,
                            k,
                            b,
                            c,
                            n,
                            ncols,
                            q > 0 || acc,
                            pf,
                            pf_lines,
                        );
                    }
                }
            }
        }
    });
}

/// Maximum rows per register tile of the AVX-512 prefill kernel (`14 x 32`:
/// 28 zmm accumulators, 2 B vectors, 1 broadcast register).
const MR512: usize = 14;
/// `k` group of the packed activation layout (see [`prefill_avx512`]).
const KG: usize = 16;
/// Default maximum `k` slice of the AVX-512 prefill path.
const KC512: usize = 1024;

/// First row of row block `ib` of `nib` balanced blocks over `m` rows
/// (`nib = m.div_ceil(MR512)`: every block has `m / nib` or one more rows,
/// at most [`MR512`]; e.g. `m = 128`: 8 blocks of 13 and 2 of 12).
fn block_start(ib: usize, nib: usize, m: usize) -> usize {
    ib * m / nib
}

/// `k` slice length of the AVX-512 prefill path: `RGR_GEMM_KC` (rounded to
/// a multiple of [`KG`]) or [`KC512`]; `k` is cut into equal slices of at
/// most that length.
fn kc_slice(k: usize) -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let over = TUNE_KC.load(Ordering::Relaxed);
    let max = if over > 0 { over.max(KG).next_multiple_of(KG) } else { *MAX.get_or_init(|| {
        std::env::var("RGR_GEMM_KC")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|v| v.max(KG).next_multiple_of(KG))
            .unwrap_or(KC512)
    }) };
    let nq = k.div_ceil(max);
    k.div_ceil(nq).next_multiple_of(KG)
}

/// How the AVX-512 prefill path reads the activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum APack {
    /// Pick per call (see [`APack::choose`]).
    Auto,
    /// Each thread packs its own copy, block by block: the first kernel
    /// call that uses a block copies it while computing (`MODE_PACK`).
    Private,
    /// Broadcast straight from the row-major input.
    Unpacked,
}

impl APack {
    /// `RGR_GEMM_APACK=auto|private|none` (default auto).
    fn from_env() -> APack {
        static V: std::sync::OnceLock<APack> = std::sync::OnceLock::new();
        match TUNE_APACK.load(Ordering::Relaxed) {
            1 => return APack::Auto,
            2 => return APack::Private,
            3 => return APack::Unpacked,
            _ => {}
        }
        *V.get_or_init(|| match std::env::var("RGR_GEMM_APACK").as_deref() {
            Ok("private") => APack::Private,
            Ok("none") => APack::Unpacked,
            _ => APack::Auto,
        })
    }

    /// Unpacked when the rows of a 12-row block spread over the 64 L1 sets
    /// (at most 3 rows per set, so a block's lines plus the weight stream
    /// fit the 12 ways: e.g. `k = 2816`), private packing otherwise (e.g.
    /// `k = 1024`: every row of the block maps to the same set, measured
    /// 1-7% slower unpacked). Packing is fused into the first kernel call per
    /// block (two extra vector ops per 16 FMAs, source prefetched), so its
    /// cost is small; a private copy per thread avoids fetching a packed copy
    /// written by another core.
    fn choose(self, k: usize) -> APack {
        match self {
            APack::Auto => {
                // Set step between consecutive rows, in 64-byte lines.
                let step = (k * 4 / 64) % 64;
                let period = if !k.is_multiple_of(16) {
                    64
                } else {
                    64 / gcd(step, 64)
                };
                if period >= 4 {
                    APack::Unpacked
                } else {
                    APack::Private
                }
            }
            x => x,
        }
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// One cache-line pair per value (no false sharing between thread cursors).
#[repr(align(128))]
struct Padded<T>(T);

/// Per-calling-thread reusable buffers of the AVX-512 prefill path.
#[derive(Default)]
struct Scratch {
    /// Private packed activations, one `m * k`-ish copy per thread.
    apk: Option<AlignedVec>,
    /// Per-thread work ranges, `front | back << 32`.
    ranges: Vec<Padded<AtomicU64>>,
    /// Per-thread SwiGlu epilogue tiles (`G x 3 x m x NR` each).
    epi: Option<AlignedVec>,
}

impl Scratch {
    /// Pointer to at least `len` floats of `slot` (grown if needed).
    fn buf(slot: &mut Option<AlignedVec>, len: usize) -> *mut f32 {
        if slot.as_ref().is_none_or(|v| v.len < len) {
            *slot = Some(AlignedVec::zeroed(len));
        }
        slot.as_mut()
            .map_or(std::ptr::null_mut(), |v| v.ptr.as_ptr())
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// Takes the next work item for thread `t`: the front of its own range, or
/// else the back of another thread's range (work stealing). Returns the
/// item and whether it came from the thread's own range.
fn next_item(ranges: &[Padded<AtomicU64>], t: usize) -> Option<(usize, bool)> {
    let unpack = |s: u64| ((s & 0xffff_ffff) as usize, (s >> 32) as usize);
    let own = &ranges[t].0;
    let mut s = own.load(Ordering::Acquire);
    loop {
        let (f, b) = unpack(s);
        if f >= b {
            break;
        }
        match own.compare_exchange_weak(s, s + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some((f, true)),
            Err(x) => s = x,
        }
    }
    let tn = ranges.len();
    for d in 1..tn {
        let r = &ranges[(t + d) % tn].0;
        let mut s = r.load(Ordering::Acquire);
        loop {
            let (f, b) = unpack(s);
            if f >= b {
                break;
            }
            match r.compare_exchange_weak(s, s - (1 << 32), Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some((b - 1, false)),
                Err(x) => s = x,
            }
        }
    }
    None
}

/// AVX-512 prefill path (`m > 8`).
///
/// - Rows are cut into `m.div_ceil(14)` balanced blocks of at most
///   [`MR512`] rows (see [`block_start`]).
/// - Work items are output panels (`NR = 32` columns, all of `k`), split
///   into two row segments when there are at least 4 row blocks (finer load
///   balancing). For SwiGlu a panel is a (gate, up) pair.
///   Thread `t` owns a contiguous range of items (each thread streams its
///   own contiguous part of the weight; every weight byte is read from
///   memory once), takes items from its front and, when done, steals from
///   the back of the other ranges (robust to a preempted thread).
/// - `k` is cut into equal slices of at most [`KC512`] (`RGR_GEMM_KC`).
///   Per item: for each slice, the `kc x 32` weight micro-panel is
///   multiplied against every row block of the segment with the `rows x 32`
///   kernel (16-step unrolled `k` groups), accumulating into a per-thread
///   contiguous `m x 32` tile (row stride 128 bytes: the output's row
///   stride is a multiple of 4 KiB for the decoder's shapes, so its tile
///   rows would all share one L1 set); the next micro-panel the thread will
///   use is prefetched into L2 meanwhile, spread over the row blocks. After
///   the last slice the epilogue (store, residual add or SwiGLU) writes the
///   segment's rows of the output.
/// - Activations (see [`APack`]): broadcast from the row-major input, or
///   from a private per-thread copy laid out as `[k/KG][rows][KG]`
///   (contiguous 64-byte row segments: no 4 KiB-stride L1 set conflicts),
///   written by the first kernel call that uses each block (the copy is
///   fused into the kernel). No extra dispatch or barrier either way.
/// - Each output element is computed by one kernel call per slice, the
///   slices summed in order, then the epilogue: results are bitwise
///   independent of the thread count.
#[cfg(target_arch = "x86_64")]
fn prefill_avx512(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    epi: Epi,
) {
    if prefill_variant() == 3 {
        return prefill_avx512_r3(a, m, k, w, out, pool, epi);
    }
    let n = w.n;
    let panels = n.div_ceil(NR);
    // "Panels" below are gate panels for SwiGlu (up panel = + `parts_off`).
    let (npan, parts_off, nparts) = if epi == Epi::SwiGlu {
        (panels / 2, panels / 2, 2)
    } else {
        (panels, 0, 1)
    };
    let threads = pool.threads();
    let kcs = kc_slice(k);
    let nq = k.div_ceil(kcs);
    let nib = m.div_ceil(MR512);
    let nseg = if nib >= 4 { 2 } else { 1 };
    let items = npan * nseg;
    let mode = APack::from_env().choose(k);
    // Packed copy size: full slices plus the last one rounded up to KG.
    let last_kc = k - (nq - 1) * kcs;
    let apk_len = m * ((nq - 1) * kcs + last_kc.next_multiple_of(KG));
    // Per thread: `nparts` accumulation tiles of `m x NR` (gate and up for
    // SwiGlu), plus the SwiGlu result tile.
    let ct_stride = (nparts + usize::from(epi == Epi::SwiGlu)) * m * NR;
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        let sc = &mut *sc;
        let apk = if mode == APack::Private {
            Scratch::buf(&mut sc.apk, apk_len * threads) as usize
        } else {
            0
        };
        let ctb = Scratch::buf(&mut sc.epi, threads * ct_stride) as usize;
        if sc.ranges.len() < threads {
            sc.ranges.resize_with(threads, || Padded(AtomicU64::new(0)));
        }
        for (t, r) in sc.ranges[..threads].iter().enumerate() {
            let (f, b) = (items * t / threads, items * (t + 1) / threads);
            r.0.store(f as u64 | (b as u64) << 32, Ordering::Relaxed);
        }
        let ranges = &sc.ranges[..threads];
        let wp = w.data.as_slice().as_ptr() as usize;
        let ap = a.as_ptr() as usize;
        let outp = out.as_mut_ptr() as usize;
        let half = n / 2;
        let call_t0 = std::time::Instant::now();

        pool.broadcast(|t| {
            let st = call_t0.elapsed().as_nanos() as u64;
            let mut n_own = 0u64;
            let mut n_steal = 0u64;
            // Threads start at different row blocks (spreads the packing
            // and the first reads of shared input lines).
            let rot = t * nib / threads;
            let apk_t = (apk as *mut f32).wrapping_add(t * apk_len);
            let mut packed = vec![false; if mode == APack::Private { nq * nib } else { 0 }];
            let ct = (ctb as *mut f32).wrapping_add(t * ct_stride);
            while let Some((it, own)) = next_item(ranges, t) {
                if own { n_own += 1 } else { n_steal += 1 }
                let (p, seg) = (it / nseg, it % nseg);
                let (ib0, ib1) = (nib * seg / nseg, nib * (seg + 1) / nseg);
                let nb = ib1 - ib0;
                // Next panel this thread most likely streams (its own range
                // is processed in order).
                let next = if own {
                    let s = ranges[t].0.load(Ordering::Relaxed);
                    let b = (s >> 32) as usize;
                    ((p + 1) * nseg < b).then_some(p + 1)
                } else {
                    None
                };
                for q in 0..nq {
                    let pc = q * kcs;
                    let kc = kcs.min(k - pc);
                    let kcp = kc.next_multiple_of(KG);
                    // Next micro-panel in this thread's order.
                    let pf_at = if q + 1 < nq {
                        Some((p, pc + kcs))
                    } else if seg + 1 == nseg {
                        next.map(|x| (x, 0))
                    } else {
                        None
                    };
                    let pf_kc = pf_at.map_or(0, |(_, ppc)| kcs.min(k - ppc));
                    let pf_total = pf_kc * NR / 16;
                    let pf_per = pf_total.div_ceil(nb);
                    for idx in 0..nb {
                        let ib = ib0 + (rot + idx) % nb;
                        let r0 = block_start(ib, nib, m);
                        let rows = block_start(ib + 1, nib, m) - r0;
                        // First use of this block by this thread: the
                        // first kernel call packs it on the fly.
                        let pack_now = mode == APack::Private && !packed[q * nib + ib];
                        if pack_now {
                            packed[q * nib + ib] = true;
                        }
                        let pf_from = (idx * pf_per).min(pf_total);
                        let pf_lines = pf_per.min(pf_total - pf_from);
                        for part in 0..nparts {
                            let panel = p + part * parts_off;
                            let pf = match pf_at {
                                Some((pp, ppc)) => (wp as *const f32).wrapping_add(
                                    (pp + part * parts_off) * NR * k + ppc * NR + pf_from * 16,
                                ),
                                None => wp as *const f32,
                            };
                            // SAFETY: the activation block (row-major in
                            // `a`, or packed above by this thread) and the
                            // `kc x NR` micro-panel of `panel` are in
                            // bounds; the tile rows `r0..r0+rows` of part
                            // `part` belong to this thread.
                            unsafe {
                                let src = (ap as *const f32).add(r0 * k + pc);
                                let (kmode, apb) = if mode != APack::Private {
                                    (x86::MODE_ROW, src)
                                } else if pack_now && part == 0 {
                                    (
                                        x86::MODE_PACK,
                                        apk_t.add(q * m * kcs + r0 * kcp) as *const f32,
                                    )
                                } else {
                                    (
                                        x86::MODE_PACKED,
                                        apk_t.add(q * m * kcs + r0 * kcp) as *const f32,
                                    )
                                };
                                let b = (wp as *const f32).add(panel * NR * k + pc * NR);
                                let tile = ct.add(part * m * NR + r0 * NR);
                                // Output: the thread's tile (SwiGlu, or not
                                // the last slice), else the output rows,
                                // adding the tile of the earlier slices.
                                let (c, ldc, ncols, accumulate, cin) =
                                    if epi == Epi::SwiGlu || q + 1 < nq {
                                        (tile, NR, NR, q > 0, std::ptr::null())
                                    } else {
                                        (
                                            (outp as *mut f32).add(r0 * n + panel * NR),
                                            n,
                                            NR.min(n - panel * NR),
                                            epi == Epi::Acc,
                                            if q > 0 { tile as *const f32 } else { std::ptr::null() },
                                        )
                                    };
                                x86::pk_avx512_dyn(
                                    kmode,
                                    rows,
                                    kc,
                                    apb,
                                    k,
                                    src,
                                    b,
                                    c,
                                    ldc,
                                    ncols,
                                    accumulate,
                                    cin,
                                    pf,
                                    if pf_at.is_some() { pf_lines } else { 0 },
                                );
                            }
                        }
                    }
                }
                // SwiGlu epilogue for this segment's rows.
                if epi == Epi::SwiGlu {
                    let (r_lo, r_hi) = (block_start(ib0, nib, m), block_start(ib1, nib, m));
                    let len = (r_hi - r_lo) * NR;
                    // SAFETY: this thread's tiles hold `m x NR` floats each
                    // (gate, up, result); output rows `r_lo..r_hi`, columns
                    // `[p*NR, p*NR+NR)` belong to this item only.
                    unsafe {
                        let gate = std::slice::from_raw_parts(ct.add(r_lo * NR), len);
                        let up = std::slice::from_raw_parts(ct.add((m + r_lo) * NR), len);
                        let res = std::slice::from_raw_parts_mut(ct.add((2 * m + r_lo) * NR), len);
                        crate::ops::silu_mul(gate, up, res);
                        for (r, row) in (r_lo..r_hi).zip(res.chunks_exact(NR)) {
                            std::ptr::copy_nonoverlapping(
                                row.as_ptr(),
                                (outp as *mut f32).add(r * half + p * NR),
                                NR,
                            );
                        }
                    }
                }
            }
            let en = call_t0.elapsed().as_nanos() as u64;
            if t < 8 {
                TRACE[t][0].fetch_add(st, Ordering::Relaxed);
                TRACE[t][1].fetch_add(en, Ordering::Relaxed);
                TRACE[t][2].fetch_add(n_own, Ordering::Relaxed);
                TRACE[t][3].fetch_add(n_steal, Ordering::Relaxed);
            }
        });
        TRACE[8][0].fetch_add(call_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        TRACE[8][1].fetch_add(1, Ordering::Relaxed);
    });
}

static PREFILL_VARIANT: AtomicU8 = AtomicU8::new(0);
static TUNE_KC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TUNE_APACK: AtomicU8 = AtomicU8::new(0);
/// A/B only: overrides `RGR_GEMM_KC` (`kc_max > 0`) and `RGR_GEMM_APACK`
/// (`apack`: 0 = env, 1 = auto, 2 = private, 3 = none).
#[doc(hidden)]
pub fn set_prefill_tuning(kc_max: usize, apack: u8) {
    TUNE_KC.store(kc_max, Ordering::Relaxed);
    TUNE_APACK.store(apack, Ordering::Relaxed);
}
/// A/B only: `3` selects the round-3 AVX-512 prefill path, anything else the
/// current one.
#[doc(hidden)]
pub fn set_prefill_variant(v: u8) {
    PREFILL_VARIANT.store(v, Ordering::Relaxed);
}
fn prefill_variant() -> u8 {
    PREFILL_VARIANT.load(Ordering::Relaxed)
}


#[cfg(target_arch = "x86_64")]
const MR512_R3: usize = 12;

/// Round-3 AVX-512 prefill path (A/B only, see `set_prefill_variant`).
///
/// - Work items are output panels (`NR = 32` columns, all of `k`), split
///   into two row segments when `k` fits one slice (finer load balancing);
///   the loops support groups of `g` panels per item, currently 1. For
///   SwiGlu a panel is a (gate, up) pair.
///   Thread `t` owns a contiguous range of items (each thread streams its
///   own contiguous part of the weight; every weight byte is read from
///   memory once), takes items from its front and, when done, steals from
///   the back of the other ranges (robust to a preempted thread).
/// - `k` is cut into equal slices of at most [`KC512`] (one slice for
///   `k = 1024`, three for 2816). Per item: for each slice, for each panel,
///   the `kc x 32` weight micro-panel (from L2) is multiplied against every
///   block of [`MR512_R3`] rows with the `12 x 32` kernel; the next
///   micro-panel the thread will use is prefetched into L2 meanwhile,
///   spread over the row blocks.
/// - Activations (see [`APack`]): broadcast from the row-major input, or
///   from a private per-thread copy laid out as `[k/KG][rows][KG]`
///   (contiguous 64-byte row segments: no 4 KiB-stride L1 set conflicts),
///   written by the first kernel call that uses each block (the copy is
///   fused into the kernel). No extra dispatch or barrier either way.
/// - Each output element is computed by one kernel call per slice in a
///   fixed order: results are bitwise independent of the thread count.
#[cfg(target_arch = "x86_64")]
fn prefill_avx512_r3(
    a: &[f32],
    m: usize,
    k: usize,
    w: &PackedWeight,
    out: &mut [f32],
    pool: &Pool,
    epi: Epi,
) {
    let n = w.n;
    let panels = n.div_ceil(NR);
    // "Panels" below are gate panels for SwiGlu (up panel = + `parts_off`).
    let (npan, parts_off) = if epi == Epi::SwiGlu {
        (panels / 2, panels / 2)
    } else {
        (panels, 0)
    };
    let threads = pool.threads();
    let kcs = kc_slice(k);
    let nq = k.div_ceil(kcs);
    // Panels per work item. Groups of 4 (reusing each activation slice
    // across panels while it is in L2) measured ~3% faster on a quiet
    // machine for k = 2816 but up to 25% slower under contention (coarse
    // items balance badly), so one panel per item.
    let g = 1;
    let ngroups = npan.div_ceil(g);
    let nib = m.div_ceil(MR512_R3);
    // Row segments per panel: finer items for load balancing (a thread that
    // starts late or runs slow is covered by stealing half a panel). Only
    // with one k slice: with several, the second segment would re-stream
    // the group's weights after they left L2.
    let nseg = if nib >= 4 && nq == 1 { 2 } else { 1 };
    let items = ngroups * nseg;
    let mode = APack::from_env().choose(k);
    // Packed copy size: full slices plus the last one rounded up to KG.
    let last_kc = k - (nq - 1) * kcs;
    let apk_len = m * ((nq - 1) * kcs + last_kc.next_multiple_of(KG));
    // SwiGlu: per thread and per panel of a group, `m x NR` gate, up and
    // result tiles (gate and up accumulated over the k slices; one
    // `silu_mul` call per segment of rows, then rows copied out).
    let ep_stride = g * m * 3 * NR;
    let epi_len = if epi == Epi::SwiGlu {
        threads * ep_stride
    } else {
        0
    };
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        let sc = &mut *sc;
        let apk = if mode == APack::Private {
            Scratch::buf(&mut sc.apk, apk_len * threads) as usize
        } else {
            0
        };
        let epib = if epi_len > 0 {
            Scratch::buf(&mut sc.epi, epi_len) as usize
        } else {
            0
        };
        if sc.ranges.len() < threads {
            sc.ranges.resize_with(threads, || Padded(AtomicU64::new(0)));
        }
        for (t, r) in sc.ranges[..threads].iter().enumerate() {
            let (f, b) = (items * t / threads, items * (t + 1) / threads);
            r.0.store(f as u64 | (b as u64) << 32, Ordering::Relaxed);
        }
        let ranges = &sc.ranges[..threads];
        let wp = w.data.as_slice().as_ptr() as usize;
        let ap = a.as_ptr() as usize;
        let outp = out.as_mut_ptr() as usize;
        let half = n / 2;

        pool.broadcast(|t| {
            // Threads start at different row blocks (spreads the packing
            // and the first reads of shared input lines).
            let rot = t * nib / threads;
            let apk_t = (apk as *mut f32).wrapping_add(t * apk_len);
            let mut packed = vec![false; if mode == APack::Private { nq * nib } else { 0 }];
            let ep_t = (epib as *mut f32).wrapping_add(t * ep_stride);
            while let Some((it, own)) = next_item(ranges, t) {
                let (pg, seg) = (it / nseg, it % nseg);
                let p0 = pg * g;
                let p1 = (p0 + g).min(npan);
                let (ib0, ib1) = (nib * seg / nseg, nib * (seg + 1) / nseg);
                let nb = ib1 - ib0;
                // First panel of the next group this thread most likely
                // runs (its own range is processed in order).
                let next = if own {
                    let s = ranges[t].0.load(Ordering::Relaxed);
                    let b = (s >> 32) as usize;
                    ((pg + 1) * nseg < b).then_some((pg + 1) * g)
                } else {
                    None
                };
                for q in 0..nq {
                    let pc = q * kcs;
                    let kc = kcs.min(k - pc);
                    let kcp = kc.next_multiple_of(KG);
                    for p in p0..p1 {
                        let ep = ep_t.wrapping_add((p - p0) * m * 3 * NR);
                        // Next micro-panel in this thread's order.
                        let pf_at = if p + 1 < p1 {
                            Some((p + 1, pc))
                        } else if q + 1 < nq {
                            Some((p0, pc + kcs))
                        } else {
                            next.map(|x| (x, 0))
                        };
                        let pf_kc = pf_at.map_or(0, |(_, ppc)| kcs.min(k - ppc));
                        let pf_total = pf_kc * NR / 16;
                        let pf_per = pf_total.div_ceil(nib);
                        let nparts = if epi == Epi::SwiGlu { 2 } else { 1 };
                        for idx in 0..nb {
                            let ib = ib0 + (rot + idx) % nb;
                            let r0 = ib * MR512_R3;
                            let rows = MR512_R3.min(m - r0);
                            // First use of this block by this thread:
                            // the first kernel call packs it on the fly.
                            let pack_now = mode == APack::Private && !packed[q * nib + ib];
                            if pack_now {
                                packed[q * nib + ib] = true;
                            }
                            let pf_from = (ib * pf_per).min(pf_total);
                            let pf_lines = pf_per.min(pf_total - pf_from);
                            for part in 0..nparts {
                                let panel = p + part * parts_off;
                                let pf = match pf_at {
                                    Some((pp, ppc)) => (wp as *const f32).wrapping_add(
                                        (pp + part * parts_off) * NR * k + ppc * NR + pf_from * 16,
                                    ),
                                    None => wp as *const f32,
                                };
                                // SAFETY: the activation block (row-major in
                                // `a`, or packed above by this thread) and
                                // the `kc x NR` micro-panel of `panel` are in
                                // bounds; the output tile (rows `r0..r0+rows`
                                // of this panel's columns, or this thread's
                                // epilogue tile) is written only by the
                                // thread that took this item.
                                unsafe {
                                    let src = (ap as *const f32).add(r0 * k + pc);
                                    let (kmode, apb) = if mode != APack::Private {
                                        (x86::MODE_ROW, src)
                                    } else if pack_now && part == 0 {
                                        (
                                            x86::MODE_PACK,
                                            apk_t.add(q * m * kcs + r0 * kcp) as *const f32,
                                        )
                                    } else {
                                        (
                                            x86::MODE_PACKED,
                                            apk_t.add(q * m * kcs + r0 * kcp) as *const f32,
                                        )
                                    };
                                    let b = (wp as *const f32).add(panel * NR * k + pc * NR);
                                    let (c, ldc, ncols, accumulate) = if epi == Epi::SwiGlu {
                                        (ep.add(part * m * NR + r0 * NR), NR, NR, q > 0)
                                    } else {
                                        (
                                            (outp as *mut f32).add(r0 * n + panel * NR),
                                            n,
                                            NR.min(n - panel * NR),
                                            q > 0 || epi == Epi::Acc,
                                        )
                                    };
                                    x86::pk_avx512_dyn_r3(
                                        kmode,
                                        rows,
                                        kc,
                                        apb,
                                        k,
                                        src,
                                        b,
                                        c,
                                        ldc,
                                        ncols,
                                        accumulate,
                                        pf,
                                        if pf_at.is_some() { pf_lines } else { 0 },
                                    );
                                }
                            }
                        }
                        if epi == Epi::SwiGlu && q + 1 == nq {
                            let (r_lo, r_hi) = (ib0 * MR512_R3, (ib1 * MR512_R3).min(m));
                            let len = (r_hi - r_lo) * NR;
                            // SAFETY: this thread's tiles for panel `p` hold
                            // `m x NR` floats each (gate, up, result); output
                            // rows `r_lo..r_hi`, columns `[p*NR, p*NR+NR)`
                            // belong to this item only.
                            unsafe {
                                let gt = std::slice::from_raw_parts(ep.add(r_lo * NR), len);
                                let up = std::slice::from_raw_parts(ep.add((m + r_lo) * NR), len);
                                let res = std::slice::from_raw_parts_mut(
                                    ep.add((2 * m + r_lo) * NR),
                                    len,
                                );
                                crate::ops::silu_mul(gt, up, res);
                                for (r, row) in (r_lo..r_hi).zip(res.chunks_exact(NR)) {
                                    std::ptr::copy_nonoverlapping(
                                        row.as_ptr(),
                                        (outp as *mut f32).add(r * half + p * NR),
                                        NR,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        });
    });
}


#[allow(clippy::declare_interior_mutable_const)]
const TZ: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const TROW: [AtomicU64; 4] = [TZ; 4];
static TRACE: [[AtomicU64; 4]; 9] = [TROW; 9];
/// Debug: per-thread (start ns, end ns, own items, stolen items) sums and
/// (total ns, calls); resets.
#[doc(hidden)]
pub fn debug_trace_take() -> Vec<[u64; 4]> {
    TRACE.iter().map(|r| [0, 1, 2, 3].map(|i| r[i].swap(0, Ordering::Relaxed))).collect()
}

/// Computes (or, with `accumulate`, adds) the `mr x ncols` tile
/// `C = A * B` where `B` is a `kc x NR` micro-panel (row stride `NR`) and A
/// is row-major with row stride `lda`.
/// `mr` may exceed the ISA's tile height; rows are then processed in blocks.
/// While computing, the first `pf_lines` 64-byte lines starting at `pf` are
/// prefetched into L2 (AVX-512 only; any address is allowed, it is a hint).
///
/// # Safety
/// `isa` must be supported; `a`, `b` must be readable for the extents above,
/// `c` writable for `mr` rows of stride `ldc` and `ncols <= NR` columns.
#[allow(clippy::too_many_arguments)]
unsafe fn tile(
    isa: Isa,
    mr: usize,
    kc: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    ncols: usize,
    accumulate: bool,
    pf: *const f32,
    pf_lines: usize,
) {
    let tile_rows = isa.mr();
    if mr > tile_rows {
        let mut r0 = 0;
        while r0 < mr {
            let rows = tile_rows.min(mr - r0);
            // SAFETY: sub-block of the caller's extents.
            unsafe {
                tile(
                    isa,
                    rows,
                    kc,
                    a.add(r0 * lda),
                    lda,
                    b,
                    c.add(r0 * ldc),
                    ldc,
                    ncols,
                    accumulate,
                    pf,
                    0,
                )
            };
            r0 += rows;
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (pf, pf_lines);
    // SAFETY: forwarded caller contract; `isa` support checked by the caller.
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => {
                if mr == 1 {
                    x86::gemv1_avx512(kc, a, b, c, ncols, accumulate)
                } else {
                    x86::tile_avx512_dyn(mr, kc, a, lda, b, c, ldc, ncols, accumulate, pf, pf_lines)
                }
            }
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                x86::tile_avx2_dyn(mr, kc, a, lda, b, c, ldc, ncols.min(16), accumulate);
                if ncols > 16 {
                    x86::tile_avx2_dyn(
                        mr,
                        kc,
                        a,
                        lda,
                        b.add(16),
                        c.add(16),
                        ldc,
                        ncols - 16,
                        accumulate,
                    );
                }
            }
            _ => tile_scalar(mr, kc, a, lda, b, c, ldc, ncols, accumulate),
        }
    }
}

/// Portable micro-kernel (`mr <= MR_SCALAR`).
///
/// # Safety
/// See [`tile`].
#[allow(clippy::too_many_arguments)]
unsafe fn tile_scalar(
    mr: usize,
    kc: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    ncols: usize,
    accumulate: bool,
) {
    debug_assert!(mr <= MR_SCALAR);
    let mut acc = [[0.0f32; NR]; MR_SCALAR];
    for p in 0..kc {
        // SAFETY: caller contract (B row p has NR floats).
        let brow: &[f32; NR] = unsafe { &*(b.add(p * NR) as *const [f32; NR]) };
        for (i, acc_i) in acc.iter_mut().enumerate().take(mr) {
            // SAFETY: caller contract on A extents.
            let av = unsafe { *a.add(i * lda + p) };
            for j in 0..NR {
                acc_i[j] += av * brow[j];
            }
        }
    }
    for (i, acc_i) in acc.iter().enumerate().take(mr) {
        for (j, &v) in acc_i.iter().enumerate().take(ncols) {
            // SAFETY: caller contract on C extents.
            unsafe {
                let dst = c.add(i * ldc + j);
                *dst = if accumulate { *dst + v } else { v };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{KG, NR};

    /// `pk_avx512` activation modes: `a` packed `[kc/KG][MR][KG]`.
    pub(super) const MODE_PACKED: u8 = 0;
    /// `a` row-major with row stride `lda`.
    pub(super) const MODE_ROW: u8 = 1;
    /// Pack while computing: read row-major `src` (stride `lda`), write the
    /// packed block to `a` (zero-padding the last group), broadcast from it.
    pub(super) const MODE_PACK: u8 = 2;
    use std::arch::x86_64::*;

    /// AVX-512 `MR x 32` tile; see `super::tile` for the contract.
    ///
    /// # Safety
    /// AVX-512F must be available; extents as in `super::tile`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile_avx512<const MR: usize>(
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
        pf: *const f32,
        pf_lines: usize,
    ) {
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        // SAFETY (whole body): every pointer offset stays within the
        // extents guaranteed by the caller; masked loads/stores never touch
        // masked-off lanes; prefetches are hints and never fault.
        unsafe {
            let step = |p: usize, acc: &mut [[__m512; 2]; MR]| {
                let bp = b.add(p * NR);
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                for (i, acc_i) in acc.iter_mut().enumerate() {
                    let av = *a.add(i * lda + p);
                    let av = _mm512_set1_ps(av);
                    acc_i[0] = _mm512_fmadd_ps(av, b0, acc_i[0]);
                    acc_i[1] = _mm512_fmadd_ps(av, b1, acc_i[1]);
                }
            };
            let npf = pf_lines.min(kc);
            for p in 0..npf {
                _mm_prefetch::<_MM_HINT_T1>(pf.wrapping_add(p * 16) as *const i8);
                step(p, &mut acc);
            }
            for p in npf..kc {
                step(p, &mut acc);
            }
            let mask = if ncols >= 32 {
                u32::MAX
            } else {
                (1u32 << ncols) - 1
            };
            let (m0, m1) = (mask as u16, (mask >> 16) as u16);
            for (i, acc_i) in acc.iter().enumerate() {
                let cp = c.add(i * ldc);
                let (mut v0, mut v1) = (acc_i[0], acc_i[1]);
                if accumulate {
                    v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(m0, cp));
                }
                _mm512_mask_storeu_ps(cp, m0, v0);
                if m1 != 0 {
                    let cp1 = cp.add(16);
                    if accumulate {
                        v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m1, cp1));
                    }
                    _mm512_mask_storeu_ps(cp1, m1, v1);
                }
            }
        }
    }

    /// Dispatches `tile_avx512` on the runtime row count.
    ///
    /// # Safety
    /// As `tile_avx512`; `1 <= mr <= 8`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn tile_avx512_dyn(
        mr: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
        pf: *const f32,
        pf_lines: usize,
    ) {
        macro_rules! go {
            ($($n:literal)*) => {
                match mr {
                    $(
                        $n => tile_avx512::<$n>(kc, a, lda, b, c, ldc, ncols, accumulate, pf, pf_lines),
                    )*
                    _ => unreachable!("tile height {mr}"),
                }
            };
        }
        // SAFETY: forwarded contract.
        unsafe { go!(1 2 3 4 5 6 7 8) }
    }

    /// AVX-512 prefill kernel: the `MR x 32` tile `C = [C +] ([Cin] + A * B)`
    /// with `A` as selected by `MODE` (see the `MODE_*` constants), `B` a
    /// `kc x 32` micro-panel (row stride `NR`), `Cin` (if not null) an
    /// `MR x 32` tile of row stride `NR` and `C` added when `accumulate`.
    /// 2*MR zmm accumulators, two B vectors per `p`, broadcasts from memory,
    /// `k` in fully unrolled groups of `KG`. While computing, the first
    /// `pf_lines` 64-byte lines from `pf` are prefetched into L2, spread over
    /// the groups.
    ///
    /// # Safety
    /// AVX-512F must be available; `a` readable for `MR * kc.next_multiple_of(KG)`
    /// floats, `b` for `kc * NR`, `cin` (if not null) for `MR * NR`, `c`
    /// writable (and readable with `accumulate`) for `MR` rows of stride
    /// `ldc` and `ncols <= 32` columns.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pk_avx512<const MR: usize, const MODE: u8>(
        kc: usize,
        a: *const f32,
        lda: usize,
        src: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
        cin: *const f32,
        pf: *const f32,
        pf_lines: usize,
    ) {
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        // SAFETY (whole body): every offset stays within the caller's
        // extents; masked loads/stores never touch masked-off lanes;
        // prefetches are hints and never fault.
        unsafe {
            if !cin.is_null() {
                // Start from `Cin` (adding it at the end instead makes the
                // register allocator spill the accumulators in the loop).
                for (i, acc_i) in acc.iter_mut().enumerate() {
                    acc_i[0] = _mm512_loadu_ps(cin.add(i * NR));
                    acc_i[1] = _mm512_loadu_ps(cin.add(i * NR + 16));
                }
            }
            #[inline(always)]
            unsafe fn step<const MR: usize>(
                ag: *const f32,
                ars: usize,
                bp: *const f32,
                acc: &mut [[__m512; 2]; MR],
            ) {
                // SAFETY: forwarded from `pk_avx512`.
                unsafe {
                    let b0 = _mm512_loadu_ps(bp);
                    let b1 = _mm512_loadu_ps(bp.add(16));
                    for (i, acc_i) in acc.iter_mut().enumerate() {
                        let av = _mm512_set1_ps(*ag.add(i * ars));
                        acc_i[0] = _mm512_fmadd_ps(av, b0, acc_i[0]);
                        acc_i[1] = _mm512_fmadd_ps(av, b1, acc_i[1]);
                    }
                }
            }
            let groups = kc / KG;
            let rem = kc % KG;
            let lpg = pf_lines.div_ceil(groups.max(1));
            let mut pf_done = 0;
            let row = MODE == MODE_ROW;
            let ars = if row { lda } else { KG };
            let ags = if row { KG } else { MR * KG };
            /// Groups ahead for the source prefetch of `MODE_PACK`.
            const SRC_AHEAD: usize = 4;
            // Pointer bumps per group and a fully unrolled group (constant
            // offsets, no per-`k` loop counter or address arithmetic: the
            // integer uops would compete with the FMAs for ports 0 and 5).
            let mut ag = a;
            let mut bg = b;
            for _ in 0..groups {
                if MODE == MODE_PACK {
                    // Copy this group's 64-byte row segments into the
                    // packed block (broadcast from there: contiguous, no
                    // set conflicts) and prefetch the source a few groups
                    // ahead (the source rows were usually written by other
                    // cores, so they come from far away).
                    // The copy is opaque to the compiler (`copy_line`):
                    // otherwise it forwards the copied vectors into the
                    // broadcasts below as lane shuffles, which run on port
                    // 5 next to the FMAs, and spills.
                    let d = ag as *mut f32;
                    let g = ag.offset_from(a) as usize / ags;
                    for i in 0..MR {
                        let sp = src.add(i * lda + g * KG);
                        copy_line(sp, d.add(i * KG));
                        _mm_prefetch::<_MM_HINT_T0>(sp.wrapping_add(SRC_AHEAD * KG) as *const i8);
                    }
                }
                let pf_end = (pf_done + lpg).min(pf_lines);
                while pf_done < pf_end {
                    _mm_prefetch::<_MM_HINT_T1>(pf.wrapping_add(pf_done * 16) as *const i8);
                    pf_done += 1;
                }
                macro_rules! steps {
                    ($($u:literal)*) => {
                        $( step::<MR>(ag.add($u), ars, bg.add($u * NR), &mut acc); )*
                    };
                }
                steps!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                ag = ag.add(ags);
                bg = bg.add(KG * NR);
            }
            if MODE == MODE_PACK && rem > 0 {
                // Last partial group, zero-padded.
                let d = ag as *mut f32;
                let mk = ((1u32 << rem) - 1) as u16;
                for i in 0..MR {
                    let v = _mm512_maskz_loadu_ps(mk, src.add(i * lda + groups * KG));
                    _mm512_storeu_ps(d.add(i * KG), v);
                }
            }
            for u in 0..rem {
                step::<MR>(ag.add(u), ars, bg.add(u * NR), &mut acc);
            }
            while pf_done < pf_lines {
                _mm_prefetch::<_MM_HINT_T1>(pf.wrapping_add(pf_done * 16) as *const i8);
                pf_done += 1;
            }
            let mask = if ncols >= 32 {
                u32::MAX
            } else {
                (1u32 << ncols) - 1
            };
            let (m0, m1) = (mask as u16, (mask >> 16) as u16);
            for (i, acc_i) in acc.iter().enumerate() {
                let cp = c.add(i * ldc);
                let (mut v0, mut v1) = (acc_i[0], acc_i[1]);
                if accumulate {
                    v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(m0, cp));
                }
                _mm512_mask_storeu_ps(cp, m0, v0);
                if m1 != 0 {
                    let cp1 = cp.add(16);
                    if accumulate {
                        v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m1, cp1));
                    }
                    _mm512_mask_storeu_ps(cp1, m1, v1);
                }
            }
        }
    }

    /// Copies 64 bytes from `src` to `dst` in one opaque `asm!` block (also a
    /// compiler memory barrier: later loads of `dst` are real loads).
    ///
    /// # Safety
    /// AVX-512F must be available; `src` readable and `dst` writable for 16
    /// floats.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn copy_line(src: *const f32, dst: *mut f32) {
        // SAFETY: caller contract.
        unsafe {
            std::arch::asm!(
                "vmovups {t}, zmmword ptr [{s}]",
                "vmovups zmmword ptr [{d}], {t}",
                s = in(reg) src,
                d = in(reg) dst,
                t = out(zmm_reg) _,
                options(nostack, preserves_flags),
            );
        }
    }

    /// Dispatches `pk_avx512` on the runtime row count.
    ///
    /// # Safety
    /// As `pk_avx512`; `1 <= mr <= 14`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn pk_avx512_dyn(
        mode: u8,
        mr: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        src: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
        cin: *const f32,
        pf: *const f32,
        pf_lines: usize,
    ) {
        macro_rules! go {
            ($($n:literal)*) => {
                match mr {
                    $(
                        $n => match mode {
                            MODE_PACKED => pk_avx512::<$n, MODE_PACKED>(
                                kc, a, lda, src, b, c, ldc, ncols, accumulate, cin, pf, pf_lines,
                            ),
                            MODE_ROW => pk_avx512::<$n, MODE_ROW>(
                                kc, a, lda, src, b, c, ldc, ncols, accumulate, cin, pf, pf_lines,
                            ),
                            _ => pk_avx512::<$n, MODE_PACK>(
                                kc, a, lda, src, b, c, ldc, ncols, accumulate, cin, pf, pf_lines,
                            ),
                        },
                    )*
                    _ => unreachable!("tile height {mr}"),
                }
            };
        }
        // SAFETY: forwarded contract.
        unsafe { go!(1 2 3 4 5 6 7 8 9 10 11 12 13 14) }
    }

    /// AVX-512 prefill kernel: the `MR x 32` tile `C (+)= A * B` with `A`
    /// as selected by `MODE` (see the `MODE_*` constants) and `B` a
    /// `kc x 32` micro-panel (row stride `NR`). 2*MR zmm accumulators, two B
    /// vectors per `p`, broadcasts straight from memory. While computing, the
    /// first `pf_lines` 64-byte lines from `pf` are prefetched into L2,
    /// spread over the `k` groups.
    ///
    /// # Safety
    /// AVX-512F must be available; `a` readable for `MR * kc.next_multiple_of(KG)`
    /// floats, `b` for `kc * NR`, `c` writable (and readable with
    /// `accumulate`) for `MR` rows of stride `ldc` and `ncols <= 32` columns.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pk_avx512_r3<const MR: usize, const MODE: u8>(
        kc: usize,
        a: *const f32,
        lda: usize,
        src: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
        pf: *const f32,
        pf_lines: usize,
    ) {
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        // SAFETY (whole body): every offset stays within the caller's
        // extents; masked loads/stores never touch masked-off lanes;
        // prefetches are hints and never fault.
        unsafe {
            #[inline(always)]
            unsafe fn step<const MR: usize>(
                ag: *const f32,
                ars: usize,
                bp: *const f32,
                acc: &mut [[__m512; 2]; MR],
            ) {
                // SAFETY: forwarded from `pk_avx512`.
                unsafe {
                    let b0 = _mm512_loadu_ps(bp);
                    let b1 = _mm512_loadu_ps(bp.add(16));
                    for (i, acc_i) in acc.iter_mut().enumerate() {
                        let av = _mm512_set1_ps(*ag.add(i * ars));
                        acc_i[0] = _mm512_fmadd_ps(av, b0, acc_i[0]);
                        acc_i[1] = _mm512_fmadd_ps(av, b1, acc_i[1]);
                    }
                }
            }
            let groups = kc / KG;
            let rem = kc % KG;
            let lpg = pf_lines.div_ceil(groups.max(1));
            let mut pf_done = 0;
            let row = MODE == MODE_ROW;
            let ars = if row { lda } else { KG };
            let ags = if row { KG } else { MR * KG };
            /// Groups ahead for the source prefetch of `MODE_PACK`.
            const SRC_AHEAD: usize = 4;
            for g in 0..groups {
                let ag = a.add(g * ags);
                let bg = b.add(g * KG * NR);
                if MODE == MODE_PACK {
                    // Copy this group's 64-byte row segments into the
                    // packed block (broadcast from there: contiguous, no
                    // set conflicts) and prefetch the source a few groups
                    // ahead (the source rows were usually written by other
                    // cores, so they come from far away).
                    let d = ag as *mut f32;
                    for i in 0..MR {
                        let sp = src.add(i * lda + g * KG);
                        _mm512_storeu_ps(d.add(i * KG), _mm512_loadu_ps(sp));
                        _mm_prefetch::<_MM_HINT_T0>(sp.wrapping_add(SRC_AHEAD * KG) as *const i8);
                    }
                }
                let pf_end = (pf_done + lpg).min(pf_lines);
                while pf_done < pf_end {
                    _mm_prefetch::<_MM_HINT_T1>(pf.wrapping_add(pf_done * 16) as *const i8);
                    pf_done += 1;
                }
                for u in 0..KG {
                    step::<MR>(ag.add(u), ars, bg.add(u * NR), &mut acc);
                }
            }
            let ag = a.add(groups * ags);
            let bg = b.add(groups * KG * NR);
            if MODE == MODE_PACK && rem > 0 {
                // Last partial group, zero-padded.
                let d = ag as *mut f32;
                let mk = ((1u32 << rem) - 1) as u16;
                for i in 0..MR {
                    let v = _mm512_maskz_loadu_ps(mk, src.add(i * lda + groups * KG));
                    _mm512_storeu_ps(d.add(i * KG), v);
                }
            }
            for u in 0..rem {
                step::<MR>(ag.add(u), ars, bg.add(u * NR), &mut acc);
            }
            while pf_done < pf_lines {
                _mm_prefetch::<_MM_HINT_T1>(pf.wrapping_add(pf_done * 16) as *const i8);
                pf_done += 1;
            }
            let mask = if ncols >= 32 {
                u32::MAX
            } else {
                (1u32 << ncols) - 1
            };
            let (m0, m1) = (mask as u16, (mask >> 16) as u16);
            for (i, acc_i) in acc.iter().enumerate() {
                let cp = c.add(i * ldc);
                let (mut v0, mut v1) = (acc_i[0], acc_i[1]);
                if accumulate {
                    v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(m0, cp));
                }
                _mm512_mask_storeu_ps(cp, m0, v0);
                if m1 != 0 {
                    let cp1 = cp.add(16);
                    if accumulate {
                        v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m1, cp1));
                    }
                    _mm512_mask_storeu_ps(cp1, m1, v1);
                }
            }
        }
    }

    /// Dispatches `pk_avx512` on the runtime row count.
    ///
    /// # Safety
    /// As `pk_avx512`; `1 <= mr <= 12`.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn pk_avx512_dyn_r3(
        mode: u8,
        mr: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        src: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
        pf: *const f32,
        pf_lines: usize,
    ) {
        macro_rules! go {
            ($($n:literal)*) => {
                match mr {
                    $(
                        $n => match mode {
                            MODE_PACKED => pk_avx512_r3::<$n, MODE_PACKED>(
                                kc, a, lda, src, b, c, ldc, ncols, accumulate, pf, pf_lines,
                            ),
                            MODE_ROW => pk_avx512_r3::<$n, MODE_ROW>(
                                kc, a, lda, src, b, c, ldc, ncols, accumulate, pf, pf_lines,
                            ),
                            _ => pk_avx512_r3::<$n, MODE_PACK>(
                                kc, a, lda, src, b, c, ldc, ncols, accumulate, pf, pf_lines,
                            ),
                        },
                    )*
                    _ => unreachable!("tile height {mr}"),
                }
            };
        }
        // SAFETY: forwarded contract.
        unsafe { go!(1 2 3 4 5 6 7 8 9 10 11 12) }
    }

    /// AVX-512 GEMV: `c[0..ncols] = a[0..kc] . B` for one `kc x 32` panel,
    /// 4-way unrolled over `p` (8 independent accumulators). Every cache
    /// line of the panel is software-prefetched 2 KiB ahead (a panel row is
    /// two lines): on the decode path, which is bound by each core's
    /// outstanding misses, this streams faster than prefetching every other
    /// line and leaving the rest to the hardware (+2 to 6 % decode in A/B).
    ///
    /// # Safety
    /// AVX-512F must be available; `a` readable for `kc` floats, `b` for
    /// `kc * NR`, `c` writable for `ncols <= 32`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn gemv1_avx512(
        kc: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ncols: usize,
        accumulate: bool,
    ) {
        /// Prefetch distance in floats (16 panel rows = 2 KiB ahead).
        const PF: usize = 16 * NR;
        // SAFETY (whole body): offsets stay within the caller's extents;
        // prefetches are hints and may point past the end.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); 8];
            let mut p = 0;
            while p + 4 <= kc {
                let bp = b.add(p * NR);
                // The 8 cache lines of the 4 panel rows 2 KiB ahead.
                for o in (0..4 * NR).step_by(16) {
                    _mm_prefetch::<_MM_HINT_T0>(bp.wrapping_add(PF + o) as *const i8);
                }
                for u in 0..4 {
                    let av = _mm512_set1_ps(*a.add(p + u));
                    let r = bp.add(u * NR);
                    acc[2 * u] = _mm512_fmadd_ps(av, _mm512_loadu_ps(r), acc[2 * u]);
                    acc[2 * u + 1] =
                        _mm512_fmadd_ps(av, _mm512_loadu_ps(r.add(16)), acc[2 * u + 1]);
                }
                p += 4;
            }
            while p < kc {
                let av = _mm512_set1_ps(*a.add(p));
                let r = b.add(p * NR);
                acc[0] = _mm512_fmadd_ps(av, _mm512_loadu_ps(r), acc[0]);
                acc[1] = _mm512_fmadd_ps(av, _mm512_loadu_ps(r.add(16)), acc[1]);
                p += 1;
            }
            let v0 = _mm512_add_ps(_mm512_add_ps(acc[0], acc[2]), _mm512_add_ps(acc[4], acc[6]));
            let v1 = _mm512_add_ps(_mm512_add_ps(acc[1], acc[3]), _mm512_add_ps(acc[5], acc[7]));
            let mask = if ncols >= 32 {
                u32::MAX
            } else {
                (1u32 << ncols) - 1
            };
            let (m0, m1) = (mask as u16, (mask >> 16) as u16);
            let (mut v0, mut v1) = (v0, v1);
            if accumulate {
                v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(m0, c));
                v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m1, c.add(16)));
            }
            _mm512_mask_storeu_ps(c, m0, v0);
            if m1 != 0 {
                _mm512_mask_storeu_ps(c.add(16), m1, v1);
            }
        }
    }

    /// AVX2 `MR x 16` tile over a half panel (B row stride `NR`).
    ///
    /// # Safety
    /// AVX2 and FMA must be available; extents as in `super::tile` with
    /// `ncols <= 16`.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile_avx2<const MR: usize>(
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
    ) {
        let mut acc = [[_mm256_setzero_ps(); 2]; MR];
        // SAFETY (whole body): offsets within the caller's extents; partial
        // tiles go through a stack buffer.
        unsafe {
            for p in 0..kc {
                let bp = b.add(p * NR);
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                for (i, acc_i) in acc.iter_mut().enumerate() {
                    let av = *a.add(i * lda + p);
                    let av = _mm256_set1_ps(av);
                    acc_i[0] = _mm256_fmadd_ps(av, b0, acc_i[0]);
                    acc_i[1] = _mm256_fmadd_ps(av, b1, acc_i[1]);
                }
            }
            for (i, acc_i) in acc.iter().enumerate() {
                let cp = c.add(i * ldc);
                if ncols == 16 {
                    let (mut v0, mut v1) = (acc_i[0], acc_i[1]);
                    if accumulate {
                        v0 = _mm256_add_ps(v0, _mm256_loadu_ps(cp));
                        v1 = _mm256_add_ps(v1, _mm256_loadu_ps(cp.add(8)));
                    }
                    _mm256_storeu_ps(cp, v0);
                    _mm256_storeu_ps(cp.add(8), v1);
                } else {
                    let mut tmp = [0.0f32; 16];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), acc_i[0]);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc_i[1]);
                    for (j, &v) in tmp.iter().enumerate().take(ncols) {
                        let d = cp.add(j);
                        *d = if accumulate { *d + v } else { v };
                    }
                }
            }
        }
    }

    /// Dispatches `tile_avx2` on the runtime row count.
    ///
    /// # Safety
    /// As `tile_avx2`; `1 <= mr <= 6`.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn tile_avx2_dyn(
        mr: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
        accumulate: bool,
    ) {
        macro_rules! go {
            ($($n:literal)*) => {
                match mr {
                    $(
                        $n => tile_avx2::<$n>(kc, a, lda, b, c, ldc, ncols, accumulate),
                    )*
                    _ => unreachable!("tile height {mr}"),
                }
            };
        }
        // SAFETY: forwarded contract.
        unsafe { go!(1 2 3 4 5 6) }
    }
}
