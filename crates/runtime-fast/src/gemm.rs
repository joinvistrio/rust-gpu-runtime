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
//!
//! # Layout
//! `w^T` (a `k x n` matrix) is cut into panels of [`NR`] = 32 columns; panel
//! `j` stores, for each `p in 0..k`, the 32 values `w[32j..32j+32][p]`
//! contiguously (`[n/32][k][32]`, last panel zero-padded, 64-byte aligned).
//! One `p` row of a panel is exactly two AVX-512 vectors (or four AVX2 ones),
//! and a whole panel is one sequential stream, which is what the GEMV path wants.
//!
//! # Algorithm
//! - Small `m` (`m <= mr`, decode, `mr` = rows per micro-tile of the ISA):
//!   panels are split dynamically across threads in chunks; each panel is
//!   streamed once from memory against all `m` rows (the rows stay in L1).
//!   `m == 1` on AVX-512 uses a dedicated GEMV kernel with 8 accumulators and
//!   software prefetch.
//! - Larger `m` (prefill): one dispatch; chunks of panels are processed in
//!   parallel. Inside a chunk, for each `KC = 256` slice of `k`, each panel's
//!   `KC x 32` micro-panel (32 KiB, L1 resident) is multiplied against every
//!   `mr x KC` block of rows of `a` (the `m x KC` slice of `a`, 128 KiB for
//!   m = 128, stays in L2), accumulating into the output tile. While a
//!   micro-panel is in use, the next one is software-prefetched into L2,
//!   because in a real prefill every layer's weights come cold from DRAM.
//!   (Packing `a` was measured: no gain on this CPU, plus an extra dispatch.)
//! - Micro-kernels: AVX-512F `mr x 32` register tile (`mr` = 8: 16 zmm
//!   accumulators, two B vector loads + `mr` embedded broadcasts per `p`);
//!   AVX2+FMA `6 x 16` (12 ymm accumulators) applied to each half panel;
//!   portable scalar `4 x 32` (auto-vectorized) everywhere else.
use crate::pool::Pool;
use std::sync::atomic::{AtomicU8, Ordering};

/// Panel width (columns of `w^T`, i.e. output features, per panel).
pub const NR: usize = 32;
/// `k` slice length of the prefill path (B micro-panel = KC * NR * 4 bytes).
const KC: usize = 256;
/// Rows per micro-tile.
const MR_AVX512: usize = 8;
const MR_AVX2: usize = 6;
const MR_SCALAR: usize = 4;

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

    /// Rows per register tile.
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

#[cfg(target_os = "linux")]
fn advise_huge(ptr: *mut u8, bytes: usize) {
    extern "C" {
        // libc, which std already links on Linux.
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    if std::env::var_os("RGR_NO_THP").is_some_and(|v| v == "1") {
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
fn advise_huge(_ptr: *mut u8, _bytes: usize) {}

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

/// `out[m, n] = a[m, k] * w^T` with the active kernel family.
pub fn matmul_t(a: &[f32], m: usize, k: usize, w: &PackedWeight, out: &mut [f32], pool: &Pool) {
    matmul_t_isa(a, m, k, w, out, pool, Isa::active());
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
    assert_eq!(k, w.k, "inner dimension");
    assert_eq!(a.len(), m * k, "input length");
    assert_eq!(out.len(), m * w.n, "output length");
    assert!(
        isa.is_supported(),
        "kernel family {isa:?} not supported by this CPU"
    );
    let n = w.n;
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    let panels = n.div_ceil(NR);
    let threads = pool.threads();
    let mr = isa.mr();
    let wp = w.data.as_slice().as_ptr() as usize;
    let ap = a.as_ptr() as usize;
    let outp = SyncPtr(out.as_mut_ptr());
    let outp = &outp;

    if m <= mr {
        // Streaming path: each panel is read once, against all m rows.
        let chunk = panels.div_ceil(threads * 4).clamp(1, 16);
        pool.parallel_for_chunks(panels, chunk, |range| {
            for jp in range {
                let ncols = NR.min(n - jp * NR);
                // SAFETY: panel `jp` lies within `w.data` (`panels*NR*k`
                // floats); rows of `a` are `k` long; the tile writes columns
                // `[jp*NR, jp*NR+ncols)` of `m` rows of `out`, disjoint across
                // panels; `isa` is supported (asserted above).
                unsafe {
                    let b = (wp as *const f32).add(jp * NR * k);
                    let c = outp.0.add(jp * NR);
                    tile(isa, m, k, ap as *const f32, k, b, c, n, ncols, false, b, 0);
                }
            }
        });
        return;
    }

    // Prefill path.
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
                        tile(isa, mrb, kc, a_blk, k, b, c, n, ncols, q > 0, pf, pf_lines);
                    }
                }
            }
        }
    });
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
                if mr == 1 && !accumulate {
                    x86::gemv1_avx512(kc, a, b, c, ncols)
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
    use super::NR;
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

    /// AVX-512 GEMV: `c[0..ncols] = a[0..kc] . B` for one `kc x 32` panel,
    /// 4-way unrolled over `p` (8 independent accumulators) with prefetch.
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
                _mm_prefetch::<_MM_HINT_T0>(bp.wrapping_add(PF) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(bp.wrapping_add(PF + 32) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(bp.wrapping_add(PF + 64) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(bp.wrapping_add(PF + 96) as *const i8);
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
