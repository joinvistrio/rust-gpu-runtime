// SPDX-License-Identifier: GPL-2.0-only
//! Opt-in AMX-BF16 prefill kernels with split-precision F32 inputs.
//!
//! **Not F32 arithmetic.** The default path of this crate is pure F32; this
//! module only runs when asked for: with `RGR_FAST_AMX=1` in the environment
//! (every [`PackedWeight`] used with `m >= 32`; the BF16 copy of a weight is
//! made by the first such call) or after [`PackedWeight::enable_amx`] on a
//! given weight. `RGR_FAST_AMX_PRODUCTS=3|4|6` picks the variant for the
//! environment switch. The default, 6, is as accurate as the F32 path; 3 and 4
//! are faster but 7 to 12 times less accurate (`docs/fast-cpu-split-precision.md`).
//!
//! # Method
//! Every F32 value is split into BF16 components by repeated
//! round-to-nearest-even: `h = bf16(v)`, `l = bf16(v - h)`,
//! `t = bf16(v - h - l)`. The subtractions are exact, `|v - h| <= 2^-8 |v|`,
//! `|v - h - l| <= 2^-16 |v|`, and `h + l + t == v` (24 = 8 + 8 + 8 bits)
//! unless a component is subnormal. The product is a sum of BF16 products
//! accumulated in F32 by `TDPBF16PS` (each BF16 product is exact in F32; RNE,
//! DAZ, FTZ, `MXCSR` ignored). To first order, per output element, on top of
//! the F32 accumulation error:
//!
//! | [`Products`] | terms | truncation error over `sum abs(a) abs(b)` |
//! |---|---|---|
//! | `Three` | hh, hl, lh | `3 * 2^-16` |
//! | `Four` | + ll | `2 * 2^-16` |
//! | `Six` | + ht, th | `2 * 2^-24` |
//!
//! (worst case; typical errors are far smaller, see the tests.)
//!
//! # Memory
//! The copy costs 4 bytes per weight value for `Three` and `Four` (as much
//! as the F32 weight itself) and 6 for `Six`, in addition to the F32 panels,
//! which the decode path and the fallback still need.
//!
//! # Fallback to F32
//! Unsupported CPU or OS, `m < 32` or too much zero padding (rows are
//! processed in groups of 32), `Six` with `k > 1024` (slower than F32), and any row of the activations or of the
//! weight whose largest magnitude is non-zero and outside `[2^-40, 2^40]`,
//! or not finite. In that range no sum overflows, and whatever DAZ/FTZ drops
//! is below `2^-36` of the row's largest product. The check precedes any
//! write to the output, so a fallback call is exactly the F32 call.
//!
//! # Layout and algorithm
//! As the AVX-512 path (`gemm`, "Layout"): panels of 32 output columns, `k`
//! in slices of at most 1024, one contiguous range of panels per thread plus
//! stealing, private packed activations. A step of 32 `k` values holds, per
//! component, two `16 x 64` byte tiles: for the weight VNNI pairs of 16
//! columns each, for the activations 16 rows each. The micro-kernel keeps a
//! `32 x 32` output block in `tmm0..3` over a whole slice, and prefetches the
//! next weight micro-panel between the tile products. Each output element is
//! computed in one fixed order: results do not depend on the thread count.
use crate::gemm::{Epi, Isa, PackedWeight, NR};
use crate::pool::Pool;

/// Which BF16 component products approximate the F32 product (see the
/// module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Products {
    /// hi\*hi + hi\*lo + lo\*hi.
    Three,
    /// `Three` + lo\*lo.
    Four,
    /// Three components per value, products up to second order.
    Six,
}

impl Products {
    /// BF16 components stored per value.
    pub fn components(self) -> usize {
        match self {
            Products::Three | Products::Four => 2,
            Products::Six => 3,
        }
    }

    /// Bound on the truncation error relative to `sum |a| |b|` (first order,
    /// rounded up to cover the higher-order terms).
    pub fn relative_bound(self) -> f64 {
        let u16 = 1.0 / 65536.0;
        match self {
            Products::Three => 3.01 * u16,
            Products::Four => 2.01 * u16,
            Products::Six => 2.05 / (1u32 << 24) as f64,
        }
    }
}

/// Largest `k` for [`Products::Six`]: beyond one slice its packed activations
/// (6 bytes per value) overflow L2 at `m = 128`, and it measured slower than
/// the F32 kernels (0.9x at `k = 2816`).
const SIX_MAX_K: usize = 1024;

/// Smallest `m` that uses AMX.
pub const MIN_M: usize = 32;
/// Rows per micro-kernel call.
const MR: usize = 32;

/// Whether `m` rows fill the 32-row groups well enough (at least 2/3).
fn rows_worthwhile(m: usize) -> bool {
    m >= MIN_M && 3 * m >= 2 * m.next_multiple_of(MR)
}

/// The variant requested by `RGR_FAST_AMX=1` / `RGR_FAST_AMX_PRODUCTS`, or
/// `None` (the default: AMX off). Read once.
pub(crate) fn env_products() -> Option<Products> {
    static V: std::sync::OnceLock<Option<Products>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        if !std::env::var("RGR_FAST_AMX").is_ok_and(|s| s.trim() == "1") {
            return None;
        }
        Some(match std::env::var("RGR_FAST_AMX_PRODUCTS").as_deref() {
            Ok("3") => Products::Three,
            Ok("4") => Products::Four,
            _ => Products::Six,
        })
    })
}

/// Name of the prefill arithmetic selected by the environment, for benchmark
/// reports: `f32`, or the split-BF16 variant when it is on and supported.
pub fn env_mode() -> &'static str {
    // Only AVX-512 calls take the AMX path (`RGR_FAST_ISA` may exclude them).
    match env_products().filter(|_| is_supported() && Isa::active() == Isa::Avx512) {
        None => "f32",
        Some(Products::Three) => "amx split-bf16, 3 products (not f32 arithmetic)",
        Some(Products::Four) => "amx split-bf16, 4 products (not f32 arithmetic)",
        Some(Products::Six) => "amx split-bf16, 6 products (not f32 arithmetic)",
    }
}

/// Whether the CPU has AMX-TILE, AMX-BF16 and AVX-512F, the OS saves the
/// tile state, and Linux granted this process permission to use it (the
/// first call asks for it).
pub fn is_supported() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(imp::detect)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    false
}

/// Split-BF16 copy of a [`PackedWeight`].
pub(crate) struct AmxWeight {
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_os = "linux")),
        allow(dead_code)
    )]
    products: Products,
    /// `[panels][k.next_multiple_of(32) / 32][component][2][16][16]` pairs.
    data: crate::gemm::AlignedVec,
}

impl AmxWeight {
    /// Splits `w`; `None` when AMX is unsupported, would not pay off
    /// ([`SIX_MAX_K`]), or a weight row is outside the supported range (see
    /// the module docs).
    pub(crate) fn new(w: &PackedWeight, products: Products, pool: &Pool) -> Option<Self> {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if is_supported() && w.k() > 0 && (products != Products::Six || w.k() <= SIX_MAX_K) {
            return imp::pack_weight(w, products, pool).map(|data| Self { products, data });
        }
        let _ = (w, products, pool);
        None
    }

    /// Bytes of the copy.
    pub(crate) fn bytes(&self) -> usize {
        self.data.as_slice().len() * 4
    }
}

/// Computes the call with AMX, or returns `false` with `out` untouched when
/// the F32 path must run. Lengths were checked by `gemm::matmul_impl`; for
/// `SwiGlu`, `n / 2` is a multiple of [`NR`].
pub(crate) fn try_matmul(
    a: &[f32],
    m: usize,
    w: &PackedWeight,
    x: &AmxWeight,
    out: &mut [f32],
    pool: &Pool,
    epi: Epi,
) -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        imp::try_matmul(a, m, w, x, out, pool, epi)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a, m, w, x, out, pool, epi);
        false
    }
}

/// Whether AMX is worth trying for `m` rows (no weight copy is made for
/// smaller calls).
pub(crate) fn wants(m: usize) -> bool {
    rows_worthwhile(m)
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod imp {
    use super::*;
    use crate::gemm::{next_item, AlignedVec, Padded, Scratch, SyncPtr};
    use std::arch::asm;
    use std::arch::x86_64::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// `k` values per kernel step (one tile row of BF16).
    const KS: usize = 32;
    /// Maximum `k` slice.
    const KC: usize = 1024;
    /// Rows per pass over the weight (bounds the packed activations).
    const MC: usize = 512;
    /// Floats of one `32 x 32` output block.
    const BLOCK: usize = MR * NR;
    /// Supported row magnitudes (bit patterns): `2^-40 ..= 2^40`.
    const MIN_BITS: u32 = (127 - 40) << 23;
    const MAX_BITS: u32 = (127 + 40) << 23;

    pub(super) fn detect() -> bool {
        if !std::arch::is_x86_feature_detected!("avx512f")
            || !std::arch::is_x86_feature_detected!("xsave")
            || __cpuid(0).eax < 7
        {
            return false;
        }
        // CPUID.(7,0):EDX: bit 22 AMX-BF16, bit 24 AMX-TILE.
        let edx = __cpuid_count(7, 0).edx;
        if edx & (1 << 22) == 0 || edx & (1 << 24) == 0 {
            return false;
        }
        let (lo, _hi): (u32, u32);
        // SAFETY: AVX-512 is usable, so the OS set CR4.OSXSAVE and XGETBV
        // with ECX = 0 (XCR0) is allowed.
        unsafe {
            asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") _hi,
                 options(nomem, nostack, preserves_flags));
        }
        // XCR0 bits 17 (TILECFG) and 18 (TILEDATA).
        if (lo >> 17) & 3 != 3 {
            return false;
        }
        extern "C" {
            // libc, which std already links on Linux.
            fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
        }
        const SYS_ARCH_PRCTL: std::ffi::c_long = 158;
        const ARCH_REQ_XCOMP_PERM: std::ffi::c_ulong = 0x1023;
        const XFEATURE_XTILEDATA: std::ffi::c_ulong = 18;
        // SAFETY: asks for permission to use the tile data state; it only
        // affects later tile use by this process (all threads) and fails
        // cleanly on kernels without AMX support.
        unsafe { syscall(SYS_ARCH_PRCTL, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0 }
    }

    /// Operand of `LDTILECFG`.
    #[repr(C, align(64))]
    struct TileCfg {
        palette: u8,
        start_row: u8,
        reserved: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    /// Tile configuration of the current thread (all eight tiles
    /// `16 x 64` bytes), released on drop.
    struct Tiles(());

    impl Tiles {
        /// # Safety
        /// `is_supported()` must have returned true.
        unsafe fn configure() -> Self {
            let mut cfg = TileCfg {
                palette: 1,
                start_row: 0,
                reserved: [0; 14],
                colsb: [0; 16],
                rows: [0; 16],
            };
            cfg.colsb[..8].fill(64);
            cfg.rows[..8].fill(16);
            // SAFETY: AMX is enabled (caller); `cfg` is a valid palette-1
            // configuration of 64 bytes. Compiled code never uses tiles.
            unsafe {
                asm!("ldtilecfg [{}]", in(reg) &cfg, options(readonly, nostack, preserves_flags),
                     out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                     out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _);
            }
            Tiles(())
        }
    }

    impl Drop for Tiles {
        fn drop(&mut self) {
            // SAFETY: AMX is enabled (see `configure`); nothing uses the
            // tiles after this.
            unsafe {
                asm!("tilerelease", options(nomem, nostack, preserves_flags),
                     out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                     out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _);
            }
        }
    }

    /// `v` rounded to BF16 (nearest even), as F32 bits with a zero low half.
    /// Finite inputs within the supported range only.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn bf16_bits(v: __m512) -> __m512i {
        let b = _mm512_castps_si512(v);
        let odd = _mm512_and_si512(_mm512_srli_epi32::<16>(b), _mm512_set1_epi32(1));
        let r = _mm512_add_epi32(_mm512_add_epi32(b, _mm512_set1_epi32(0x7fff)), odd);
        _mm512_and_si512(r, _mm512_set1_epi32(0xffff_0000u32 as i32))
    }

    /// The first `N` BF16 components of `v` (see [`bf16_bits`]).
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn split<const N: usize>(v: __m512) -> [__m512i; N] {
        let mut rest = v;
        let mut out = [_mm512_setzero_si512(); N];
        for o in &mut out {
            *o = bf16_bits(rest);
            rest = _mm512_sub_ps(rest, _mm512_castsi512_ps(*o));
        }
        out
    }

    /// Whether every lane of `max` (absolute values as bits) is zero or a
    /// supported magnitude.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn in_range(max: __m512i) -> bool {
        let bad = _mm512_cmplt_epu32_mask(max, _mm512_set1_epi32(MIN_BITS as i32))
            & _mm512_test_epi32_mask(max, max)
            | _mm512_cmpgt_epu32_mask(max, _mm512_set1_epi32(MAX_BITS as i32));
        bad == 0
    }

    /// Splits `w` in parallel; `None` if a weight row is out of range.
    pub(super) fn pack_weight(
        w: &PackedWeight,
        products: Products,
        pool: &Pool,
    ) -> Option<AlignedVec> {
        let (panels, k) = (w.n().div_ceil(NR), w.k());
        let comps = products.components();
        let len = NR * k.next_multiple_of(KS) * comps / 2;
        let mut data = AlignedVec::zeroed(panels * len);
        let dst = SyncPtr(data.as_mut_slice().as_mut_ptr());
        let dst = &dst;
        let ok = AtomicBool::new(true);
        let src = w.panels();
        pool.parallel_for(panels, |p| {
            let from = &src[p * NR * k..(p + 1) * NR * k];
            // SAFETY: panel `p` owns this disjoint range; AVX-512F is
            // available (`is_supported` was checked).
            let good = unsafe {
                let to = std::slice::from_raw_parts_mut(dst.0.add(p * len), len);
                match comps {
                    2 => pack_weight_panel::<2>(from, to),
                    _ => pack_weight_panel::<3>(from, to),
                }
            };
            if !good {
                ok.store(false, Ordering::Relaxed);
            }
        });
        ok.into_inner().then_some(data)
    }

    /// One panel, `[k][32]` floats to `[k/32][N][2][16][16]` BF16 pairs.
    /// Returns whether all columns are in range.
    #[target_feature(enable = "avx512f")]
    fn pack_weight_panel<const N: usize>(from: &[f32], to: &mut [f32]) -> bool {
        let abs = _mm512_set1_epi32(0x7fff_ffff);
        let mut max = [_mm512_setzero_si512(); 2];
        let zero = [0.0f32; NR];
        for (step, dst) in from.chunks(KS * NR).zip(to.chunks_exact_mut(N * 2 * 256)) {
            for (i, two) in step.chunks(2 * NR).enumerate() {
                let (r0, r1) = two.split_at(NR);
                let r1 = if r1.is_empty() { &zero[..] } else { r1 };
                for c in 0..2 {
                    // SAFETY: `r0` and `r1` hold 32 floats, `c < 2`.
                    let (v0, v1) = unsafe {
                        (
                            _mm512_loadu_ps(r0[c * 16..][..16].as_ptr()),
                            _mm512_loadu_ps(r1[c * 16..][..16].as_ptr()),
                        )
                    };
                    for v in [v0, v1] {
                        let x = _mm512_and_si512(_mm512_castps_si512(v), abs);
                        max[c] = _mm512_max_epu32(max[c], x);
                    }
                    let (s0, s1) = (split::<N>(v0), split::<N>(v1));
                    for j in 0..N {
                        let pair = _mm512_or_si512(_mm512_srli_epi32::<16>(s0[j]), s1[j]);
                        let d = &mut dst[(2 * j + c) * 256 + i * 16..][..16];
                        // SAFETY: `d` holds 16 floats.
                        unsafe { _mm512_storeu_si512(d.as_mut_ptr().cast(), pair) };
                    }
                }
            }
        }
        in_range(max[0]) && in_range(max[1])
    }

    /// Whether every row of `rows` (`k` floats each) is in range.
    #[target_feature(enable = "avx512f")]
    fn rows_in_range(rows: &[f32], k: usize) -> bool {
        let abs = _mm512_set1_epi32(0x7fff_ffff);
        rows.chunks_exact(k).all(|row| {
            let mut max = [_mm512_setzero_si512(); 4];
            let mut it = row.chunks_exact(64);
            for c in &mut it {
                for (u, mx) in max.iter_mut().enumerate() {
                    // SAFETY: `c` holds 64 floats.
                    let v = unsafe { _mm512_loadu_si512(c.as_ptr().add(16 * u).cast()) };
                    *mx = _mm512_max_epu32(*mx, _mm512_and_si512(v, abs));
                }
            }
            for c in it.remainder().chunks(16) {
                let mask = ((1u32 << c.len()) - 1) as __mmask16;
                // SAFETY: only the `c.len()` valid lanes are read.
                let v = unsafe { _mm512_maskz_loadu_epi32(mask, c.as_ptr().cast()) };
                max[0] = _mm512_max_epu32(max[0], _mm512_and_si512(v, abs));
            }
            let m01 = _mm512_max_epu32(max[0], max[1]);
            let m23 = _mm512_max_epu32(max[2], max[3]);
            let m = _mm512_reduce_max_epu32(_mm512_max_epu32(m01, m23));
            m == 0 || (MIN_BITS..=MAX_BITS).contains(&m)
        })
    }

    /// Packs `rows` rows of a `k` slice (`valid` values per row, padded with
    /// zeros to `steps * 32`) as `[steps][N][32 rows][32]` BF16. Missing rows
    /// are zeroed.
    ///
    /// # Safety
    /// AVX-512F; `a` readable for `rows <= 32` rows of `valid` floats with
    /// stride `lda`; `to` writable for `steps * N * 512` floats, 64-byte
    /// aligned.
    #[target_feature(enable = "avx512f")]
    unsafe fn pack_rows<const N: usize>(
        a: *const f32,
        lda: usize,
        rows: usize,
        valid: usize,
        steps: usize,
        to: *mut f32,
    ) {
        for s in 0..steps {
            let left = valid.saturating_sub(s * KS).min(KS);
            let mask = ((1u64 << left) - 1) as u32;
            for r in 0..MR {
                // SAFETY: caller contract; masked-off lanes are not read,
                // prefetches never fault.
                unsafe {
                    let parts = if r < rows {
                        let src = a.add(r * lda + s * KS);
                        _mm_prefetch::<_MM_HINT_T0>(src.wrapping_add(64).cast());
                        _mm_prefetch::<_MM_HINT_T0>(src.wrapping_add(80).cast());
                        let v0 = _mm512_maskz_loadu_ps(mask as u16, src);
                        let v1 = _mm512_maskz_loadu_ps((mask >> 16) as u16, src.wrapping_add(16));
                        let (s0, s1) = (split::<N>(v0), split::<N>(v1));
                        std::array::from_fn(|j| {
                            let lo = _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(s0[j]));
                            let hi = _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(s1[j]));
                            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
                        })
                    } else {
                        [_mm512_setzero_si512(); N]
                    };
                    for (j, v) in parts.into_iter().enumerate() {
                        let d = to.add((s * N + j) * 512 + r * 16);
                        _mm512_store_si512(d.cast(), v);
                    }
                }
            }
        }
    }

    // Kernel text. `tmm0..3`: output blocks (row half, column half) =
    // (0,0) (0,1) (1,0) (1,1); `tmm4/5`: activation halves; `tmm6/7`: weight
    // halves. Consecutive products always hit different output tiles (the
    // latency of TDPBF16PS is about three times its issue interval).
    macro_rules! pf {
        ($($l:literal)*) => {
            concat!($("prefetcht1 [{pf} + 64*", $l, "]\n",)*)
        };
    }
    // New weight component at byte `$b`, same activations.
    macro_rules! new_b {
        ($b:literal, $p0:expr, $p1:expr, $p2:expr, $p3:expr) => {
            concat!(
                "tileloadd tmm6, [{b} + {s} + ",
                $b,
                "]\n",
                "tdpbf16ps tmm0, tmm4, tmm6\n",
                $p0,
                "tileloadd tmm7, [{b} + {s} + ",
                $b,
                " + 1024]\n",
                "tdpbf16ps tmm1, tmm4, tmm7\n",
                $p1,
                "tdpbf16ps tmm2, tmm5, tmm6\n",
                $p2,
                "tdpbf16ps tmm3, tmm5, tmm7\n",
                $p3,
            )
        };
    }
    // New activation component at byte `$a`, same weights.
    macro_rules! new_a {
        ($a:literal, $p0:expr, $p1:expr, $p2:expr, $p3:expr) => {
            concat!(
                "tileloadd tmm4, [{a} + {s} + ",
                $a,
                "]\n",
                "tdpbf16ps tmm0, tmm4, tmm6\n",
                $p0,
                "tdpbf16ps tmm1, tmm4, tmm7\n",
                $p1,
                "tileloadd tmm5, [{a} + {s} + ",
                $a,
                " + 1024]\n",
                "tdpbf16ps tmm2, tmm5, tmm6\n",
                $p2,
                "tdpbf16ps tmm3, tmm5, tmm7\n",
                $p3,
            )
        };
    }
    // Both new.
    macro_rules! new_ab {
        ($a:literal, $b:literal, $p0:expr, $p1:expr, $p2:expr, $p3:expr) => {
            concat!(
                "tileloadd tmm6, [{b} + {s} + ",
                $b,
                "]\n",
                "tileloadd tmm4, [{a} + {s} + ",
                $a,
                "]\n",
                "tdpbf16ps tmm0, tmm4, tmm6\n",
                $p0,
                "tileloadd tmm7, [{b} + {s} + ",
                $b,
                " + 1024]\n",
                "tdpbf16ps tmm1, tmm4, tmm7\n",
                $p1,
                "tileloadd tmm5, [{a} + {s} + ",
                $a,
                " + 1024]\n",
                "tdpbf16ps tmm2, tmm5, tmm6\n",
                $p2,
                "tdpbf16ps tmm3, tmm5, tmm7\n",
                $p3,
            )
        };
    }
    macro_rules! kernel {
        ($(#[$doc:meta])* $name:ident, $step:literal, $body:expr) => {
            $(#[$doc])*
            /// `c (+)= a * b` for one `32 x 32` block over `steps` steps; the
            /// output is overwritten unless `acc`. Prefetches from `pf`,
            /// advancing `pf_step` bytes per step.
            ///
            /// # Safety
            /// Tiles configured by [`Tiles::configure`] on this thread;
            /// `steps >= 1`; `a` and `b` readable for `steps` steps; `c`
            /// valid for [`BLOCK`] floats.
            unsafe fn $name(
                steps: usize,
                a: *const f32,
                b: *const f32,
                c: *mut f32,
                acc: bool,
                pf: *const u8,
                pf_step: usize,
            ) {
                // SAFETY: caller contract. All tile data use is inside this
                // block; prefetches never fault.
                unsafe {
                    asm!(
                        "test {acc:e}, {acc:e}",
                        "jnz 3f",
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        "tilezero tmm3",
                        "jmp 2f",
                        "3:",
                        "tileloadd tmm0, [{c} + {s}]",
                        "tileloadd tmm1, [{c} + {s} + 1024]",
                        "tileloadd tmm2, [{c} + {s} + 2048]",
                        "tileloadd tmm3, [{c} + {s} + 3072]",
                        "2:",
                        $body,
                        concat!("add {a}, ", $step),
                        concat!("add {b}, ", $step),
                        "add {pf}, {pfs}",
                        "dec {n}",
                        "jnz 2b",
                        "tilestored [{c} + {s}], tmm0",
                        "tilestored [{c} + {s} + 1024], tmm1",
                        "tilestored [{c} + {s} + 2048], tmm2",
                        "tilestored [{c} + {s} + 3072], tmm3",
                        a = inout(reg) a => _,
                        b = inout(reg) b => _,
                        c = in(reg) c,
                        s = in(reg) 64usize,
                        n = inout(reg) steps => _,
                        pf = inout(reg) pf => _,
                        pfs = in(reg) pf_step,
                        acc = in(reg) acc as u32,
                        out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                        out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                        options(nostack),
                    );
                }
            }
        };
    }
    // Component byte offsets in a step: h 0, l 2048, t 4096.
    kernel!(
        /// lh, hh, hl.
        kernel3,
        4096,
        concat!(
            new_ab!(2048, 0, pf!(0), pf!(1 2), pf!(3), pf!(4)),
            new_a!(0, pf!(5 6), pf!(7), pf!(8), pf!(9 10)),
            new_b!(2048, pf!(11), pf!(12), pf!(13 14), pf!(15)),
        )
    );
    kernel!(
        /// lh, hh, hl, ll.
        kernel4,
        4096,
        concat!(
            new_ab!(2048, 0, pf!(0), pf!(1), pf!(2), pf!(3)),
            new_a!(0, pf!(4), pf!(5), pf!(6), pf!(7)),
            new_b!(2048, pf!(8), pf!(9), pf!(10), pf!(11)),
            new_a!(2048, pf!(12), pf!(13), pf!(14), pf!(15)),
        )
    );
    kernel!(
        /// th, lh, ll, hl, hh, ht.
        kernel6,
        6144,
        concat!(
            new_ab!(4096, 0, pf!(0), pf!(1), pf!(2), pf!(3)),
            new_a!(2048, pf!(4), pf!(5), pf!(6), pf!(7)),
            new_b!(2048, pf!(8), pf!(9), pf!(10), pf!(11)),
            new_a!(0, pf!(12), pf!(13), pf!(14), pf!(15)),
            new_b!(0, pf!(16), pf!(17), pf!(18), pf!(19)),
            new_b!(4096, pf!(20), pf!(21), pf!(22), pf!(23)),
        )
    );

    /// Start of row `r` of the output blocks (left half; the right half is
    /// 256 floats further).
    #[inline]
    fn block_row(r: usize) -> usize {
        r / MR * BLOCK + (r % MR) / 16 * 512 + r % 16 * 16
    }

    /// Copies (or adds) `m` rows of `ncols` columns from output blocks.
    ///
    /// # Safety
    /// AVX-512F; `blocks` holds `m.div_ceil(32)` blocks; `out` writable for
    /// `m` rows of `ncols <= 32` floats with stride `ldc`.
    #[target_feature(enable = "avx512f")]
    unsafe fn store_blocks(
        blocks: *const f32,
        m: usize,
        ncols: usize,
        out: *mut f32,
        ldc: usize,
        acc: bool,
    ) {
        let mask = ((1u64 << ncols) - 1) as u32;
        for r in 0..m {
            for (h, mk) in [(0, mask as u16), (1, (mask >> 16) as u16)] {
                // SAFETY: caller contract; masked-off lanes are not accessed.
                unsafe {
                    let mut v = _mm512_loadu_ps(blocks.add(block_row(r) + h * 256));
                    let o = out.wrapping_add(r * ldc + h * 16);
                    if acc {
                        v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, o));
                    }
                    _mm512_mask_storeu_ps(o, mk, v);
                }
            }
        }
    }

    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> =
            std::cell::RefCell::new(Scratch::default());
    }

    pub(super) fn try_matmul(
        a: &[f32],
        m: usize,
        w: &PackedWeight,
        x: &AmxWeight,
        out: &mut [f32],
        pool: &Pool,
        epi: Epi,
    ) -> bool {
        let k = w.k();
        if !rows_worthwhile(m) || k == 0 {
            return false;
        }
        let ok = AtomicBool::new(true);
        pool.parallel_for_chunks(m, m.div_ceil(pool.threads()), |r| {
            // SAFETY: an `AmxWeight` exists only if AVX-512F is available.
            if !unsafe { rows_in_range(&a[r.start * k..r.end * k], k) } {
                ok.store(false, Ordering::Relaxed);
            }
        });
        if !ok.into_inner() {
            return false;
        }
        let ld = out.len() / m;
        for (a, out) in a.chunks(MC * k).zip(out.chunks_mut(MC * ld)) {
            run(a, a.len() / k, w, x, out, pool, epi);
        }
        true
    }

    /// The product for `m <= MC` rows, inputs in range.
    fn run(
        a: &[f32],
        m: usize,
        w: &PackedWeight,
        x: &AmxWeight,
        out: &mut [f32],
        pool: &Pool,
        epi: Epi,
    ) {
        let (n, k) = (w.n(), w.k());
        let comps = x.products.components();
        let kernel = match x.products {
            Products::Three => kernel3,
            Products::Four => kernel4,
            Products::Six => kernel6,
        };
        let panels = n.div_ceil(NR);
        // Items are output panels; for SwiGlu (gate, up) panel pairs.
        let (items, parts) = if epi == Epi::SwiGlu {
            (panels / 2, 2)
        } else {
            (panels, 1)
        };
        let ldc = out.len() / m;
        let threads = pool.threads();
        let groups = m.div_ceil(MR);
        // Equal slices of whole steps.
        let steps = k.div_ceil(KS);
        let nq = steps.div_ceil(KC / KS);
        let qs = steps.div_ceil(nq);
        // Floats per step of one panel / one row group, and per panel.
        let fs = comps * 512;
        let panel_len = steps * fs;
        // Prefetch: `comps * 32` lines per step of the next micro-panel,
        // split over the first four row groups (a quarter each).
        let pf_lines = comps * 8;
        let apk_len = groups * steps * fs;
        let epi_len = 3 * groups * BLOCK;
        let wp = SyncPtr(x.data.as_slice().as_ptr().cast_mut());
        let outp = SyncPtr(out.as_mut_ptr());
        SCRATCH.with(|sc| {
            let sc = &mut *sc.borrow_mut();
            let apk = SyncPtr(Scratch::buf(&mut sc.apk, apk_len * threads));
            let blk = SyncPtr(Scratch::buf(&mut sc.epi, epi_len * threads));
            if sc.ranges.len() < threads {
                sc.ranges.resize_with(threads, || Padded(AtomicU64::new(0)));
            }
            for (t, r) in sc.ranges[..threads].iter().enumerate() {
                let (f, b) = (items * t / threads, items * (t + 1) / threads);
                r.0.store(f as u64 | (b as u64) << 32, Ordering::Relaxed);
            }
            let ranges = &sc.ranges[..threads];
            let (wp, outp, apk, blk) = (&wp, &outp, &apk, &blk);

            pool.broadcast(|t| {
                // SAFETY: an `AmxWeight` exists only if AMX is supported.
                let _tiles = unsafe { Tiles::configure() };
                // SAFETY: share `t` owns these parts of the scratch buffers.
                let (apk, blk) = unsafe { (apk.0.add(t * apk_len), blk.0.add(t * epi_len)) };
                // Threads start at different row groups (spreads the first
                // reads of the shared activations).
                let rot = t * groups / threads;
                let mut packed = vec![false; nq * groups];
                while let Some((p, own)) = next_item(ranges, t) {
                    let more = own && {
                        let s = ranges[t].0.load(Ordering::Relaxed);
                        (s & 0xffff_ffff) < (s >> 32)
                    };
                    for q in 0..nq {
                        let s0 = q * qs;
                        let ns = qs.min(steps - s0);
                        for part in 0..parts {
                            // SAFETY: panel `p + part * items` and slice `q`
                            // lie within the weight copy.
                            let b = unsafe {
                                wp.0.add((p + part * items) * panel_len + s0 * fs)
                                    .cast_const()
                            };
                            // What this thread reads next of this part: the
                            // following slice or panel, contiguous in memory.
                            let next = b.wrapping_add(ns * fs) as *const u8;
                            let pf_on = q + 1 < nq || more;
                            for gi in 0..groups {
                                let g = (gi + rot) % groups;
                                let (pf, pf_step) = if pf_on && gi < 4 {
                                    (next.wrapping_add(gi * ns * pf_lines * 64), pf_lines * 64)
                                } else {
                                    (b as *const u8, 0)
                                };
                                // SAFETY: the packed group `(q, g)` is this
                                // share's, written before its first use from
                                // in-bounds rows of `a`; output blocks are
                                // this share's; tiles are configured.
                                unsafe {
                                    let ap = apk.add(s0 * groups * fs + g * ns * fs);
                                    let done = &mut packed[q * groups + g];
                                    if !std::mem::replace(done, true) {
                                        let src = a.as_ptr().add(g * MR * k + s0 * KS);
                                        let rows = MR.min(m - g * MR);
                                        let valid = k - s0 * KS;
                                        match comps {
                                            2 => pack_rows::<2>(src, k, rows, valid, ns, ap),
                                            _ => pack_rows::<3>(src, k, rows, valid, ns, ap),
                                        }
                                    }
                                    let c = blk.add((part * groups + g) * BLOCK);
                                    kernel(ns, ap, b, c, q > 0, pf, pf_step);
                                }
                            }
                        }
                    }
                    let len = groups * BLOCK;
                    // SAFETY: the three block arrays of this share are
                    // disjoint; output columns `p*32..` of all rows belong to
                    // this item only.
                    unsafe {
                        let o = outp.0.add(p * NR);
                        if epi == Epi::SwiGlu {
                            let gate = std::slice::from_raw_parts(blk, len);
                            let up = std::slice::from_raw_parts(blk.add(len), len);
                            let res = std::slice::from_raw_parts_mut(blk.add(2 * len), len);
                            crate::ops::silu_mul(gate, up, res);
                            store_blocks(res.as_ptr(), m, NR, o, ldc, false);
                        } else {
                            let ncols = NR.min(n - p * NR);
                            store_blocks(blk, m, ncols, o, ldc, epi == Epi::Acc);
                        }
                    }
                }
            });
        });
    }
}
