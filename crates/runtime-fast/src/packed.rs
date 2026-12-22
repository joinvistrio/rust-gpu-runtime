// SPDX-License-Identifier: GPL-2.0-only
//! Lossless 28-bit encoding of F32 weights for the decode path (AVX-512).
//!
//! Decode is bound by DRAM: every token streams all linear weights. F32
//! weights of one tensor use few exponents, so 28 bits per weight (sign, 23
//! mantissa bits, 4-bit exponent offset from a per-panel base) hold almost
//! all of them exactly: 1/8 less traffic. The rest (exponent outside the
//! 16-value window) go to a per-panel exception list. This is a storage
//! format, not a quantization: [`Packed28::unpack`] returns the original
//! bits of every weight, NaN payloads and signed zeros included.
//!
//! # Layout
//! Same panels as [`PackedWeight`] (`[n/32][k][32]`). Four rows of a panel
//! are 8 vectors of 16 lanes; they are stored in 7 aligned cache lines (448
//! bytes, not 512). Line `i < 7` holds vector `i` with every F32's 8-bit
//! exponent `e` replaced by 4 junk bits (30..27) and `e - base` (26..23);
//! sign and mantissa stay where they are. The 28 bits of vector 7 are cut
//! into 7 nibbles, one per line, stored in the junk bits:
//!
//! ```text
//! line i, lane c:  s | nibble i of v7 | e - base | mantissa
//!                 31   30..27           26..23     22..0
//! ```
//!
//! Decoding a line is one AND and one integer ADD; vector 7 takes 7 shifts,
//! 6 bit selects and the same AND / ADD. No load crosses a cache line. (A
//! bit-contiguous layout, 16 weights in 56 bytes, ran at about 0.6 times the
//! speed of plain F32 from DRAM, whatever the prefetch: most loads cross a
//! line.)
//!
//! # Product and summation order
//! Column sums run exactly as in the F32 GEMV kernel (4 accumulators per
//! column by row mod 4, same final adds), with an excepted weight `w`
//! replaced by the placeholder `ph = 2^(base - 127)` (`0` if `base = 0`).
//! Then, for the panel's exceptions in storage order (row, then column), the
//! column gets `y = fma(x, w, fma(-x, ph, y))`; the residual add (`acc`)
//! comes last. If after that `|x ph| > |y|` for one of the column's
//! exceptions, or `y` is not finite, the placeholder's term may have absorbed
//! the others (a huge activation on a tiny or zero weight), and the column is
//! recomputed exactly as the F32 kernel does. Panels without exceptions
//! therefore give results bit-identical to the F32 kernel, others differ by
//! the rounding of the reordered terms only. Results do not depend on how
//! panels are grouped.
//!
//! # Streaming
//! Up to [`STREAMS`] panels are computed together, 8 rows at a time in turn
//! (accumulators parked in L1 between turns), each prefetched into L2 far
//! ahead and into L1 near: more DRAM pages open at once and more misses in
//! flight than one stream gets (see `examples/packed_bench.rs`).
use crate::gemm::{gemv, AlignedVec, Isa, PackedWeight, NR};
use crate::pool::Pool;
use std::ops::Range;

/// Panels computed together by the kernel (also the decoder's panels per
/// work item).
pub const STREAMS: usize = 4;
/// Bytes per group of 4 rows of a panel.
const GROUP: usize = 448;
/// Largest exponent base (`base + 15 <= 254`: never an Inf/NaN pattern).
const MAX_BASE: u32 = 239;
/// A tensor with more than one exception per this many weights stays F32
/// (an exception costs 12 bytes and two scalar FMAs).
const MIN_WEIGHTS_PER_EXCEPTION: usize = 512;

/// A weight outside its panel's exponent window.
#[derive(Clone, Copy, Debug)]
struct Exception {
    row: u32,
    col: u32,
    value: f32,
}

#[derive(Clone, Copy, Debug)]
struct Panel {
    /// Smallest exponent of the panel's window.
    base: u32,
    /// The panel's exceptions, `first..first + count`.
    first: u32,
    count: u32,
}

/// A [`PackedWeight`] in the 28-bit format (see the module docs).
pub struct Packed28 {
    n: usize,
    k: usize,
    data: AlignedVec,
    panels: Vec<Panel>,
    exceptions: Vec<Exception>,
}

#[inline]
fn exponent(u: u32) -> u32 {
    (u >> 23) & 255
}

/// The exponent base whose window holds the most of `panel`'s weights.
fn choose_base(panel: &[f32], ncols: usize) -> u32 {
    let mut hist = [0u32; 256];
    for row in panel.chunks_exact(NR) {
        for v in &row[..ncols] {
            hist[exponent(v.to_bits()) as usize] += 1;
        }
    }
    let mut inside: u32 = hist[..16].iter().sum();
    let (mut best, mut base) = (inside, 0);
    for b in 1..=MAX_BASE as usize {
        inside = inside - hist[b - 1] + hist[b + 15];
        if inside >= best {
            (best, base) = (inside, b as u32);
        }
    }
    base
}

/// Encodes `panel` (`k * NR` floats, the first `ncols` columns valid) into
/// `out` (`k / 4 * GROUP / 4` words); appends its exceptions.
fn encode_panel(panel: &[f32], ncols: usize, out: &mut [u32], exc: &mut Vec<Exception>) -> u32 {
    let base = choose_base(panel, ncols);
    for (g, (rows, words)) in panel
        .chunks_exact(4 * NR)
        .zip(out.chunks_exact_mut(GROUP / 4))
        .enumerate()
    {
        let mut code = [0u32; 4 * NR];
        for (i, (c, w)) in code.iter_mut().zip(rows).enumerate() {
            let u = w.to_bits();
            let e = exponent(u);
            if (base..base + 16).contains(&e) {
                *c = (u & 0x807f_ffff) | (e - base) << 23;
            } else if i % NR < ncols {
                // Code 0 is the placeholder. (Padding columns outside the
                // window keep it too; their sums are never stored.)
                exc.push(Exception {
                    row: (4 * g + i / NR) as u32,
                    col: (i % NR) as u32,
                    value: *w,
                });
            }
        }
        for lane in 0..16 {
            let v7 = code[7 * 16 + lane];
            for line in 0..7 {
                let nibble = nibble_of(v7, line);
                words[line * 16 + lane] = code[line * 16 + lane] | nibble << 27;
            }
        }
    }
    base
}

/// Nibble `line` of the 28 code bits of vector 7: bits 26..3 from the top
/// for lines 0 to 5, then bits 2..0 and the sign.
#[inline]
fn nibble_of(v7: u32, line: usize) -> u32 {
    if line < 6 {
        (v7 >> (23 - 4 * line)) & 15
    } else {
        v7.rotate_left(1) & 15
    }
}

/// Weight `i` (row `i / NR`, column `i % NR`) of a group of 4 rows of a panel
/// with exponent base `base`; the placeholder for an excepted weight.
fn decode(group: &[f32], i: usize, base: u32) -> f32 {
    let (vec, lane) = (i / 16, i % 16);
    let code = if vec < 7 {
        group[vec * 16 + lane].to_bits() & 0x87ff_ffff
    } else {
        (0..7).fold(0, |v, line| {
            let nibble = (group[line * 16 + lane].to_bits() >> 27) & 15;
            v | if line < 6 {
                nibble << (23 - 4 * line)
            } else {
                nibble.rotate_right(1)
            }
        })
    };
    f32::from_bits(code + (base << 23))
}

impl Packed28 {
    /// Whether this CPU (and `RGR_FAST_ISA`) can run the kernel.
    pub fn is_supported() -> bool {
        cfg!(target_arch = "x86_64") && Isa::active() == Isa::Avx512
    }

    /// Encodes `w`, or `None` when the format does not suit it: `k` not a
    /// multiple of 4, no weights, or too many exceptions.
    pub fn new(w: &PackedWeight, pool: &Pool) -> Option<Self> {
        let (n, k) = (w.n(), w.k());
        let np = gemv::items(w);
        if n == 0 || k == 0 || !k.is_multiple_of(4) || u32::try_from(n * k).is_err() {
            return None;
        }
        let words = k / 4 * GROUP / 4;
        let mut data = AlignedVec::zeroed(np * words);
        /// The destination buffer, shared by the encoding tasks.
        struct Out(*mut u32);
        // SAFETY: every task writes only its own panel's words.
        unsafe impl Sync for Out {}
        let out = Out(data.as_mut_slice().as_mut_ptr() as *mut u32);
        let out = &out;
        let parts: Vec<std::sync::Mutex<(u32, Vec<Exception>)>> =
            (0..np).map(|_| Default::default()).collect();
        pool.parallel_for(np, |jp| {
            // SAFETY: panel `jp` owns words `jp * words..(jp + 1) * words`;
            // u32 and f32 have the same layout and any bits are valid.
            let dst = unsafe { std::slice::from_raw_parts_mut(out.0.add(jp * words), words) };
            let mut exc = Vec::new();
            let base = encode_panel(w.panel(jp), NR.min(n - jp * NR), dst, &mut exc);
            *parts[jp].lock().unwrap_or_else(|e| e.into_inner()) = (base, exc);
        });
        let mut panels = Vec::with_capacity(np);
        let mut exceptions = Vec::new();
        for p in parts {
            let (base, exc) = p.into_inner().unwrap_or_else(|e| e.into_inner());
            panels.push(Panel {
                base,
                first: exceptions.len() as u32,
                count: exc.len() as u32,
            });
            exceptions.extend(exc);
        }
        if exceptions.len() > n * k / MIN_WEIGHTS_PER_EXCEPTION {
            return None;
        }
        Some(Self {
            n,
            k,
            data,
            panels,
            exceptions,
        })
    }

    /// Output features.
    pub fn n(&self) -> usize {
        self.n
    }
    /// Input features.
    pub fn k(&self) -> usize {
        self.k
    }
    /// Weights kept in the exception list.
    pub fn exceptions(&self) -> usize {
        self.exceptions.len()
    }
    /// Heap bytes held.
    pub fn bytes(&self) -> usize {
        self.data.as_slice().len() * 4
            + std::mem::size_of_val(&self.panels[..])
            + std::mem::size_of_val(&self.exceptions[..])
    }

    /// Bytes per panel of the main stream.
    fn stride(&self) -> usize {
        self.k / 4 * GROUP
    }

    /// Start of panel `jp` and bytes up to the end of panel `end - 1`, for
    /// prefetching.
    pub(crate) fn span(&self, jp: usize, end: usize) -> (*const u8, usize) {
        let p = self.data.as_slice().as_ptr() as *const u8;
        (
            p.wrapping_add(jp * self.stride()),
            end.saturating_sub(jp) * self.stride(),
        )
    }

    /// Decodes everything back to the row-major `[n, k]` weight (portable
    /// code; bit-identical to the encoder's input).
    pub fn unpack(&self) -> Vec<f32> {
        let (n, k) = (self.n, self.k);
        let words = self.stride() / 4;
        let mut w = vec![0.0f32; n * k];
        for (jp, panel) in self.data.as_slice().chunks_exact(words).enumerate() {
            let info = self.panels[jp];
            let ncols = NR.min(n - jp * NR);
            for (g, group) in panel.chunks_exact(GROUP / 4).enumerate() {
                for i in 0..4 * NR {
                    if i % NR < ncols {
                        w[(jp * NR + i % NR) * k + 4 * g + i / NR] = decode(group, i, info.base);
                    }
                }
            }
            for e in self.panel_exceptions(info) {
                w[(jp * NR + e.col as usize) * k + e.row as usize] = e.value;
            }
        }
        w
    }

    fn panel_exceptions(&self, p: Panel) -> &[Exception] {
        &self.exceptions[p.first as usize..(p.first + p.count) as usize]
    }

    /// `out = w a` (`out += w a` with `acc`) on `pool`.
    ///
    /// Panics on length mismatches or without AVX-512 (see
    /// [`Packed28::is_supported`]).
    pub fn matvec(&self, a: &[f32], out: &mut [f32], acc: bool, pool: &Pool) {
        assert_eq!(a.len(), self.k, "input length");
        assert_eq!(out.len(), self.n, "output length");
        assert!(Isa::Avx512.is_supported(), "AVX-512 required");
        struct Out(*mut f32);
        // SAFETY: tasks write disjoint panels' columns.
        unsafe impl Sync for Out {}
        let out = Out(out.as_mut_ptr());
        let out = &out;
        let np = self.panels.len();
        pool.parallel_for_chunks(np.div_ceil(STREAMS), 2, |r| {
            // SAFETY: lengths and CPU support checked above; every panel is
            // in one task.
            unsafe {
                self.range(
                    a.as_ptr(),
                    r.start * STREAMS..(r.end * STREAMS).min(np),
                    out.0,
                    acc,
                )
            }
        });
    }

    /// `out[j] (+)= a . w[j]` for the columns `j` of `panels`.
    ///
    /// # Safety
    /// AVX-512F available; `a` readable for `k` floats; `out` writable for
    /// `n` floats; `panels` within the weight; no other thread accesses the
    /// written columns concurrently.
    pub(crate) unsafe fn range(
        &self,
        a: *const f32,
        panels: Range<usize>,
        out: *mut f32,
        acc: bool,
    ) {
        let mut jp = panels.start;
        while jp < panels.end {
            let s = match panels.end - jp {
                STREAMS.. => STREAMS,
                2.. => 2,
                _ => 1,
            };
            let ids: [usize; STREAMS] = std::array::from_fn(|i| jp + i.min(s - 1));
            let mut y = Sums::default();
            // SAFETY: caller contract; the first `s` ids are in `panels`.
            unsafe {
                self.sums(a, &ids[..s], &mut y);
                for (i, y) in y.0.iter().enumerate().take(s) {
                    let col = (jp + i) * NR;
                    let o = std::slice::from_raw_parts_mut(out.add(col), NR.min(self.n - col));
                    if acc {
                        o.iter_mut().zip(y).for_each(|(o, y)| *o += y);
                    } else {
                        o.copy_from_slice(&y[..o.len()]);
                    }
                }
            }
            jp += s;
        }
    }

    /// `out[j] = silu(a . gate[j]) * (a . up[j])` for the columns of gate
    /// panels `items` of a `[gate; up]` weight whose halves are whole panels.
    ///
    /// # Safety
    /// As in [`Packed28::range`], with `out` writable for `n / 2` floats,
    /// `n / 2` a multiple of `NR` and `items.end <= n / 2 / NR`.
    pub(crate) unsafe fn swiglu_range(&self, a: *const f32, items: Range<usize>, out: *mut f32) {
        const PAIRS: usize = STREAMS / 2;
        let half = self.n / 2 / NR;
        let mut jp = items.start;
        while jp < items.end {
            let pairs = if items.end - jp >= PAIRS { PAIRS } else { 1 };
            // Gate panels, then their up panels.
            let ids: [usize; STREAMS] = std::array::from_fn(|i| {
                let i = i % (2 * pairs);
                jp + i % pairs + i / pairs * half
            });
            let mut y = Sums::default();
            // SAFETY: caller contract; all ids are panels of this weight.
            unsafe {
                self.sums(a, &ids[..2 * pairs], &mut y);
                for i in 0..pairs {
                    let o = std::slice::from_raw_parts_mut(out.add((jp + i) * NR), NR);
                    crate::ops::silu_mul(&y.0[i], &y.0[pairs + i], o);
                }
            }
            jp += pairs;
        }
    }

    /// Column sums of panels `ids` (1, 2 or [`STREAMS`] of them).
    ///
    /// # Safety
    /// AVX-512F available; `a` readable for `k` floats; `ids` in range.
    #[inline]
    unsafe fn sums(&self, a: *const f32, ids: &[usize], y: &mut Sums) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: forwarded contract; lengths match the const parameter.
        unsafe {
            match ids.len() {
                1 => self.sums_avx512::<1>(a, ids, y),
                2 => self.sums_avx512::<2>(a, ids, y),

                STREAMS => self.sums_avx512::<STREAMS>(a, ids, y),
                _ => unreachable!("panel group size"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a, ids, y);
            unreachable!("Packed28 needs AVX-512");
        }
    }

    /// See [`Packed28::sums`]; `S == ids.len()`.
    ///
    /// # Safety
    /// As in [`Packed28::sums`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn sums_avx512<const S: usize>(&self, a: *const f32, ids: &[usize], y: &mut Sums) {
        use std::arch::x86_64::*;
        /// Rows per turn of a stream.
        const TURN: usize = 8;
        /// Prefetch distances in bytes: into L1, and into L2.
        const NEAR: usize = 2048;
        const FAR: usize = 12288;
        let ids: &[usize; S] = ids.try_into().expect("panel group size");
        let info = ids.map(|jp| self.panels[jp]);
        let k = self.k;
        // SAFETY (whole body): every load stays inside panel `ids[s]`'s
        // `k / 4` groups or `a[0..k]`; prefetches are hints and may point
        // anywhere; `Sums` rows are 64-byte aligned.
        unsafe {
            let base = self.data.as_slice().as_ptr() as *const u8;
            let ptr = ids.map(|jp| base.add(jp * self.stride()));
            for p in &info {
                // Used after the panel: fetch them meanwhile.
                for line in (0..p.count.min(64) as usize).step_by(5) {
                    let e = self
                        .exceptions
                        .as_ptr()
                        .wrapping_add(p.first as usize + line);
                    _mm_prefetch::<_MM_HINT_T0>(e as *const i8);
                }
            }
            let bias = info.map(|p| _mm512_set1_epi32((p.base << 23) as i32));
            let keep = _mm512_set1_epi32(0x87ff_ffff_u32 as i32);
            // Bits of vector 7 already in place before merging line i + 1.
            let have = [
                0x0780_0000,
                0x07f8_0000,
                0x07ff_8000,
                0x07ff_f800,
                0x07ff_ff80,
                0x07ff_fff8,
            ]
            .map(|m| _mm512_set1_epi32(m));
            let mut parked = [[_mm512_setzero_ps(); 8]; S];
            let mut row = 0;
            while row < k {
                let turn = TURN.min(k - row);
                for s in 0..S {
                    let mut acc = parked[s];
                    for r in (row..row + turn).step_by(4) {
                        let q = ptr[s].add(r / 4 * GROUP);
                        for l in 0..7 {
                            let q = q.wrapping_add(l * 64);
                            _mm_prefetch::<_MM_HINT_T0>(q.wrapping_add(NEAR) as *const i8);
                            _mm_prefetch::<_MM_HINT_T1>(q.wrapping_add(FAR) as *const i8);
                        }
                        let line = |i: usize| _mm512_load_si512(q.add(i * 64) as *const __m512i);
                        let float = |code: __m512i| {
                            _mm512_castsi512_ps(_mm512_add_epi32(
                                _mm512_and_si512(code, keep),
                                bias[s],
                            ))
                        };
                        let l: [__m512i; 7] = [
                            line(0),
                            line(1),
                            line(2),
                            line(3),
                            line(4),
                            line(5),
                            line(6),
                        ];
                        // `mask ? done : next`, bit by bit.
                        macro_rules! merge {
                            ($done:expr, $next:expr, $i:expr) => {
                                _mm512_ternarylogic_epi32::<0xe4>($done, $next, have[$i])
                            };
                        }
                        let v = _mm512_srli_epi32::<4>(l[0]);
                        let v = merge!(v, _mm512_srli_epi32::<8>(l[1]), 0);
                        let v = merge!(v, _mm512_srli_epi32::<12>(l[2]), 1);
                        let v = merge!(v, _mm512_srli_epi32::<16>(l[3]), 2);
                        let v = merge!(v, _mm512_srli_epi32::<20>(l[4]), 3);
                        let v = merge!(v, _mm512_srli_epi32::<24>(l[5]), 4);
                        let v = merge!(v, _mm512_rol_epi32::<4>(l[6]), 5);
                        let w = [l[0], l[1], l[2], l[3], l[4], l[5], l[6], v];
                        for u in 0..4 {
                            let x = _mm512_set1_ps(*a.add(r + u));
                            acc[2 * u] = _mm512_fmadd_ps(x, float(w[2 * u]), acc[2 * u]);
                            acc[2 * u + 1] =
                                _mm512_fmadd_ps(x, float(w[2 * u + 1]), acc[2 * u + 1]);
                        }
                    }
                    parked[s] = acc;
                }
                row += turn;
            }
            for s in 0..S {
                let t = &parked[s];
                let y = &mut y.0[s];
                for half in 0..2 {
                    let v = _mm512_add_ps(
                        _mm512_add_ps(t[half], t[2 + half]),
                        _mm512_add_ps(t[4 + half], t[6 + half]),
                    );
                    _mm512_storeu_ps(y.as_mut_ptr().add(16 * half), v);
                }
                let ph = f32::from_bits(info[s].base << 23);
                let exceptions = self.panel_exceptions(info[s]);
                for e in exceptions {
                    let x = *a.add(e.row as usize);
                    let y = &mut y[e.col as usize];
                    *y = x.mul_add(e.value, (-x).mul_add(ph, *y));
                }
                let mut redone = 0u32;
                for e in exceptions {
                    // (Overflows of the placeholder's term included.)
                    let ghost = (*a.add(e.row as usize) * ph).abs();
                    let y = &mut y[e.col as usize];
                    if (ghost > y.abs() || !y.is_finite()) && redone & (1 << e.col) == 0 {
                        redone |= 1 << e.col;
                        *y = self.column(a, ids[s], e.col as usize);
                    }
                }
            }
        }
    }

    /// Column `col` of panel `jp` times `a`, exactly as the F32 GEMV kernel
    /// computes it.
    ///
    /// # Safety
    /// AVX-512F available; `a` readable for `k` floats.
    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[target_feature(enable = "avx512f")]
    unsafe fn column(&self, a: *const f32, jp: usize, col: usize) -> f32 {
        // SAFETY: caller contract.
        let a = unsafe { std::slice::from_raw_parts(a, self.k) };
        let words = self.stride() / 4;
        let panel = &self.data.as_slice()[jp * words..(jp + 1) * words];
        let info = self.panels[jp];
        // In row order.
        let mut exceptions = self
            .panel_exceptions(info)
            .iter()
            .filter(|e| e.col as usize == col)
            .peekable();
        let mut acc = [0.0f32; 4];
        for (p, &x) in a.iter().enumerate() {
            let w = match exceptions.next_if(|e| e.row as usize == p) {
                Some(e) => e.value,
                None => {
                    let group = &panel[p / 4 * (GROUP / 4)..][..GROUP / 4];
                    decode(group, p % 4 * NR + col, info.base)
                }
            };
            acc[p % 4] = x.mul_add(w, acc[p % 4]);
        }
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }
}

/// Column sums of up to [`STREAMS`] panels.
#[derive(Default)]
#[repr(align(64))]
struct Sums([[f32; NR]; STREAMS]);

/// The decode step's view of a weight: the F32 panels, or their 28-bit form
/// when there is one. Work items are panels for F32 and groups of up to
/// [`STREAMS`] panels for the 28-bit form.
#[derive(Clone, Copy)]
pub(crate) struct DecodeWeight<'a> {
    f32: &'a PackedWeight,
    packed: Option<&'a Packed28>,
}

impl<'a> DecodeWeight<'a> {
    pub(crate) fn new(f32: &'a PackedWeight, packed: Option<&'a Packed28>) -> Self {
        Self { f32, packed }
    }

    /// Output columns.
    pub(crate) fn n(&self) -> usize {
        self.f32.n()
    }

    /// Panels of item `j`, `per` panels per item, out of `total`.
    fn group(j: usize, per: usize, total: usize) -> Range<usize> {
        (j * per).min(total)..((j + 1) * per).min(total)
    }

    /// Work items for [`DecodeWeight::item`].
    pub(crate) fn items(&self) -> usize {
        let np = gemv::items(self.f32);
        match self.packed {
            Some(_) => np.div_ceil(STREAMS),
            None => np,
        }
    }

    /// Work items for [`DecodeWeight::swiglu_item`], or `None` as in
    /// `gemv::swiglu_items`.
    pub(crate) fn swiglu_items(&self) -> Option<usize> {
        let pairs = gemv::swiglu_items(self.f32)?;
        Some(match self.packed {
            Some(_) => pairs.div_ceil(STREAMS / 2),
            None => pairs,
        })
    }

    /// Output columns of item `j`.
    pub(crate) fn columns(&self, j: usize) -> Range<usize> {
        let per = if self.packed.is_some() { STREAMS } else { 1 };
        Self::group(j, per * NR, self.f32.n())
    }

    /// `out[c] (+)= a . w[c]` for the columns `c` of item `j`.
    ///
    /// # Safety
    /// `a` readable for `k` floats, `out` writable for `n`; `j < items()`;
    /// no other thread accesses the written columns concurrently.
    pub(crate) unsafe fn item(&self, a: *const f32, j: usize, out: *mut f32, acc: bool) {
        // SAFETY: caller contract; a `Packed28` is only handed to the
        // decoder when `Packed28::is_supported`.
        unsafe {
            match self.packed {
                Some(p) => p.range(a, Self::group(j, STREAMS, p.panels.len()), out, acc),
                None => gemv::range(a, self.f32, j..j + 1, out, acc),
            }
        }
    }

    /// Fused SwiGLU of item `j` of a `[gate; up]` weight.
    ///
    /// # Safety
    /// As in [`DecodeWeight::item`], with `out` writable for `n / 2` floats
    /// and `j < swiglu_items()`.
    pub(crate) unsafe fn swiglu_item(&self, a: *const f32, j: usize, out: *mut f32) {
        // SAFETY: as in `item`.
        unsafe {
            match self.packed {
                Some(p) => {
                    let pairs = p.n / 2 / NR;
                    p.swiglu_range(a, Self::group(j, STREAMS / 2, pairs), out)
                }
                None => gemv::swiglu_range(a, self.f32, j..j + 1, out),
            }
        }
    }

    /// Memory region number `r` (address, bytes) of the items `items`, in
    /// the order a thread reads them; `None` past the last one. `swiglu`:
    /// the items are (gate, up) ones.
    pub(crate) fn region(
        &self,
        items: &Range<usize>,
        swiglu: bool,
        r: usize,
    ) -> Option<(*const u8, usize)> {
        let span = |a: usize, b: usize| match self.packed {
            Some(p) => p.span(a, b),
            None => (
                gemv::panel_ptr(self.f32, a),
                (b - a) * gemv::panel_bytes(self.f32),
            ),
        };
        let total = gemv::items(self.f32);
        if !swiglu {
            let per = if self.packed.is_some() { STREAMS } else { 1 };
            // The home panels are contiguous.
            return (r == 0 && !items.is_empty())
                .then(|| span(items.start * per, (items.end * per).min(total)));
        }
        // Gate and up panels of each home item, in turn.
        let per = if self.packed.is_some() {
            STREAMS / 2
        } else {
            1
        };
        let j = items.start + r / 2;
        (j < items.end).then(|| {
            let g = Self::group(j, per, total / 2);
            let up = r % 2 * (total / 2);
            span(g.start + up, g.end + up)
        })
    }
}
