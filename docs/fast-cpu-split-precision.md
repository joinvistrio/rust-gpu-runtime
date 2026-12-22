# Split-precision (2x/3xBF16) prefill GEMM: error analysis

Companion to `fast-cpu-numerics.md` (called "NUM" below; same notation, `u = 2^-24`,
`σ` = std of the oracle logits, "max" = `max_v |z_v − z*_v| / σ`). It covers a prefill GEMM on
AMX-BF16 that splits every F32 operand into BF16 parts and sums partial products in F32
with `TDPBF16PS`. Decode, attention scores, softmax, norms and the KV cache stay F32.

**Status in the code** (`crates/runtime-fast/src/amx.rs`): opt-in, off by default. `RGR_FAST_AMX=1` turns it on for
products with at least 32 rows; `RGR_FAST_AMX_PRODUCTS` = 6 (default), 4 or 3. With **6 products only weights with
k ≤ 1024 are split**: beyond that it was slower than F32, so on m the down projection (k = 2816) stays F32
in every layer; on s (k ≤ 704) nothing is excluded. 3 and 4 products have no such limit. The last layer's q, attention,
o, gate, up, down and the lm_head run at m = 1 and are always F32.

## Summary

| products | parts per value | error per GEMM output (rms, relative) | logits max, m, protocol prompt | logits max, m, 12 prompts | passes tier `f32` (5e-5)? |
|---|---|---|---|---|---|
| 3 `{11,12,21}` | 2 | 74u, any k | 4.8e-5 (engine rule 4.5e-5) | 4.5e-5 to **5.5e-5** | protocol prompt yes, by 1.05x to 1.1x; 3 of 12 prompts **fail** (all GEMMs split) |
| 4 `{11,12,21,22}` | 2 | 58u, any k | 3.5e-5 (3.2e-5) | 3.4e-5 to 4.9e-5 | yes, by 1.4x to 1.6x; thinnest prompt 1.03x |
| 6 `{11,12,21,22,13,31}` | 3 | 4u to 7u | 3.9e-6 (4.1e-6) | 3.3e-6 to 4.5e-6 | yes, by 12x: same as plain F32 |
| 6 as shipped: down projection of m in F32 (real engine) | 3 | 4u; down 14u | 5.9e-6 | up to 6.1e-6 | yes, by 8x |
| plain F32 (NumPy sgemm / `runtime-fast` round 4) | | 6u (one FMA chain: 10u to 16u) | 4.1e-6 / 7.2e-6 | 3.3e-6 to 4.2e-6 / up to 7.9e-6 | yes, 12x / 7x |
| llama.cpp F32 KV, no FA (NUM) | | | 2.4e-6 | | yes, 21x |
| llama.cpp F16 KV (NUM) | | | 6.4e-4 | | no, 13x over |

- **3 and 4 products are not F32 accuracy.** At the logits of m, 3 products is 7x (against
  `runtime-fast`) to 12x (NumPy sgemm) and 4 products 5x to 9x above plain F32; both are 15x to 20x above
  llama.cpp F32 and 13x to 18x below llama.cpp F16-KV. They pass the gate on the protocol
  prompt, but without a dependable margin.
- **6 products is F32 accuracy**: the three parts represent every F32 value exactly
  (barring underflow) and the F32 accumulation chains are shorter than an FMA chain. It is as
  accurate as plain F32 here, typically and in the worst case.
- All greedy tokens match the oracle in every variant (128 teacher-forced steps, s and m).
- Recommendation: keep the default and the headline pure F32; report split modes as separate,
  labelled rows; if one is shipped as the opt-in fast mode, prefer 6 products (section 5).

## 1. Error of one output

### 1.1 Representation

BF16 has 8 significant bits. For `2^e ≤ |v| < 2^(e+1)`:

- `v1 = bf16(v)`, `d1 = v − v1` is exact in F32, `|d1| ≤ 2^(e−8) ≤ 2^-8 |v|`;
- `v2 = bf16(d1)`, `d2 = d1 − v2` exact. `|d1| ≤ 2^(e−8)` with equality only for a power of two
  (then `d2 = 0`), so the exponent of `d1` is ≤ `e−9` and `|d2| ≤ 2^(e−17) ≤ 2^-17 |v|`
  (one bit better than `2^-8 · 2^-8`: the sign of `v2` is a free bit);
- `d2` is a multiple of `2^(e−23)`, at most 64 units, so it fits in BF16:
  **`v1 + v2 + v3 = v` exactly** (checked on 10^6 values over 58 binades).

Typical size for Gaussian data, relative to rms(v): `η1 = rms(d1) = 0.425 · 2^-8 = 1.66e-3`;
`η2 = rms(d2) = 41u = 2.5e-6` (`d1` is uniform, so `η2/η1 = 2^-8/√7`).

### 1.2 Truncation

With `a = a1 + d1`, `b = b1 + d1'`, the neglected part of each product is

| variant | neglected | worst case, per `Σ\|a_i b_i\|` | rms, relative to an output of zero-mean data |
|---|---|---|---|
| 3 | `d1·d1' + a1·d2' + d2·b1` | `2^-16 + 2·2^-17 = 2^-15` = 512u | `√(2η2² + η1⁴)` = √(41² + 41² + 46²)u = **74u** |
| 4 | `a·d2' + d2·b − d2·d2'` | `2^-16` = 256u | `√2 η2` = **58u** |
| 6 | `a2·b3 + a3·b2 + a3·b3` | `2^-24` = 1u | `√2 η1η2` ≈ 0.1u |

(First order; the corrections are < 1 %.) The rms column does not depend on k: numerator
and denominator both grow as √k. The dropped `22` term is as large as either residual, which is
why the fourth product only gains 1.28x.

### 1.3 Accumulation

BF16 x BF16 products are exact in F32. In each 32-k tile step the even and odd products form two
chains of 16 from zero, which are added together and then to the destination, so a term passes
`15 + 1` inner additions and `P·k/32` destination additions (P = number of products):

- worst case: `(16 + P·k/32) u · Σ|a_i b_i|`;
- statistical (NUM section 2, 0.42u per rounding, `S_j ≈ σ_p √j`):
  `0.42u · √(P·k/64 + 9.4)`, against `0.42u · √(k/2)` for one FMA chain.

The AMX kernel cuts k into slices of at most 1024 but reloads the output tile at the start of each, so
slicing changes nothing in these numbers. A residual is added once, to the complete product.

### 1.4 Total per output

Worst case in units of `u·Σ|a_i b_i|`, rms in u relative to the output rms. "Measured": Gaussian
128 x k by k x 256 (64 for k = 1024), against FP64.

| | worst case, k = 1024 | k = 2816 | rms predicted, k = 1024 / 2816 | rms measured |
|---|---|---|---|---|
| F32, one FMA chain | 1024 | 2816 | 9.5 / 15.8 | 9.6 / 16.0 |
| F32, OpenBLAS sgemm (blocks k) | | | | 5.8 / 6.2 |
| 3 products | 512 + 112 = 624 | 512 + 280 = 792 | 74.4 / 74.5 | 74.0 / 74.0 |
| 4 products | 256 + 144 = 400 | 256 + 368 = 624 | 58.3 / 58.5 | 58.4 / 58.1 |
| 6 products | 1 + 208 = 209 | 1 + 544 = 545 | 4.3 / 6.9 | 4.2 / 6.9 |

The largest measured error / `Σ|ab|` is 15u (3 products, k = 1024). Two readings of this table must
not be confused: the *worst-case* bound of every split variant is below that of an FMA
chain at these k (not at k = 256, where 3 products has 552u against 256u), but that only says
that the textbook F32 bound is loose. The *typical* error, which is what the logits
see, is 4x to 13x larger for 3 and 4 products.

## 2. Propagation to the logits

NUM section 3 (injection per layer, amplification by the later layers, lm_head in quadrature, `√(2 ln V)`
for the maximum) with the per-GEMM errors `t(k)` above in every GEMM:

| | predicted rms / max, m | emulated rms / max, m | predicted rms / max, s | emulated rms / max, s |
|---|---|---|---|---|
| F32, sgemm | 1.1e-6 / 5.0e-6 | 9.4e-7 / 4.1e-6 | 7.6e-7 / 3.1e-6 | 7.0e-7 / 2.6e-6 |
| F32, FMA chain | 2.1e-6 / 9.4e-6 | | 8.4e-7 / 3.4e-6 | |
| 3 products | 1.4e-5 / 6.1e-5 | 1.22e-5 / 4.8e-5 | 1.1e-5 / 4.3e-5 | 9.6e-6 / 3.5e-5 |
| 4 products | 1.1e-5 / 4.8e-5 | 9.1e-6 / 3.5e-5 | 8.3e-6 / 3.4e-5 | 8.1e-6 / 3.3e-5 |
| 6 products, all k | 1.0e-6 / 4.4e-6 | 8.6e-7 / 3.9e-6 | 4.8e-7 / 1.9e-6 | 3.8e-7 / 1.3e-6 |

The prediction is 1.0x to 1.3x the emulated rms in every row. An earlier version of this table was 1.2x to 1.55x too
low, for all variants alike: it assumed that later layers do not amplify a perturbation. NUM section 3 now has the gains.

Worst case (all bounds attained and added linearly, no amplification): 1.0e-2 (3 products),
7e-3 (4), 5e-3 (6), 2.3e-2 (F32 FMA chain) on m. Valid only as an ordering; useless as a tolerance.

Scaling: the split error grows as `√L · √(2 ln V)`, like the F32 one. A 28-layer model with the same
residual scales would give about 1e-4 with 3 products, 2x over 5e-5. (The f32 tolerance itself
is to be rescaled with the F32 error, NUM section 4; the ratio of about 12 between 3 products and F32 stays.)

## 3. Emulation

`TDPBF16PS` was emulated in NumPy (appendix) and checked bit for bit against the instruction
on this host: random GEMMs at k = 256, 1024, 2816, and the complete prefill logits (s: 3, 4, 6
products; m: 3 products) are identical. The sweeps below then used the instruction itself.
Order inside each 32-k step: small products first. The engine's kernels have another order for 4 and 6 products
(appendix), which changes last bits only. Decoder: the `Decoder` class of
`accuracy.py`, F64 RoPE table; the oracle is the same class in FP64.

"All" = every weight GEMM of the prefill, lm_head included. "Engine rule" = the last layer's o, gate,
up, down and the lm_head in plain F32, as in `runtime-fast`, where they run at m = 1 (as does the last q, split here:
negligible). The engine's F32 fallback for k > 1024 with 6 products is *not* part of these rows; see "Real engine". "Decode max" =
largest value over 128 teacher-forced steps of the oracle's tokens (positions 128 to 255), decoded in
plain F32 on the KV cache left by the split prefill. The margin is 5e-5 / max.

| variant | s prefill | margin | s decode max | m prefill | margin | m decode max | margin |
|---|---|---|---|---|---|---|---|
| plain F32 | 2.6e-6 | 19x | 1.7e-6 | 4.1e-6 | 12x | 3.9e-6 | 13x |
| 3, all | 3.5e-5 | 1.4x | 1.5e-5 | 4.8e-5 | **1.05x** | 2.2e-5 | 2.3x |
| 3, engine rule | 2.9e-5 | 1.8x | 1.5e-5 | 4.5e-5 | **1.1x** | 2.2e-5 | 2.3x |
| 4, all | 3.3e-5 | 1.5x | 1.1e-5 | 3.5e-5 | 1.4x | 2.0e-5 | 2.5x |
| 4, engine rule | 2.9e-5 | 1.7x | 1.1e-5 | 3.2e-5 | 1.6x | 2.0e-5 | 2.5x |
| 6, all | 1.3e-6 | 37x | 1.6e-6 | 3.9e-6 | 13x | 3.5e-6 | 14x |
| 6, engine rule | 1.8e-6 | 28x | 1.6e-6 | 4.1e-6 | 12x | 3.5e-6 | 14x |

The decode columns do not depend on the engine rule, because the last layer's K and V are the same. The argmax equals the oracle's at the prompt and at all 128 steps
in every row. With 3 products the flip probability of NUM section 5 is about 3e-5 per token
(F32: 2.5e-6; F16 KV: 4e-4).

**Other prompts** (the protocol prompt plus uniformly random 128-token prompts; prefill max):

| variant | s, 64 prompts: median / max | m, 12 prompts: median / max |
|---|---|---|
| plain F32 | 2.4e-6 / 3.3e-6 | 3.7e-6 / 4.2e-6 |
| 3, all | 3.7e-5 / 4.7e-5 | 4.8e-5 / **5.45e-5** (3 of 12 fail) |
| 3, engine rule | 3.1e-5 / 4.9e-5 | 4.4e-5 / 4.9e-5 |
| 4, all | 2.9e-5 / 3.6e-5 | 3.8e-5 / 4.9e-5 |
| 4, engine rule | 2.5e-5 / 3.4e-5 | 3.5e-5 / 3.8e-5 |
| 6, all | 1.5e-6 / 2.1e-6 | 3.7e-6 / 4.5e-6 |

A pass of the 3-product variant on the protocol prompt is therefore partly luck of the prompt.

**Which GEMMs matter** (3 products in one group only, m, rms): gate+up 9.0e-6, down 5.6e-6, lm_head
4.5e-6, v 3.5e-6, o 3.2e-6, q+k 2.5e-6. A hybrid with 6 products for gate and up and 3 elsewhere
(engine rule) gives 3.3e-5 at the prompt, 3.8e-5 at worst over the 12 prompts; 6 products for
the whole FFN gives 1.9e-5 and 2.4e-5. Neither is F32-level.

**Real engine.** `runtime-fast` at commit ab2ae5c, 4 threads, against the same oracle: prompt logits, worst of 128
teacher-forced decode steps (28-bit decode weights), and the worst prompt logits over the prompts of the previous table:

| products | s prompt / decode / 64 prompts | m prompt / decode / 12 prompts | 32 greedy tokens |
|---|---|---|---|
| off (F32 AVX-512) | 3.1e-6 / 2.3e-6 / 3.6e-6 | 7.2e-6 / 5.6e-6 / 7.9e-6 | match |
| 6 | 1.4e-6 / 2.0e-6 / 2.0e-6 | 5.9e-6 / 5.5e-6 / 6.1e-6 | match |
| 3 | 3.0e-5 / 1.4e-5 / 4.2e-5 | 4.9e-5 / 2.4e-5 / **5.01e-5** (1 of 12 fails) | match |

The emulation predicts the engine. With 6 products the engine is *closer* to the oracle than its own F32 path on both models. On
m the margin over F32 is small (1.2x) because the F32 down projection, one long FMA chain at 13.9u, now
dominates; the prototype that split it too (branch r4/amx, commit 1c7a8c8) had 3.7e-6. It had 3.5e-5 with 4 products (m), 2.5e-5 (s).

**Speed** (m, prefill, paired and interleaved against the default F32 path, round 4 VM, noisy host, commit 8d70185;
two sessions of 16 pairs, the second cut short from 24 by an interruption): 6 products
0.98x [0.89 1.04] and 1.01x [0.93 1.16], **no measurable gain**; 3 products 1.49x [1.33 1.64] and 1.57x [1.36 1.65].

## 4. Failure modes and guard

Splitting is relative per element, so the scale of the data does not matter inside the exponent
range, and outliers do not hurt by themselves. Measured rms relative error (k = 1024 unless noted):

| input | χ (4.2) | F32 sgemm | 3 | 4 | 6 |
|---|---|---|---|---|---|
| Gaussian | 1.0 | 5.8u | 74u | 59u | 4.0u |
| all positive | 0.05 | 3.0u | 4.4u | 4.0u | 3.3u |
| one input column x1000, in a / in both a and b | 1.0 | 9.5u / 8.4u | 64u / 61u | 52u / 50u | 4.9u / 3.3u |
| heavy tails (lognormal scale, s = 2) | 1.0 | 3.8u | 88u | 77u | 2.2u |
| common mode: a = N(0,1) + 3 / 30 / 300, weights summing to 0 | 3.2 / 31 / 305 | 15u / 133u / 1.4e3u | 241u / 2.0e3u / 2.5e4u | 195u / 1.6e3u / 1.9e4u | 8u / 65u / 650u |
| pairwise cancellation to 1e-3 | 1400 | 420u | 7.8e4u | 5.8e4u | 281u |
| k = 16384 (one slice) | 1.0 | 6.4u | 74u | 59u | 17u |

- **Cancellation** is the real risk for 3 and 4 products: the absolute error is tied to
  `‖a∘b‖₂` (worst case `2^-15 Σ|ab|`), not to the output. When outputs are small against that, the
  relative error grows by the same factor. F32 loses accuracy too, but from a base 10x to 190x
  lower. 6 products stays at the F32 level or below in every row but the last, where k is not sliced.
- **Outliers**: a dominating term makes the error approach that term's own (≤ `2^-15`
  relative instead of an average); the rms is unchanged.
- **Long k**: truncation stays at 74u / 58u; only the accumulation grows (`√k`), and
  slicing k caps it.
- **Low-precision checkpoints**: if the weights came from BF16, `b2 = 0`: products `{11, 21}`
  give the 3-product result (43u, the activation residual). If they came from F16, `d2' = 0` and 4
  products gives about 41u (predicted). The activations' residual keeps every 2-part variant ≥ 41u.
- **Underflow.** All parts are multiples of `2^(e−23)`, hence normal or zero if `|v| ≥ 2^-103`.
  Below that DAZ drops low parts, and `|v| < 2^-126` is dropped entirely. Independently, FTZ drops
  partial products and sums below `2^-126`: an absolute error of at most `P·k·2^-126` per
  output. Measured (either operand or both scaled): no effect for output rms ≥ `2^-100`; 6 products
  degrades to 28u at `2^-103`; about 2300u at `2^-110` and 12 % at `2^-120`, where plain F32
  without FTZ still gives 6u. Deep SiLU tails (`g < −71`) reach this range, but
  only as terms next to others of order 1: harmless.
- **Overflow.** `|v| ≥ (2 − 2^-8)·2^127` (bits ≥ `0x7f7f8000`, 3.39618e38, the top 0.2 % below `FLT_MAX`)
  rounds to `v1 = ±inf`; then `v2 = ∓inf` or NaN and the output is **NaN** where F32 would be
  finite. An `inf` input gives NaN where F32 gives `±inf`. Never silent: the existing finiteness checks
  see it, but a finite F32 result can turn into an error.

### 4.1 Range guard (needed for all variants)

Per row of a and per weight tensor: take the integer max of the absolute bits while
packing (one `vpandd` + `vpmaxud` per vector). Use the split path only if every nonzero row maximum
is within `[2^-40, 2^40]`; otherwise fall back to F32 before writing anything. Then no part or
sum overflows for any practical k, and what DAZ/FTZ drops is, per term, below `2^-46` of the product of the two
row maxima. `amx.rs` does this, per row of a and per output column of the weight; it is sufficient for range. It does not detect
cancellation. RMSNorm outputs satisfy it by construction (`|a| ≤ √h·|w_norm|`), so in
practice it is a check on weights and on the o and down inputs.

### 4.2 Cancellation guard (3 and 4 products only)

For row i of a, with `ω_j = Σ_c w_cj²` (precomputed per weight tensor, k floats):

`χ_i = √(Σ_j a_ij² ω_j) / ‖y_i‖₂`, and the predicted rms relative error of the row is `74u·χ_i` (3) or
`58u·χ_i` (4).

This tracks the table above within about 30 % (241u measured against 239u predicted at χ = 3.2, 2.0e3u
against 2.3e3u at 31). Cost: k + n multiply-adds per row against P·k·n, about 0.1 % on m. On all prefill
GEMMs of s and m, χ is within 0.87 to 1.18. Suggested rule: χ > 2 for any row means redo in F32. With the
fused SwiGLU and residual epilogues `‖y_i‖` is only known after the output has been consumed,
so the practical form is a sticky flag that aborts the (uncommitted) prefill call and reruns
it in F32. χ is a row average: a single cancelling output in a normal row is not seen (nor does it
matter much: its absolute error is that of its neighbours).

6 products does not need this guard. **It is not implemented**: `amx.rs` has the range guard only, so 3 and 4 products
run unprotected against cancellation. They are explicit choices for that reason.

## 5. May it be called "F32 compute"?

`PROTOCOL.md` says "F32 compute" and only frees the KV-cache dtype and the attention variant. It does not
define the term, and it was not written with this in mind. The gate (`accuracy.py`) is an accuracy
check, not a definition: passing it is necessary, not sufficient.

**3 and 4 products: no.** The operands are used at 17 significant bits, not 24, and 3 products also
drops a second-order term. The logits are 5x to 7x less accurate than the engine's own F32 path, and
the best competitor's are 15x to 20x more accurate. Two arguments for "yes" exist and I reject both: that it
passes the f32 tier (by 5 % on the protocol prompt, not on every prompt; the 5e-5 threshold was placed in an
empty gap between F32 and 16-bit engines, and this mode sits in that gap), and that its worst-case bound is
below the textbook F32 one (true at k ≥ 1024, but the comparison people make is of typical error).
The tolerance must not be loosened to give it margin.

**6 products: F32-equivalent accuracy, but not F32 arithmetic.** Inputs and outputs are F32, no input bit is lost,
the error bound is below that of an F32 FMA chain, and the measured error is the same within noise. Any
accuracy-based reading of "F32 compute" is satisfied. What differs: the multiplications are BF16,
the exponent range is slightly smaller (4.1 guards it), FTZ/DAZ cannot be turned off, and it needs AMX.
Precedent: Intel's oneMKL on GPUs has `gemm` algorithms named `bf16x2` and `bf16x3` (by the names, this
decomposition; not checked in detail); Intel describes `bf16x3` as similar in accuracy to standard
single-precision `gemm`, and names it separately from it
([oneAPI GPU optimization guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/boost-matrix-multiplication-performance-with-intel.html)).

**On the plan** (default and headline pure F32, this mode reported separately): I agree, with
three amendments. (State after the merge in brackets.)

1. Do not treat "this mode" as one mode. Report 3 (or 4) and 6 products as different rows: the first is a
   reduced-precision mode, the second is an F32-accurate one. A reader who sees a single "AMX split" number
   will attach the accuracy of the best variant to the speed of the fastest. [`run_all.py` has one row, `runtime-fast amx`: 6 products.]
2. Make 6 products the default of the opt-in switch if it is measurably faster than F32, and
   3/4 an explicit further choice. It is the only variant that needs no accuracy caveat and no
   cancellation guard. If the protocol is ever to admit it to the headline, amend `PROTOCOL.md` first
   (define F32 compute by an error bound, for all engines) and measure afterwards, not the reverse.
   [6 is the default of the switch, but the condition "measurably faster" is not met on m, section 3: today it buys accuracy, not speed.]
3. Label the output. The JSON must record the GEMM mode, for example
   `"prefill_gemm": "amx-bf16x2-3p"`; `"dtype": "f32"` with `"ops": "avx512"`, which the prototype
   prints with AMX active (commit 1c7a8c8), is wrong for these runs. Gate 3 and 4 products at a tier of
   their own; `2e-4` leaves about 4x above the measured 4.8e-5 to 5.5e-5 and stays 2x below the smallest 16-bit
   storage error (4.5e-4). Keep 6 products at tier `f32`. [Done: `bench` prints
   `"prefill_gemm": "amx split-bf16, 6 products (not f32 arithmetic)"`. `accuracy.py` has no tier for 3 and 4 products;
   gated at `f32` they pass on the protocol prompt by 1.02x (3).]

## 6. Limits of this analysis

Two synthetic models with Gaussian weights, one sequence length, 12 and 64 prompts. A trained model
can have χ far from 1 in either direction and larger activation outliers; section 4 says what happens then,
but no trained model was measured.

## Appendix: the emulation

Bit-identical to `VCVTNEPS2BF16` + `TDPBF16PS` as long as nothing underflows (k a multiple of 32), and, with the order
of products below, to `amx.rs` (checked at commit ab2ae5c: 128 x k by k x 64, k = 1024 for 3, 4 and 6 products, k = 2816 for 3 and 4).
The sweeps of section 3 used `4: [(1,1), (1,0), (0,0), (0,1)]` and `6: [(2,0), (0,2), (1,1), (1,0), (0,0), (0,1)]`.

```python
import numpy as np
f32 = np.float32
def bf16(x):                                   # round to nearest even, kept as F32
    i = np.ascontiguousarray(x, f32).view(np.uint32)
    return ((i + 0x7FFF + ((i >> 16) & 1)) & np.uint32(0xFFFF0000)).view(f32)
def split(x, parts):
    out, r = [], np.ascontiguousarray(x, f32)
    for _ in range(parts): out.append(bf16(r)); r = r - out[-1]
    return out                                 # sum(split(x, 3)) == x exactly
PRODUCTS = {3: [(1, 0), (0, 0), (0, 1)], 4: [(1, 0), (0, 0), (0, 1), (1, 1)],  # (part of a, part of b)
            6: [(2, 0), (1, 0), (1, 1), (0, 1), (0, 0), (0, 2)]}
def matmul_t(x, w, n):                         # x (m, k), w (outputs, k): x @ w.T
    a, b = split(x, 3), [p.T for p in split(w, 3)]
    c = np.zeros((x.shape[0], w.shape[0]), f32)
    for q in range(0, x.shape[1], 32):         # one tile step: 16 pairs of k
        for i, j in PRODUCTS[n]:
            even, odd = np.zeros_like(c), np.zeros_like(c)
            for t in range(q, q + 32, 2):
                even += np.multiply.outer(a[i][:, t], b[j][t])
                odd += np.multiply.outer(a[i][:, t + 1], b[j][t + 1])
            c += even + odd
    return c
```

To reproduce section 3, give `accuracy.py`'s `Decoder` a `Precision` with `dtype=np.float32` whose `mm`
calls `matmul_t`, run the prefill, then switch `mm` back to `x @ w.T` for the decode steps. The random prompts are
`np.random.default_rng(i).integers(0, vocab, 128)` for i = 1, 2, ...
