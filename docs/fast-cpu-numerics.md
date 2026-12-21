# F32 CPU decoder numerics: error analysis and accuracy gate

This note covers the `tiny_decoder` benchmark models of
`benchmarks/compare/PROTOCOL.md` computed in F32 with reordered/blocked
accumulation (the `runtime-fast` decoder, llama.cpp and candle). It derives the
expected last-token logit error against the FP64 oracle, fixes the tolerance used by
`benchmarks/compare/accuracy.py`, states when greedy argmax must agree, and lists the
implementation choices that are numerically risky together with the cheapest safe
alternative.

## Summary

| quantity | model s | model m |
|---|---|---|
| oracle last-token logit std σ | 0.9985 | 1.0167 |
| oracle top-2 gap, last prompt token | 2.21e-2 | 9.16e-2 |
| smallest oracle top-2 gap, first 32 greedy tokens | 1.44e-3 (step 17) | 1.26e-2 (step 10) |
| smallest oracle top-2 gap, first 128 greedy tokens | 4.29e-4 (step 91) | 2.28e-3 (step 63) |
| correct F32 engine, max\|err\|/σ (measured: llama.cpp, candle, emulations) | 1.4e-6 to 4.3e-6 | 2.4e-6 to 7.1e-6 |
| predicted from first principles (section 3) | ~4.9e-6 | ~5.4e-6 |
| F16 KV cache or llama.cpp CPU flash attention, max\|err\|/σ (measured) | 4.5e-4 to 5.8e-4 | 6.3e-4 to 7.9e-4 |
| **gate tolerance, tier `f32`** | **5e-5 σ = 4.99e-5** | **5e-5 σ = 5.08e-5** |
| gate tolerance, tier `f16kv` | 5e-3 σ = 4.99e-3 | 5e-3 σ = 5.08e-3 |

- **Gate (tier `f32`, the headline F32 comparison):** `max_v |z_v − z*_v| ≤ 5·10⁻⁵ · std(z*)`,
  where `z*` are the FP64 oracle logits. Because σ ≈ 1 on both models this is also an
  absolute bound of 5·10⁻⁵. At the protocol prompt it sits ≥ 7× above every correct F32
  implementation measured (llama.cpp and candle dumps, naive sequential accumulation,
  f32 RoPE angles) and ≥ 9× below the smallest error caused by any single 16-bit storage
  step (F16 K/V, llama.cpp CPU flash attention, a 12-bit `rsqrt` estimate).
- **Greedy:** if `max|err| ≤ ε`, the argmax is guaranteed equal whenever the oracle's top-2
  gap exceeds `2ε`. At the `f32` tier (`2ε ≈ 1.0e-4`) every one of the first 128 oracle
  greedy steps on s and m has a larger gap (smallest 4.3e-4), so **the 32 protocol tokens
  must match the oracle exactly**; a divergence is a bug.
- **F16 KV cache** changes the error measurably (≈150× the F32 error, 4.5e-4 to 7.9e-4 σ)
  but not the protocol's greedy tokens on these models (emulation: all 128 match on s and m;
  llama.cpp F16-KV runs: all 32 match on m).
  It cannot pass the `f32` tier; an engine run that way is gated at tier `f16kv` and must be
  reported as such.
- The dominant F32 error is the rounding of every intermediate to F32 propagated through
  the network, not the accumulation order. FMA + many independent accumulators (the fastest
  layout) is as accurate as anything else worth paying for; Kahan, pairwise or F64
  accumulation buys nothing measurable at these sizes.

## 1. Setting

F32 has unit roundoff `u = 2⁻²⁴ ≈ 5.96·10⁻⁸`; each operation (an FMA counts as one) returns
`fl(x ∘ y) = (x ∘ y)(1 + δ)`, `|δ| ≤ u`. For round-to-nearest on "generic" values the
relative rounding error behaves like a zero-mean random variable with rms
`≈ 0.42 u` (uniform absolute error over a log-uniform significand); we use this for the
statistical estimates and `u` for worst-case bounds.

Model scales (weights `N(0, 1/fan_in)`, embeddings `N(0, 1)`, norm weights `1 + 0.1·N(0,1)`),
measured on the FP64 oracle for the protocol prompt:

| | s | m |
|---|---|---|
| L layers, hidden h, intermediate, heads × head_dim, vocab V | 4, 256, 704, 8 × 32, 4096 | 7, 1024, 2816, 16 × 64, 16384 |
| residual rms, layer input 0 → final | 0.98 → 1.56 | 0.97 → 2.01 |
| q, k entries (after RMSNorm, projection) | rms ≈ 1 | rms ≈ 1 |
| attention scores `q·k/√d`, last token | std ≈ 1, max ≈ 3.5 | std ≈ 1, max ≈ 3.9 |
| effective attended positions `1/Σp²` | 50 to 64 of 128 | 51 to 61 of 128 |
| attention branch output rms | 0.14 → 0.33 | 0.16 → 0.41 |
| FFN gate rms / FFN branch output rms | 1.0 / 0.5 to 0.66 | 1.0 / 0.54 to 0.64 |
| final normalized hidden rms, logit std | 1.00, 0.9985 | 1.01, 1.0167 |

Everything is O(1): no overflow or underflow risk at these scales, the softmax is diffuse,
and the logits are approximately `N(0, 1)` across the vocabulary.

## 2. Per-operation error

### Dot products (all projections, n = 1024 / 704 / 2816 / 256, and the lm_head)

Let `p_i = a_i b_i`, `S_j` the running partial sums.

*Worst case* (Higham, Thm 3.1/3.5): `|fl(a·b) − a·b| ≤ γ_k Σ|p_i|`, `γ_k = ku/(1−ku)`, with
`k = n` for one sequential accumulator, `k = ⌈n/K⌉ + ⌈log₂K⌉` for K independent
accumulators (SIMD lanes × unroll) combined by a tree, and `k = ⌈log₂ n⌉ + 1` for pairwise.
For zero-mean random data `Σ|p_i| / |a·b| ≈ (2/π)√n` (≈ 20 for n = 1024, ≈ 34 for n = 2816),
so the worst-case relative bound for K = 8 is 1.6e-4 (n = 1024) and 7.2e-4 (n = 2816).
These bounds are valid but 2 to 3 orders of magnitude pessimistic and are not used for the
tolerance.

*Statistical estimate* (independent rounding errors, Higham & Mary 2019 style): each
addition contributes `δ_j S_j`, so `Var(err) ≈ (0.42u)² Σ_j S_j²`. With
`S_j ≈ σ_p √j` this gives a relative rms error of the result of

- one sequential FMA accumulator: `0.42 u √(n/2)` = 9.5u (n = 1024), 15.8u (n = 2816);
- K accumulators: `0.42 u √(n/(2K))`, i.e. √K smaller (3.4u / 5.6u at K = 8);
- without FMA add one product rounding per term: `+0.42u` in quadrature (negligible).

A BLAS/GEMM micro-kernel keeps one register lane per output and accumulates the whole k
loop in it (sequential FMA, possibly in KC-sized blocks), so 9.5u to 16u is the right
figure for GEMM-based engines; a GEMV with K ≥ 8 lanes is 3× better. Either way the
result is ≲ 1e-6 relative per output, comparable to the other roundings below.

### RMSNorm

`y = x · w / sqrt(mean(x²) + ε)`. The sum of squares has only positive terms, condition
number 1, so its relative error is at most `γ_k` and typically `0.42u√(n/2K)`; sqrt and
division add `u` each. Total ≈ 2 to 3u relative, identical for every element of a row
(it is a per-row scale). There is no subtraction, hence no cancellation (see section 6 for
the LayerNorm-style pitfall). `ε = 1e-5` against `mean(x²) ≈ 1` to 4 changes the result by
≤ 5e-6 relative, so even a misplaced or missing ε is near the F32 noise floor on these
synthetic models: the gate cannot be relied on to catch it; get it right by construction
(`sqrt(mean + ε)`, as in the oracle).

### Softmax

With max subtraction all arguments of `exp` are ≤ 0, no overflow, and the result is
well conditioned: `δp_i / p_i = δs_i − Σ_j p_j δs_j`, so absolute score errors become
relative probability errors one-for-one. Score errors come from the q/k roundings and the
length-d dot (≈ 10 to 15u relative on scores of size ≈ 1); a 1 to 2 ulp `expf` and an F32
sum over ≤ 256 terms add a few u. Without the max subtraction the scores here (|s| < 4)
would not overflow, but trained models routinely exceed 88 (F32 `exp` overflow) and
`exp(s)/Σexp(s)` then yields inf/inf = NaN; the subtraction costs one pass and must stay.
Online (flash-style) rescaling is equally accurate.

### RoPE

`θ_{p,j} = p · b^(−2j/d)`, `b = 10⁴`. The rotation is orthogonal, so the error is
`|δθ|` (angle error) plus the rounding of cos/sin and of the two FMAs (≈ u each).
Measured maximum angle error over all pairs (`python3 -I` reproduction in the
appendix):

| positions 0..P−1 | f64 angle → f32 cos/sin table | f32 `inv_freq`, f32 `p·inv_freq` (candle) | ggml: `scale = b^(−2/d)` in f32, `θ_{j+1} = θ_j·scale` |
|---|---|---|---|
| P = 128, d = 64 | 4e-8 (rounding only) | 4.5e-6 | 1.5e-5 |
| P = 256, d = 64 | 4e-8 | 9.0e-6 | 3.2e-5 |
| P = 512, d = 64 | 4e-8 | 1.8e-5 | 6.4e-5 |
| P = 4096, d = 64 | 4e-8 | 1.5e-4 | 5.2e-4 |
| P = 32768, d = 64 | 4e-8 | 1.2e-3 | 4.2e-3 |

The f32 angle error is `≈ p·ω_j·u` per rounding (the product rounding alone is ≤ `p·u`,
1.5e-5 at p = 255), i.e. it grows linearly with position, ~100× the table rounding at the
protocol positions; ggml's repeated multiplication compounds the error of `scale` j times
(3.5× worse for d = 64). The effect on logits is damped (only the few high-frequency pairs
have large angles; score errors are averaged over ~50 attended positions): measured logit
error at the prompt goes from 4.1e-6 (f64 table) to 3.6e-6 (candle style) and 5.5e-6 (ggml
style) on m, and up to 1.05e-5 at decode positions ~190 to 255 with ggml style. Harmless
here, 10 to 100× worse at the 4k to 32k positions of real models. A precomputed table
`cos/sin[max_seq][d/2]` built from F64 angles costs 128 KiB for m (512 × 32 × 2 × 4 bytes),
nothing at run time, and removes the position dependence entirely: use it.

### SiLU and SwiGLU

`g·σ(g)·up` with `σ(g) = 1/(1 + exp(−g))`: for `g → −∞`, `exp(−g)` overflows to +inf and
the result is a correctly signed 0; for `g → +∞`, `exp(−g) → 0` and the result is `g`. The
algebraically equal `exp(g)/(1 + exp(g))` returns inf/inf = NaN for `g > 88`. Relative error
≈ 3 to 4u with a 1 to 2 ulp `expf`; the gate values here are ~N(0, 1), so the form only
matters for robustness, but it must be the `1/(1+exp(−g))` one.

## 3. Propagation to the logits

**Logit error = relative error of the final hidden state.** `z = W n`, with `n` the final
normalized hidden state (rms ≈ 1) and `W` rows i.i.d. `N(0, 1/h)`. For a fixed hidden error
`δn`, `δz_v = W_v·δn ~ N(0, ‖δn‖²/h)`, so `rms_v(δz) = rms(δn) / rms(n) · σ_z` and the vocabulary
maximum of `V` nearly independent Gaussians is `≈ √(2 ln V) · rms` (4.08 for s, 4.40 for m).
The lm_head dot itself adds 9.5u relative (GEMM order).

**Per-layer injection.** Measured branch magnitudes (section 1) and the per-op estimates
give, per layer, absolute error injected into the residual stream (in units of u, residual
rms 1 to 2):

- FFN branch (rms ≈ 0.6): down projection 15.8u, plus the propagated gate/up errors
  (9.5u each, through SiLU·up with gain ≈ 1) → ≈ 21u relative → ≈ 13u absolute;
- attention branch (rms 0.15 to 0.4): q/k/v/o projections and softmax ≈ 20u relative →
  ≈ 6u absolute;
- two residual-add roundings: 0.42u × |x| each.

In quadrature ≈ 14u absolute per layer. Layer errors are independent and the residual
network is close to isometric for small perturbations (no amplification beyond the √L
random walk is observed between s and m), so after L layers the absolute error is
`≈ 14u √L` and the relative error of the final hidden state is
`≈ 14u √L / rms(x_L)`:

| | s (L = 4, rms(x_L) = 1.56) | m (L = 7, rms(x_L) = 2.01) |
|---|---|---|
| predicted rms logit error | 18u ⊕ 9.5u = 20u = 1.2e-6 | 18.4u ⊕ 9.5u = 21u = 1.2e-6 |
| predicted max\|err\| (× √(2 ln V)) | 4.9e-6 | 5.5e-6 |
| measured rms / max, F32 emulation (BLAS sgemm, f64 RoPE table) | 7.0e-7 / 2.6e-6 | 9.6e-7 / 4.2e-6 |

The estimate is deliberately on the pessimistic side (it treats every GEMM output as one
sequential accumulator and every rounding as maximally random) and lands within 1.3 to
1.9× of the emulation (the real llama.cpp/candle dumps are 0.75 to 3.5× below the estimate); the error grows like `√L` (measured s → m ratio of rms 1.37 vs
`√(7/4)` = 1.32). A compact rule for this family:

`max|δz| / σ_z ≈ 6u · √L · √(2 ln V)` (fits the emulation on both models within 15 %).

### Measurements

`accuracy.py --emulate` runs the same decoder in F32 with selected deviations; numbers
are max|err|/σ of the last-prompt-token logits ("prefill") and the maximum over decode steps
of a teacher-forced run of the same `Decoder` class over the oracle's 128 greedy tokens
(positions 128 to 255).

| variant | s prefill | s decode max | m prefill | m decode max |
|---|---|---|---|---|
| F32, sgemm (sequential FMA per output), f64 RoPE table | 2.6e-6 | 2.6e-6 | 4.1e-6 | 4.1e-6 |
| F32, candle-style f32 RoPE angles | 3.0e-6 | 3.0e-6 | 3.6e-6 | 4.3e-6 |
| F32, ggml-style RoPE angles | 2.6e-6 | 3.0e-6 | 5.4e-6 | 1.05e-5 |
| F32, naive sequential non-FMA dots (worst realistic order) | 3.5e-6 | 4.3e-6 | n/m | n/m |
| **llama.cpp, F32 weights, F32 KV, no flash attention** (real dump) | 1.4e-6 | | 2.4e-6 | |
| **candle 0.11.1, F32, gemm backend / MKL backend** (real dump) | 3.3e-6 / 2.9e-6 | | 7.1e-6 / 5.0e-6 | |
| F32 + F16 K/V cache | 4.7e-4 | 5.8e-4 | 6.3e-4 | 7.9e-4 |
| **llama.cpp, F16 KV** (real dump, FA off / on) | 4.6e-4 / 4.5e-4 | | 6.4e-4 (FA off) | |
| **llama.cpp, F32 KV, flash attention on** (real dump) | 4.5e-4 | | | |
| F32 + 12-bit `rsqrt` estimate in RMSNorm, no Newton step | 1.2e-3 | | 1.4e-3 | |

(Real dumps: llama.cpp build 6a72ead8115d, files `/tmp/{s,m}_{f32,f16}_{off,on}.f32` (KV
dtype, flash attention) written by the llama.cpp harness, and candle's
`/home/claude/competitors/candle-out/{s,m}_{default,mkl}.f32`, all from 2026-12-21. The
llama.cpp F32/F16 × FA on/off runs and both candle runs on m also produce greedy tokens
identical to the oracle's first 32. "n/m" = not measured, too slow in NumPy on the shared
CPU.)

Takeaways: accuracy differences between correct F32 accumulation orders are within 2×;
RoPE in f32 is visible but small at ≤ 255 positions; anything that stores attention
operands in 16 bits jumps by two orders of magnitude. llama.cpp's CPU flash-attention path
is F16-level even with an F32 KV cache: `src/llama-graph.cpp` casts F32 K and V to F16 before
`ggml_flash_attn_ext`, and the CPU kernel converts Q to K's dot type (F16). llama.cpp
therefore belongs in the `f32` tier only with flash attention off and `-ctk f32 -ctv f32`.

## 4. Tolerance

Gate on the infinity norm relative to the oracle logit std:

`PASS ⇔ all finite ∧ max_v |z_v − z*_v| ≤ τ · std(z*) ∧ (argmax z = argmax z* ∨ gap* ≤ 2τ·std(z*))`

- **Tier `f32`: τ = 5·10⁻⁵** (absolute 4.99e-5 on s, 5.08e-5 on m).
  - Lower side: the largest correct-F32 error observed at the protocol prompt is 7.1e-6
    (candle, gemm backend, m: 7× margin); the first-principles estimate is ≤ 5.5e-6; the worst
    realistic accumulation order is within 2× of the best. The vocabulary maximum of ~10⁴ Gaussian errors is very
    concentrated (Gumbel spread ≈ 1/(2 ln V) ≈ 5 %), so a correct engine will not fail
    by bad luck. Decode-position errors with the worst RoPE construction (1.05e-5) are still
    5× below.
  - Upper side: one 16-bit rounding of an operand on the attention or residual path injects
    `0.42·2⁻¹¹ ≈ 2·10⁻⁴` relative error into that tensor and produces ≥ 4.5e-4 at the logits
    (9× above τ). Real bugs (wrong RoPE pairing or sign, positions off by one, missing
    `1/√d`, wrong mask, stale KV) give errors of 10⁻² to 1.
  - Use max-norm, not rms: a localized error (one bad row of a tiled lm_head, one lane of
    a reduction) shows up only in the max.
  - Do not gate on raw relative error per logit: logits cross zero.
- **Tier `f16kv`: τ = 5·10⁻³** for runs with an IEEE-half K/V cache. Measured F16-KV errors
  4.5e-4 to 7.9e-4 (6× margin at the worst decode step, 8× at the prompt); estimated from
  section 3 with the K/V rounding (`2·10⁻⁴` relative → attention output `≈ 2.9·10⁻⁴`
  relative, scaled by `rms(attn)/rms(x_L)` and summed over layers): 1.1e-4 rms on m vs 1.7e-4
  measured. BF16 storage (u = 2⁻⁸, 8× F16) would land at ≈ 4 to 6e-3 and is not admissible
  at either tier.
- If the protocol prompt/positions change, rescale: τ_f32 should stay ≈ 10× above
  `6u√L√(2 ln V)` and, if engines use f32 RoPE angles, above the position-proportional term
  (≈ 4·10⁻⁸ × max position, from the ggml column above).

## 5. Greedy agreement

If `|z_v − z*_v| ≤ ε` for all v, then for the oracle winner a and any b ≠ a,
`z_a − z_b ≥ (z*_a − z*_b) − 2ε`; hence **the argmax agrees whenever the oracle's top-2 gap
`g* = z*_(1) − z*_(2)` exceeds 2ε** (ties go to the lowest index in both). Conversely, when
`g* ≤ 2ε` a flip to a token whose oracle margin is ≤ 2ε is not evidence of a bug.

`accuracy.py --generated` applies this step by step with ε = the tier tolerance: tokens must
equal the oracle's greedy tokens up to the first divergence; that divergence is admissible
only if the oracle's margin for the engine's token is ≤ 2ε; after it the contexts differ, so
the oracle is re-run on the engine's own tokens and every later token must again be within
2ε of the oracle's maximum.

How often a correct engine sees a near-tie: the top-2 spacing of V Gaussians is close to
exponential with mean `b = σ/√(2 ln V)` (0.245σ for s, 0.227σ for m; predicted median
`0.69 b` = 0.17 and 0.16, observed over 128 steps 0.27 and 0.18). With an rms logit error ε_rms, a flip needs the error difference of two
logits (`√2 ε_rms` rms) to exceed the gap, which happens with probability
`≈ ε_rms / (b √π)` per token:

| | ε_rms | flip probability per token | over 32 / 128 tokens |
|---|---|---|---|
| F32 (m) | 1e-6 | 2.5e-6 | 8e-5 / 3e-4 |
| F16 KV (m) | 1.7e-4 | 4.2e-4 | 1.3 % / 5 % |

On the actual protocol prompts the smallest oracle gaps are 4.3e-4 (s, step 91) and 2.3e-3
(m, step 63), all ≫ the F32 2ε = 1e-4: **every protocol greedy token must match**. With F16
KV the s step-91 gap is within the realized error range (emulation still matched all 128
tokens on both models); at tier `f16kv` such a flip would be accepted as explained.

## 6. Implementation choices

Cheapest safe choices (each is as fast as or faster than the alternatives):

1. **Dots/GEMM:** FMA, F32 accumulators, as many independent accumulators as the kernel
   naturally has (register tile × SIMD lanes), reduce once at the end. No Kahan, pairwise or
   F64 accumulation: the accumulation share of the error is already ≲ the storage rounding.
   Split the reduction (k) dimension across threads only with a fixed order: results stay
   within tolerance either way, but run-to-run bit differences make debugging harder.
2. **RMSNorm:** one pass `Σx²` in F32 with several accumulators, `r = 1/sqrt(mean + ε)`
   computed once per row with a correctly rounded sqrt and divide (or `rsqrt` estimate plus
   one Newton step `r ← r(1.5 − 0.5·m·r²)`, which brings a 12-bit estimate to ~2⁻²²), then
   `x·r·w`.
3. **Softmax:** subtract the row max (or online rescaling), vectorized `expf` with ≤ 2 ulp
   error (Cody–Waite range reduction + degree ≥ 5 polynomial, as in SLEEF/ggml `v_expf`),
   F32 sum, multiply by `1/sum`. Exclude masked positions by loop bounds (causal decode never
   needs a mask).
4. **RoPE:** precomputed F32 `cos/sin[max_seq][head_dim/2]` from F64 angles at load time;
   rotate adjacent pairs `(2j, 2j+1)` with two FMAs each.
5. **SiLU:** `g / (1 + expf(−g))` with the same `expf`; let overflow produce ±0 / g.
6. **KV cache and residual stream in F32.** Flush-to-zero / denormals-are-zero may be enabled:
   denormals appear only in underflowing `exp` terms whose weight is < 1e-38.

Risky choices to avoid:

| choice | consequence here | at real-model scale |
|---|---|---|
| any 16-bit storage of activations, K/V, softmax operands (F16/BF16), incl. CPU flash-attention paths that convert to F16 | ≥ 4.5e-4 (F16) / ~5e-3 (BF16): fails tier `f32` | larger with sharp attention |
| `rsqrt`/`rcp` hardware estimates (12-bit `rsqrtps`, 14-bit AVX-512) without a Newton step | 1.2e-3 to 1.4e-3 (a per-row scale error of every logit) | same |
| `exp` via bit tricks (Schraudolph, ~4 % error) or degree-2/3 polynomials (1e-3 to 1e-4) | 10⁻⁴ to 10⁻² | same |
| softmax without max subtraction | fine only because |s| < 4 here | inf/NaN once any score > 88 |
| `exp(g)/(1+exp(g))` SiLU, or SiLU from an F16 lookup table (old ggml `GGML_SILU_FP16`) | NaN for g > 88 / ~1e-3 relative | same |
| RoPE angle `pos · θ^(−2j/d)` formed in F32 at run time, or ggml's repeated `θ *= scale` | +0 to 1.5× here (≤ 255 positions) | 1e-4 to 4e-3 rad error at 4k to 32k |
| `sin/cos` polynomials without range reduction (valid only on [−π, π]) | garbage for angles up to 255 rad | same |
| masking by arithmetic, e.g. `s·m + (−inf)·(1 − m)` | `(−inf)·0 = NaN` | same |
| one-pass variance `E[x²] − E[x]²` (if a LayerNorm is ever added) | cancellation when |mean| ≫ std | same; use two-pass or Welford |
| computing the attention max over unmasked garbage / uninitialized KV slots | wrong softmax shift; NaN if garbage is inf | same |

## 7. Running the gate

```sh
# Logits: one or more NAME=PATH files (raw f32 LE, vocab_size values), before list options.
python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/m \
    runtime-fast=/tmp/fast-m.f32 llama.cpp=/tmp/llama-m.f32 candle=/tmp/candle-m.f32

# Greedy tokens from the benchmark JSON outputs ("generated" list).
python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/m \
    --generated runtime-fast=/tmp/fast-m.json llama.cpp=/tmp/llama-m.json

# A run with an F16 KV cache:
python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/m --tier f16kv llama.cpp-f16kv=/tmp/l.f32

# Oracle greedy tokens and gaps, the gate self-test, and the emulations behind section 3:
python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/s --greedy 128 --self-test --emulate all
```

The FP64 oracle (prefill + up to N greedy decode steps with an FP64 KV cache, NumPy BLAS)
takes ≈ 1 s on s and ≈ 6 to 11 s on m; results (last-prompt logits, greedy tokens,
per-step logits and gaps) are cached in `/home/claude/bench-models/oracle-cache/<sha256>.npz`,
keyed by the SHA-256 of `model.safetensors`. The oracle matches `tools/reference_oracle.py`
to 7e-15 and its KV-cached decode matches full recomputation to 5e-15. Exit status 0 = all
PASS, 1 = some FAIL, 2 = bad input. `--json` prints a machine-readable summary.

## Appendix: reproducing the RoPE angle table

```python
import numpy as np
f32, d, P = np.float32, 64, 256
pos = np.arange(P); exact = pos[:, None] * 10000.0 ** (-np.arange(0, d, 2) / d)
inv = (f32(1) / np.power(f32(10000), np.arange(0, d, 2, dtype=f32) / f32(d), dtype=f32)).astype(f32)
candle = pos[:, None].astype(f32) * inv
scale, cur, ggml = np.power(f32(10000), f32(-2) / f32(d), dtype=f32), pos.astype(f32), []
for _ in range(d // 2): ggml.append(cur); cur = (cur * scale).astype(f32)
print(abs(candle - exact).max(), abs(np.stack(ggml, 1) - exact).max())
```

## Round 2 review (commit fe496e7, `crates/runtime-fast`)

Code-reading review of `git diff 478da83 fe496e7 -- crates/runtime-fast` (no builds or runs:
an evaluator was timing on the machine). Line numbers refer to fe496e7.

**Verdict: no bug found; nothing threatens the `f32` gate or correctness.** Every new kernel
keeps F32 storage and F32 accumulation, the vector `exp` and RoPE tables are unchanged from
round 1, softmax is max-subtracted and masked by bounds and lane masks, and attention never
reads a cache slot that was not written by a committed call or by the current call.

### What was checked and holds

- **12×32 GEMM with K slices** (`gemm.rs` `prefill_avx512`, `pk_avx512`): accumulators start
  at zero for every slice; the slice's partial sums are added to the F32 values already in
  `out` with one `add_ps` per slice (`gemm.rs:1367`), i.e. an exact F32 reload and one extra
  rounding per slice. For `k = 2816` (3 slices of 944/944/928) this replaces one 2816-long
  FMA chain (≈ 15.8u relative, section 2) by three ~940-long chains plus two adds (≈ 9u):
  slightly *more* accurate. Slices are `k`-only (`kc_slice`), never thread-dependent. Packed
  activations are exact copies (zero-padded last group, `MODE_PACK`), so packed, unpacked and
  private-copy modes give bit-identical results. Per-row arithmetic does not depend on the
  12-row block, row segment, rotation or work stealing: thread-count determinism holds.
- **`matmul_t_acc`**: the residual is added once per slice (`x + P₁ + P₂ + P₃` for the down
  projection on m, once for `k ≤ 1024` and in the decode path). The two extra roundings at
  |x| ≈ 2 add ≈ 1.2u absolute per layer in quadrature to the ≈ 14u budget of section 3
  (< 1 % of the error). Accumulators are not seeded with `x`, so the FMA chain does not round
  at the residual's magnitude.
- **`matmul_t_swiglu`**: gate and up tiles are complete F32 products (summed over slices in a
  per-thread tile) before `silu_mul`; the epilogue is `g / (1 + exp(−g)) · u` with a true
  division. Panel pairing (`up = gate panel + i/32`) is correct when `i % 32 == 0`; other `i`
  and AVX2/scalar prefill fall back to the unfused product + `silu_mul`. `g = NaN` → NaN;
  `g → +∞` → `g·u`; large negative `g`: see note N1.
- **Vector `exp`** (unchanged): Cephes/Cody–Waite, ~1 ulp, NaN propagates, `exp(88.72)` stays
  finite (n = 128 is handled by `scalef`), the lower clamp gives 0 or the smallest subnormal.
- **RoPE** (`ops.rs` `avx::rope`, `avx::rope_store_keys`): tables from F64 angles
  (`decoder.rs` `new`, `θ^(−2j/d)` with `j` the even index, as the oracle), transposed copy
  holds the same F32 values; both kernels compute `a·c − fl(b·s)` / `b·c + fl(a·s)`, so decode
  keys (`rope_into` + `store_keys`) and prefill keys (`rope_store_keys`) are bit-identical.
  The pair swap (`permute 0b1011_0001`) and even-length tails are correct.
- **Blocked-key attention** (`ops.rs` `avx::attention_block`): 32-key steps and the ≤ 16-key
  tail both start at multiples of `KB`; full loads only cover keys `< ctx`, the partial block
  uses masked loads, so slots past `ctx` (stale after `reset()` or a failed call) are never
  used. Each query's softmax max and sum run over exactly its own `ctx0 + j` scores (masked
  max, masked `exp`, lanes zeroed before the sum); positions after a query's prefix are set
  to 0 by assignment (not by arithmetic masking). The per-query FMA chains do not depend on
  `NQ`/`DV`, so a query's result does not depend on how many queries share the block.
- **Slots read**: `ctx = slot0 + lo + nq ≤ cache.len + (tokens written so far in this call)`;
  in each head task the chunk's K and V are stored before its attention, earlier chunks of
  the same call are staged in slots `cache.len..slot0`. Bounds: `n ≤ max_seq − len`,
  positions `< max_seq`, score stride `= max_seq ≥ ctx`, `pos0 + rows ≤ tstride` asserted.
- **Last-layer pruning**: cache contents are bit-identical (the qkv GEMM still runs on all
  `m` rows, RoPE/stores unchanged). The last token's attention output is bit-identical
  (blocks aligned to the chunk start, per-query arithmetic independent of `NQ`). The *only*
  differences for the last token are the last layer's o, gate/up and down products (m = 1
  GEMV with 8 partial accumulators vs the 12×32 tile, or the `m ≤ 8` streaming tile) and the
  per-slice residual adds; final norm and lm_head are the m = 1 path in both variants. The
  reported ≈ 5e-7 relative logit difference is the expected size of re-rounding one
  layer's FFN/attention branch (≈ 10u relative on a branch of rms 0.6 against a residual of
  rms 2, ×√(2 ln V) for the vocabulary maximum) and is 100× below the gate: benign. With
  chunked prefill only the final chunk is pruned; a final chunk of one token runs unpruned.
- **Finiteness**: under pruning the last layer's K/V for all `m` tokens are checked directly
  (`decoder.rs:811`), the other rows are checked at the last layer's input, the last row and
  the logits at the end; unpruned paths rely on propagation through each token's own
  attention term (V always propagates, also through `0·inf = NaN`; K: see N2).

### Findings

| severity | where | finding | suggested fix |
|---|---|---|---|
| risk (soundness, formal) | `decoder.rs:805` | `ks` is a `&[f32]` spanning rows `0..m` of the qkv scratch, i.e. it also covers other heads' q columns that their tasks rotate in place through `&mut` slices at the same time. No byte is both read and written, so there is no data race on real hardware and no plausible miscompile, but under Rust's aliasing model a shared reference to concurrently mutated memory is UB (Miri would flag it). | Give `rope_store_keys` a raw-pointer (or strided-view) source, or copy the head's k columns first; keep the slice API for tests. |
| note (N1) | `ops.rs:493`, `ops.rs:720` | The `exp` upper clamp (88.72) makes `exp(−g)` saturate at 3.4e38 instead of overflowing, so SiLU for `g < −88.7` returns `g / 3.4e38` (absolute error ≤ |g|·3e-39, negligible below |g| ≈ 1e30) and `silu(−∞) = −∞·u` instead of 0/NaN. Section 6 rule 5 ("let overflow produce ±0") is not literally met; harmless at any realistic scale, and a −∞ gate is already non-finite and caught downstream. | If exactness matters, raise the upper clamp to ≥ 89 (so `n = 128` and `scalef` returns +inf; softmax arguments are ≤ 0 and unaffected) or blend `g < −88 → 0` in `silu_mul`. |
| note (N2) | `ops.rs:825`, `decoder.rs:596` | Propagation-based checking has one hole: a key with an infinite component whose own query's score is −∞ gets weight 0 in its own row and its token's output stays finite, so it can be committed unchecked (later queries with a positive score would then fail every call). Requires the k projection to overflow from finite RMSNorm output and finite weights: not reachable with sane weights. Same in round 1. | If the contract must be literal, check K/V finiteness directly in every path (the pruned path already does it per head; cost is one pass over the new K/V). |
| note | `ops.rs:31`, `ops.rs:640` | Pre-existing: `Σx²` in F32 overflows for |x| ≳ 1.8e19, giving `inv = 0` and an all-zero, *finite* RMSNorm output that no check catches (the oracle in F64 would not overflow). Unreachable on these models. | Accumulate `Σx²` in F64, or on `inf` rescale by `max|x|` and recompute. |
| note | `gemm.rs` `matmul_impl` | Summation order depends on `m`: m = 1 (GEMV, 8 partial sums), 2..8 (streaming tile, one chain over all of `k`), > 8 (12×32 tile, `k` slices). Chunk boundaries (e.g. a 4-token final chunk) and pruning therefore change the last bits of affected rows. Thread count does not. This is within F32 noise and consistent with the "fixed order per shape" rule of section 6. | Document "deterministic for a given call shape", not "independent of chunking". |
| note (test gap) | `tests/decoder.rs` `check_pruning` | Pruning is tested only with the default epilogue setting; pruning with `RGR_FAST_EPILOGUE=0` (compact `delta` rows, final `add_assign` at `r0`) is correct by reading but untested. | Loop `check_pruning` over `fused ∈ {true, false}`. |
| note (perf, not numerics) | `decoder.rs:204`, `decoder.rs:208` | std's `alloc_zeroed` with 2 MiB alignment zero-fills (touches) the memory before `madvise(MADV_HUGEPAGE)`, so the KV cache is first faulted as 4 KiB pages unless THP is in `always` mode (gemm's `AlignedVec` advises before zeroing). | `alloc` + `madvise` + `write_bytes`, as in `AlignedVec::zeroed`. |
| note | `gemm.rs:180` vs `decoder.rs:249` | `RGR_NO_THP` means "== 1" in gemm and "!= 0" in decoder. | Use one parse. |

Accuracy gate impact: none expected. The changes either leave per-element arithmetic
identical to round 1 (RoPE, `exp`, softmax, attention per query) or re-order F32 sums in
ways that are at most a few u per layer (K slicing makes the dominant chains shorter), so
the error stays in the 1e-6 band of section 3, ≥ 10× below τ = 5e-5 σ, and the protocol's
greedy tokens must still match the oracle exactly.
