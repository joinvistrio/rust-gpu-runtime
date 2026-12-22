// SPDX-License-Identifier: GPL-2.0-only
//! FastDecoder (F32) against the FP64 ReferenceDecoder.
//!
//! Tolerance: the fast path stores activations in F32 (unit roundoff
//! u = 2^-24 ~ 6e-8) and accumulates dot products of length K in F32, so
//! per-layer relative error grows roughly like sqrt(K) * u (random rounding)
//! up to K * u (worst case). With K <= 2816 and a handful of layers the
//! expected logit error is ~1e-6..1e-5 of the logit scale; we gate at
//! `max_abs_err <= 1e-4 * max(1, max |logit|)` on the fixture and
//! `<= 1e-3 * max(1, max |logit|)` on model `s`, which leaves margin for
//! kernel reassociation (thread-count dependent GEMM blocking) while still
//! catching any real math bug (those show up as O(1) relative errors).
use runtime_fast::{FastDecoder, FastKvCache};
use runtime_model::{ModelConfig, WeightTensor, Weights};
use runtime_reference::ReferenceDecoder;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/oracle_decoder")
}

fn model_s_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("RUNTIME_FAST_MODEL_S")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/claude/bench-models/s"));
    dir.join("model.safetensors").exists().then_some(dir)
}

fn load(dir: &Path) -> (ModelConfig, Weights) {
    let config = ModelConfig::from_json(&fs::read(dir.join("config.json")).unwrap()).unwrap();
    let weights = Weights::from_safetensors(&dir.join("model.safetensors"), &config).unwrap();
    (config, weights)
}

fn clone_weights(config: &ModelConfig, weights: &Weights) -> BTreeMap<String, WeightTensor> {
    config
        .tensor_shapes()
        .into_keys()
        .map(|n| {
            let w = weights.get(&n).unwrap().clone();
            (n, w)
        })
        .collect()
}

/// Returns (max abs error, logit scale).
fn compare(fast: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(fast.len(), reference.len());
    let mut err = 0.0f64;
    let mut scale = 0.0f64;
    for (&a, &b) in fast.iter().zip(reference) {
        assert!(a.is_finite());
        err = err.max((f64::from(a) - f64::from(b)).abs());
        scale = scale.max(f64::from(b).abs());
    }
    (err, scale)
}

struct Checker {
    rel_tol: f64,
    worst: f64,
    worst_scale: f64,
}

impl Checker {
    fn new(rel_tol: f64) -> Self {
        Self {
            rel_tol,
            worst: 0.0,
            worst_scale: 0.0,
        }
    }
    fn check(&mut self, fast: &[f32], reference: &[f32], what: &str) {
        let (err, scale) = compare(fast, reference);
        let tol = self.rel_tol * scale.max(1.0);
        assert!(
            err <= tol,
            "{what}: max abs err {err:e} > {tol:e} (scale {scale})"
        );
        if err > self.worst {
            self.worst = err;
            self.worst_scale = scale;
        }
    }
}

fn prompt(n: usize, vocab: usize, offset: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + 1 + offset) % vocab) as u32)
        .collect()
}

/// Prefill + incremental decode at several split points, for 1 and 4 threads,
/// against the reference's full (uncached) forward.
fn check_model(dir: &Path, n: usize, start: usize, splits: &[usize], rel_tol: f64) -> f64 {
    let (config, weights) = load(dir);
    let tokens = prompt(n, config.vocab_size, start);
    let positions: Vec<usize> = (start..start + n).collect();
    let reference = ReferenceDecoder::new(config.clone(), clone_weights_into(&config, &weights))
        .unwrap()
        .forward(&tokens, &positions)
        .unwrap();
    let mut checker = Checker::new(rel_tol);
    for threads in [1, 4] {
        let fast = FastDecoder::new(config.clone(), &weights, threads).unwrap();
        // Whole sequence in one call, all logits.
        let mut cache = fast.new_kv_cache();
        let all = fast
            .forward_with_kv_cache(&tokens, &positions, &mut cache)
            .unwrap();
        assert_eq!(cache.len(), n);
        for (t, (a, b)) in all.iter().zip(&reference).enumerate() {
            checker.check(a, b, &format!("threads {threads} full row {t}"));
        }
        // Prefill a prefix, then one token per call.
        for &split in splits {
            let mut cache = fast.new_kv_cache();
            let last = fast
                .forward_last_with_kv_cache(&tokens[..split], &positions[..split], &mut cache)
                .unwrap();
            checker.check(
                &last,
                &reference[split - 1],
                &format!("threads {threads} prefill {split}"),
            );
            let mut out = vec![0.0; config.vocab_size];
            for t in split..n {
                fast.forward_last_into(&tokens[t..=t], &positions[t..=t], &mut cache, &mut out)
                    .unwrap();
                checker.check(
                    &out,
                    &reference[t],
                    &format!("threads {threads} split {split} decode {t}"),
                );
            }
            assert_eq!(cache.len(), n);
        }
    }
    eprintln!(
        "{}: n={n} start={start} worst max abs err {:e} at logit scale {} (rel {:e})",
        dir.display(),
        checker.worst,
        checker.worst_scale,
        checker.worst / checker.worst_scale.max(1.0)
    );
    checker.worst
}

fn clone_weights_into(config: &ModelConfig, weights: &Weights) -> Weights {
    Weights::from_tensors(clone_weights(config, weights), config).unwrap()
}

#[test]
fn fixture_matches_reference() {
    let dir = fixture_dir();
    check_model(&dir, 12, 0, &[1, 5, 11], 1e-4);
    check_model(&dir, 7, 9, &[1, 3, 6], 1e-4);
    check_model(&dir, 32, 0, &[1, 31], 1e-4);
}

#[test]
fn model_s_matches_reference() {
    let Some(dir) = model_s_dir() else {
        eprintln!("model s not found; skipping");
        return;
    };
    check_model(&dir, 160, 0, &[1, 37, 128, 159], 1e-3);
}

#[test]
fn model_s_long_prefill_crosses_chunks() {
    let Some(dir) = model_s_dir() else {
        eprintln!("model s not found; skipping");
        return;
    };
    // 300 tokens > internal chunk (256); starts at a nonzero position.
    check_model(&dir, 300, 3, &[290], 1e-3);
}

fn fixture_fast(threads: usize) -> (ModelConfig, FastDecoder) {
    let (config, weights) = load(&fixture_dir());
    let fast = FastDecoder::new(config.clone(), &weights, threads).unwrap();
    (config, fast)
}

fn continue_matches(fast: &FastDecoder, cache: &mut FastKvCache, fresh: &mut FastKvCache) {
    let (t, p) = ([3u32, 6], [cache.len(), cache.len() + 1]);
    let a = fast.forward_with_kv_cache(&t, &p, cache).unwrap();
    let b = fast.forward_with_kv_cache(&t, &p, fresh).unwrap();
    assert_eq!(a, b);
}

#[test]
fn rejects_invalid_inputs_and_keeps_cache() {
    for threads in [1, 4] {
        let (_, fast) = fixture_fast(threads);
        let mut empty = fast.new_kv_cache();
        for (t, p) in [
            (vec![], vec![]),
            (vec![1], vec![]),
            (vec![8], vec![0]),
            (vec![1], vec![32]),
            (vec![1, 2], vec![1, 0]),
            (vec![1, 2], vec![0, 0]),
            (vec![1; 33], (0..33).collect()),
        ] {
            assert!(fast.forward_with_kv_cache(&t, &p, &mut empty).is_err());
            assert!(fast.forward_last_with_kv_cache(&t, &p, &mut empty).is_err());
            assert!(empty.is_empty());
        }

        let mut cache = fast.new_kv_cache();
        let mut fresh = fast.new_kv_cache();
        fast.forward_with_kv_cache(&[1, 2], &[0, 1], &mut cache)
            .unwrap();
        fast.forward_with_kv_cache(&[1, 2], &[0, 1], &mut fresh)
            .unwrap();
        for (t, p) in [
            (vec![1], vec![1]),               // not contiguous with the cache
            (vec![1], vec![3]),               // gap
            (vec![9], vec![2]),               // invalid token
            (vec![1; 31], (2..33).collect()), // exceeds context
            (vec![1, 1], vec![2, 4]),
        ] {
            assert!(fast.forward_with_kv_cache(&t, &p, &mut cache).is_err());
            assert!(fast.forward_last_with_kv_cache(&t, &p, &mut cache).is_err());
            assert_eq!(cache.len(), 2);
        }
        let mut wrong = vec![0.0; 3];
        assert!(fast
            .forward_last_into(&[1], &[2], &mut cache, &mut wrong)
            .is_err());
        assert_eq!(cache.len(), 2);
        continue_matches(&fast, &mut cache, &mut fresh);

        // Exactly filling the context works; one more token fails.
        let mut full = fast.new_kv_cache();
        let t = prompt(32, 8, 0);
        fast.forward_last_with_kv_cache(&t, &(0..32).collect::<Vec<_>>(), &mut full)
            .unwrap();
        assert!(fast
            .forward_last_with_kv_cache(&[1], &[32], &mut full)
            .is_err());
        assert_eq!(full.len(), 32);
    }
}

#[test]
fn cache_is_bound_to_its_decoder() {
    let (_, a) = fixture_fast(1);
    let (_, b) = fixture_fast(1);
    let mut cache = a.new_kv_cache();
    assert!(b.forward_with_kv_cache(&[1], &[0], &mut cache).is_err());
    assert!(cache.is_empty());
    a.forward_with_kv_cache(&[1], &[0], &mut cache).unwrap();
    assert_eq!(cache.len(), 1);
    cache.clear();
    assert!(cache.is_empty());
    a.forward_with_kv_cache(&[1], &[5], &mut cache).unwrap();
}

/// Fixture variant where token 7 drives an overflowing logit: coordinate 0 of
/// the residual stream is nonzero only for token 7's embedding, the final
/// norm scales it by 1e36 and the lm_head by 1e10.
fn overflow_model() -> (ModelConfig, Weights) {
    let (config, weights) = load(&fixture_dir());
    let h = config.hidden_size;
    let mut t = clone_weights(&config, &weights);
    let emb = &mut t.get_mut("token_embedding.weight").unwrap().data;
    for tok in 0..config.vocab_size {
        emb[tok * h] = if tok == 7 { 1.0 } else { 0.0 };
    }
    for l in 0..config.num_layers {
        for name in ["o_proj", "down_proj"] {
            let w = t.get_mut(&format!("layers.{l}.{name}.weight")).unwrap();
            let k = w.shape[1];
            w.data[..k].fill(0.0); // output row 0
        }
    }
    t.get_mut("final_norm.weight").unwrap().data[0] = 1e36;
    let lm = t.get_mut("lm_head.weight").unwrap();
    for r in 0..config.vocab_size {
        lm.data[r * h] = 1e10;
    }
    let w = Weights::from_tensors(t, &config).unwrap();
    (config, w)
}

#[test]
fn nonfinite_logits_leave_cache_unchanged() {
    let (config, weights) = overflow_model();
    let reference =
        ReferenceDecoder::new(config.clone(), clone_weights_into(&config, &weights)).unwrap();
    let mut rcache = reference.new_kv_cache();
    reference
        .forward_with_kv_cache(&[1, 2], &[0, 1], &mut rcache)
        .unwrap();
    assert!(reference
        .forward_with_kv_cache(&[7], &[2], &mut rcache)
        .is_err());
    for threads in [1, 4] {
        let fast = FastDecoder::new(config.clone(), &weights, threads).unwrap();
        let mut cache = fast.new_kv_cache();
        let mut fresh = fast.new_kv_cache();
        fast.forward_with_kv_cache(&[1, 2], &[0, 1], &mut cache)
            .unwrap();
        fast.forward_with_kv_cache(&[1, 2], &[0, 1], &mut fresh)
            .unwrap();
        assert!(fast.forward_with_kv_cache(&[7], &[2], &mut cache).is_err());
        assert!(fast
            .forward_with_kv_cache(&[3, 7], &[2, 3], &mut cache)
            .is_err());
        assert!(fast
            .forward_last_with_kv_cache(&[7], &[2], &mut cache)
            .is_err());
        assert_eq!(cache.len(), 2);
        continue_matches(&fast, &mut cache, &mut fresh);
        // Documented difference: `forward_last_*` only produces (and checks)
        // the last token's logits plus the hidden state of every token (where
        // it enters the last layer under last-layer pruning, and the last
        // layer's K/V entries), so a nonfinite logit of an earlier token
        // does not make it fail, while the all-logits call does.
        let mut c1 = fast.new_kv_cache();
        assert!(fast
            .forward_with_kv_cache(&[7, 3], &[0, 1], &mut c1)
            .is_err());
        assert!(c1.is_empty());
        assert!(fast
            .forward_last_with_kv_cache(&[7, 3], &[0, 1], &mut c1)
            .is_ok());
        assert_eq!(c1.len(), 2);
    }
}

/// Token 7 (and only it) makes the last layer's keys overflow: a pruned
/// prefill must notice it although that token's last-layer output is never
/// computed, and leave the cache unchanged, on every path.
#[test]
fn nonfinite_last_layer_keys_leave_cache_unchanged() {
    let (config, base) = overflow_model();
    let h = config.hidden_size;
    let mut t = clone_weights(&config, &base);
    t.get_mut("final_norm.weight").unwrap().data[0] = 1.0;
    let last = config.num_layers - 1;
    let norm = format!("layers.{last}.attention_norm.weight");
    t.get_mut(&norm).unwrap().data[0] = 1e20;
    let k = t.get_mut(&format!("layers.{last}.k_proj.weight")).unwrap();
    k.data[0] = 1e20;
    for r in 1..h {
        k.data[r * h] = 0.0;
    }
    let weights = Weights::from_tensors(t, &config).unwrap();
    for threads in [1, 4] {
        for (gang, fused) in [(true, true), (true, false), (false, true)] {
            let mut fast = FastDecoder::new(config.clone(), &weights, threads).unwrap();
            fast.set_variant(true, fused);
            fast.set_decode_variant(gang, 0);
            let mut cache = fast.new_kv_cache();
            fast.forward_last_with_kv_cache(&[1, 2], &[0, 1], &mut cache)
                .unwrap();
            let mut fresh = fast.new_kv_cache();
            fast.forward_last_with_kv_cache(&[1, 2], &[0, 1], &mut fresh)
                .unwrap();
            for bad in [[7, 3, 4], [3, 7, 4], [3, 4, 7]] {
                assert!(
                    fast.forward_last_with_kv_cache(&bad, &[2, 3, 4], &mut cache)
                        .is_err(),
                    "threads {threads} gang {gang} fused {fused}: {bad:?}"
                );
            }
            assert_eq!(cache.len(), 2);
            continue_matches(&fast, &mut cache, &mut fresh);
        }
    }
}

#[test]
fn results_do_not_depend_on_call_history() {
    let (_, fast) = fixture_fast(4);
    let t = prompt(10, 8, 2);
    let p: Vec<usize> = (0..10).collect();
    let mut a = fast.new_kv_cache();
    let first = fast.forward_with_kv_cache(&t, &p, &mut a).unwrap();
    // Run unrelated work through the shared scratch, then repeat.
    let mut b = fast.new_kv_cache();
    fast.forward_with_kv_cache(&prompt(20, 8, 5), &(3..23).collect::<Vec<_>>(), &mut b)
        .unwrap();
    a.clear();
    let second = fast.forward_with_kv_cache(&t, &p, &mut a).unwrap();
    assert_eq!(first, second);
}

/// Max abs difference and logit scale between two logit vectors.
fn diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    compare(a, b)
}

/// Last-layer pruning (`forward_last_*`) leaves the cache bit-identical to the
/// unpruned path and changes the last token's logits only at F32 rounding
/// level (the pruned token's o/gate-up/down products use the m = 1 GEMV
/// instead of the batched GEMM tile, a different summation order).
fn check_pruning(dir: &Path, n: usize, start: usize, tol: f64) {
    let (config, weights) = load(dir);
    let tokens = prompt(n, config.vocab_size, start);
    let positions: Vec<usize> = (start..start + n).collect();
    let mut worst = 0.0f64;
    // Both epilogue variants: fused (residual adds in the GEMM epilogue) and
    // unfused (`RGR_FAST_EPILOGUE=0`: compact `delta` rows, final add).
    for (threads, fused) in [(1, true), (4, true), (1, false), (4, false)] {
        let mut fast = FastDecoder::new(config.clone(), &weights, threads).unwrap();
        let mut caches = Vec::new();
        let mut lasts = Vec::new();
        for prune in [true, false] {
            fast.set_variant(prune, fused);
            assert_eq!(fast.prunes_last_layer(), prune);
            assert_eq!(fast.uses_fused_epilogues(), fused);
            let mut cache = fast.new_kv_cache();
            if start > 0 {
                // Occupy positions 0..start first (prefix in another call).
                let pre = prompt(start, config.vocab_size, 99);
                fast.forward_with_kv_cache(&pre, &(0..start).collect::<Vec<_>>(), &mut cache)
                    .unwrap();
            }
            lasts.push(
                fast.forward_last_with_kv_cache(&tokens, &positions, &mut cache)
                    .unwrap(),
            );
            caches.push(cache);
        }
        assert!(
            caches[0].same_contents(&caches[1]),
            "threads {threads} fused {fused}: pruned prefill changed the cache"
        );
        // The all-logits path (never pruned) leaves the same cache.
        let mut c = fast.new_kv_cache();
        if start > 0 {
            let pre = prompt(start, config.vocab_size, 99);
            fast.forward_with_kv_cache(&pre, &(0..start).collect::<Vec<_>>(), &mut c)
                .unwrap();
        }
        let all = fast
            .forward_with_kv_cache(&tokens, &positions, &mut c)
            .unwrap();
        assert!(c.same_contents(&caches[1]));
        let (err, scale) = diff(&all[n - 1], &lasts[0]);
        assert!(err <= tol * scale.max(1.0), "all-logits vs pruned: {err:e}");
        let (err, scale) = diff(&lasts[0], &lasts[1]);
        assert!(
            err <= tol * scale.max(1.0),
            "threads {threads}: pruned vs unpruned logits differ by {err:e} (scale {scale})"
        );
        let argmax = |x: &[f32]| runtime_fast::ops::argmax(x);
        assert_eq!(argmax(&lasts[0]), argmax(&lasts[1]));
        worst = worst.max(err / scale.max(1.0));
        // Decoding continues identically from either cache.
        fast.set_variant(true, fused);
        let p = start + n;
        let (mut a, mut b) = (vec![0.0; config.vocab_size], vec![0.0; config.vocab_size]);
        for step in 0..3 {
            let tok = [(step * 5 + 2) as u32 % config.vocab_size as u32];
            let pos = [p + step];
            fast.forward_last_into(&tok, &pos, &mut caches[0], &mut a)
                .unwrap();
            fast.forward_last_into(&tok, &pos, &mut caches[1], &mut b)
                .unwrap();
            assert_eq!(
                a, b,
                "threads {threads}: decode step {step} after pruned prefill"
            );
        }
        assert!(caches[0].same_contents(&caches[1]));
    }
    eprintln!(
        "{}: pruning n={n} start={start}: worst |pruned - unpruned| / scale = {worst:e}",
        dir.display()
    );
}

#[test]
fn pruned_prefill_matches_unpruned_fixture() {
    let dir = fixture_dir();
    check_pruning(&dir, 12, 0, 1e-5);
    check_pruning(&dir, 9, 3, 1e-5);
    check_pruning(&dir, 1, 0, 1e-5);
}

#[test]
fn pruned_prefill_matches_unpruned_model_s() {
    let Some(dir) = model_s_dir() else {
        eprintln!("model s not found; skipping");
        return;
    };
    check_pruning(&dir, 128, 0, 1e-5);
    // Crosses the internal chunk: only the final chunk is pruned.
    check_pruning(&dir, 300, 0, 1e-5);
    check_pruning(&dir, 37, 50, 1e-5);
}

#[test]
fn reset_reuses_cache() {
    for threads in [1, 4] {
        let (config, fast) = fixture_fast(threads);
        let v = config.vocab_size;
        let long = prompt(20, v, 1);
        let short = prompt(5, v, 4);
        let pos = |n: usize| (0..n).collect::<Vec<usize>>();

        let mut reused = fast.new_kv_cache();
        let first = fast
            .forward_with_kv_cache(&long, &pos(20), &mut reused)
            .unwrap();
        assert_eq!(reused.len(), 20);
        reused.reset();
        assert!(reused.is_empty());
        // A shorter sequence after reset: stale slots 5..20 must not leak in.
        let mut fresh = fast.new_kv_cache();
        let a = fast
            .forward_with_kv_cache(&short, &pos(5), &mut reused)
            .unwrap();
        let b = fast
            .forward_with_kv_cache(&short, &pos(5), &mut fresh)
            .unwrap();
        assert_eq!(a, b);
        assert!(reused.same_contents(&fresh));
        let mut out_a = vec![0.0; v];
        let mut out_b = vec![0.0; v];
        for t in 5..12 {
            fast.forward_last_into(&[t as u32 % v as u32], &[t], &mut reused, &mut out_a)
                .unwrap();
            fast.forward_last_into(&[t as u32 % v as u32], &[t], &mut fresh, &mut out_b)
                .unwrap();
            assert_eq!(out_a, out_b);
        }
        // Reset again and repeat the first sequence: identical results.
        reused.reset();
        let again = fast
            .forward_with_kv_cache(&long, &pos(20), &mut reused)
            .unwrap();
        assert_eq!(first, again);
        // Positions restart at any value after a reset, like a new cache.
        reused.reset();
        fast.forward_with_kv_cache(&[1], &[7], &mut reused).unwrap();
        assert_eq!(reused.len(), 1);
        assert!(fast.forward_with_kv_cache(&[1], &[7], &mut reused).is_err());
    }
}

/// The gang decode step (one pool job per token) and the per-op path give
/// bit-identical logits and caches, for any thread count, for both output
/// kinds, and when a decode call is nested inside another pool's job (the
/// gang then runs serially on the calling thread).
fn check_gang_decode(dir: &Path, n: usize, steps: usize) {
    let (config, weights) = load(dir);
    let v = config.vocab_size;
    let tokens = prompt(n, v, 3);
    let positions: Vec<usize> = (0..n).collect();
    let mut reference: Option<Vec<Vec<f32>>> = None;
    for threads in [1, 2, 3, 4] {
        let mut fast = FastDecoder::new(config.clone(), &weights, threads).unwrap();
        // Bit-identity holds for the F32 panels (28-bit weights: tests/packed.rs).
        fast.set_packed(false);
        let mut runs = Vec::new();
        for (gang, pf) in [
            (false, 0),
            (true, 0),
            (true, fast.decode_prefetch_bytes().max(1)),
        ] {
            fast.set_decode_variant(gang, pf);
            let mut cache = fast.new_kv_cache();
            let mut out = vec![0.0; v];
            fast.forward_last_into(&tokens, &positions, &mut cache, &mut out)
                .unwrap();
            let mut logits = vec![out.clone()];
            let mut next = runtime_fast::ops::argmax(&out) as u32;
            for step in 0..steps {
                let pos = n + step;
                if step % 2 == 0 {
                    fast.forward_last_into(&[next], &[pos], &mut cache, &mut out)
                        .unwrap();
                } else {
                    out = fast
                        .forward_with_kv_cache(&[next], &[pos], &mut cache)
                        .unwrap()
                        .remove(0);
                }
                logits.push(out.clone());
                next = runtime_fast::ops::argmax(&out) as u32;
            }
            assert_eq!(cache.len(), n + steps);
            runs.push((logits, cache));
        }
        for (logits, cache) in &runs[1..] {
            assert!(
                logits == &runs[0].0,
                "threads {threads}: gang decode logits differ from the per-op path"
            );
            assert!(cache.same_contents(&runs[0].1));
        }
        match &reference {
            None => reference = Some(runs[0].0.clone()),
            Some(r) => assert!(
                r == &runs[0].0,
                "threads {threads}: thread-count dependence"
            ),
        }
        // Nested inside another pool's job: serial gang, same results.
        fast.set_decode_variant(true, 0);
        let outer = runtime_fast::Pool::new(2);
        let nested = std::sync::Mutex::new(Vec::new());
        outer.broadcast(|t| {
            if t != 0 {
                return;
            }
            let mut cache = fast.new_kv_cache();
            let mut out = vec![0.0; v];
            fast.forward_last_into(&tokens, &positions, &mut cache, &mut out)
                .unwrap();
            let mut logits = vec![out.clone()];
            for step in 0..steps {
                let next = runtime_fast::ops::argmax(&out) as u32;
                fast.forward_last_into(&[next], &[n + step], &mut cache, &mut out)
                    .unwrap();
                logits.push(out.clone());
            }
            *nested.lock().unwrap() = logits;
        });
        assert!(
            nested.into_inner().unwrap() == runs[0].0,
            "threads {threads}: nested (serial) gang decode differs"
        );
    }
}

#[test]
fn gang_decode_matches_per_op_path_fixture() {
    check_gang_decode(&fixture_dir(), 5, 20);
}

#[test]
fn gang_decode_matches_per_op_path_model_s() {
    let Some(dir) = model_s_dir() else {
        eprintln!("model s not found; skipping");
        return;
    };
    check_gang_decode(&dir, 40, 24);
}
