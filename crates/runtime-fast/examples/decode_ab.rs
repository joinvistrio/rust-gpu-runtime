// SPDX-License-Identifier: GPL-2.0-only
//! In-process interleaved A/B of decode-step variants (development tool).
//!
//! cargo run -p runtime-fast --release --example decode_ab -- \
//!     --model DIR [--threads 4] [--rounds 20] [--gen 128] VARIANT...
//!
//! A variant is `gang` (the gang decode step), `gang,pfN` (with N KiB of
//! barrier prefetch), `gang,p28` / `gang,f32` (28-bit or F32 decode weights;
//! default: the decoder's) or `ops` (per-op dispatch path). Each round runs the
//! 128-token prompt prefill and `--gen` greedy decode steps once per
//! variant (order rotated every round, fresh cache state via `reset`) and
//! prints decode tok/s; the summary gives per-variant medians and the
//! median of the per-round ratios against the first variant. With
//! `--block B`, each round is one decode run instead, switching variant
//! every B tokens (all variants compute the same tokens bit for bit), which
//! cancels most of the host's slow drift.
use runtime_fast::{ops, FastDecoder};
use runtime_model::{ModelConfig, Weights};
use std::{fs, io::Read, path::PathBuf, time::Instant};

fn main() {
    let mut model = None;
    let (mut threads, mut rounds, mut gen, mut block) = (4usize, 20usize, 128usize, 0usize);
    let mut variants: Vec<String> = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model = it.next().map(PathBuf::from),
            "--threads" => threads = it.next().and_then(|v| v.parse().ok()).expect("--threads N"),
            "--rounds" => rounds = it.next().and_then(|v| v.parse().ok()).expect("--rounds N"),
            "--gen" => gen = it.next().and_then(|v| v.parse().ok()).expect("--gen N"),
            "--block" => block = it.next().and_then(|v| v.parse().ok()).expect("--block N"),
            _ => variants.push(a),
        }
    }
    let dir = model.expect("--model DIR");
    if variants.is_empty() {
        variants = vec!["ops".into(), "gang".into()];
    }
    let mut raw = Vec::new();
    fs::File::open(dir.join("config.json"))
        .and_then(|mut f| f.read_to_end(&mut raw))
        .expect("config.json");
    let config = ModelConfig::from_json(&raw).expect("config");
    let weights =
        Weights::from_safetensors(&dir.join("model.safetensors"), &config).expect("weights");
    let mut d = FastDecoder::new(config.clone(), &weights, threads).expect("decoder");
    drop(weights);
    // Variant: comma-separated settings applied to the defaults (gang
    // step, default barrier prefetch): `ops` (per-op path), `pfN` (KiB).
    let pf_default = d.decode_prefetch_bytes();
    let packed_default = d.packed_stats().0 > 0;
    let parse = |v: &str| -> (bool, usize, bool) {
        let (mut gang, mut pf, mut packed) = (true, pf_default, packed_default);
        for part in v.split(',') {
            if part == "ops" {
                gang = false;
            } else if part == "gang" {
            } else if part == "p28" || part == "f32" {
                packed = part == "p28";
            } else if let Some(n) = part.strip_prefix("pf") {
                pf = n.parse::<usize>().expect("pfN") * 1024;
            } else {
                panic!("unknown variant setting {part}");
            }
        }
        (gang, pf, packed)
    };
    let prompt: Vec<u32> = (0..128)
        .map(|i| ((i * 7 + 1) % config.vocab_size) as u32)
        .collect();
    let positions: Vec<usize> = (0..prompt.len()).collect();
    let mut cache = d.new_kv_cache();
    let mut logits = vec![0.0f32; config.vocab_size];
    let nv = variants.len();
    let mut res = vec![Vec::new(); nv];
    let mut gens: Vec<Option<Vec<u32>>> = vec![None; nv];
    if block > 0 {
        // Fine interleaving: one decode run per round, the variant switching
        // every `block` tokens (all variants compute the same tokens).
        for r in 0..rounds + 1 {
            cache.reset();
            d.forward_last_into(&prompt, &positions, &mut cache, &mut logits)
                .expect("prefill");
            let mut next = ops::argmax(&logits) as u32;
            let mut ns = vec![0f64; nv];
            let mut cnt = vec![0usize; nv];
            for step in 0..gen {
                let vi = (step.checked_div(block).unwrap_or(0) + r) % nv;
                let (g, pf, packed) = parse(&variants[vi]);
                d.set_decode_variant(g, pf);
                d.set_packed(packed);
                let t0 = Instant::now();
                d.forward_last_into(&[next], &[prompt.len() + step], &mut cache, &mut logits)
                    .expect("decode");
                next = ops::argmax(&logits) as u32;
                ns[vi] += t0.elapsed().as_secs_f64();
                cnt[vi] += 1;
            }
            if r == 0 {
                continue;
            }
            let mut line = String::new();
            for vi in 0..nv {
                let tps = cnt[vi] as f64 / ns[vi];
                res[vi].push(tps);
                line += &format!(" {}={tps:.2}", variants[vi]);
            }
            println!("round {r}:{line}");
        }
    }
    for r in 0..if block > 0 { 0 } else { rounds + 1 } {
        let mut line = String::new();
        for j in 0..nv {
            let vi = (j + r) % nv;
            let (g, pf, packed) = parse(&variants[vi]);
            d.set_decode_variant(g, pf);
            d.set_packed(packed);
            cache.reset();
            d.forward_last_into(&prompt, &positions, &mut cache, &mut logits)
                .expect("prefill");
            let mut next = ops::argmax(&logits) as u32;
            let mut toks = vec![next];
            let t0 = Instant::now();
            for step in 0..gen {
                d.forward_last_into(&[next], &[prompt.len() + step], &mut cache, &mut logits)
                    .expect("decode");
                next = ops::argmax(&logits) as u32;
                toks.push(next);
            }
            let tps = gen as f64 / t0.elapsed().as_secs_f64();
            match &gens[vi] {
                Some(g0) => assert_eq!(g0, &toks, "generation differs"),
                None => gens[vi] = Some(toks),
            }
            if r > 0 {
                res[vi].push(tps);
                line += &format!(" {}={tps:.2}", variants[vi]);
            }
        }
        if r > 0 {
            println!("round {r}:{line}");
        }
    }
    let med = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        let n = s.len();
        if n % 2 == 1 {
            s[n / 2]
        } else {
            (s[n / 2 - 1] + s[n / 2]) / 2.0
        }
    };
    for (vi, v) in variants.iter().enumerate() {
        let r = &res[vi];
        let mean = r.iter().sum::<f64>() / r.len() as f64;
        let sd = (r.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
        let ratios: Vec<f64> = r.iter().zip(&res[0]).map(|(a, b)| a / b).collect();
        let ahead = ratios.iter().filter(|&&x| x > 1.0).count();
        println!(
            "{v:10} median {:.2} cv {:.1}% | ratio vs {}: median {:.4} min {:.4} max {:.4} ahead {ahead}/{}",
            med(r),
            100.0 * sd / mean,
            variants[0],
            med(&ratios),
            ratios.iter().copied().fold(f64::INFINITY, f64::min),
            ratios.iter().copied().fold(0.0, f64::max),
            ratios.len()
        );
    }
    let same = gens.windows(2).all(|w| w[0] == w[1]);
    println!("generated tokens identical across variants: {same}");
}
