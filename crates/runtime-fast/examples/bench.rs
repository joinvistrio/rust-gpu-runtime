// SPDX-License-Identifier: GPL-2.0-only
//! Competitive CPU benchmark (benchmarks/compare/PROTOCOL.md) for runtime-fast.
//!
//! cargo run -p runtime-fast --release --example bench -- \
//!     --model DIR [--threads 4] [--warmup 1] [--reps 5] \
//!     [--prompt-len 128] [--gen 128] [--dump-logits FILE] [--breakdown]
//!
//! Prints one JSON object on stdout. `--breakdown` additionally prints (on
//! stderr) a per-phase profile and the time spent in the model's GEMMs
//! measured in isolation.
//!
//! KV cache: every warmup run uses a freshly created cache; the timed reps
//! share one cache, created (all pages committed) before the first rep and
//! emptied with `FastKvCache::reset` before each rep, like a server reusing
//! its KV buffer between requests. Cache creation is never timed.
use runtime_fast::{decoder::Profile, matmul_t, ops, FastDecoder, FastKvCache, PackedWeight, Pool};
use runtime_model::{ModelConfig, Weights};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::exit,
    time::{Duration, Instant},
};

struct Args {
    model: PathBuf,
    threads: usize,
    warmup: usize,
    reps: usize,
    prompt_len: usize,
    gen: usize,
    dump_logits: Option<PathBuf>,
    breakdown: bool,
}

fn usage(msg: &str) -> ! {
    eprintln!("error: {msg}");
    eprintln!(
        "usage: bench --model DIR [--threads 4] [--warmup 1] [--reps 5] \
         [--prompt-len 128] [--gen 128] [--dump-logits FILE] [--breakdown]"
    );
    exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        model: PathBuf::new(),
        threads: 4,
        warmup: 1,
        reps: 5,
        prompt_len: 128,
        gen: 128,
        dump_logits: None,
        breakdown: false,
    };
    let mut model = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--breakdown" {
            a.breakdown = true;
            continue;
        }
        let value = it
            .next()
            .unwrap_or_else(|| usage(&format!("{flag} needs a value")));
        let num = |v: &str| -> usize {
            v.parse()
                .unwrap_or_else(|_| usage(&format!("{flag}: invalid number {v}")))
        };
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value)),
            "--threads" => a.threads = num(&value),
            "--warmup" => a.warmup = num(&value),
            "--reps" => a.reps = num(&value),
            "--prompt-len" => a.prompt_len = num(&value),
            "--gen" => a.gen = num(&value),
            "--dump-logits" => a.dump_logits = Some(PathBuf::from(value)),
            _ => usage(&format!("unknown flag {flag}")),
        }
    }
    a.model = model.unwrap_or_else(|| usage("--model is required"));
    if a.threads == 0 || a.reps == 0 || a.prompt_len == 0 {
        usage("--threads, --reps and --prompt-len must be positive");
    }
    a
}

fn load(dir: &Path) -> Result<(ModelConfig, Weights), String> {
    let mut raw = Vec::new();
    fs::File::open(dir.join("config.json"))
        .map_err(|e| e.to_string())?
        .take(65537)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    let config = ModelConfig::from_json(&raw).map_err(|e| e.to_string())?;
    let weights = Weights::from_safetensors(&dir.join("model.safetensors"), &config)
        .map_err(|e| e.to_string())?;
    Ok((config, weights))
}

struct Run {
    prefill: Duration,
    decode: Duration,
    generated: Vec<u32>,
    prompt_logits: Vec<f32>,
    prefill_profile: Profile,
    decode_profile: Profile,
}

fn run_once(d: &FastDecoder, cache: &mut FastKvCache, prompt: &[u32], gen: usize) -> Run {
    let c = d.config();
    let n = prompt.len();
    let positions: Vec<usize> = (0..n).collect();
    assert!(cache.is_empty(), "each run starts from an empty cache");
    let mut logits = vec![0.0f32; c.vocab_size];
    let mut generated = Vec::with_capacity(gen + 1);

    d.take_profile();
    let t0 = Instant::now();
    d.forward_last_into(prompt, &positions, cache, &mut logits)
        .unwrap_or_else(|e| panic!("prefill failed: {e}"));
    let prefill = t0.elapsed();
    let prefill_profile = d.take_profile();
    let prompt_logits = logits.clone();
    let mut next = ops::argmax(&logits) as u32;
    generated.push(next);

    let t1 = Instant::now();
    for step in 0..gen {
        let pos = n + step;
        d.forward_last_into(&[next], &[pos], cache, &mut logits)
            .unwrap_or_else(|e| panic!("decode step {step} failed: {e}"));
        next = ops::argmax(&logits) as u32;
        generated.push(next);
    }
    let decode = t1.elapsed();
    let decode_profile = d.take_profile();
    Run {
        prefill,
        decode,
        generated,
        prompt_logits,
        prefill_profile,
        decode_profile,
    }
}

fn add(a: &mut Profile, b: &Profile) {
    a.total_ns += b.total_ns;
    a.gemm_ns += b.gemm_ns;
    a.attention_ns += b.attention_ns;
    a.lm_head_ns += b.lm_head_ns;
    a.norm_ns += b.norm_ns;
    a.silu_ns += b.silu_ns;
    a.rope_kv_cpu_ns += b.rope_kv_cpu_ns;
    a.attention_cpu_ns += b.attention_cpu_ns;
    a.tail_ns += b.tail_ns;
}

fn print_profile(what: &str, p: &Profile, calls: f64) {
    let ms = |ns: u64| ns as f64 / 1e6 / calls;
    let other = p.total_ns.saturating_sub(
        p.gemm_ns + p.attention_ns + p.lm_head_ns + p.norm_ns + p.silu_ns + p.tail_ns,
    );
    let pct = |ns: u64| 100.0 * ns as f64 / p.total_ns.max(1) as f64;
    eprintln!(
        "profile {what}: total {:.3} ms | gemm {:.3} ({:.1}%) | attention {:.3} ({:.1}%) | \
         lm_head {:.3} ({:.1}%) | norm {:.3} ({:.1}%) | silu {:.3} ({:.1}%) | tail {:.3} ({:.1}%) | other {:.3} ({:.1}%) \
         | attention cpu-sum: rope+kv {:.3}, attn {:.3}",
        ms(p.total_ns),
        ms(p.gemm_ns),
        pct(p.gemm_ns),
        ms(p.attention_ns),
        pct(p.attention_ns),
        ms(p.lm_head_ns),
        pct(p.lm_head_ns),
        ms(p.norm_ns),
        pct(p.norm_ns),
        ms(p.silu_ns),
        pct(p.silu_ns),
        ms(p.tail_ns),
        pct(p.tail_ns),
        ms(other),
        pct(other),
        ms(p.rope_kv_cpu_ns),
        ms(p.attention_cpu_ns),
    );
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

fn json_floats(v: &[f64]) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
    format!("[{}]", items.join(", "))
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Times the model's GEMM shapes in isolation (random weights) for the
/// prefill (m = prompt_len) and decode (m = 1) workloads.
fn gemm_breakdown(c: &ModelConfig, threads: usize, prompt_len: usize, gen: usize) {
    let (h, i, v, l) = (
        c.hidden_size,
        c.intermediate_size,
        c.vocab_size,
        c.num_layers,
    );
    let pool = Pool::new(threads);
    let shapes = [(3 * h, h), (h, h), (2 * i, h), (h, i)];
    let mk = |n: usize, k: usize| -> PackedWeight {
        let w: Vec<f32> = (0..n * k)
            .map(|j| ((j % 97) as f32 - 48.0) * 1e-3)
            .collect();
        PackedWeight::new(&w, n, k)
    };
    // One copy per layer so decode streams weights from memory like the model.
    let layers: Vec<Vec<PackedWeight>> = (0..l)
        .map(|_| shapes.iter().map(|&(n, k)| mk(n, k)).collect())
        .collect();
    let lm = mk(v, h);
    let time = |m: usize, reps: usize, with_lm: bool| -> f64 {
        let a = vec![0.01f32; m * i.max(h)];
        let mut out = vec![0.0f32; m * (2 * i).max(3 * h).max(v)];
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t = Instant::now();
            for layer in &layers {
                for w in layer {
                    matmul_t(&a[..m * w.k()], m, w.k(), w, &mut out[..m * w.n()], &pool);
                }
            }
            if with_lm {
                matmul_t(&a[..h], 1, h, &lm, &mut out[..v], &pool);
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        best
    };
    let prefill = time(prompt_len, 5, true);
    let decode = time(1, 50, true);
    eprintln!(
        "gemm-only: prefill {:.2} ms ({:.0} GFLOP/s), decode {:.3} ms/token ({:.1} GB/s weights)",
        prefill * 1e3,
        2.0 * (prompt_len * l * (4 * h * h + 3 * h * i)) as f64 / prefill / 1e9,
        decode * 1e3,
        4.0 * (l * (4 * h * h + 3 * h * i) + v * h) as f64 / decode / 1e9,
    );
    let _ = gen;
}

fn main() {
    let a = parse_args();
    let (config, weights) = load(&a.model).unwrap_or_else(|e| {
        eprintln!("error: failed to load {}: {e}", a.model.display());
        exit(1)
    });
    if a.prompt_len + a.gen > config.max_sequence_length {
        usage("prompt-len + gen exceeds the model's max_sequence_length");
    }
    let decoder = FastDecoder::new(config.clone(), &weights, a.threads).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        exit(1)
    });
    drop(weights);
    let prompt: Vec<u32> = (0..a.prompt_len)
        .map(|i| ((i * 7 + 1) % config.vocab_size) as u32)
        .collect();

    let mut first: Option<Run> = None;
    for _ in 0..a.warmup {
        let mut fresh = decoder.new_kv_cache();
        let r = run_once(&decoder, &mut fresh, &prompt, a.gen);
        first.get_or_insert(r);
    }
    let mut cache = decoder.new_kv_cache();
    decoder.set_profiling(a.breakdown);
    let (mut pp, mut dp) = (Profile::default(), Profile::default());
    let mut prefill = Vec::with_capacity(a.reps);
    let mut decode = Vec::with_capacity(a.reps);
    for _ in 0..a.reps {
        cache.reset();
        let r = run_once(&decoder, &mut cache, &prompt, a.gen);
        prefill.push(a.prompt_len as f64 / r.prefill.as_secs_f64());
        decode.push(a.gen as f64 / r.decode.as_secs_f64());
        add(&mut pp, &r.prefill_profile);
        add(&mut dp, &r.decode_profile);
        if let Some(f) = &first {
            assert_eq!(f.generated, r.generated, "nondeterministic generation");
        }
        first.get_or_insert(r);
    }
    let run = first.expect("at least one run");
    if let Some(path) = &a.dump_logits {
        let bytes: Vec<u8> = run
            .prompt_logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        fs::write(path, bytes).unwrap_or_else(|e| {
            eprintln!("error: writing {}: {e}", path.display());
            exit(1)
        });
    }
    let generated: Vec<String> = run.generated.iter().take(32).map(u32::to_string).collect();
    let simd = if ops::simd_enabled() {
        "avx512"
    } else {
        "scalar"
    };
    println!(
        "{{\"engine\": \"rust-gpu-runtime/runtime-fast\", \"config\": {{\"model\": {}, \
         \"prompt_len\": {}, \"gen\": {}, \"warmup\": {}, \"reps\": {}, \"dtype\": \"f32\", \
         \"prefill_gemm\": \"{}\", \"decode_weights\": \"{}\", \
         \"kv_cache\": \"f32\", \"attention\": \"exact softmax, f32\", \"ops\": \"{simd}\", \
         \"hidden_size\": {}, \"num_layers\": {}, \"vocab_size\": {}, \
\"last_layer_pruning\": {}, \"fused_gemm_epilogues\": {}, \"prefill_tail\": \"{}\", \
         \"decode_path\": \"{}\", \"barrier_prefetch_bytes\": {}, \"kv_cache_reuse\": \"warmup: fresh cache per run; timed \
         reps: one cache (pages committed at creation, untimed) reset between reps\"}}, \
         \"threads\": {}, \
         \"prefill_tok_s\": {}, \"decode_tok_s\": {}, \"median_prefill_tok_s\": {:.3}, \
         \"median_decode_tok_s\": {:.3}, \"generated\": [{}]}}",
        json_str(&a.model.display().to_string()),
        a.prompt_len,
        a.gen,
        a.warmup,
        a.reps,
        runtime_fast::amx::env_mode(),
        if decoder.packed_stats().0 > 0 {
            "f32, lossless 28-bit packing"
        } else {
            "f32"
        },
        config.hidden_size,
        config.num_layers,
        config.vocab_size,
        decoder.prunes_last_layer(),
        decoder.uses_fused_epilogues(),
        decoder.prefill_tail_path(),
        decoder.decode_path(),
        decoder.decode_prefetch_bytes(),
        a.threads,
        json_floats(&prefill),
        json_floats(&decode),
        median(&prefill),
        median(&decode),
        generated.join(", ")
    );
    if a.breakdown {
        print_profile("prefill (per call)", &pp, a.reps as f64);
        print_profile("decode (per token)", &dp, (a.reps * a.gen.max(1)) as f64);
        gemm_breakdown(&config, a.threads, a.prompt_len, a.gen);
    }
}
