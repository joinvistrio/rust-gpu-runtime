// SPDX-License-Identifier: GPL-2.0-only
//! GPU benchmark of the `ggml-cuda` decoder (benchmarks/compare/gpu/README.md).
//!
//! gpu_bench --model DIR [--warmup 2] [--reps 10] [--prompt 128] [--gen 128]
//!           [--dump-logits FILE] [--profile]
//!
//! Same workload and timing as benchmarks/compare/llamacpp/bench.cpp: prompt
//! token[i] = (i*7+1) % vocab in one call, then greedy single-token steps (ties to the
//! lowest index), each repetition from an empty cache. Prefill includes what
//! `InferenceSession::prefill` does, a new KV cache per prompt. Model loading is excluded.
//!
//! `--profile` prints where the time goes instead of a speed: per phase, and per op
//! with every node synchronized (shares only).
//!
//! No external crates: the artifact reader below understands only what
//! tools/bench_model.py writes. `runtime-model` stays the validating loader.
use backend_nvidia::{
    CudaDecoderConfig, CudaDecoderExecutor, CudaDecoderLayerWeights, CudaDecoderWeights,
    CudaProfile, CudaProfileLevel,
};
use std::{fs, path::Path, process::exit, time::Instant};

type Result<T> = std::result::Result<T, String>;

struct Args {
    model: String,
    warmup: usize,
    reps: usize,
    prompt: usize,
    gen: usize,
    dump_logits: Option<String>,
    profile: bool,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: String::new(),
        warmup: 2,
        reps: 10,
        prompt: 128,
        gen: 128,
        dump_logits: None,
        profile: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--profile" {
            a.profile = true;
            continue;
        }
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        let num = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("{flag}: invalid number"))
        };
        match flag.as_str() {
            "--model" => a.model = value,
            "--warmup" => a.warmup = num()?,
            "--reps" => a.reps = num()?,
            "--prompt" => a.prompt = num()?,
            "--gen" => a.gen = num()?,
            "--dump-logits" => a.dump_logits = Some(value),
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    if a.model.is_empty() || a.reps == 0 || a.prompt == 0 || a.gen == 0 {
        return Err("--model is required; --reps, --prompt and --gen must be positive".into());
    }
    Ok(a)
}

/// The text after `"key":` in compact or indented JSON without that key nested twice.
fn after_key<'a>(json: &'a str, key: &str) -> Result<&'a str> {
    let quoted = format!("\"{key}\"");
    let at = json.find(&quoted).ok_or(format!("missing {key}"))?;
    let rest = json[at + quoted.len()..].trim_start();
    Ok(rest
        .strip_prefix(':')
        .ok_or(format!("bad {key}"))?
        .trim_start())
}

fn number(json: &str, key: &str) -> Result<f64> {
    let rest = after_key(json, key)?;
    let end = rest.find([',', '}', '\n']).unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse()
        .map_err(|_| format!("bad number for {key}"))
}

struct Artifact {
    header: String,
    payload: Vec<f32>,
}

impl Artifact {
    fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = u64::from_le_bytes(bytes.get(..8).ok_or("truncated")?.try_into().unwrap());
        let end = usize::try_from(len).map_err(|e| e.to_string())? + 8;
        let header = std::str::from_utf8(bytes.get(8..end).ok_or("truncated")?)
            .map_err(|e| e.to_string())?
            .to_string();
        let payload = bytes[end..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(Self { header, payload })
    }

    fn tensor(&self, name: &str) -> Result<&[f32]> {
        let offsets = after_key(after_key(&self.header, name)?, "data_offsets")?;
        let close = offsets.find(']').ok_or("bad offsets")?;
        let mut it = offsets[1..close]
            .split(',')
            .map(|v| v.trim().parse::<usize>());
        let (Some(Ok(a)), Some(Ok(b))) = (it.next(), it.next()) else {
            return Err(format!("bad offsets for {name}"));
        };
        self.payload
            .get(a / 4..b / 4)
            .ok_or(format!("{name} is out of range"))
    }
}

fn load(dir: &Path) -> Result<CudaDecoderExecutor> {
    let text = fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?;
    let int = |key: &str| number(&text, key).map(|v| v as usize);
    let config = CudaDecoderConfig {
        vocab_size: int("vocab_size")?,
        hidden_size: int("hidden_size")?,
        intermediate_size: int("intermediate_size")?,
        num_layers: int("num_layers")?,
        num_heads: int("num_heads")?,
        max_sequence_length: int("max_sequence_length")?,
        rms_norm_eps: number(&text, "rms_norm_eps")?,
        rope_theta: number(&text, "rope_theta")?,
    };
    let artifact = Artifact::load(&dir.join("model.safetensors"))?;
    let layers = (0..config.num_layers)
        .map(|l| {
            let t = |part: &str| artifact.tensor(&format!("layers.{l}.{part}.weight"));
            Ok(CudaDecoderLayerWeights {
                attn_norm: t("attention_norm")?,
                q_proj: t("q_proj")?,
                k_proj: t("k_proj")?,
                v_proj: t("v_proj")?,
                o_proj: t("o_proj")?,
                ffn_norm: t("ffn_norm")?,
                gate_proj: t("gate_proj")?,
                up_proj: t("up_proj")?,
                down_proj: t("down_proj")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let weights = CudaDecoderWeights {
        token_embedding: artifact.tensor("token_embedding.weight")?,
        final_norm: artifact.tensor("final_norm.weight")?,
        lm_head: artifact.tensor("lm_head.weight")?,
        layers,
    };
    // Every tensor is checked for its exact length and finite values here.
    CudaDecoderExecutor::new(0, config, &weights).map_err(|e| e.to_string())
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i; // strict: ties keep the lowest index
        }
    }
    best as u32
}

struct Run {
    prefill_s: f64,
    decode_s: f64,
    generated: Vec<u32>,
    prompt_logits: Vec<f32>,
}

fn run_once(d: &CudaDecoderExecutor, prompt: usize, gen: usize) -> Result<Run> {
    let vocab = d.config().vocab_size;
    let tokens: Vec<u32> = (0..prompt).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
    let positions: Vec<usize> = (0..prompt).collect();
    let err = |e: backend_nvidia::CudaDecoderError| e.to_string();

    let t0 = Instant::now();
    let mut cache = d.new_kv_cache().map_err(err)?;
    let mut logits = d
        .forward_with_kv_cache(&tokens, &positions, &mut cache)
        .map_err(err)?
        .pop()
        .ok_or("no logits")?;
    let prefill_s = t0.elapsed().as_secs_f64();

    let prompt_logits = logits.clone();
    let mut generated = vec![argmax(&logits)];
    let t1 = Instant::now();
    for step in 0..gen {
        let next = generated[step];
        logits = d
            .forward_with_kv_cache(&[next], &[prompt + step], &mut cache)
            .map_err(err)?
            .pop()
            .ok_or("no logits")?;
        generated.push(argmax(&logits));
    }
    let decode_s = t1.elapsed().as_secs_f64();
    Ok(Run {
        prefill_s,
        decode_s,
        generated,
        prompt_logits,
    })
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

fn list(v: &[f64]) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
    format!("[{}]", items.join(", "))
}

/// Mean milliseconds per call of `calls` evaluations, as a JSON object.
fn profile_json(p: &CudaProfile, calls: usize) -> String {
    let phases: Vec<String> = p
        .phases
        .iter()
        .map(|(name, ms)| format!("\"{name}\": {:.5}", ms / calls as f64))
        .collect();
    let ops: Vec<String> = p
        .ops
        .iter()
        .map(|(name, ms, n)| {
            format!(
                "\"{name}\": {{\"ms\": {:.5}, \"nodes\": {:.1}}}",
                ms / calls as f64,
                *n as f64 / calls as f64
            )
        })
        .collect();
    format!(
        "{{\"phases_ms\": {{{}}}, \"ops_ms\": {{{}}}}}",
        phases.join(", "),
        ops.join(", ")
    )
}

/// Profiles prefill and decode apart, at one level. Returns their JSON objects.
fn profile(d: &CudaDecoderExecutor, a: &Args, level: CudaProfileLevel) -> Result<(String, String)> {
    let vocab = d.config().vocab_size;
    let tokens: Vec<u32> = (0..a.prompt)
        .map(|i| ((i * 7 + 1) % vocab) as u32)
        .collect();
    let positions: Vec<usize> = (0..a.prompt).collect();
    let err = |e: backend_nvidia::CudaDecoderError| e.to_string();

    let mut last = None;
    let mut cache_ms = 0.0;
    d.start_profile(level).map_err(err)?;
    for _ in 0..a.reps {
        let t0 = Instant::now();
        let mut cache = d.new_kv_cache().map_err(err)?;
        cache_ms += t0.elapsed().as_secs_f64() * 1e3;
        let logits = d
            .forward_with_kv_cache(&tokens, &positions, &mut cache)
            .map_err(err)?;
        last = Some((cache, argmax(logits.last().ok_or("no logits")?)));
    }
    let mut p = d.profile().map_err(err)?;
    p.phases.insert(0, ("new_kv_cache", cache_ms)); // part of every prefill
    let prefill = profile_json(&p, a.reps);

    let (mut cache, mut next) = last.ok_or("no prefill")?;
    d.start_profile(level).map_err(err)?;
    for step in 0..a.gen {
        let logits = d
            .forward_with_kv_cache(&[next], &[a.prompt + step], &mut cache)
            .map_err(err)?;
        next = argmax(&logits[0]);
    }
    let decode = profile_json(&d.profile().map_err(err)?, a.gen);
    d.start_profile(CudaProfileLevel::Off).map_err(err)?;
    Ok((prefill, decode))
}

fn run() -> Result<()> {
    let a = parse_args()?;
    let d = load(Path::new(&a.model))?;
    let warm = run_once(&d, a.prompt, a.gen)?;
    for _ in 1..a.warmup {
        run_once(&d, a.prompt, a.gen)?;
    }
    if let Some(path) = &a.dump_logits {
        let bytes: Vec<u8> = warm
            .prompt_logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        fs::write(path, bytes).map_err(|e| e.to_string())?;
    }
    let head = format!(
        "\"engine\": \"rust-gpu-runtime\", \"config\": {{\"weights\": \"f32\", \"kv_cache_type\": \"f32\", \
         \"prompt_tokens\": {}, \"decode_tokens\": {}, \"warmup\": {}, \"graph_nodes\": {}}}",
        a.prompt,
        a.gen,
        a.warmup,
        d.last_graph_nodes().unwrap_or(0)
    );
    if a.profile {
        let (prefill, decode) = profile(&d, &a, CudaProfileLevel::Phases)?;
        let (prefill_ops, decode_ops) = profile(&d, &a, CudaProfileLevel::Ops)?;
        println!(
            "{{{head}, \"prefill\": {prefill}, \"decode\": {decode}, \
             \"prefill_by_node\": {prefill_ops}, \"decode_by_node\": {decode_ops}}}"
        );
        return Ok(());
    }

    let (mut prefill, mut decode, mut generated) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..a.reps {
        let r = run_once(&d, a.prompt, a.gen)?;
        if r.generated != warm.generated {
            eprintln!("warning: generation differs between runs");
        }
        prefill.push(a.prompt as f64 / r.prefill_s);
        decode.push(a.gen as f64 / r.decode_s);
        generated = r.generated;
    }
    generated.truncate(32);
    println!(
        "{{{head}, \"prefill_tok_s\": {}, \"decode_tok_s\": {}, \"median_prefill_tok_s\": {:.3}, \
         \"median_decode_tok_s\": {:.3}, \"generated\": {generated:?}}}",
        list(&prefill),
        list(&decode),
        median(&prefill),
        median(&decode)
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        exit(1);
    }
}
