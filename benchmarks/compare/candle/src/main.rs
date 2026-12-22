//! Competitor harness: the benchmark `tiny_decoder` implemented with Hugging Face
//! candle (CPU, F32), measured per benchmarks/compare/PROTOCOL.md.
//!
//! Usage: candle-bench MODEL_DIR [--dump-logits FILE] [--threads N]
//!                     [--no-fuse] [--no-pretranspose] [--kv cat|prealloc]
//!                     [--reps N] [--decode N]

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::kv_cache::KvCache;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const PROMPT_LEN: usize = 128;

#[derive(Clone, Copy, PartialEq, Debug)]
enum KvMode {
    Cat,
    Prealloc,
}

struct Opts {
    model: PathBuf,
    dump_logits: Option<PathBuf>,
    threads: usize,
    fuse: bool,
    pretranspose: bool,
    kv: KvMode,
    reps: usize,
    decode: usize,
}

fn parse_args() -> Opts {
    let mut args = std::env::args().skip(1);
    let mut o = Opts {
        model: PathBuf::new(),
        dump_logits: None,
        threads: 4,
        fuse: true,
        pretranspose: true,
        kv: KvMode::Prealloc,
        reps: 5,
        decode: 128,
    };
    let mut model = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dump-logits" => o.dump_logits = Some(args.next().expect("FILE").into()),
            "--threads" => o.threads = args.next().unwrap().parse().unwrap(),
            "--no-fuse" => o.fuse = false,
            "--no-pretranspose" => o.pretranspose = false,
            "--kv" => {
                o.kv = match args.next().unwrap().as_str() {
                    "cat" => KvMode::Cat,
                    "prealloc" => KvMode::Prealloc,
                    k => panic!("unknown kv mode {k}"),
                }
            }
            "--reps" => o.reps = args.next().unwrap().parse().unwrap(),
            "--decode" => o.decode = args.next().unwrap().parse().unwrap(),
            _ if model.is_none() => model = Some(PathBuf::from(a)),
            _ => panic!("unexpected argument {a}"),
        }
    }
    o.model = model.expect("usage: candle-bench MODEL_DIR [--dump-logits FILE]");
    o
}

struct Config {
    vocab: usize,
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    max_seq: usize,
    eps: f64,
    theta: f64,
}

fn load_config(dir: &PathBuf) -> Config {
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let u = |k: &str| v[k].as_u64().unwrap() as usize;
    Config {
        vocab: u("vocab_size"),
        hidden: u("hidden_size"),
        inter: u("intermediate_size"),
        layers: u("num_layers"),
        heads: u("num_heads"),
        max_seq: u("max_sequence_length"),
        eps: v["rms_norm_eps"].as_f64().unwrap(),
        theta: v["rope_theta"].as_f64().unwrap(),
    }
}

/// A bias-free linear layer. With `pretranspose` the weight is stored as a
/// contiguous (in, out) matrix so `x @ w` needs no strided view; otherwise it
/// follows candle_nn::Linear (x @ w.t()).
struct Lin {
    w: Tensor,
    transposed: bool,
}

impl Lin {
    fn new(w: Tensor, pretranspose: bool) -> Result<Self> {
        if pretranspose {
            Ok(Self { w: w.t()?.contiguous()?, transposed: true })
        } else {
            Ok(Self { w, transposed: false })
        }
    }
    /// x: (t, in) -> (t, out)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.transposed {
            x.matmul(&self.w)
        } else {
            x.matmul(&self.w.t()?)
        }
    }
}

enum Qkv {
    Fused(Lin),
    Split(Lin, Lin, Lin),
}

enum Ffn {
    Fused(Lin),
    Split(Lin, Lin),
}

struct Layer {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    qkv: Qkv,
    o: Lin,
    gate_up: Ffn,
    down: Lin,
}

enum Cache {
    Cat(Option<(Tensor, Tensor)>),
    Pre(KvCache),
}

struct Model {
    cfg: Config,
    emb: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    lm_head: Lin,
    cos: Tensor,
    sin: Tensor,
    kv: KvMode,
}

impl Model {
    fn load(dir: &PathBuf, o: &Opts, dev: &Device) -> Result<Self> {
        let cfg = load_config(dir);
        let mut t: HashMap<String, Tensor> =
            candle_core::safetensors::load(dir.join("model.safetensors"), dev)?;
        let mut take = |n: &str| t.remove(n).unwrap_or_else(|| panic!("missing tensor {n}"));
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let p = format!("layers.{l}.");
            let q = take(&format!("{p}q_proj.weight"));
            let k = take(&format!("{p}k_proj.weight"));
            let v = take(&format!("{p}v_proj.weight"));
            let g = take(&format!("{p}gate_proj.weight"));
            let u = take(&format!("{p}up_proj.weight"));
            let qkv = if o.fuse {
                Qkv::Fused(Lin::new(Tensor::cat(&[&q, &k, &v], 0)?, o.pretranspose)?)
            } else {
                Qkv::Split(
                    Lin::new(q, o.pretranspose)?,
                    Lin::new(k, o.pretranspose)?,
                    Lin::new(v, o.pretranspose)?,
                )
            };
            let gate_up = if o.fuse {
                Ffn::Fused(Lin::new(Tensor::cat(&[&g, &u], 0)?, o.pretranspose)?)
            } else {
                Ffn::Split(Lin::new(g, o.pretranspose)?, Lin::new(u, o.pretranspose)?)
            };
            layers.push(Layer {
                attn_norm: take(&format!("{p}attention_norm.weight")),
                ffn_norm: take(&format!("{p}ffn_norm.weight")),
                qkv,
                o: Lin::new(take(&format!("{p}o_proj.weight")), o.pretranspose)?,
                gate_up,
                down: Lin::new(take(&format!("{p}down_proj.weight")), o.pretranspose)?,
            });
        }
        let emb = take("token_embedding.weight");
        let final_norm = take("final_norm.weight");
        let lm_head = Lin::new(take("lm_head.weight"), o.pretranspose)?;
        // RoPE tables for adjacent pairs: inv_freq[j] = theta^(-2j/d).
        let d = cfg.hidden / cfg.heads;
        let inv: Vec<f64> = (0..d / 2)
            .map(|j| cfg.theta.powf(-((2 * j) as f64) / d as f64))
            .collect();
        let mut cos = Vec::with_capacity(cfg.max_seq * d / 2);
        let mut sin = Vec::with_capacity(cfg.max_seq * d / 2);
        for p in 0..cfg.max_seq {
            for &f in &inv {
                let a = p as f64 * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos, (cfg.max_seq, d / 2), dev)?;
        let sin = Tensor::from_vec(sin, (cfg.max_seq, d / 2), dev)?;
        Ok(Self { cfg, emb, layers, final_norm, lm_head, cos, sin, kv: o.kv })
    }

    fn new_cache(&self) -> Vec<Cache> {
        (0..self.cfg.layers)
            .map(|_| match self.kv {
                KvMode::Cat => Cache::Cat(None),
                KvMode::Prealloc => Cache::Pre(KvCache::new(2, self.cfg.max_seq)),
            })
            .collect()
    }

    /// Run `tokens` at positions pos..pos+len; returns logits (vocab,) of the last token.
    fn forward(&self, tokens: &Tensor, pos: usize, cache: &mut [Cache]) -> Result<Tensor> {
        let cfg = &self.cfg;
        let t = tokens.dim(0)?;
        let h = cfg.heads;
        let d = cfg.hidden / h;
        let eps = cfg.eps as f32;
        let scale = 1.0 / (d as f64).sqrt();
        let cos = self.cos.narrow(0, pos, t)?;
        let sin = self.sin.narrow(0, pos, t)?;
        let mask = if t > 1 {
            // Causal mask for a prefill starting at `pos` (cache empty or not).
            let total = pos + t;
            let m: Vec<f32> = (0..t)
                .flat_map(|i| {
                    (0..total).map(move |j| if j > pos + i { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            Some(Tensor::from_vec(m, (t, total), tokens.device())?)
        } else {
            None
        };
        let mut x = self.emb.index_select(tokens, 0)?; // (t, hidden)
        for (layer, c) in self.layers.iter().zip(cache.iter_mut()) {
            let n = candle_nn::ops::rms_norm(&x, &layer.attn_norm, eps)?;
            let (q, k, v) = match &layer.qkv {
                Qkv::Fused(w) => {
                    let qkv = w.forward(&n)?;
                    let hs = cfg.hidden;
                    (qkv.narrow(1, 0, hs)?, qkv.narrow(1, hs, hs)?, qkv.narrow(1, 2 * hs, hs)?)
                }
                Qkv::Split(wq, wk, wv) => (wq.forward(&n)?, wk.forward(&n)?, wv.forward(&n)?),
            };
            // (t, h*d) -> (1, h, t, d)
            let to_heads = |a: Tensor| -> Result<Tensor> {
                a.reshape((1, t, h, d))?.transpose(1, 2)?.contiguous()
            };
            let q = candle_nn::rotary_emb::rope_i(&to_heads(q)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope_i(&to_heads(k)?, &cos, &sin)?;
            let v = to_heads(v)?;
            let (k, v) = match c {
                Cache::Cat(slot) => {
                    let (k, v) = match slot.take() {
                        None => (k, v),
                        Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
                    };
                    *slot = Some((k.clone(), v.clone()));
                    (k, v)
                }
                Cache::Pre(kv) => kv.append(&k, &v)?,
            };
            // Prealloc cache returns a narrowed view; make the K^T and V operands
            // matmul-friendly (no-op copy-free when already contiguous).
            let k = k.contiguous()?;
            let v = v.contiguous()?;
            let mut att = (q.matmul(&k.t()?)? * scale)?; // (1, h, t, total)
            if let Some(m) = &mask {
                att = att.broadcast_add(m)?;
            }
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let y = att.matmul(&v)?; // (1, h, t, d)
            let y = y.transpose(1, 2)?.reshape((t, cfg.hidden))?;
            x = (x + layer.o.forward(&y)?)?;
            let n = candle_nn::ops::rms_norm(&x, &layer.ffn_norm, eps)?;
            let (g, u) = match &layer.gate_up {
                Ffn::Fused(w) => {
                    let gu = w.forward(&n)?;
                    (gu.narrow(1, 0, cfg.inter)?, gu.narrow(1, cfg.inter, cfg.inter)?)
                }
                Ffn::Split(wg, wu) => (wg.forward(&n)?, wu.forward(&n)?),
            };
            let f = (candle_nn::ops::silu(&g)? * u)?;
            x = (x + layer.down.forward(&f)?)?;
        }
        // Logits only for the last token.
        let last = x.narrow(0, t - 1, 1)?;
        let last = candle_nn::ops::rms_norm(&last, &self.final_norm, eps)?;
        self.lm_head.forward(&last)?.i(0)
    }
}

/// Greedy argmax with ties broken to the lowest index.
fn argmax(logits: &Tensor) -> Result<u32> {
    let v: Vec<f32> = logits.to_vec1()?;
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

struct RunResult {
    prefill_s: f64,
    decode_s: f64,
    generated: Vec<u32>,
    logits: Tensor,
}

fn run(model: &Model, prompt: &[u32], decode: usize, dev: &Device) -> Result<RunResult> {
    let mut cache = model.new_cache();
    let toks = Tensor::new(prompt, dev)?;
    let t0 = Instant::now();
    let logits = model.forward(&toks, 0, &mut cache)?;
    let mut next = argmax(&logits)?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut generated = Vec::with_capacity(decode);
    let t1 = Instant::now();
    let mut pos = prompt.len();
    for _ in 0..decode {
        generated.push(next);
        let tok = Tensor::new(&[next], dev)?;
        let l = model.forward(&tok, pos, &mut cache)?;
        next = argmax(&l)?;
        pos += 1;
    }
    let decode_s = t1.elapsed().as_secs_f64();
    Ok(RunResult { prefill_s, decode_s, generated, logits })
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

fn main() -> Result<()> {
    let o = parse_args();
    // candle's CPU kernels and the gemm crate size their thread pools from
    // RAYON_NUM_THREADS; set it before any rayon/gemm work happens.
    std::env::set_var("RAYON_NUM_THREADS", o.threads.to_string());
    std::env::set_var("MKL_NUM_THREADS", o.threads.to_string());
    std::env::set_var("OMP_NUM_THREADS", o.threads.to_string());
    let _ = rayon::ThreadPoolBuilder::new().num_threads(o.threads).build_global();
    let dev = Device::Cpu;
    let model = Model::load(&o.model, &o, &dev)?;
    let vocab = model.cfg.vocab;
    let prompt: Vec<u32> = (0..PROMPT_LEN).map(|i| ((i * 7 + 1) % vocab) as u32).collect();

    // Warmup (untimed).
    let warm = run(&model, &prompt, o.decode, &dev)?;
    if let Some(path) = &o.dump_logits {
        let v: Vec<f32> = warm.logits.to_dtype(DType::F32)?.to_vec1()?;
        let mut f = std::fs::File::create(path).expect("create logits file");
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for x in &v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        f.write_all(&bytes).unwrap();
    }
    let mut pre = Vec::new();
    let mut dec = Vec::new();
    let mut generated = warm.generated.clone();
    for _ in 0..o.reps {
        let r = run(&model, &prompt, o.decode, &dev)?;
        assert_eq!(r.generated, warm.generated, "non-deterministic generation");
        pre.push(PROMPT_LEN as f64 / r.prefill_s);
        dec.push(o.decode as f64 / r.decode_s);
        generated = r.generated;
    }
    let backend = if cfg!(feature = "mkl") { "mkl" } else { "gemm (default)" };
    let out = serde_json::json!({
        "engine": "candle",
        "config": {
            "candle_version": "0.11.1",
            "backend": backend,
            "dtype": "f32",
            "kv_cache": match o.kv { KvMode::Cat => "f32 Tensor::cat", KvMode::Prealloc => "f32 candle_nn::kv_cache::KvCache (preallocated)" },
            "attention": "matmul + softmax_last_dim (no fused SDPA on CPU)",
            "fused_qkv_gate_up": o.fuse,
            "pretransposed_weights": o.pretranspose,
            "target_cpu_native": true,
            "kmp_blocktime": std::env::var("KMP_BLOCKTIME").ok(),
            "model": o.model.to_string_lossy(),
            "decode_tokens": o.decode,
        },
        "threads": o.threads,
        "prefill_tok_s": pre,
        "decode_tok_s": dec,
        "median_prefill_tok_s": median(&pre),
        "median_decode_tok_s": median(&dec),
        "generated": generated.iter().take(32).collect::<Vec<_>>(),
    });
    println!("{out}");
    Ok(())
}
