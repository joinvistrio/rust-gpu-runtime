// SPDX-License-Identifier: GPL-2.0-only
use runtime_inference::{BackendRequest, InferenceSession};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path, process::Command, time::Instant};

#[derive(Debug, Serialize, Deserialize)]
pub struct Statistics {
    pub samples_ns: Vec<u64>,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
}

pub fn summarize(samples: &[u64]) -> Result<Statistics, String> {
    if samples.is_empty() {
        return Err("no samples".into());
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let rank = |p: usize| sorted[(sorted.len() * p).div_ceil(100) - 1];
    Ok(Statistics {
        samples_ns: samples.to_vec(),
        p50_ns: rank(50),
        p95_ns: rank(95),
        p99_ns: rank(99),
    })
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BenchmarkManifest {
    pub schema_version: u32,
    pub status: String,
    pub backend: String,
    pub hardware: String,
    pub environment: String,
    pub observed_source_revision: String,
    pub observed_source_sha256: String,
    pub executable_sha256: String,
    pub build_source_sha256: Option<String>,
    pub model_sha256: String,
    pub config_sha256: String,
    pub baseline: String,
    pub dtype: String,
    pub batch: usize,
    pub context: usize,
    pub input_tokens: Vec<u32>,
    pub warmup: usize,
    pub repetitions: usize,
    pub synchronization: String,
    pub procedure: String,
    pub prefill: Statistics,
    pub decode: Statistics,
    pub generated_tokens: Vec<u32>,
    pub memory_bytes: Option<u64>,
    pub queue_ns: Option<u64>,
}

impl BenchmarkManifest {
    pub fn validate(&self) -> Result<(), String> {
        for value in [
            &self.hardware,
            &self.environment,
            &self.baseline,
            &self.observed_source_revision,
            &self.synchronization,
            &self.procedure,
        ] {
            if value.trim().is_empty() {
                return Err("missing evidence field".into());
            }
        }
        for value in [
            &self.model_sha256,
            &self.config_sha256,
            &self.observed_source_sha256,
            &self.executable_sha256,
        ] {
            if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err("invalid checksum".into());
            }
        }
        // Build-source provenance is unavailable; never infer it from runtime files.
        if self.build_source_sha256.is_some() {
            return Err("build-source provenance is not available in this schema".into());
        }
        let valid_profile = matches!(
            (self.status.as_str(), self.backend.as_str()),
            ("cpu-smoke-no-comparison", "cpu-reference")
                | ("nvidia-smoke-no-comparison", "nvidia-ggml-cuda")
        );
        if self.schema_version != 2
            || !valid_profile
            || self.batch != 1
            || self.context == 0
            || self.context != self.input_tokens.len()
            || self.repetitions == 0
            || self.generated_tokens.len() != self.repetitions
        {
            return Err("invalid workload or unsupported claim".into());
        }
        for stats in [&self.prefill, &self.decode] {
            if stats.samples_ns.len() != self.repetitions {
                return Err("sample count mismatch".into());
            }
            let expected = summarize(&stats.samples_ns)?;
            if (stats.p50_ns, stats.p95_ns, stats.p99_ns)
                != (expected.p50_ns, expected.p95_ns, expected.p99_ns)
            {
                return Err("incorrect percentiles".into());
            }
        }
        Ok(())
    }
}

fn command_bytes(program: &str, args: &[&str]) -> Result<Vec<u8>, String> {
    let result = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    if !result.status.success() {
        return Err(format!("{program} metadata unavailable"));
    }
    Ok(result.stdout)
}

fn command(program: &str, args: &[&str]) -> Result<String, String> {
    let stdout = command_bytes(program, args)?;
    String::from_utf8(stdout)
        .map(|s| s.trim().to_string())
        .map_err(|e| e.to_string())
}

fn checksum(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn source_identity() -> Result<(String, String), String> {
    let root = command("git", &["rev-parse", "--show-toplevel"])?;
    let revision = command("git", &["-C", &root, "rev-parse", "HEAD"])?;
    let dirty = !command("git", &["-C", &root, "status", "--porcelain"])?.is_empty();
    let listing = command_bytes(
        "git",
        &[
            "-C",
            &root,
            "ls-files",
            "-z",
            "--full-name",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "crates",
            "tools",
            "tests",
        ],
    )?;
    let mut paths: Vec<&str> = listing
        .split(|&b| b == 0)
        .filter(|entry| !entry.is_empty())
        .map(|entry| std::str::from_utf8(entry).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    if paths.is_empty() {
        return Err("no observed source files found".into());
    }
    paths.sort_unstable();
    paths.dedup();
    let mut hash = Sha256::new();
    for path in paths {
        hash.update(path.as_bytes());
        hash.update([0]);
        let absolute = Path::new(&root).join(path);
        if absolute.is_file() {
            hash.update(checksum(&absolute)?.as_bytes());
        } else {
            hash.update(b"deleted");
        }
        hash.update([0]);
    }
    Ok((
        format!("{revision}{}", if dirty { "+dirty" } else { "" }),
        format!("{:x}", hash.finalize()),
    ))
}

fn nvidia_hardware_summary(ordinal: u32) -> String {
    let id = ordinal.to_string();
    match command(
        "nvidia-smi",
        &[
            "--id",
            &id,
            "--query-gpu=name,driver_version,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ],
    ) {
        Ok(line) if !line.is_empty() => format!("NVIDIA cuda:{ordinal} ({line} MiB)"),
        _ => format!("NVIDIA cuda:{ordinal} (nvidia-smi unavailable)"),
    }
}

/// Each repetition resets the same prompt and measures one greedy decode on CPU.
/// Loading, warmup, metadata collection and JSON output are outside the timer.
pub fn measure(
    model: &Path,
    tokens: &[u32],
    warmup: usize,
    repetitions: usize,
) -> Result<BenchmarkManifest, String> {
    measure_with_backend(model, BackendRequest::Cpu, tokens, warmup, repetitions)
}

/// Each repetition resets the same prompt and measures one greedy decode on the requested backend.
/// Loading, warmup, metadata collection and JSON output are outside the timer.
pub fn measure_with_backend(
    model: &Path,
    backend: BackendRequest,
    tokens: &[u32],
    warmup: usize,
    repetitions: usize,
) -> Result<BenchmarkManifest, String> {
    if repetitions == 0 || repetitions > 100000 || warmup > 100000 || tokens.is_empty() {
        return Err("invalid iteration count or prompt".into());
    }
    // Hash both before and after to reject artifacts changing during measurement.
    let weights = checksum(&model.join("model.safetensors"))?;
    let config = checksum(&model.join("config.json"))?;
    let mut session = InferenceSession::load(model, backend).map_err(|e| e.to_string())?;
    let (revision, source_hash) = source_identity()?;
    let executable_hash = checksum(&std::env::current_exe().map_err(|e| e.to_string())?)?;
    let cpu = fs::read_to_string("/proc/cpuinfo").map_err(|e| e.to_string())?;
    let cpu_name = cpu
        .lines()
        .find(|s| s.starts_with("model name"))
        .unwrap_or("CPU model unavailable");
    let memory = fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
    let host_hw = format!(
        "{cpu_name}; logical CPUs={}; {}; memory type unmeasured",
        cpu.lines().filter(|s| s.starts_with("processor\t")).count(),
        memory.lines().next().unwrap_or("memory unavailable")
    );
    let hardware = match backend {
        BackendRequest::Cpu => host_hw,
        BackendRequest::Nvidia { ordinal } => {
            format!("{}; host: {host_hw}", nvidia_hardware_summary(ordinal))
        }
    };
    let environment = format!(
        "{}; observed compiler={}; profile={}",
        command("uname", &["-srmo"])?,
        command("rustc", &["--version"])?,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    let mut prefill = Vec::new();
    let mut decode = Vec::new();
    let mut generated = Vec::new();
    for i in 0..warmup + repetitions {
        let start = Instant::now();
        session.prefill(tokens).map_err(|e| e.to_string())?;
        let prefill_ns = u64::try_from(start.elapsed().as_nanos()).map_err(|e| e.to_string())?;
        let start = Instant::now();
        let token = session.decode_one().map_err(|e| e.to_string())?;
        let decode_ns = u64::try_from(start.elapsed().as_nanos()).map_err(|e| e.to_string())?;
        if i >= warmup {
            prefill.push(prefill_ns);
            decode.push(decode_ns);
            generated.push(token);
        }
    }
    session.close();
    if weights != checksum(&model.join("model.safetensors"))?
        || config != checksum(&model.join("config.json"))?
        || source_hash != source_identity()?.1
    {
        return Err("artifacts changed during measurement".into());
    }
    let (status, backend_id, dtype, synchronization, procedure) = match backend {
        BackendRequest::Cpu => (
            "cpu-smoke-no-comparison",
            "cpu-reference",
            "F32 weights/output, F64 intermediates",
            "synchronous CPU return",
            "Instant wall clock, nearest-rank percentiles; one cached decode per reset prompt; per-layer FP64 KV cache; model loading and warmup excluded; CPU scheduling noise included",
        ),
        BackendRequest::Nvidia { .. } => (
            "nvidia-smoke-no-comparison",
            "nvidia-ggml-cuda",
            "F32 weights/output, F32 CUDA accumulator (GGML_PREC_F32)",
            "synchronous ggml_backend_graph_compute + host logit transfer",
            "Instant wall clock, nearest-rank percentiles; one cached decode per reset prompt; per-layer GPU F32 KV cache; model loading and warmup excluded; host-device transfer included",
        ),
    };
    let report = BenchmarkManifest {
        schema_version: 2,
        status: status.into(),
        backend: backend_id.into(),
        hardware,
        environment,
        observed_source_revision: revision,
        observed_source_sha256: source_hash,
        executable_sha256: executable_hash,
        build_source_sha256: None,
        model_sha256: weights,
        config_sha256: config,
        baseline: "none: smoke only; no comparative claim".into(),
        dtype: dtype.into(),
        batch: 1,
        context: tokens.len(),
        input_tokens: tokens.to_vec(),
        warmup,
        repetitions,
        synchronization: synchronization.into(),
        procedure: procedure.into(),
        prefill: summarize(&prefill)?,
        decode: summarize(&decode)?,
        generated_tokens: generated,
        memory_bytes: None,
        queue_ns: None,
    };
    report.validate()?;
    Ok(report)
}
