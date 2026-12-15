// SPDX-License-Identifier: GPL-2.0-only
use runtime_bench::{measure, summarize, BenchmarkManifest};

fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/oracle_decoder")
}

#[test]
fn percentiles_use_nearest_rank_and_keep_raw_samples() {
    let stats = summarize(&[5, 1, 3, 2, 4]).unwrap();
    assert_eq!((stats.p50_ns, stats.p95_ns, stats.p99_ns), (3, 5, 5));
    assert_eq!(stats.samples_ns, vec![5, 1, 3, 2, 4]);
    assert!(summarize(&[]).is_err());
}

#[test]
fn cpu_run_is_reproducible_metadata_without_claiming_a_comparison() {
    let report = measure(&fixture(), &[1, 3], 2, 5).unwrap();
    report.validate().unwrap();
    assert_eq!(report.prefill.samples_ns.len(), 5);
    assert_eq!(report.decode.samples_ns.len(), 5);
    assert_eq!(report.generated_tokens, vec![6; 5]);
    assert_eq!(report.warmup, 2);
    assert_eq!(report.context, 2);
    assert_eq!(report.backend, "cpu-reference");
    assert_eq!(report.status, "cpu-smoke-no-comparison");
    assert!(report.memory_bytes.is_none());
    let json = serde_json::to_string(&report).unwrap();
    let parsed: BenchmarkManifest = serde_json::from_str(&json).unwrap();
    assert_eq!(serde_json::to_string(&parsed).unwrap(), json);
    for field in [
        "hardware",
        "baseline",
        "model_sha256",
        "observed_source_revision",
        "executable_sha256",
    ] {
        let mut value = serde_json::to_value(&report).unwrap();
        value[field] = "".into();
        let invalid: BenchmarkManifest = serde_json::from_value(value).unwrap();
        assert!(invalid.validate().is_err(), "accepted empty {field}");
    }
}

#[test]
fn rejects_invalid_work_before_measuring() {
    assert!(measure(&fixture(), &[1, 3], 0, 0).is_err());
    assert!(measure(&fixture(), &[], 0, 1).is_err());
    assert!(measure(&fixture(), &[u32::MAX], 0, 1).is_err());
}

#[test]
fn validates_nvidia_profile_and_rejects_mismatched_status_backend_pairs() {
    let report = measure(&fixture(), &[1, 3], 0, 2).unwrap();

    let mut nvidia = serde_json::to_value(&report).unwrap();
    nvidia["status"] = "nvidia-smoke-no-comparison".into();
    nvidia["backend"] = "nvidia-ggml-cuda".into();
    let valid_nv: BenchmarkManifest = serde_json::from_value(nvidia).unwrap();
    valid_nv.validate().unwrap();

    let mut mismatch_a = serde_json::to_value(&report).unwrap();
    mismatch_a["status"] = "nvidia-smoke-no-comparison".into();
    let bad_a: BenchmarkManifest = serde_json::from_value(mismatch_a).unwrap();
    assert!(bad_a.validate().is_err());

    let mut mismatch_b = serde_json::to_value(&report).unwrap();
    mismatch_b["backend"] = "nvidia-ggml-cuda".into();
    let bad_b: BenchmarkManifest = serde_json::from_value(mismatch_b).unwrap();
    assert!(bad_b.validate().is_err());
}
