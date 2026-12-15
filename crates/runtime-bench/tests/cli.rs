// SPDX-License-Identifier: GPL-2.0-only
use sha2::{Digest, Sha256};
use std::process::Command;

#[test]
fn provenance_is_independent_of_cwd_and_identifies_the_actual_binary() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_runtime-bench"))
        .canonicalize()
        .unwrap();
    let temp = std::env::temp_dir().join(format!("bench-provenance-{}", std::process::id()));
    std::fs::create_dir_all(temp.join("crates/example/src")).unwrap();
    assert!(Command::new("git")
        .args(["init", "--quiet"])
        .arg(&temp)
        .status()
        .unwrap()
        .success());
    // HEAD is required by the reporting contract; no user repository is changed.
    assert!(Command::new("git")
        .arg("-C")
        .arg(&temp)
        .args([
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "fixture"
        ])
        .status()
        .unwrap()
        .success());
    std::fs::write(temp.join("crates/example/src/lib.rs"), "// initial\n").unwrap();
    let run = |cwd: &std::path::Path| {
        let out = Command::new(&bin)
            .current_dir(cwd)
            .arg("--model")
            .arg(root.join("tests/fixtures/oracle_decoder"))
            .args(["--warmup", "0", "--repetitions", "1"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };
    let a = run(&temp);
    let b = run(&temp.join("crates/example"));
    assert_eq!(a["observed_source_sha256"], b["observed_source_sha256"]);
    assert!(a["observed_source_sha256"]
        .as_str()
        .is_some_and(|s| s.len() == 64));
    let expected = format!("{:x}", Sha256::digest(std::fs::read(&bin).unwrap()));
    assert_eq!(a["executable_sha256"], expected);
    std::fs::write(
        temp.join("crates/example/src/lib.rs"),
        "// changed without rebuild\n",
    )
    .unwrap();
    let changed = run(&temp);
    assert_ne!(
        a["observed_source_sha256"],
        changed["observed_source_sha256"]
    );
    assert_eq!(a["executable_sha256"], changed["executable_sha256"]);
    assert!(changed["build_source_sha256"].is_null());
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn cli_emits_manifest_and_rejects_gpu_and_bad_flags() {
    let bin = env!("CARGO_BIN_EXE_runtime-bench");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new(bin)
        .current_dir(&root)
        .args([
            "--backend",
            "cpu",
            "--fixture",
            "tiny_decoder",
            "--warmup",
            "2",
            "--repetitions",
            "5",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest: runtime_bench::BenchmarkManifest =
        serde_json::from_slice(&output.stdout).unwrap();
    manifest.validate().unwrap();
    assert_eq!(manifest.repetitions, 5);
    let mut failing_cases = vec![
        vec!["--backend", "cpu", "--device", "0"],
        vec!["--backend", "nvidia", "--device", "-1"],
        vec!["--warmup", "bad"],
        vec!["--unknown", "x"],
        vec!["--repetitions"],
    ];
    if !runtime_inference::InferenceSession::nvidia_available() {
        failing_cases.push(vec!["--backend", "nvidia"]);
    }
    for args in failing_cases {
        let output = Command::new(bin)
            .current_dir(&root)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
    }
}
