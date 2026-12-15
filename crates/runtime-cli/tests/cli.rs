use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_runtime-cli"))
        .args(args)
        .output()
        .unwrap()
}
fn model() -> String {
    format!(
        "{}/../../tests/fixtures/oracle_decoder",
        env!("CARGO_MANIFEST_DIR")
    )
}
#[test]
fn cpu_generates_deterministic_json() {
    let path = model();
    let args = [
        "--model",
        &path,
        "--backend",
        "cpu",
        "--tokens",
        "1,3",
        "--generate",
        "2",
    ];
    let a = run(&args);
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    let b = run(&args);
    assert_eq!(a.stdout, b.stdout);
    let output: serde_json::Value = serde_json::from_slice(&a.stdout).unwrap();
    assert_eq!(output["backend"], "cpu");
    assert_eq!(output["token_count"], 4);
    assert_eq!(output["generated"].as_array().unwrap().len(), 2);
    assert_eq!(output["logits"].as_array().unwrap().len(), 8);
}
#[test]
fn malformed_requests_and_gpu_requests_fail() {
    let path = model();
    let mut failing_cases = vec![
        vec![
            "--model",
            &path,
            "--backend",
            "cpu",
            "--device",
            "0",
            "--tokens",
            "1",
        ],
        vec![
            "--model",
            &path,
            "--backend",
            "nvidia",
            "--device",
            "-1",
            "--tokens",
            "1",
        ],
        vec!["--model", &path, "--tokens", "99"],
        vec!["--model", &path, "--tokens", "1", "--generate", "-1"],
        vec!["--model", &path, "--tokens", ""],
        vec!["--model", &path, "--tokens", "1", "--unknown", "x"],
    ];
    if !runtime_inference::InferenceSession::nvidia_available() {
        failing_cases.push(vec![
            "--model",
            &path,
            "--backend",
            "nvidia",
            "--tokens",
            "1",
        ]);
    }
    for args in failing_cases {
        let output = run(&args);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
}

#[test]
#[ignore = "requires NVIDIA GPU, --features ggml-cuda-exec, and GGML_CUDA_EXEC_DIR"]
fn nvidia_cli_generates_matching_json_output() {
    let path = model();
    let cpu_out = run(&[
        "--model",
        &path,
        "--backend",
        "cpu",
        "--tokens",
        "1,3",
        "--generate",
        "2",
    ]);
    assert!(
        cpu_out.status.success(),
        "{}",
        String::from_utf8_lossy(&cpu_out.stderr)
    );
    let gpu_out = run(&[
        "--model",
        &path,
        "--backend",
        "nvidia",
        "--device",
        "0",
        "--tokens",
        "1,3",
        "--generate",
        "2",
    ]);
    assert!(
        gpu_out.status.success(),
        "{}",
        String::from_utf8_lossy(&gpu_out.stderr)
    );
    let cpu: serde_json::Value = serde_json::from_slice(&cpu_out.stdout).unwrap();
    let gpu: serde_json::Value = serde_json::from_slice(&gpu_out.stdout).unwrap();
    assert_eq!(gpu["backend"], "nvidia");
    assert_eq!(gpu["device"], "cuda:0");
    assert_eq!(gpu["execution"], "ggml-cuda-kv-cache");
    assert_eq!(gpu["generated"], cpu["generated"]);
    assert_eq!(gpu["token_count"], cpu["token_count"]);
}
