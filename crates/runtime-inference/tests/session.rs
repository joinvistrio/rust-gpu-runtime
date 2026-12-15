use runtime_inference::{BackendRequest, InferenceSession, SessionError};
use std::path::PathBuf;

#[test]
fn load_rejects_oversized_config_before_parsing_or_weights() {
    let path = std::env::temp_dir().join(format!("runtime-config-limit-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let file = std::fs::File::create(path.join("config.json")).unwrap();
    file.set_len(128 * 1024 * 1024).unwrap();
    let result = InferenceSession::load(&path, BackendRequest::Cpu);
    std::fs::remove_dir_all(path).unwrap();
    assert!(
        matches!(result, Err(SessionError::Model(message)) if message == "configuration exceeds 65536 bytes")
    );
}

fn model() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/oracle_decoder")
}

#[test]
fn gpu_request_never_silently_falls_back() {
    if !InferenceSession::nvidia_available() {
        assert!(matches!(
            InferenceSession::load(&model(), BackendRequest::Nvidia { ordinal: 0 }),
            Err(SessionError::UnsupportedBackend(_))
        ));
    }
}

#[test]
#[ignore = "requires NVIDIA GPU, --features ggml-cuda-exec, and GGML_CUDA_EXEC_DIR"]
fn nvidia_session_matches_cpu_prefill_decode_and_rollback() {
    assert!(
        InferenceSession::nvidia_available(),
        "compile with --features ggml-cuda-exec and GGML_CUDA_EXEC_DIR"
    );
    let mut cpu = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    let mut gpu = InferenceSession::load(&model(), BackendRequest::Nvidia { ordinal: 0 }).unwrap();
    assert_eq!(gpu.backend_name(), "nvidia");
    assert_eq!(gpu.device_label(), "cuda:0");
    assert_eq!(gpu.execution_mode(), "ggml-cuda-kv-cache");

    cpu.prefill(&[1, 3]).unwrap();
    gpu.prefill(&[1, 3]).unwrap();
    assert_eq!(gpu.cached_token_count(), 2);
    for (a, b) in cpu.logits().unwrap().iter().zip(gpu.logits().unwrap()) {
        assert!((a - b).abs() < 1e-5, "prefill mismatch: cpu={a} gpu={b}");
    }

    for _ in 0..4 {
        let cpu_tok = cpu.decode_one().unwrap();
        let gpu_tok = gpu.decode_one().unwrap();
        assert_eq!(cpu_tok, gpu_tok);
        assert_eq!(gpu.cached_token_count(), cpu.cached_token_count());
        for (a, b) in cpu.logits().unwrap().iter().zip(gpu.logits().unwrap()) {
            assert!((a - b).abs() < 1e-5, "decode mismatch: cpu={a} gpu={b}");
        }
    }

    let before_logits = gpu.logits().unwrap().to_vec();
    let before_cached = gpu.cached_token_count();
    assert!(gpu.prefill(&[99]).is_err());
    assert_eq!(gpu.cached_token_count(), before_cached);
    assert_eq!(gpu.logits().unwrap(), before_logits);

    gpu.close();
    assert_eq!(gpu.cached_token_count(), 0);
    assert!(gpu.logits().is_err());
}

#[test]
fn prefill_decode_matches_full_sequence() {
    let mut incremental = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    incremental.prefill(&[1, 3]).unwrap();
    let predicted = incremental.decode_one().unwrap();
    assert!(predicted < 8);
    assert_eq!(incremental.token_count(), 3);
    let mut complete = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    complete.prefill(&[1, 3, predicted]).unwrap();
    let a = incremental.logits().unwrap();
    let b = complete.logits().unwrap();
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 2e-6);
    }
}

#[test]
fn cache_is_reset_by_prefill_and_tracks_each_successful_decode() {
    let mut session = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    assert_eq!(session.cached_token_count(), 0);
    session.prefill(&[1, 3]).unwrap();
    let mut tokens = vec![1, 3];
    for _ in 0..6 {
        tokens.push(session.decode_one().unwrap());
        let mut full = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
        full.prefill(&tokens).unwrap();
        assert_eq!(session.logits().unwrap(), full.logits().unwrap());
        assert_eq!(session.cached_token_count(), tokens.len());
    }
    assert!(session.prefill(&[99]).is_err());
    assert_eq!(session.cached_token_count(), tokens.len());
    session.prefill(&[7]).unwrap();
    assert_eq!(session.cached_token_count(), 1);
    session.close();
    assert_eq!(session.cached_token_count(), 0);
}

#[test]
fn invalid_requests_preserve_existing_state() {
    let mut session = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    assert!(session.decode_one().is_err());
    assert!(session.prefill(&[]).is_err());
    session.prefill(&[1, 3]).unwrap();
    let before = session.logits().unwrap().to_vec();
    assert!(session.prefill(&[99]).is_err());
    assert_eq!(session.logits().unwrap(), before);
    assert_eq!(session.token_count(), 2);
    assert!(session.prefill(&[1; 33]).is_err());
    assert_eq!(session.token_count(), 2);
    session.close();
    assert!(session.logits().is_err());
    assert!(session.prefill(&[1]).is_err());
}

#[test]
fn repeatable_and_isolated_sessions() {
    let mut a = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    let mut b = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    a.prefill(&[1, 3, 2]).unwrap();
    b.prefill(&[1, 3, 2]).unwrap();
    assert_eq!(a.logits().unwrap(), b.logits().unwrap());
    a.decode_one().unwrap();
    assert_eq!(b.token_count(), 3);
}

#[test]
fn decode_at_context_limit_preserves_state_and_close_is_idempotent() {
    let mut session = InferenceSession::load(&model(), BackendRequest::Cpu).unwrap();
    session.prefill(&[1; 32]).unwrap();
    let logits = session.logits().unwrap().to_vec();
    assert!(session.decode_one().is_err());
    assert_eq!(session.token_count(), 32);
    assert_eq!(session.logits().unwrap(), logits);
    session.close();
    session.close();
    assert_eq!(session.token_count(), 0);
    assert!(session.decode_one().is_err());
}
