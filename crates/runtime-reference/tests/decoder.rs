use runtime_model::{ModelConfig, Weights};
use runtime_reference::ReferenceDecoder;
use std::{fs, path::PathBuf};
fn decoder() -> ReferenceDecoder {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/oracle_decoder");
    let config = ModelConfig::from_json(&fs::read(path.join("config.json")).unwrap()).unwrap();
    let weights = Weights::from_safetensors(&path.join("model.safetensors"), &config).unwrap();
    ReferenceDecoder::new(config, weights).unwrap()
}
#[test]
fn matches_independent_fp64_oracle() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/oracle_decoder/oracle.json");
    let oracle: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let d = decoder();
    for case in oracle["cases"].as_array().unwrap() {
        let t: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
        let p: Vec<usize> = serde_json::from_value(case["positions"].clone()).unwrap();
        let expected: Vec<Vec<f64>> = serde_json::from_value(case["logits"].clone()).unwrap();
        let actual = d.forward(&t, &p).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.len(), b.len());
            for (&x, &y) in a.iter().zip(b) {
                assert!(
                    x.is_finite() && (f64::from(x) - y).abs() <= 2e-6 + 2e-5 * y.abs(),
                    "{x} != {y}"
                );
            }
        }
    }
}
#[test]
fn causal_and_repeated_tokens() {
    let d = decoder();
    assert_eq!(
        d.forward(&[1, 1], &[0, 1]).unwrap(),
        d.forward(&[1, 1, 7], &[0, 1, 2]).unwrap()[..2]
    );
}
#[test]
fn rejects_invalid_inputs() {
    let d = decoder();
    for (t, p) in [
        (vec![], vec![]),
        (vec![1], vec![]),
        (vec![8], vec![0]),
        (vec![1], vec![32]),
        (vec![1, 2], vec![1, 0]),
        (vec![1, 2], vec![0, 0]),
        (vec![1; 33], (0..33).collect()),
    ] {
        assert!(d.forward(&t, &p).is_err());
    }
}

#[test]
fn cached_chunks_match_full_forward_with_nonzero_positions_and_isolated_state() {
    let d = decoder();
    let tokens = [1, 1, 7, 3, 0, 6];
    let positions = [3, 4, 5, 6, 7, 8];
    let expected = d.forward(&tokens, &positions).unwrap();
    for split in 1..tokens.len() {
        let mut cache = d.new_kv_cache();
        let mut actual = d
            .forward_with_kv_cache(&tokens[..split], &positions[..split], &mut cache)
            .unwrap();
        actual.extend(
            d.forward_with_kv_cache(&tokens[split..], &positions[split..], &mut cache)
                .unwrap(),
        );
        assert_eq!(actual, expected);
        assert_eq!(cache.len(), tokens.len());
    }
    let mut cache = d.new_kv_cache();
    let first = d.forward_with_kv_cache(&[1], &[0], &mut cache).unwrap();
    for (tokens, positions) in [
        (vec![8], vec![1]),
        (vec![1], vec![2]),
        (vec![1; 32], (1..33).collect()),
    ] {
        assert!(d
            .forward_with_kv_cache(&tokens, &positions, &mut cache)
            .is_err());
        assert_eq!(cache.len(), 1);
    }
    assert!(decoder()
        .forward_with_kv_cache(&[1], &[1], &mut cache)
        .is_err());
    let second = d.forward_with_kv_cache(&[3], &[1], &mut cache).unwrap();
    assert_eq!(
        [first, second].concat(),
        d.forward(&[1, 3], &[0, 1]).unwrap()
    );
    let mut full = d.new_kv_cache();
    d.forward_with_kv_cache(&[1; 32], &(0..32).collect::<Vec<_>>(), &mut full)
        .unwrap();
    assert!(d.forward_with_kv_cache(&[1], &[32], &mut full).is_err());
    assert_eq!(full.len(), 32);
}
