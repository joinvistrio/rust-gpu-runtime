use runtime_model::{ModelConfig, WeightTensor, Weights};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/oracle_decoder")
}
fn config() -> ModelConfig {
    ModelConfig::from_json(&fs::read(fixture().join("config.json")).unwrap()).unwrap()
}
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Artifact(PathBuf);
impl Artifact {
    fn new(bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!(
            "runtime-model-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("model.safetensors"), bytes).unwrap();
        fs::write(
            path.join("model.sha256"),
            format!("{:x}\n", Sha256::digest(bytes)),
        )
        .unwrap();
        Self(path)
    }
    fn load(&self) -> Result<Weights, runtime_model::ModelLoadError> {
        Weights::from_safetensors(&self.0.join("model.safetensors"), &config())
    }
}
impl Drop for Artifact {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn parts() -> (Value, Vec<u8>) {
    let bytes = fs::read(fixture().join("model.safetensors")).unwrap();
    let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    (
        serde_json::from_slice(&bytes[8..8 + length]).unwrap(),
        bytes[8 + length..].to_vec(),
    )
}
fn encode(header: &Value, payload: &[u8]) -> Vec<u8> {
    raw_encode(&serde_json::to_vec(header).unwrap(), payload)
}
fn raw_encode(header: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    bytes
}

#[test]
fn loads_oracle_and_never_executes_extra_files() {
    let bytes = fs::read(fixture().join("model.safetensors")).unwrap();
    let artifact = Artifact::new(&bytes);
    fs::write(
        artifact.0.join("model.py"),
        "raise Exception('must never execute')",
    )
    .unwrap();
    let weights = artifact.load().unwrap();
    let tensor = weights.get("token_embedding.weight").unwrap();
    assert_eq!(tensor.shape, [8, 8]);
    assert_eq!(tensor.data.len(), 64);
    assert!(weights.get("absent").is_none());
    assert_eq!(weights.get("final_norm.weight").unwrap().data[0], 1.0);
}

#[test]
fn rejects_invalid_configs() {
    let original: Value =
        serde_json::from_slice(&fs::read(fixture().join("config.json")).unwrap()).unwrap();
    for (key, value) in [
        ("schema_version", json!(2)),
        ("architecture", json!("other")),
        ("hidden_size", json!(0)),
        ("num_heads", json!(3)),
        ("hidden_size", json!(6)),
        ("num_layers", json!(100000)),
        ("rms_norm_eps", json!(0)),
        ("rope_theta", json!(-1)),
        ("tokenizer", json!("code")),
        ("hidden_size", json!(4097)),
        ("vocab_size", json!(65536)),
    ] {
        let mut c = original.clone();
        c[key] = value;
        assert!(
            ModelConfig::from_json(&serde_json::to_vec(&c).unwrap()).is_err(),
            "{key}: {c}"
        );
    }
    for raw in [
        b"{".as_slice(),
        b"{}",
        b"{\"schema_version\":1,\"schema_version\":1}",
    ] {
        assert!(ModelConfig::from_json(raw).is_err());
    }
}

#[test]
fn rejects_wrong_tensor_contracts() {
    let (header, payload) = parts();
    for kind in ["missing", "extra", "shape", "dtype", "field", "overflow"] {
        let mut h = header.clone();
        match kind {
            "missing" => {
                h.as_object_mut().unwrap().remove("final_norm.weight");
            }
            "extra" => {
                h["extra"] = h["final_norm.weight"].clone();
            }
            "shape" => h["final_norm.weight"]["shape"] = json!([4, 2]),
            "dtype" => h["final_norm.weight"]["dtype"] = json!("F16"),
            "field" => h["final_norm.weight"]["execute"] = json!(true),
            "overflow" => h["final_norm.weight"]["shape"] = json!([u64::MAX, u64::MAX]),
            _ => unreachable!(),
        }
        assert!(
            Artifact::new(&encode(&h, &payload)).load().is_err(),
            "{kind}"
        );
    }
}

#[test]
fn rejects_offsets_nonfinite_and_trailing_data() {
    let (header, payload) = parts();
    for offsets in [[0, 32], [1, 33], [0, u64::MAX], [33, 1]] {
        let mut h = header.clone();
        h["final_norm.weight"]["data_offsets"] = json!(offsets);
        // An offset mutation must actually differ from the fixture.
        if h != header {
            assert!(Artifact::new(&encode(&h, &payload)).load().is_err());
        }
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut p = payload.clone();
        p[..4].copy_from_slice(&value.to_le_bytes());
        assert!(Artifact::new(&encode(&header, &p)).load().is_err());
    }
    let mut p = payload.clone();
    p.push(0);
    assert!(Artifact::new(&encode(&header, &p)).load().is_err());
    assert!(
        Artifact::new(&encode(&header, &payload[..payload.len() - 1]))
            .load()
            .is_err()
    );
}

#[test]
fn rejects_duplicate_keys_and_malformed_headers() {
    let (header, payload) = parts();
    let text = serde_json::to_string(&header).unwrap();
    let entry = format!("\"final_norm.weight\":{},", header["final_norm.weight"]);
    let duplicate = format!("{{{entry}{}", &text[1..]);
    let nested = text.replacen(
        "\"dtype\":\"F32\"",
        "\"dtype\":\"F32\",\"dtype\":\"F32\"",
        1,
    );
    for raw in [
        duplicate.as_bytes(),
        nested.as_bytes(),
        b"{} trailing",
        b"[]",
        b"{",
        b"",
    ] {
        assert!(Artifact::new(&raw_encode(raw, &payload)).load().is_err());
    }
    for raw in [
        vec![0; 7],
        u64::MAX.to_le_bytes().to_vec(),
        (16_u64 * 1024 * 1024 + 1).to_le_bytes().to_vec(),
        100_u64.to_le_bytes().to_vec(),
    ] {
        assert!(Artifact::new(&raw).load().is_err());
    }
}

#[test]
fn checksum_is_mandatory_and_checked() {
    let bytes = fs::read(fixture().join("model.safetensors")).unwrap();
    let artifact = Artifact::new(&bytes);
    for hash in ["0".repeat(64), "invalid".into(), "f".repeat(5000)] {
        fs::write(artifact.0.join("model.sha256"), hash).unwrap();
        assert!(artifact.load().is_err());
    }
    fs::remove_file(artifact.0.join("model.sha256")).unwrap();
    assert!(artifact.load().is_err());
}

#[test]
fn rejects_overlapping_ranges_before_decoding_tensor_values() {
    let (mut header, mut payload) = parts();
    // All 8x8 projections reference one shared region. Its NaNs must not be
    // decoded: the complete range table must fail validation first.
    for entry in header.as_object_mut().unwrap().values_mut() {
        if entry["shape"] == json!([8, 8]) {
            entry["data_offsets"] = json!([0, 256]);
        }
    }
    payload[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let err = Artifact::new(&encode(&header, &payload))
        .load()
        .unwrap_err();
    assert_eq!(err.to_string(), "invalid tensor ranges: gap or overlap");
}

#[test]
fn from_tensors_validates_public_input_and_mutated_config() {
    let (header, payload) = parts();
    let mut tensors = BTreeMap::new();
    for (name, entry) in header.as_object().unwrap() {
        let start = entry["data_offsets"][0].as_u64().unwrap() as usize;
        let end = entry["data_offsets"][1].as_u64().unwrap() as usize;
        tensors.insert(
            name.clone(),
            WeightTensor {
                shape: serde_json::from_value(entry["shape"].clone()).unwrap(),
                data: payload[start..end]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
            },
        );
    }
    assert!(Weights::from_tensors(tensors.clone(), &config()).is_ok());
    let mut invalid = tensors.clone();
    invalid.get_mut("final_norm.weight").unwrap().data.pop();
    assert!(Weights::from_tensors(invalid, &config()).is_err());
    let mut invalid = tensors.clone();
    invalid.get_mut("final_norm.weight").unwrap().data[0] = f32::NAN;
    assert!(Weights::from_tensors(invalid, &config()).is_err());
    let mut c = config();
    c.num_heads = 0;
    assert!(Weights::from_tensors(tensors, &c).is_err());
}
