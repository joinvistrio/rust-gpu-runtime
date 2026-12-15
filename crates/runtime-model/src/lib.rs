//! Validated tiny decoder artifacts. SPDX-License-Identifier: GPL-2.0-only
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt, fs, path::Path};

#[derive(Debug)]
pub struct ModelLoadError(pub String);
impl fmt::Display for ModelLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ModelLoadError {}
fn error(s: impl ToString) -> ModelLoadError {
    ModelLoadError(s.to_string())
}

// Parse maps without serde_json::Value's usual duplicate-key replacement.
struct Unique(Value);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("unique JSON values")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Unique, M::Error> {
                let mut out = serde_json::Map::new();
                while let Some((k, v)) = m.next_entry::<String, Unique>()? {
                    if out.insert(k, v.0).is_some() {
                        return Err(de::Error::custom("duplicate key"));
                    }
                }
                Ok(Unique(Value::Object(out)))
            }
            fn visit_seq<S: SeqAccess<'de>>(self, mut s: S) -> Result<Unique, S::Error> {
                let mut v = Vec::new();
                while let Some(x) = s.next_element::<Unique>()? {
                    v.push(x.0);
                }
                Ok(Unique(Value::Array(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(Value::String(v.into())))
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(Value::Bool(v)))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(Value::from(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(Value::from(v)))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(Value::from(v)))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
        }
        d.deserialize_any(V)
    }
}
fn json(bytes: &[u8]) -> Result<Value, ModelLoadError> {
    serde_json::from_slice::<Unique>(bytes)
        .map(|v| v.0)
        .map_err(error)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub schema_version: u32,
    pub architecture: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub max_sequence_length: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
}
impl ModelConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self, ModelLoadError> {
        if bytes.len() > 65536 {
            return Err(error("config too large"));
        }
        let c: Self = serde_json::from_value(json(bytes)?).map_err(error)?;
        c.validate()?;
        Ok(c)
    }
    pub fn validate(&self) -> Result<(), ModelLoadError> {
        if self.schema_version != 1
            || self.architecture != "tiny_decoder"
            || self.vocab_size == 0
            || self.vocab_size > 32768
            || self.hidden_size == 0
            || self.hidden_size > 4096
            || self.intermediate_size == 0
            || self.intermediate_size > 16384
            || self.num_layers == 0
            || self.num_layers > 64
            || self.num_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_heads)
            || !(self.hidden_size / self.num_heads).is_multiple_of(2)
            || self.max_sequence_length == 0
            || self.max_sequence_length > 4096
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(error("unsupported model configuration"));
        }
        Ok(())
    }
    pub fn tensor_shapes(&self) -> BTreeMap<String, Vec<usize>> {
        let h = self.hidden_size;
        let i = self.intermediate_size;
        let mut s = BTreeMap::from([
            ("token_embedding.weight".into(), vec![self.vocab_size, h]),
            ("final_norm.weight".into(), vec![h]),
            ("lm_head.weight".into(), vec![self.vocab_size, h]),
        ]);
        for l in 0..self.num_layers {
            for n in ["attention_norm", "ffn_norm"] {
                s.insert(format!("layers.{l}.{n}.weight"), vec![h]);
            }
            for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                s.insert(format!("layers.{l}.{n}.weight"), vec![h, h]);
            }
            for n in ["gate_proj", "up_proj"] {
                s.insert(format!("layers.{l}.{n}.weight"), vec![i, h]);
            }
            s.insert(format!("layers.{l}.down_proj.weight"), vec![h, i]);
        }
        s
    }
}
#[derive(Clone, Debug)]
pub struct WeightTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
#[derive(Debug)]
pub struct Weights(BTreeMap<String, WeightTensor>);
impl Weights {
    pub fn get(&self, name: &str) -> Option<&WeightTensor> {
        self.0.get(name)
    }
    pub fn from_tensors(
        t: BTreeMap<String, WeightTensor>,
        c: &ModelConfig,
    ) -> Result<Self, ModelLoadError> {
        c.validate()?;
        let shapes = c.tensor_shapes();
        if t.len() != shapes.len() {
            return Err(error("tensor count mismatch"));
        }
        for (name, shape) in shapes {
            let x = t.get(&name).ok_or_else(|| error("missing tensor"))?;
            let size = shape
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))
                .ok_or_else(|| error("shape overflow"))?;
            if x.shape != shape || x.data.len() != size || x.data.iter().any(|v| !v.is_finite()) {
                return Err(error("invalid tensor"));
            }
        }
        Ok(Self(t))
    }
    pub fn from_safetensors(path: &Path, c: &ModelConfig) -> Result<Self, ModelLoadError> {
        c.validate()?;
        let mut file = fs::File::open(path).map_err(error)?;
        let size = file.metadata().map_err(error)?.len();
        if !(8..=512 * 1024 * 1024).contains(&size) {
            return Err(error("artifact size limit"));
        }
        use std::io::Read;
        let mut bytes = Vec::new();
        file.by_ref()
            .take(512 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(error)?;
        if bytes.len() as u64 != size {
            return Err(error("artifact changed during read"));
        }
        let checksum = fs::File::open(path.with_extension("sha256")).map_err(error)?;
        let mut hash = String::new();
        checksum
            .take(4097)
            .read_to_string(&mut hash)
            .map_err(error)?;
        let hash = hash.trim();
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || !hash.eq_ignore_ascii_case(&format!("{:x}", Sha256::digest(&bytes)))
        {
            return Err(error("checksum mismatch"));
        }
        let len =
            usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).map_err(error)?;
        if len > 16 * 1024 * 1024 || len > bytes.len() - 8 {
            return Err(error("invalid header length"));
        }
        let header = json(&bytes[8..8 + len])?;
        let header = header
            .as_object()
            .ok_or_else(|| error("header must be object"))?;
        let shapes = c.tensor_shapes();
        if header.len() != shapes.len() {
            return Err(error("unexpected tensor count"));
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Entry {
            dtype: String,
            shape: Vec<usize>,
            data_offsets: [usize; 2],
        }
        let payload = &bytes[8 + len..];
        let mut ranges = Vec::new();
        let mut entries = Vec::new();
        for (name, shape) in shapes {
            let e: Entry = serde_json::from_value(
                header
                    .get(&name)
                    .ok_or_else(|| error("missing tensor"))?
                    .clone(),
            )
            .map_err(error)?;
            let count = shape
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| error("byte overflow"))?;
            let [start, end] = e.data_offsets;
            if e.dtype != "F32"
                || e.shape != shape
                || start % 4 != 0
                || end.checked_sub(start) != Some(count)
                || end > payload.len()
            {
                return Err(error("invalid tensor metadata"));
            }
            entries.push((name, shape, start, end));
            ranges.push((start, end));
        }
        ranges.sort_unstable();
        let mut offset = 0;
        for (start, end) in ranges {
            if start != offset {
                return Err(error("invalid tensor ranges: gap or overlap"));
            }
            offset = end;
        }
        if offset != payload.len() {
            return Err(error("trailing data"));
        }
        // Materialize only after every range is valid and payload coverage is
        // exact. Malformed overlapping views cannot amplify tensor allocations.
        let mut tensors = BTreeMap::new();
        for (name, shape, start, end) in entries {
            let data = payload[start..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            tensors.insert(name, WeightTensor { shape, data });
        }
        Self::from_tensors(tensors, c)
    }
}
