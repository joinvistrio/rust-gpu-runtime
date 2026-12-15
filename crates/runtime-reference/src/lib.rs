// SPDX-License-Identifier: GPL-2.0-only
//! Simple CPU reference, using FP64 accumulation and F32 model storage/output.
use runtime_model::{ModelConfig, WeightTensor, Weights};
use std::{fmt, sync::Arc};
#[derive(Debug)]
pub struct ReferenceError(pub String);
impl fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ReferenceError {}
pub struct ReferenceDecoder {
    config: ModelConfig,
    weights: Weights,
    identity: Arc<()>,
}
/// Private per-layer rotated keys and values, bound to one decoder instance.
/// Existing entries are read-only until all newly evaluated logits are finite.
pub struct KvCache {
    identity: Arc<()>,
    layers: Vec<LayerCache>,
    positions: Vec<usize>,
}
#[derive(Default)]
struct LayerCache {
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
}
impl KvCache {
    pub fn len(&self) -> usize {
        self.positions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}
fn linear(x: &[f64], w: &WeightTensor) -> Vec<f64> {
    w.data
        .chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(&a, &b)| f64::from(a) * b).sum())
        .collect()
}
fn norm(x: &[f64], w: &WeightTensor, eps: f64) -> Vec<f64> {
    let scale = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter()
        .zip(&w.data)
        .map(|(&a, &b)| a / scale * f64::from(b))
        .collect()
}
fn rope(x: &mut [f64], heads: usize, position: usize, theta: f64) {
    let dim = x.len() / heads;
    for head in x.chunks_exact_mut(dim) {
        for j in (0..dim).step_by(2) {
            let angle = position as f64 * theta.powf(-(j as f64) / dim as f64);
            let (sin, cos) = angle.sin_cos();
            let a = head[j];
            let b = head[j + 1];
            head[j] = a * cos - b * sin;
            head[j + 1] = a * sin + b * cos;
        }
    }
}
impl ReferenceDecoder {
    pub fn new(config: ModelConfig, weights: Weights) -> Result<Self, ReferenceError> {
        config
            .validate()
            .map_err(|e| ReferenceError(e.to_string()))?;
        for (name, shape) in config.tensor_shapes() {
            let w = weights
                .get(&name)
                .ok_or_else(|| ReferenceError("missing tensor".into()))?;
            if w.shape != shape
                || w.data.len() != shape.iter().product::<usize>()
                || w.data.iter().any(|v| !v.is_finite())
            {
                return Err(ReferenceError("invalid weights".into()));
            }
        }
        Ok(Self {
            config,
            weights,
            identity: Arc::new(()),
        })
    }
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn w(&self, n: &str) -> &WeightTensor {
        self.weights.get(n).expect("validated immutable weights")
    }
    pub fn forward(
        &self,
        tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<Vec<f32>>, ReferenceError> {
        self.evaluate(tokens, positions, None)
    }
    pub fn new_kv_cache(&self) -> KvCache {
        KvCache {
            identity: self.identity.clone(),
            layers: (0..self.config.num_layers)
                .map(|_| LayerCache::default())
                .collect(),
            positions: Vec::new(),
        }
    }
    /// Evaluates only the appended tokens; positions must continue the cache.
    /// Errors leave all cached positions/keys/values unchanged.
    pub fn forward_with_kv_cache(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>, ReferenceError> {
        if !Arc::ptr_eq(&self.identity, &cache.identity) {
            return Err(ReferenceError("cache belongs to another decoder".into()));
        }
        if cache
            .positions
            .last()
            .is_some_and(|&last| positions.first() != Some(&(last + 1)))
        {
            return Err(ReferenceError("cache positions must be contiguous".into()));
        }
        self.evaluate(tokens, positions, Some(cache))
    }
    fn evaluate(
        &self,
        tokens: &[u32],
        positions: &[usize],
        mut cache: Option<&mut KvCache>,
    ) -> Result<Vec<Vec<f32>>, ReferenceError> {
        let c = &self.config;
        let n = tokens.len();
        let prefix = cache.as_ref().map_or(0, |cache| cache.len());
        let h = c.hidden_size;
        let dim = h / c.num_heads;
        if n == 0
            || n > c.max_sequence_length.saturating_sub(prefix)
            || n != positions.len()
            || tokens.iter().any(|&t| t as usize >= c.vocab_size)
            || positions.iter().any(|&p| p >= c.max_sequence_length)
            || positions.windows(2).any(|p| p[1] != p[0] + 1)
        {
            return Err(ReferenceError("invalid tokens or positions".into()));
        }
        let embedding = self.w("token_embedding.weight");
        let mut x: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&t| {
                embedding.data[t as usize * h..(t as usize + 1) * h]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect()
            })
            .collect();
        let mut staged = Vec::new();
        for l in 0..c.num_layers {
            let weight = |name: &str| self.w(&format!("layers.{l}.{name}.weight"));
            let normalized: Vec<_> = x
                .iter()
                .map(|row| norm(row, weight("attention_norm"), c.rms_norm_eps))
                .collect();
            let mut q: Vec<_> = normalized
                .iter()
                .map(|row| linear(row, weight("q_proj")))
                .collect();
            let mut k: Vec<_> = normalized
                .iter()
                .map(|row| linear(row, weight("k_proj")))
                .collect();
            let v: Vec<_> = normalized
                .iter()
                .map(|row| linear(row, weight("v_proj")))
                .collect();
            for t in 0..n {
                rope(&mut q[t], c.num_heads, positions[t], c.rope_theta);
                rope(&mut k[t], c.num_heads, positions[t], c.rope_theta);
            }
            let old = cache.as_ref().map(|cache| &cache.layers[l]);
            let key_at = |s: usize| -> &[f64] {
                if s < prefix {
                    &old.expect("nonempty prefix").keys[s]
                } else {
                    &k[s - prefix]
                }
            };
            let value_at = |s: usize| -> &[f64] {
                if s < prefix {
                    &old.expect("nonempty prefix").values[s]
                } else {
                    &v[s - prefix]
                }
            };
            for t in 0..n {
                let mut attention = vec![0.0; h];
                for head in 0..c.num_heads {
                    let start = head * dim;
                    let end = start + dim;
                    let mut scores: Vec<f64> = (0..=prefix + t)
                        .map(|s| {
                            q[t][start..end]
                                .iter()
                                .zip(&key_at(s)[start..end])
                                .map(|(a, b)| a * b)
                                .sum::<f64>()
                                / (dim as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    for s in &mut scores {
                        *s = (*s - max).exp();
                    }
                    let sum = scores.iter().sum::<f64>();
                    for (s, score) in scores.iter().enumerate() {
                        for (value, cached) in attention[start..end]
                            .iter_mut()
                            .zip(&value_at(s)[start..end])
                        {
                            *value += score / sum * cached;
                        }
                    }
                }
                let projected = linear(&attention, weight("o_proj"));
                for j in 0..h {
                    x[t][j] += projected[j];
                }
                let normalized = norm(&x[t], weight("ffn_norm"), c.rms_norm_eps);
                let gate = linear(&normalized, weight("gate_proj"));
                let up = linear(&normalized, weight("up_proj"));
                let activation: Vec<_> = gate
                    .iter()
                    .zip(up)
                    .map(|(&g, u)| {
                        let sigmoid = if g >= 0.0 {
                            1.0 / (1.0 + (-g).exp())
                        } else {
                            let e = g.exp();
                            e / (1.0 + e)
                        };
                        g * sigmoid * u
                    })
                    .collect();
                let down = linear(&activation, weight("down_proj"));
                for j in 0..h {
                    x[t][j] += down[j];
                }
            }
            if cache.is_some() {
                staged.push(LayerCache { keys: k, values: v });
            }
        }
        let out: Vec<Vec<f32>> = x
            .iter()
            .map(|row| {
                linear(
                    &norm(row, self.w("final_norm.weight"), c.rms_norm_eps),
                    self.w("lm_head.weight"),
                )
                .into_iter()
                .map(|v| v as f32)
                .collect()
            })
            .collect();
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(ReferenceError("nonfinite output".into()));
        }
        if let Some(cache) = cache.as_mut() {
            for (layer, new) in cache.layers.iter_mut().zip(staged) {
                layer.keys.extend(new.keys);
                layer.values.extend(new.values);
            }
            cache.positions.extend_from_slice(positions);
        }
        Ok(out)
    }
}
