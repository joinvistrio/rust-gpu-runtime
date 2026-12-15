//! Deterministic single-request CPU and optional NVIDIA CUDA (`ggml-cuda`) inference.
#[cfg(feature = "ggml-cuda-exec")]
use backend_nvidia::{
    CudaDecoderConfig, CudaDecoderExecutor, CudaDecoderKvCache, CudaDecoderLayerWeights,
    CudaDecoderWeights,
};
use runtime_model::{ModelConfig, Weights};
use runtime_reference::{KvCache, ReferenceDecoder};
use std::{fmt, fs, io::Read, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendRequest {
    Cpu,
    Nvidia { ordinal: u32 },
}
#[derive(Debug)]
pub enum SessionError {
    UnsupportedBackend(String),
    Model(String),
    InvalidInput(String),
    Closed,
    NotPrefilled,
    Execution(String),
}
impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for SessionError {}

enum DecoderEngine {
    Cpu(ReferenceDecoder),
    #[cfg(feature = "ggml-cuda-exec")]
    Nvidia(CudaDecoderExecutor),
}

enum CacheEngine {
    Cpu(KvCache),
    #[cfg(feature = "ggml-cuda-exec")]
    Nvidia(CudaDecoderKvCache),
}

impl CacheEngine {
    fn len(&self) -> usize {
        match self {
            Self::Cpu(cache) => cache.len(),
            #[cfg(feature = "ggml-cuda-exec")]
            Self::Nvidia(cache) => cache.len(),
        }
    }
}

impl DecoderEngine {
    fn new_kv_cache(&self) -> Result<CacheEngine, SessionError> {
        match self {
            Self::Cpu(decoder) => Ok(CacheEngine::Cpu(decoder.new_kv_cache())),
            #[cfg(feature = "ggml-cuda-exec")]
            Self::Nvidia(decoder) => decoder
                .new_kv_cache()
                .map(CacheEngine::Nvidia)
                .map_err(|e| SessionError::Execution(e.to_string())),
        }
    }

    fn forward_with_kv_cache(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut CacheEngine,
    ) -> Result<Vec<Vec<f32>>, SessionError> {
        match (self, cache) {
            (Self::Cpu(decoder), CacheEngine::Cpu(kv)) => decoder
                .forward_with_kv_cache(tokens, positions, kv)
                .map_err(|e| SessionError::Execution(e.to_string())),
            #[cfg(feature = "ggml-cuda-exec")]
            (Self::Nvidia(decoder), CacheEngine::Nvidia(kv)) => decoder
                .forward_with_kv_cache(tokens, positions, kv)
                .map_err(|e| SessionError::Execution(e.to_string())),
            #[cfg(feature = "ggml-cuda-exec")]
            _ => Err(SessionError::Execution("mismatched backend cache".into())),
        }
    }
}

#[cfg(feature = "ggml-cuda-exec")]
fn build_cuda_decoder(
    ordinal: u32,
    config: &ModelConfig,
    weights: &Weights,
) -> Result<CudaDecoderExecutor, SessionError> {
    let tensor = |name: &str| -> Result<&[f32], SessionError> {
        weights
            .get(name)
            .map(|t| t.data.as_slice())
            .ok_or_else(|| SessionError::Model(format!("missing tensor {name}")))
    };
    let mut layers = Vec::with_capacity(config.num_layers);
    for l in 0..config.num_layers {
        layers.push(CudaDecoderLayerWeights {
            attn_norm: tensor(&format!("layers.{l}.attention_norm.weight"))?,
            q_proj: tensor(&format!("layers.{l}.q_proj.weight"))?,
            k_proj: tensor(&format!("layers.{l}.k_proj.weight"))?,
            v_proj: tensor(&format!("layers.{l}.v_proj.weight"))?,
            o_proj: tensor(&format!("layers.{l}.o_proj.weight"))?,
            ffn_norm: tensor(&format!("layers.{l}.ffn_norm.weight"))?,
            gate_proj: tensor(&format!("layers.{l}.gate_proj.weight"))?,
            up_proj: tensor(&format!("layers.{l}.up_proj.weight"))?,
            down_proj: tensor(&format!("layers.{l}.down_proj.weight"))?,
        });
    }
    let cuda_config = CudaDecoderConfig {
        vocab_size: config.vocab_size,
        hidden_size: config.hidden_size,
        intermediate_size: config.intermediate_size,
        num_layers: config.num_layers,
        num_heads: config.num_heads,
        max_sequence_length: config.max_sequence_length,
        rms_norm_eps: config.rms_norm_eps,
        rope_theta: config.rope_theta,
    };
    let cuda_weights = CudaDecoderWeights {
        token_embedding: tensor("token_embedding.weight")?,
        final_norm: tensor("final_norm.weight")?,
        lm_head: tensor("lm_head.weight")?,
        layers,
    };
    CudaDecoderExecutor::new(ordinal, cuda_config, &cuda_weights)
        .map_err(|e| SessionError::Execution(e.to_string()))
}

pub struct InferenceSession {
    backend: BackendRequest,
    decoder: Option<DecoderEngine>,
    cache: Option<CacheEngine>,
    tokens: Vec<u32>,
    last_logits: Option<Vec<f32>>,
    max_sequence_length: usize,
    vocab_size: usize,
}
impl InferenceSession {
    pub const fn nvidia_available() -> bool {
        #[cfg(feature = "ggml-cuda-exec")]
        {
            CudaDecoderExecutor::available()
        }
        #[cfg(not(feature = "ggml-cuda-exec"))]
        {
            false
        }
    }

    pub fn load(path: &Path, backend: BackendRequest) -> Result<Self, SessionError> {
        if let BackendRequest::Nvidia { ordinal } = backend {
            if !Self::nvidia_available() {
                return Err(SessionError::UnsupportedBackend(format!(
                    "NVIDIA device {ordinal} requires --features ggml-cuda-exec and GGML_CUDA_EXEC_DIR"
                )));
            }
        }
        let file = fs::File::open(path.join("config.json"))
            .map_err(|e| SessionError::Model(e.to_string()))?;
        let mut raw = Vec::new();
        file.take(65537)
            .read_to_end(&mut raw)
            .map_err(|e| SessionError::Model(e.to_string()))?;
        if raw.len() > 65536 {
            return Err(SessionError::Model(
                "configuration exceeds 65536 bytes".into(),
            ));
        }
        let config =
            ModelConfig::from_json(&raw).map_err(|e| SessionError::Model(e.to_string()))?;
        let weights = Weights::from_safetensors(&path.join("model.safetensors"), &config)
            .map_err(|e| SessionError::Model(e.to_string()))?;
        let max_sequence_length = config.max_sequence_length;
        let vocab_size = config.vocab_size;
        let decoder = match backend {
            BackendRequest::Cpu => DecoderEngine::Cpu(
                ReferenceDecoder::new(config, weights)
                    .map_err(|e| SessionError::Model(e.to_string()))?,
            ),
            BackendRequest::Nvidia { ordinal } => {
                #[cfg(feature = "ggml-cuda-exec")]
                {
                    DecoderEngine::Nvidia(build_cuda_decoder(ordinal, &config, &weights)?)
                }
                #[cfg(not(feature = "ggml-cuda-exec"))]
                {
                    return Err(SessionError::UnsupportedBackend(format!(
                        "NVIDIA device {ordinal} has no compiled CUDA execution adapter"
                    )));
                }
            }
        };
        let cache = decoder.new_kv_cache()?;
        Ok(Self {
            backend,
            cache: Some(cache),
            decoder: Some(decoder),
            tokens: Vec::new(),
            last_logits: None,
            max_sequence_length,
            vocab_size,
        })
    }

    pub fn backend_request(&self) -> BackendRequest {
        self.backend
    }

    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            BackendRequest::Cpu => "cpu",
            BackendRequest::Nvidia { .. } => "nvidia",
        }
    }

    pub fn device_label(&self) -> String {
        match self.backend {
            BackendRequest::Cpu => "cpu".into(),
            BackendRequest::Nvidia { ordinal } => format!("cuda:{ordinal}"),
        }
    }

    pub fn execution_mode(&self) -> &'static str {
        match self.backend {
            BackendRequest::Cpu => "cpu-kv-cache",
            BackendRequest::Nvidia { .. } => "ggml-cuda-kv-cache",
        }
    }

    fn evaluate(&self, tokens: &[u32], cache: &mut CacheEngine) -> Result<Vec<f32>, SessionError> {
        let decoder = self.decoder.as_ref().ok_or(SessionError::Closed)?;
        if tokens.is_empty() || tokens.len() > self.max_sequence_length.saturating_sub(cache.len())
        {
            return Err(SessionError::InvalidInput("invalid sequence length".into()));
        }
        if tokens.iter().any(|&t| t as usize >= self.vocab_size) {
            return Err(SessionError::InvalidInput(
                "token outside vocabulary".into(),
            ));
        }
        let positions: Vec<usize> = (cache.len()..cache.len() + tokens.len()).collect();
        let output = decoder.forward_with_kv_cache(tokens, &positions, cache)?;
        let last = output
            .last()
            .ok_or_else(|| SessionError::Execution("missing logits".into()))?;
        if last.len() != self.vocab_size || last.iter().any(|x| !x.is_finite()) {
            return Err(SessionError::Execution("invalid output logits".into()));
        }
        Ok(last.clone())
    }
    /// Validate and compute before replacing the session state.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), SessionError> {
        let mut cache = self
            .decoder
            .as_ref()
            .ok_or(SessionError::Closed)?
            .new_kv_cache()?;
        let logits = self.evaluate(tokens, &mut cache)?;
        self.cache = Some(cache);
        self.tokens = tokens.to_vec();
        self.last_logits = Some(logits);
        Ok(())
    }
    /// Greedy selection, lowest token ID on ties. Appends one token to the KV cache.
    pub fn decode_one(&mut self) -> Result<u32, SessionError> {
        let logits = self.logits()?;
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        let token = best as u32;
        let mut cache = self.cache.take().ok_or(SessionError::Closed)?;
        let result = self.evaluate(&[token], &mut cache);
        self.cache = Some(cache);
        let logits = result?;
        self.tokens.push(token);
        self.last_logits = Some(logits);
        Ok(token)
    }
    pub fn logits(&self) -> Result<&[f32], SessionError> {
        if self.decoder.is_none() {
            return Err(SessionError::Closed);
        }
        self.last_logits
            .as_deref()
            .ok_or(SessionError::NotPrefilled)
    }
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }
    pub fn cached_token_count(&self) -> usize {
        self.cache.as_ref().map_or(0, CacheEngine::len)
    }
    pub fn close(&mut self) {
        self.cache = None;
        self.decoder = None;
        self.last_logits = None;
        self.tokens.clear();
    }
}
