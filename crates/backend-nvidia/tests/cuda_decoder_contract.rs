// SPDX-License-Identifier: GPL-2.0-only
use backend_nvidia::{
    validate_step_inputs, CudaDecoderConfig, CudaDecoderError, CudaDecoderExecutor,
    CudaDecoderLayerWeights, CudaDecoderWeights,
};

fn oracle_config() -> CudaDecoderConfig {
    CudaDecoderConfig {
        vocab_size: 8,
        hidden_size: 8,
        intermediate_size: 12,
        num_layers: 2,
        num_heads: 2,
        max_sequence_length: 32,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
    }
}

struct OwnedWeights {
    token_embedding: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    attn_norm: Vec<Vec<f32>>,
    q_proj: Vec<Vec<f32>>,
    k_proj: Vec<Vec<f32>>,
    v_proj: Vec<Vec<f32>>,
    o_proj: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    gate_proj: Vec<Vec<f32>>,
    up_proj: Vec<Vec<f32>>,
    down_proj: Vec<Vec<f32>>,
}

impl OwnedWeights {
    fn zeros(cfg: &CudaDecoderConfig) -> Self {
        let l = cfg.num_layers;
        Self {
            token_embedding: vec![0.0; cfg.vocab_size * cfg.hidden_size],
            final_norm: vec![1.0; cfg.hidden_size],
            lm_head: vec![0.0; cfg.vocab_size * cfg.hidden_size],
            attn_norm: vec![vec![1.0; cfg.hidden_size]; l],
            q_proj: vec![vec![0.0; cfg.hidden_size * cfg.hidden_size]; l],
            k_proj: vec![vec![0.0; cfg.hidden_size * cfg.hidden_size]; l],
            v_proj: vec![vec![0.0; cfg.hidden_size * cfg.hidden_size]; l],
            o_proj: vec![vec![0.0; cfg.hidden_size * cfg.hidden_size]; l],
            ffn_norm: vec![vec![1.0; cfg.hidden_size]; l],
            gate_proj: vec![vec![0.0; cfg.intermediate_size * cfg.hidden_size]; l],
            up_proj: vec![vec![0.0; cfg.intermediate_size * cfg.hidden_size]; l],
            down_proj: vec![vec![0.0; cfg.hidden_size * cfg.intermediate_size]; l],
        }
    }

    fn as_view(&self) -> CudaDecoderWeights<'_> {
        let layers = (0..self.attn_norm.len())
            .map(|i| CudaDecoderLayerWeights {
                attn_norm: &self.attn_norm[i],
                q_proj: &self.q_proj[i],
                k_proj: &self.k_proj[i],
                v_proj: &self.v_proj[i],
                o_proj: &self.o_proj[i],
                ffn_norm: &self.ffn_norm[i],
                gate_proj: &self.gate_proj[i],
                up_proj: &self.up_proj[i],
                down_proj: &self.down_proj[i],
            })
            .collect();
        CudaDecoderWeights {
            token_embedding: &self.token_embedding,
            final_norm: &self.final_norm,
            lm_head: &self.lm_head,
            layers,
        }
    }
}

#[test]
fn config_rejects_invalid_dimensions_and_hyperparameters() {
    let base = oracle_config();
    assert!(base.validate().is_ok());

    let mut bad = base;
    bad.vocab_size = 0;
    assert_eq!(bad.validate(), Err(CudaDecoderError::InvalidConfig));

    let mut bad = base;
    bad.num_layers = 65;
    assert_eq!(bad.validate(), Err(CudaDecoderError::InvalidConfig));

    let mut bad = base;
    bad.num_heads = 3; // 8 not divisible by 3
    assert_eq!(bad.validate(), Err(CudaDecoderError::InvalidConfig));

    let mut bad = base;
    bad.hidden_size = 6;
    bad.num_heads = 2; // head_dim = 3 (odd)
    assert_eq!(bad.validate(), Err(CudaDecoderError::InvalidConfig));

    let mut bad = base;
    bad.rms_norm_eps = 1e-300; // underflows to 0.0 in f32
    assert_eq!(bad.validate(), Err(CudaDecoderError::InvalidConfig));

    let mut bad = base;
    bad.rope_theta = f64::INFINITY;
    assert_eq!(bad.validate(), Err(CudaDecoderError::InvalidConfig));
}

#[test]
fn weights_reject_wrong_lengths_and_non_finite_values() {
    let cfg = oracle_config();
    let owned = OwnedWeights::zeros(&cfg);
    assert!(owned.as_view().validate(&cfg).is_ok());

    let mut bad = OwnedWeights::zeros(&cfg);
    bad.gate_proj[1].pop();
    assert_eq!(
        bad.as_view().validate(&cfg),
        Err(CudaDecoderError::InvalidWeights("gate_proj"))
    );

    let mut bad = OwnedWeights::zeros(&cfg);
    bad.q_proj[0][3] = f32::NAN;
    assert_eq!(
        bad.as_view().validate(&cfg),
        Err(CudaDecoderError::NonFiniteWeights)
    );

    let mut bad = OwnedWeights::zeros(&cfg);
    bad.lm_head[0] = f32::NEG_INFINITY;
    assert_eq!(
        bad.as_view().validate(&cfg),
        Err(CudaDecoderError::NonFiniteWeights)
    );
}

#[test]
fn step_input_validation_enforces_bounds_and_contiguous_continuation() {
    let cfg = oracle_config();

    assert!(validate_step_inputs(&cfg, 0, None, &[1, 3], &[0, 1]).is_ok());
    assert!(validate_step_inputs(&cfg, 0, None, &[7, 0, 5], &[4, 5, 6]).is_ok());
    assert!(validate_step_inputs(&cfg, 2, Some(1), &[2], &[2]).is_ok());

    assert_eq!(
        validate_step_inputs(&cfg, 0, None, &[], &[]),
        Err(CudaDecoderError::InvalidInput("empty token batch"))
    );
    assert_eq!(
        validate_step_inputs(&cfg, 0, None, &[1, 2], &[0]),
        Err(CudaDecoderError::InvalidInput(
            "tokens and positions length mismatch"
        ))
    );
    assert_eq!(
        validate_step_inputs(&cfg, 0, None, &[8], &[0]),
        Err(CudaDecoderError::InvalidTokenId { index: 0, value: 8 })
    );
    assert_eq!(
        validate_step_inputs(&cfg, 0, None, &[1], &[32]),
        Err(CudaDecoderError::InvalidPosition {
            index: 0,
            value: 32
        })
    );
    assert_eq!(
        validate_step_inputs(&cfg, 0, None, &[1, 2], &[0, 2]),
        Err(CudaDecoderError::NonConsecutivePositions {
            index: 1,
            previous: 0,
            current: 2
        })
    );
    assert_eq!(
        validate_step_inputs(&cfg, 2, Some(1), &[2], &[3]),
        Err(CudaDecoderError::NonContiguousContinuation {
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(
        validate_step_inputs(&cfg, 32, Some(31), &[0], &[32]),
        Err(CudaDecoderError::SequenceTooLong)
    );
}

#[test]
fn executor_reports_unavailable_when_native_cuda_bridge_is_not_linked() {
    if CudaDecoderExecutor::available() {
        return;
    }
    let cfg = oracle_config();
    let owned = OwnedWeights::zeros(&cfg);
    assert_eq!(
        CudaDecoderExecutor::device_count(),
        Err(CudaDecoderError::ExecutorUnavailable)
    );
    assert!(matches!(
        CudaDecoderExecutor::new(0, cfg, &owned.as_view()),
        Err(CudaDecoderError::ExecutorUnavailable)
    ));
}
