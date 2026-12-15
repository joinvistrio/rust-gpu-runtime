// SPDX-License-Identifier: GPL-2.0-only
//! Real-hardware differential validation of `CudaDecoderExecutor` against the
//! independent NumPy FP64 oracle (`tests/fixtures/oracle_decoder`).
//! Requires `--features ggml-cuda-exec`, `GGML_CUDA_EXEC_DIR`, and a live GPU.

use backend_nvidia::{
    CudaDecoderConfig, CudaDecoderError, CudaDecoderExecutor, CudaDecoderLayerWeights,
    CudaDecoderWeights,
};
use std::{collections::BTreeMap, fs, path::PathBuf};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tests/fixtures/oracle_decoder")
}

/// Minimal zero-dependency SafeTensors F32 loader for the trusted local test fixture.
fn load_fixture_safetensors(path: &std::path::Path) -> BTreeMap<String, Vec<f32>> {
    let bytes = fs::read(path).expect("read fixture model.safetensors");
    assert!(bytes.len() >= 8, "truncated safetensors header");
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let payload_start = 8 + header_len;
    assert!(
        payload_start <= bytes.len(),
        "invalid safetensors header_len"
    );
    let header = std::str::from_utf8(&bytes[8..payload_start]).expect("UTF-8 safetensors header");

    let mut out = BTreeMap::new();
    let mut cursor = 0usize;
    while let Some(rel_key_start) = header[cursor..].find('"') {
        let key_start = cursor + rel_key_start + 1;
        let key_end = key_start + header[key_start..].find('"').expect("closing quote");
        let key = &header[key_start..key_end];
        cursor = key_end + 1;

        let after_key = header[cursor..].trim_start();
        if !after_key.starts_with(':') {
            continue;
        }
        let colon_pos = cursor + (header[cursor..].len() - after_key.len()) + 1;
        let val_trimmed = header[colon_pos..].trim_start();
        if !val_trimmed.starts_with('{') {
            continue;
        }
        let obj_start = colon_pos + (header[colon_pos..].len() - val_trimmed.len());
        let obj_end = obj_start + header[obj_start..].find('}').expect("closing brace") + 1;
        let obj = &header[obj_start..obj_end];
        cursor = obj_end;

        if key == "__metadata__" {
            continue;
        }
        assert!(
            obj.contains("\"dtype\":\"F32\"") || obj.contains("\"dtype\": \"F32\""),
            "expected F32 tensor for {key}"
        );
        let offsets_pos = obj.find("\"data_offsets\"").expect("data_offsets field");
        let bracket_start = offsets_pos + obj[offsets_pos..].find('[').expect("[");
        let bracket_end = bracket_start + obj[bracket_start..].find(']').expect("]");
        let nums: Vec<usize> = obj[bracket_start + 1..bracket_end]
            .split(',')
            .map(|s| s.trim().parse::<usize>().expect("offset integer"))
            .collect();
        assert_eq!(nums.len(), 2, "expected [start, end] offsets for {key}");
        let start = payload_start + nums[0];
        let end = payload_start + nums[1];
        assert!(start <= end && end <= bytes.len() && (end - start).is_multiple_of(4));
        let (chunks, _) = bytes[start..end].as_chunks::<4>();
        let floats: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
        out.insert(key.to_string(), floats);
    }
    out
}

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

fn build_weights<'a>(
    tensors: &'a BTreeMap<String, Vec<f32>>,
    num_layers: usize,
) -> CudaDecoderWeights<'a> {
    let get = |name: &str| {
        tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .as_slice()
    };
    let layers = (0..num_layers)
        .map(|l| CudaDecoderLayerWeights {
            attn_norm: get(&format!("layers.{l}.attention_norm.weight")),
            q_proj: get(&format!("layers.{l}.q_proj.weight")),
            k_proj: get(&format!("layers.{l}.k_proj.weight")),
            v_proj: get(&format!("layers.{l}.v_proj.weight")),
            o_proj: get(&format!("layers.{l}.o_proj.weight")),
            ffn_norm: get(&format!("layers.{l}.ffn_norm.weight")),
            gate_proj: get(&format!("layers.{l}.gate_proj.weight")),
            up_proj: get(&format!("layers.{l}.up_proj.weight")),
            down_proj: get(&format!("layers.{l}.down_proj.weight")),
        })
        .collect();
    CudaDecoderWeights {
        token_embedding: get("token_embedding.weight"),
        final_norm: get("final_norm.weight"),
        lm_head: get("lm_head.weight"),
        layers,
    }
}

fn assert_close_oracle(
    label: &str,
    actual: &[Vec<f32>],
    expected: &[&[f64]],
    atol: f64,
    rtol: f64,
) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}: row count mismatch");
    let mut max_abs = 0.0f64;
    for (t, (row_a, row_e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            row_a.len(),
            row_e.len(),
            "{label}: vocab mismatch at row {t}"
        );
        for (v, (&a, &e)) in row_a.iter().zip(row_e.iter()).enumerate() {
            assert!(a.is_finite(), "{label}: non-finite output at [{t}][{v}]");
            let diff = (f64::from(a) - e).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            let tol = atol + rtol * e.abs();
            assert!(
                diff <= tol,
                "{label}[{t}][{v}]: actual={a} expected={e} diff={diff} tol={tol}"
            );
        }
    }
    max_abs
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

// Exact expected logits from tests/fixtures/oracle_decoder/oracle.json (NumPy FP64).
const CASE1_LOGITS: &[&[f64]] = &[&[
    -0.9648183271636215,
    0.8877940947896932,
    -0.4361469450741055,
    -0.1995413628863682,
    0.7510291004245381,
    -0.985604711811901,
    0.8042841989949052,
    -0.2835794614189643,
]];

const CASE2_LOGITS: &[&[f64]] = &[
    &[
        -0.9648183271636215,
        0.8877940947896932,
        -0.4361469450741055,
        -0.1995413628863682,
        0.7510291004245381,
        -0.985604711811901,
        0.8042841989949052,
        -0.2835794614189643,
    ],
    &[
        -0.44481840429212327,
        0.8410843704070424,
        -0.8824375639223883,
        0.5514281078368958,
        0.012267733084453614,
        -0.5707869569787511,
        0.8884509382871857,
        -0.8312147752431038,
    ],
    &[
        0.48336355191672337,
        -0.6220794412737904,
        0.4982961610644136,
        -0.16424657344750312,
        -0.2391102264048346,
        0.5415695560425033,
        -0.6155025104795818,
        0.42971155219595597,
    ],
    &[
        -0.6005752514206032,
        0.4437401434398497,
        -0.09965978222982402,
        -0.286474059233055,
        0.5517242939915711,
        -0.5841631608653489,
        0.37010239801193484,
        0.00013067363029527706,
    ],
];

const CASE3_LOGITS: &[&[f64]] = &[
    &[
        0.36992291266157046,
        -0.5716779676674503,
        0.5322017930987694,
        -0.26815213075663674,
        -0.10904982217946681,
        0.44023595722501596,
        -0.585655507914663,
        0.4839456969006463,
    ],
    &[
        0.3645446416994254,
        -0.30415866380961754,
        0.11542669983408069,
        0.12201194291116439,
        -0.30796515174592987,
        0.36396613864624755,
        -0.26638414198608007,
        0.056395910180434626,
    ],
    &[
        0.39547770317003356,
        -0.36788195848439487,
        0.18505087837467465,
        0.07586623222777421,
        -0.3047700370342544,
        0.4050698644554234,
        -0.33444215011415834,
        0.12268972472664656,
    ],
];

#[test]
#[ignore = "requires NVIDIA GPU, --features ggml-cuda-exec, and GGML_CUDA_EXEC_DIR"]
fn gpu_decoder_matches_fp64_oracle_and_kv_cache_splits() {
    assert!(
        CudaDecoderExecutor::available(),
        "ggml-cuda-exec native bridge is not linked (set GGML_CUDA_EXEC_DIR and --features ggml-cuda-exec)"
    );
    let devices = CudaDecoderExecutor::device_count().expect("query CUDA devices");
    assert!(devices >= 1, "expected at least one NVIDIA CUDA device");

    let cfg = oracle_config();
    let tensors = load_fixture_safetensors(&fixture_dir().join("model.safetensors"));
    let weights = build_weights(&tensors, cfg.num_layers);

    let exec = CudaDecoderExecutor::new(0, cfg, &weights).expect("create CUDA executor");
    // F32 CUDA vs FP64 NumPy oracle tolerance.
    let atol = 5e-5;
    let rtol = 5e-5;

    let out1 = exec.forward(&[1], &[0]).expect("case 1 forward");
    let err1 = assert_close_oracle("case1", &out1, CASE1_LOGITS, atol, rtol);
    assert_eq!(exec.last_graph_nodes(), Some(72));

    let out2 = exec
        .forward(&[1, 3, 2, 1], &[0, 1, 2, 3])
        .expect("case 2 forward");
    let err2 = assert_close_oracle("case2_full", &out2, CASE2_LOGITS, atol, rtol);
    assert_eq!(exec.last_graph_nodes(), Some(72));

    let out3 = exec
        .forward(&[7, 0, 5], &[4, 5, 6])
        .expect("case 3 offset forward");
    let err3 = assert_close_oracle("case3_offset", &out3, CASE3_LOGITS, atol, rtol);

    // Verify all KV cache splits of Case 2 match the FP64 oracle and full GPU forward.
    let tokens = [1u32, 3, 2, 1];
    let positions = [0usize, 1, 2, 3];
    let mut max_kv_err = 0.0f64;

    // 1 + 1 + 1 + 1 single-token decode
    let mut kv = exec.new_kv_cache().expect("alloc kv");
    let mut gathered = Vec::new();
    for i in 0..tokens.len() {
        let step = exec
            .forward_with_kv_cache(&tokens[i..=i], &positions[i..=i], &mut kv)
            .expect("single-token decode");
        assert_eq!(kv.len(), i + 1);
        assert_eq!(kv.last_position(), Some(i));
        gathered.extend(step);
    }
    max_kv_err = max_kv_err.max(assert_close_oracle(
        "case2_1_1_1_1",
        &gathered,
        CASE2_LOGITS,
        atol,
        rtol,
    ));

    // All 2-part splits: 1+3, 2+2, 3+1
    for split in 1..tokens.len() {
        let mut kv_split = exec.new_kv_cache().expect("alloc split kv");
        let mut out = exec
            .forward_with_kv_cache(&tokens[..split], &positions[..split], &mut kv_split)
            .expect("split prefill");
        let tail = exec
            .forward_with_kv_cache(&tokens[split..], &positions[split..], &mut kv_split)
            .expect("split continuation");
        out.extend(tail);
        assert_eq!(kv_split.len(), tokens.len());
        max_kv_err = max_kv_err.max(assert_close_oracle(
            &format!("case2_split_{split}"),
            &out,
            CASE2_LOGITS,
            atol,
            rtol,
        ));
    }

    // Verify greedy generation parity with CPU CLI ([1, 3] -> generates [6, 4]).
    let mut gen_kv = exec.new_kv_cache().expect("alloc gen kv");
    let mut last_logits = exec
        .forward_with_kv_cache(&[1, 3], &[0, 1], &mut gen_kv)
        .expect("gen prefill")
        .pop()
        .unwrap();
    let mut generated = Vec::new();
    for pos in 2..4 {
        let next = argmax(&last_logits);
        generated.push(next);
        last_logits = exec
            .forward_with_kv_cache(&[next], &[pos], &mut gen_kv)
            .expect("gen decode")
            .pop()
            .unwrap();
    }
    assert_eq!(
        generated,
        vec![6, 4],
        "greedy GPU generation must match CPU [6, 4]"
    );

    // Verify foreign cache rejection AND drop executor before its KV cache
    // to exercise Rc drop ordering safety.
    let mut foreign_kv = {
        let exec_other = CudaDecoderExecutor::new(0, cfg, &weights).expect("second executor");
        let mut kv = exec_other.new_kv_cache().expect("foreign kv");
        assert_eq!(
            exec.forward_with_kv_cache(&[1], &[0], &mut kv),
            Err(CudaDecoderError::ForeignCache)
        );
        assert_eq!(kv.len(), 0);
        kv
    };
    assert_eq!(
        exec.forward_with_kv_cache(&[1], &[0], &mut foreign_kv),
        Err(CudaDecoderError::ForeignCache)
    );
    assert_eq!(foreign_kv.len(), 0);

    // Invalid continuation must leave gen_kv intact at len=4, last_pos=3.
    assert_eq!(
        exec.forward_with_kv_cache(&[0], &[5], &mut gen_kv),
        Err(CudaDecoderError::NonContiguousContinuation {
            expected: 4,
            actual: 5
        })
    );
    assert_eq!(
        exec.forward_with_kv_cache(&[99], &[4], &mut gen_kv),
        Err(CudaDecoderError::InvalidTokenId {
            index: 0,
            value: 99
        })
    );
    assert_eq!(gen_kv.len(), 4);
    assert_eq!(gen_kv.last_position(), Some(3));
    let continued = exec
        .forward_with_kv_cache(&[0], &[4], &mut gen_kv)
        .expect("valid decode after rejected errors");
    assert_eq!(continued.len(), 1);
    assert_eq!(gen_kv.len(), 5);

    println!(
        "GPU_DECODER_DIFF_PASS devices={devices} err1={err1:.3e} err2={err2:.3e} err3={err3:.3e} max_kv_err={max_kv_err:.3e} generated={generated:?}"
    );
}
