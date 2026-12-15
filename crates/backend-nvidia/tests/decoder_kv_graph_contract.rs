use backend_nvidia::{DecoderGraphError, DecoderKvGraphShape};

#[test]
fn validates_oracle_decoder_kv_prefill_and_decode_payloads() {
    // Prefill (past_len=0, count=3) matching tests/fixtures/oracle_decoder/config.json:
    // vocab=8, hidden=8, intermediate=12, num_layers=2, num_heads=2, max_seq=32
    let prefill = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 0, 3, 1e-5, 10000.0).unwrap();
    assert_eq!(prefill.vocab(), 8);
    assert_eq!(prefill.hidden(), 8);
    assert_eq!(prefill.intermediate(), 12);
    assert_eq!(prefill.num_layers(), 2);
    assert_eq!(prefill.num_heads(), 2);
    assert_eq!(prefill.head_dim(), 4);
    assert_eq!(prefill.max_sequence_length(), 32);
    assert_eq!(prefill.past_len(), 0);
    assert_eq!(prefill.token_count(), 3);
    assert_eq!(prefill.total_sequence_length(), 3);
    assert_eq!(prefill.rms_norm_eps(), 1e-5_f32);
    assert_eq!(prefill.rope_theta(), 10000.0_f32);

    let p_payload = prefill.payload();
    assert_eq!(p_payload.weight_bytes, 5024);
    // KV cache: 2 layers * 2 (K, V) * 8 hidden * 32 max_seq * 4 bytes = 4096 bytes.
    assert_eq!(p_payload.kv_cache_bytes, 4096);
    // Inputs: ids(3*4) + positions(3*4) + causal_mask(3*3*4) = 60 bytes.
    assert_eq!(p_payload.input_bytes, 60);
    assert_eq!(p_payload.expected_graph_nodes, 4 + 34 * 2);
    assert_eq!(
        p_payload.total_bytes,
        p_payload.weight_bytes
            + p_payload.kv_cache_bytes
            + p_payload.input_bytes
            + p_payload.activation_bytes
    );

    // Single-token incremental decode (past_len=3, count=1, total_len=4).
    let decode = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1, 1e-5, 10000.0).unwrap();
    assert_eq!(decode.past_len(), 3);
    assert_eq!(decode.token_count(), 1);
    assert_eq!(decode.total_sequence_length(), 4);
    let d_payload = decode.payload();
    assert_eq!(d_payload.weight_bytes, 5024);
    assert_eq!(d_payload.kv_cache_bytes, 4096);
    // Inputs: ids(1*4) + positions(1*4) + causal_mask(4*1*4) = 24 bytes.
    assert_eq!(d_payload.input_bytes, 24);
    assert_eq!(d_payload.expected_graph_nodes, 4 + 34 * 2);
    assert_eq!(
        d_payload.total_bytes,
        d_payload.weight_bytes
            + d_payload.kv_cache_bytes
            + d_payload.input_bytes
            + d_payload.activation_bytes
    );

    let ids = [4];
    let positions = [3];
    let request = decode.request(&ids, &positions).unwrap();
    assert_eq!(request.ids(), &ids);
    assert_eq!(request.positions(), &positions);
    assert_eq!(
        request.execute(),
        Err(DecoderGraphError::ExecutorUnavailable)
    );
}

#[test]
fn rejects_invalid_kv_dimensions_past_len_scalars_and_overflow() {
    // past_len >= max_seq or past_len + count > max_seq
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 32, 1, 1e-5, 10000.0),
        Err(DecoderGraphError::SequenceTooLong)
    );
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 30, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::SequenceTooLong)
    );
    // past_len exceeding i32::MAX
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, i32::MAX as usize + 1, 1, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    // odd head_dim, >64 layers, zero token_count
    assert_eq!(
        DecoderKvGraphShape::new(8, 6, 12, 2, 2, 32, 0, 1, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 65, 2, 32, 0, 1, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 0, 0, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    // invalid scalars
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 0, 1, f64::MIN_POSITIVE, 10000.0),
        Err(DecoderGraphError::InvalidEpsilon)
    );
    assert_eq!(
        DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 0, 1, 1e-5, f64::MAX),
        Err(DecoderGraphError::InvalidRopeTheta)
    );
    // KV cache capacity [hidden, max_seq] byte overflow
    assert_eq!(
        DecoderKvGraphShape::new(
            8,
            i32::MAX as usize - 1,
            8,
            1,
            1,
            i32::MAX as usize,
            0,
            1,
            1e-5,
            10000.0,
        ),
        Err(DecoderGraphError::SizeOverflow)
    );
}

#[test]
fn rejects_invalid_kv_ids_and_positions() {
    let shape = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0).unwrap();
    assert_eq!(
        shape.request(&[1], &[4, 5]).unwrap_err(),
        DecoderGraphError::InvalidBufferLength
    );
    assert_eq!(
        shape.request(&[1, 2], &[4]).unwrap_err(),
        DecoderGraphError::InvalidBufferLength
    );
    assert_eq!(
        shape.request(&[1, 8], &[4, 5]).unwrap_err(),
        DecoderGraphError::InvalidTokenId { index: 1, value: 8 }
    );
    // Position before past_len must be rejected (impossible consecutive non-negative prefix).
    assert_eq!(
        shape.request(&[1, 2], &[3, 4]).unwrap_err(),
        DecoderGraphError::InvalidPosition { index: 0, value: 3 }
    );
    assert_eq!(
        shape.request(&[1, 2], &[31, 32]).unwrap_err(),
        DecoderGraphError::InvalidPosition {
            index: 1,
            value: 32
        }
    );
    assert_eq!(
        shape.request(&[1, 2], &[4, 6]).unwrap_err(),
        DecoderGraphError::NonConsecutivePositions {
            index: 1,
            previous: 4,
            current: 6,
        }
    );
    // Valid offset position (>= past_len) is accepted, matching ReferenceDecoder.
    assert!(shape.request(&[1, 2], &[6, 7]).is_ok());
}
