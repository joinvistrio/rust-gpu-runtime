use backend_nvidia::{DecoderGraphError, DecoderGraphShape};

#[test]
fn validates_oracle_decoder_shape_and_logical_payload() {
    // Matches tests/fixtures/oracle_decoder/config.json:
    // vocab=8, hidden=8, intermediate=12, num_layers=2, num_heads=2, max_seq=32
    let shape = DecoderGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1e-5, 10000.0).unwrap();
    assert_eq!(shape.vocab(), 8);
    assert_eq!(shape.hidden(), 8);
    assert_eq!(shape.intermediate(), 12);
    assert_eq!(shape.num_layers(), 2);
    assert_eq!(shape.num_heads(), 2);
    assert_eq!(shape.head_dim(), 4);
    assert_eq!(shape.max_sequence_length(), 32);
    assert_eq!(shape.token_count(), 3);
    assert_eq!(shape.rms_norm_eps(), 1e-5_f32);
    assert_eq!(shape.rope_theta(), 10000.0_f32);

    let payload = shape.payload();
    // Weights:
    // - token_embedding [8,8] = 64 f32
    // - final_norm [8] = 8 f32
    // - lm_head [8,8] = 64 f32
    // - per layer: 2*8 (norms) + 4*64 (q/k/v/o) + 3*96 (gate/up/down) = 560 f32
    // Total weights = (136 + 2 * 560) * 4 = 1256 * 4 = 5024 bytes.
    assert_eq!(payload.weight_bytes, 5024);
    // Inputs: ids(3*4) + positions(3*4) + causal_mask(3*3*4) = 60 bytes.
    assert_eq!(payload.input_bytes, 60);
    assert_eq!(payload.expected_graph_nodes, 4 + 29 * 2);
    assert_eq!(
        payload.total_bytes,
        payload.weight_bytes + payload.input_bytes + payload.activation_bytes
    );

    let ids = [1, 1, 7];
    let positions = [0, 1, 2];
    let request = shape.request(&ids, &positions).unwrap();
    assert_eq!(request.ids(), &ids);
    assert_eq!(request.positions(), &positions);
    assert_eq!(
        request.execute(),
        Err(DecoderGraphError::ExecutorUnavailable)
    );
}

#[test]
fn rejects_invalid_dimensions_scalars_and_overflow() {
    assert_eq!(
        DecoderGraphShape::new(0, 8, 12, 2, 2, 32, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    assert_eq!(
        DecoderGraphShape::new(8, 8, 12, 0, 2, 32, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    assert_eq!(
        DecoderGraphShape::new(8, 8, 12, 65, 2, 32, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    // hidden not divisible by num_heads
    assert_eq!(
        DecoderGraphShape::new(8, 8, 12, 2, 3, 32, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    // odd head_dim (6 / 2 = 3)
    assert_eq!(
        DecoderGraphShape::new(8, 6, 12, 2, 2, 32, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::InvalidDimensions)
    );
    // sequence longer than max_sequence_length
    assert_eq!(
        DecoderGraphShape::new(8, 8, 12, 2, 2, 2, 3, 1e-5, 10000.0),
        Err(DecoderGraphError::SequenceTooLong)
    );
    // invalid epsilon (pre- and post-f32 cast)
    for bad_eps in [
        0.0,
        -1e-5,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::MIN_POSITIVE,
    ] {
        assert_eq!(
            DecoderGraphShape::new(8, 8, 12, 2, 2, 32, 3, bad_eps, 10000.0),
            Err(DecoderGraphError::InvalidEpsilon)
        );
    }
    // invalid rope_theta (pre- and post-f32 cast)
    for bad_theta in [
        0.0,
        -10000.0,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::MIN_POSITIVE,
    ] {
        assert_eq!(
            DecoderGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1e-5, bad_theta),
            Err(DecoderGraphError::InvalidRopeTheta)
        );
    }
    // checked byte overflow
    assert_eq!(
        DecoderGraphShape::new(
            i32::MAX as usize,
            i32::MAX as usize - 1,
            8,
            1,
            1,
            32,
            1,
            1e-5,
            10000.0,
        ),
        Err(DecoderGraphError::SizeOverflow)
    );
}

#[test]
fn rejects_invalid_ids_and_positions() {
    let shape = DecoderGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1e-5, 10000.0).unwrap();
    assert_eq!(
        shape.request(&[1, 2], &[0, 1, 2]).unwrap_err(),
        DecoderGraphError::InvalidBufferLength
    );
    assert_eq!(
        shape.request(&[1, 2, 3], &[0, 1]).unwrap_err(),
        DecoderGraphError::InvalidBufferLength
    );
    assert_eq!(
        shape.request(&[1, -1, 2], &[0, 1, 2]).unwrap_err(),
        DecoderGraphError::InvalidTokenId {
            index: 1,
            value: -1
        }
    );
    assert_eq!(
        shape.request(&[1, 2, 8], &[0, 1, 2]).unwrap_err(),
        DecoderGraphError::InvalidTokenId { index: 2, value: 8 }
    );
    assert_eq!(
        shape.request(&[1, 2, 3], &[-1, 0, 1]).unwrap_err(),
        DecoderGraphError::InvalidPosition {
            index: 0,
            value: -1
        }
    );
    assert_eq!(
        shape.request(&[1, 2, 3], &[30, 31, 32]).unwrap_err(),
        DecoderGraphError::InvalidPosition {
            index: 2,
            value: 32
        }
    );
    assert_eq!(
        shape.request(&[1, 2, 3], &[0, 2, 3]).unwrap_err(),
        DecoderGraphError::NonConsecutivePositions {
            index: 1,
            previous: 0,
            current: 2,
        }
    );
}
