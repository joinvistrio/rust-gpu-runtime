// SPDX-License-Identifier: GPL-2.0-only
use backend_nvidia::{EmbeddingNormError as Error, EmbeddingNormShape};

#[test]
fn repeated_ids_validate_contiguous_f32_request_but_never_execute() {
    let shape = EmbeddingNormShape::new(3, 2, 3, 1e-5).unwrap();
    let table = [1., 2., 3., 4., 5., 6.];
    let weights = [1., 2.];
    let ids = [2, 0, 2];
    let request = shape.request(&table, &weights, &ids).unwrap();
    assert_eq!(request.shape(), shape);
    assert_eq!(shape.dimensions(), (3, 2, 3));
    assert_eq!(request.table(), &table);
    assert_eq!(request.weights(), &weights);
    assert_eq!(request.ids(), &ids);
    assert_eq!(shape.epsilon(), 1e-5_f32);
    assert_eq!(request.execute(), Err(Error::ExecutorUnavailable));
}

#[test]
fn rejects_each_zero_or_i32_unrepresentable_dimension() {
    for dims in [
        (0, 2, 1),
        (2, 0, 1),
        (2, 2, 0),
        (i32::MAX as usize + 1, 2, 1),
        (2, i32::MAX as usize + 1, 1),
        (2, 2, i32::MAX as usize + 1),
    ] {
        assert_eq!(
            EmbeddingNormShape::new(dims.0, dims.1, dims.2, 1e-5),
            Err(Error::InvalidDimensions)
        );
    }
}

#[test]
fn rejects_epsilon_invalid_before_or_after_f32_conversion() {
    for epsilon in [
        0.,
        -1.,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
    ] {
        assert_eq!(
            EmbeddingNormShape::new(2, 2, 1, epsilon),
            Err(Error::InvalidEpsilon)
        );
    }
    assert!(EmbeddingNormShape::new(2, 2, 1, f32::MIN_POSITIVE as f64).is_ok());
    assert!(EmbeddingNormShape::new(2, 2, 1, f32::from_bits(1) as f64).is_ok());
}

#[test]
fn exact_lengths_required_for_table_weights_and_ids() {
    let shape = EmbeddingNormShape::new(2, 2, 2, 1e-5).unwrap();
    for (table, weights, ids) in [
        (3, 2, 2),
        (5, 2, 2),
        (4, 1, 2),
        (4, 3, 2),
        (4, 2, 1),
        (4, 2, 3),
    ] {
        assert!(matches!(
            shape.request(&vec![0.; table], &vec![1.; weights], &vec![0; ids]),
            Err(Error::InvalidBufferLength)
        ));
    }
}

#[test]
fn ids_reject_negative_and_upper_boundary_before_executor() {
    let shape = EmbeddingNormShape::new(2, 2, 2, 1e-5).unwrap();
    for ids in [[-1, 0], [0, 2], [i32::MIN, 0], [0, i32::MAX]] {
        assert!(matches!(
            shape.request(&[0.; 4], &[1.; 2], &ids),
            Err(Error::InvalidTokenId { .. })
        ));
    }
    assert!(shape.request(&[0.; 4], &[1.; 2], &[0, 1]).is_ok());
    assert!(matches!(
        shape.request(&[0.; 4], &[1.; 2], &[0, 2]),
        Err(Error::InvalidTokenId { index: 1, value: 2 })
    ));
}

#[test]
fn payload_counts_each_tensor_separately_and_excludes_unknown_overhead() {
    let payload = EmbeddingNormShape::new(3, 2, 3, 1e-5).unwrap().payload();
    assert_eq!(payload.table_bytes, 24);
    assert_eq!(payload.weight_bytes, 8);
    assert_eq!(payload.id_bytes, 12);
    assert_eq!(payload.embedding_bytes, 24);
    assert_eq!(payload.normalized_bytes, 24);
    assert_eq!(payload.output_bytes, 24);
    assert_eq!(payload.total_bytes, 116);
}

#[test]
fn overflowing_tensor_bytes_and_aggregate_payload_are_rejected_without_allocation() {
    let max = i32::MAX as usize;
    assert_eq!(
        EmbeddingNormShape::new(max, max, 1, 1e-5),
        Err(Error::SizeOverflow)
    );
    assert_eq!(
        EmbeddingNormShape::new(1, max, max, 1e-5),
        Err(Error::SizeOverflow)
    );
    assert_eq!(
        EmbeddingNormShape::new(max, max / 2, max, 1e-5),
        Err(Error::SizeOverflow)
    );
}
