// SPDX-License-Identifier: GPL-2.0-only
use backend_nvidia::{GemmShape, NvidiaError};

#[test]
fn rectangular_gemm_requires_exact_row_major_lengths() {
    let shape = GemmShape::new(2, 3, 4).unwrap();
    assert_eq!(shape.lengths(), (8, 12, 6));
    assert_eq!(shape.validate_inputs(8, 12), Ok(()));
    assert_eq!(
        shape.validate_inputs(7, 12),
        Err(NvidiaError::InvalidBufferLength)
    );
    assert_eq!(
        shape.validate_inputs(8, 13),
        Err(NvidiaError::InvalidBufferLength)
    );
}

#[test]
fn zero_and_cublas_dimension_overflow_are_rejected() {
    for dims in [
        (0, 3, 4),
        (2, 0, 4),
        (2, 3, 0),
        (i32::MAX as usize + 1, 1, 1),
    ] {
        assert_eq!(
            GemmShape::new(dims.0, dims.1, dims.2),
            Err(NvidiaError::InvalidGemmDimensions)
        );
    }
}

#[cfg(feature = "cuda-adapter")]
#[test]
fn zero_budget_rejects_before_loading_cuda() {
    assert!(matches!(
        backend_nvidia::CudaSession::new(0, 0),
        Err(NvidiaError::InvalidMemoryLimit)
    ));
}

#[cfg(feature = "cuda-adapter")]
#[test]
fn unrepresentable_cuda_ordinal_rejects_before_loading_cuda() {
    assert!(matches!(
        backend_nvidia::CudaSession::new(u32::MAX, 4096),
        Err(NvidiaError::InvalidDeviceOrdinal(u32::MAX))
    ));
}
