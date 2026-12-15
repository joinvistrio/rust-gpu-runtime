// SPDX-License-Identifier: GPL-2.0-only
#![cfg(feature = "cuda-adapter")]
use backend_nvidia::{CudaSession, GemmShape, NvidiaError};

#[test]
#[ignore = "requires real CUDA driver and cuBLAS; hardware validation pending"]
fn real_copy_rectangular_gemm_sync_and_ownership() {
    let session = CudaSession::new(0, 4096).unwrap();
    let a = session.upload(&[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    assert_eq!(
        session.download(&a).unwrap(),
        [1., 2., 3., 4., 5., 6., 7., 8.]
    );
    let b = session
        .upload(&[1., 0., 2., 0., 1., 3., 1., 1., 0., 2., 0., 1.])
        .unwrap();
    let c = session
        .gemm(GemmShape::new(2, 3, 4).unwrap(), &a, &b)
        .unwrap();
    session.synchronize().unwrap();
    assert_eq!(session.download(&c).unwrap(), [12., 5., 12., 28., 13., 36.]);
    assert!(matches!(
        session.allocate_zeros(1025),
        Err(NvidiaError::MemoryLimitExceeded { .. })
    ));
    let other = CudaSession::new(0, 4096).unwrap();
    assert!(matches!(
        other.download(&a),
        Err(NvidiaError::ForeignBuffer)
    ));
    assert!(matches!(
        other.gemm(GemmShape::new(2, 3, 4).unwrap(), &a, &b),
        Err(NvidiaError::ForeignBuffer)
    ));
    drop(session);
    // Buffers retain the stream/context even after the public session is gone.
    drop(c);
    drop(b);
    drop(a);
}
