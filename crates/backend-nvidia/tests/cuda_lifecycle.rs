// SPDX-License-Identifier: GPL-2.0-only
//! Real CUDA tests, never mocks. Compilation/ignored status is not hardware validation.
//! Run only on an approved runner with its device/driver/cuBLAS versions recorded:
//! cargo test --locked -p backend-nvidia --features cuda-adapter --test cuda_lifecycle -- --ignored --nocapture --test-threads=1
//! These tests use CUDA-visible ordinal 0. Two sessions on that ordinal have
//! separate streams/handles but may share cudarc's primary CUDA context; they
//! do not demonstrate switching between distinct device contexts or GPUs.
#![cfg(feature = "cuda-adapter")]

use backend_nvidia::{CudaSession, GemmShape, NvidiaError};

#[test]
#[ignore = "requires real CUDA driver/cuBLAS; hardware validation PENDING"]
fn dropping_buffers_restores_exact_live_byte_budget() {
    let session = CudaSession::new(0, 32).unwrap();
    let retained = session.upload(&[1., 2., 3., 4.]).unwrap(); // 16 bytes
    let temporary = session.allocate_zeros(4).unwrap(); // remaining 16 bytes
    assert_eq!(session.download(&temporary).unwrap(), [0.; 4]);
    assert!(matches!(
        session.allocate_zeros(1),
        Err(NvidiaError::MemoryLimitExceeded {
            required: 36,
            limit: 32
        })
    ));
    drop(temporary);
    // Repeated failures must not consume budget; dropping one allocation must
    // reclaim exactly its bytes without releasing the still-live input.
    for _ in 0..3 {
        assert!(matches!(
            session.allocate_zeros(5),
            Err(NvidiaError::MemoryLimitExceeded {
                required: 36,
                limit: 32
            })
        ));
        let replacement = session.allocate_zeros(4).unwrap();
        assert_eq!(session.download(&retained).unwrap(), [1., 2., 3., 4.]);
        drop(replacement);
    }
    drop(retained);
    let full_budget = session.allocate_zeros(8).unwrap();
    assert_eq!(session.download(&full_budget).unwrap(), [0.; 8]);
    session.synchronize().unwrap();
}

#[test]
#[ignore = "requires real CUDA driver/cuBLAS; hardware validation PENDING"]
fn buffers_can_be_destroyed_after_public_session_is_dropped() {
    let (input, result) = {
        let session = CudaSession::new(0, 32).unwrap();
        let input = session.upload(&[1., 2., 3., 4.]).unwrap();
        let result = session
            .gemm(GemmShape::new(2, 2, 2).unwrap(), &input, &input)
            .unwrap();
        assert_eq!(session.download(&result).unwrap(), [7., 10., 15., 22.]);
        session.synchronize().unwrap();
        (input, result)
    };
    // The public API cannot read a buffer without its originating session.
    // This exercises deferred resource destruction, not post-drop readback or
    // a direct observation of the private context's reference count.
    let other = CudaSession::new(0, 16).unwrap();
    let live = other.upload(&[9., 8., 7., 6.]).unwrap();
    drop(input);
    assert_eq!(other.download(&live).unwrap(), [9., 8., 7., 6.]);
    drop(result); // releases the final owner of the original session state
    assert_eq!(other.download(&live).unwrap(), [9., 8., 7., 6.]);
    other.synchronize().unwrap();
}

#[test]
#[ignore = "requires real CUDA driver/cuBLAS; hardware validation PENDING"]
fn alternating_sessions_preserves_results_and_independent_budgets() {
    let first = CudaSession::new(0, 48).unwrap();
    let a = first.upload(&[1., 2., 3., 4.]).unwrap();
    let second = CudaSession::new(0, 48).unwrap();
    let b = second.upload(&[2., 0., 0., 3.]).unwrap();
    for _ in 0..3 {
        let aa = first
            .gemm(GemmShape::new(2, 2, 2).unwrap(), &a, &a)
            .unwrap();
        let bb = second
            .gemm(GemmShape::new(2, 2, 2).unwrap(), &b, &b)
            .unwrap();
        first.synchronize().unwrap();
        second.synchronize().unwrap();
        assert_eq!(first.download(&aa).unwrap(), [7., 10., 15., 22.]);
        assert_eq!(second.download(&bb).unwrap(), [4., 0., 0., 9.]);
        // Output buffers drop each iteration; leaked budget fails next GEMM.
    }
    drop(first);
    drop(a);
    let bb = second
        .gemm(GemmShape::new(2, 2, 2).unwrap(), &b, &b)
        .unwrap();
    assert_eq!(second.download(&bb).unwrap(), [4., 0., 0., 9.]);
}

#[test]
#[ignore = "requires real CUDA driver/cuBLAS; hardware validation PENDING"]
fn foreign_inputs_are_rejected_in_either_gemm_position_without_budget_loss() {
    let owner = CudaSession::new(0, 16).unwrap();
    let foreign = owner.upload(&[1., 2., 3., 4.]).unwrap();
    let receiver = CudaSession::new(0, 32).unwrap();
    let local = receiver.upload(&[2., 0., 0., 3.]).unwrap();
    assert!(matches!(
        receiver.download(&foreign),
        Err(NvidiaError::ForeignBuffer)
    ));
    let shape = GemmShape::new(2, 2, 2).unwrap();
    assert!(matches!(
        receiver.gemm(shape, &foreign, &local),
        Err(NvidiaError::ForeignBuffer)
    ));
    assert!(matches!(
        receiver.gemm(shape, &local, &foreign),
        Err(NvidiaError::ForeignBuffer)
    ));
    // Only one output fits. Rejected calls must leave that capacity available.
    let result = receiver.gemm(shape, &local, &local).unwrap();
    assert_eq!(receiver.download(&result).unwrap(), [4., 0., 0., 9.]);
    assert_eq!(owner.download(&foreign).unwrap(), [1., 2., 3., 4.]);
}

#[test]
#[ignore = "requires real CUDA driver/cuBLAS; hardware validation PENDING"]
fn rectangular_row_and_column_outputs_match_hand_computed_dot_products() {
    let session = CudaSession::new(0, 256).unwrap();
    let a = session.upload(&[1., 2., 3.]).unwrap();
    let b = session.upload(&[1., 2., 3., 4., 5., 6.]).unwrap();
    let row = session
        .gemm(GemmShape::new(1, 2, 3).unwrap(), &a, &b)
        .unwrap();
    // [1*1+2*3+3*5, 1*2+2*4+3*6]
    assert_eq!(session.download(&row).unwrap(), [22., 28.]);
    let c = session.upload(&[2., -1.]).unwrap();
    let column = session
        .gemm(GemmShape::new(3, 1, 2).unwrap(), &b, &c)
        .unwrap();
    // [1*2-2, 3*2-4, 5*2-6]
    assert_eq!(session.download(&column).unwrap(), [0., 2., 4.]);
    session.synchronize().unwrap();
}

#[test]
#[ignore = "requires real CUDA driver/cuBLAS; hardware validation PENDING"]
fn same_input_buffer_is_valid_for_both_read_only_gemm_operands() {
    let session = CudaSession::new(0, 32).unwrap();
    let a = session.upload(&[1., 2., 3., 4.]).unwrap();
    let squared = session
        .gemm(GemmShape::new(2, 2, 2).unwrap(), &a, &a)
        .unwrap();
    // [1*1+2*3, 1*2+2*4; 3*1+4*3, 3*2+4*4]
    assert_eq!(session.download(&squared).unwrap(), [7., 10., 15., 22.]);
    // Output must not overwrite the aliased read-only inputs.
    assert_eq!(session.download(&a).unwrap(), [1., 2., 3., 4.]);
    drop(squared);
    let squared_again = session
        .gemm(GemmShape::new(2, 2, 2).unwrap(), &a, &a)
        .unwrap();
    assert_eq!(
        session.download(&squared_again).unwrap(),
        [7., 10., 15., 22.]
    );
}
