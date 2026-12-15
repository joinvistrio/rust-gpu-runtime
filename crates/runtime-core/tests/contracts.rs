// SPDX-License-Identifier: GPL-2.0-only
use runtime_core::*;

fn tensor() -> TensorSpec {
    TensorSpec {
        dtype: DType::F32,
        device: Device::Cpu,
        shape: Shape(vec![2, 3]),
        strides: Strides(vec![3, 1]),
        layout: Layout::Contiguous,
        byte_offset: 0,
        storage_bytes: 24,
    }
}

fn caps() -> BackendCapabilities {
    BackendCapabilities {
        dtypes: vec![DType::F32],
        layouts: vec![Layout::Contiguous],
        operations: vec![Operation::Linear],
        max_tensor_bytes: Some(24),
        memory_limit_bytes: Some(48),
        nvidia_device_count: 1,
        supports_cpu: true,
        deterministic: false,
        supports_streams: false,
        allows_cpu_fallback: false,
    }
}

#[test]
fn contiguous_and_scalar_specs_are_valid() {
    assert_eq!(validate_tensor_spec(&tensor()), Ok(()));
    let mut scalar = tensor();
    scalar.shape = Shape(vec![]);
    scalar.strides = Strides(vec![]);
    scalar.storage_bytes = 4;
    assert_eq!(validate_tensor_spec(&scalar), Ok(()));
}

#[test]
fn transposed_and_padded_strides_require_explicit_strided_layout() {
    let mut t = tensor();
    t.strides = Strides(vec![1, 2]);
    assert_eq!(validate_tensor_spec(&t), Err(BackendError::InvalidLayout));
    t.layout = Layout::Strided;
    assert_eq!(validate_tensor_spec(&t), Ok(()));
    t.strides = Strides(vec![4, 1]);
    t.storage_bytes = 28;
    assert_eq!(validate_tensor_spec(&t), Ok(()));
}

#[test]
fn non_positive_dimensions_and_stride_rank_are_rejected() {
    for dimension in [0, -1, i64::MIN] {
        let mut t = tensor();
        t.shape.0[1] = dimension;
        assert_eq!(
            validate_tensor_spec(&t),
            Err(BackendError::InvalidDimension {
                axis: 1,
                value: dimension
            })
        );
    }
    let mut t = tensor();
    t.strides.0.pop();
    assert_eq!(
        validate_tensor_spec(&t),
        Err(BackendError::RankMismatch {
            dimensions: 2,
            strides: 1
        })
    );
}

#[test]
fn checked_arithmetic_rejects_element_byte_and_offset_overflow() {
    for (shape, strides) in [
        (vec![i64::MAX, 3], vec![3, 1]),
        (vec![i64::MAX], vec![1]),
        (vec![2], vec![u64::MAX]),
    ] {
        let mut t = tensor();
        t.shape = Shape(shape);
        t.strides = Strides(strides);
        t.layout = Layout::Strided;
        t.storage_bytes = u64::MAX;
        assert_eq!(validate_tensor_spec(&t), Err(BackendError::SizeOverflow));
    }
    let mut t = tensor();
    t.byte_offset = u64::MAX - 3;
    t.storage_bytes = u64::MAX;
    assert_eq!(validate_tensor_spec(&t), Err(BackendError::SizeOverflow));
}

#[test]
fn alignment_and_backing_storage_are_checked() {
    let mut t = tensor();
    t.byte_offset = 2;
    assert_eq!(
        validate_tensor_spec(&t),
        Err(BackendError::MisalignedOffset {
            offset: 2,
            alignment: 4
        })
    );
    t.byte_offset = 4;
    assert_eq!(
        validate_tensor_spec(&t),
        Err(BackendError::StorageTooSmall {
            required: 28,
            available: 24
        })
    );
    t.storage_bytes = 28;
    assert_eq!(validate_tensor_spec(&t), Ok(()));
}

#[test]
fn overlapping_and_broadcast_views_are_rejected() {
    for strides in [vec![1, 1], vec![0, 1], vec![2, 1]] {
        let mut t = tensor();
        t.layout = Layout::Strided;
        t.strides = Strides(strides);
        assert_eq!(validate_tensor_spec(&t), Err(BackendError::AliasingLayout));
    }
    let mut t = tensor();
    t.shape = Shape(vec![1, 3]);
    t.strides = Strides(vec![0, 1]);
    t.layout = Layout::Strided;
    assert_eq!(validate_tensor_spec(&t), Ok(()));
}

#[test]
fn negative_device_ordinals_fail_before_backend_calls() {
    let mut t = tensor();
    t.device = Device::Nvidia { ordinal: -1 };
    assert_eq!(
        validate_tensor_spec(&t),
        Err(BackendError::InvalidDeviceOrdinal { ordinal: -1 })
    );
}

#[test]
fn capability_validation_reports_exact_unsupported_categories() {
    let c = caps();
    assert_eq!(c.validate_tensor(&tensor()), Ok(()));
    let mut t = tensor();
    t.dtype = DType::BF16;
    assert_eq!(
        c.validate_tensor(&t),
        Err(BackendError::UnsupportedDType(DType::BF16))
    );
    t = tensor();
    t.layout = Layout::Strided;
    assert_eq!(
        c.validate_tensor(&t),
        Err(BackendError::UnsupportedLayout(Layout::Strided))
    );
    t = tensor();
    t.device = Device::Nvidia { ordinal: 1 };
    assert_eq!(
        c.validate_tensor(&t),
        Err(BackendError::InvalidDeviceOrdinal { ordinal: 1 })
    );
    t.device = Device::Nvidia { ordinal: 0 };
    assert_eq!(c.validate_tensor(&t), Ok(()));
    assert_eq!(
        c.require_operation(Operation::Attention),
        Err(BackendError::UnsupportedCapability {
            operation: Operation::Attention
        })
    );
    assert_eq!(c.require_operation(Operation::Linear), Ok(()));
}

#[test]
fn capabilities_enforce_byte_limits_and_cpu_availability() {
    let mut c = caps();
    c.max_tensor_bytes = Some(23);
    assert_eq!(
        c.validate_tensor(&tensor()),
        Err(BackendError::MemoryLimitExceeded {
            required: 24,
            limit: 23
        })
    );
    c.max_tensor_bytes = None;
    c.memory_limit_bytes = Some(23);
    assert_eq!(
        c.validate_tensor(&tensor()),
        Err(BackendError::MemoryLimitExceeded {
            required: 24,
            limit: 23
        })
    );
    c.memory_limit_bytes = None;
    c.supports_cpu = false;
    assert_eq!(
        c.validate_tensor(&tensor()),
        Err(BackendError::UnsupportedDevice(Device::Cpu))
    );
}

#[test]
fn dtype_widths_determine_required_bytes() {
    for (dtype, bytes) in [
        (DType::F32, 24),
        (DType::F64, 48),
        (DType::F16, 12),
        (DType::BF16, 12),
        (DType::I64, 48),
        (DType::U32, 24),
        (DType::U8, 6),
    ] {
        let mut t = tensor();
        t.dtype = dtype;
        t.storage_bytes = bytes;
        assert_eq!(validate_tensor_spec(&t), Ok(()));
        t.storage_bytes -= 1;
        assert_eq!(
            validate_tensor_spec(&t),
            Err(BackendError::StorageTooSmall {
                required: bytes,
                available: bytes - 1
            })
        );
    }
}
