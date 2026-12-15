// SPDX-License-Identifier: GPL-2.0-only
use crate::BackendError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
    I64,
    U32,
    U8,
}

impl DType {
    pub const fn size_bytes(self) -> u64 {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::U32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::U8 => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Nvidia { ordinal: i32 },
}

/// Signed fixed-width dimensions permit validation of malformed serialized input.
/// An empty shape denotes a scalar; zero-sized dimensions are unsupported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape(pub Vec<i64>);

/// Element strides (not bytes). Negative strides are not representable/supported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strides(pub Vec<u64>);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    Contiguous,
    Strided,
}

/// Metadata only, with no storage ownership or backend handles.
/// `storage_bytes` is the whole backing allocation; `byte_offset` locates the view.
/// Validation cannot establish actual pointer alignment or cross-tensor aliasing:
/// the backend must check those against its owned buffer before execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub dtype: DType,
    pub device: Device,
    pub shape: Shape,
    pub strides: Strides,
    pub layout: Layout,
    pub byte_offset: u64,
    pub storage_bytes: u64,
}

/// Validates arithmetic, alignment, storage bounds and non-overlap without a device.
/// Strided views must satisfy the conservative sorted-stride non-overlap rule:
/// each non-singleton stride covers the complete span of smaller-stride axes.
/// Some exotic non-overlapping views are deliberately rejected. Singleton strides
/// are ignored, including for row-major contiguity. Broadcast views are rejected.
pub fn validate_tensor_spec(spec: &TensorSpec) -> Result<(), BackendError> {
    use BackendError::*;
    if let Device::Nvidia { ordinal } = spec.device {
        if ordinal < 0 {
            return Err(InvalidDeviceOrdinal { ordinal });
        }
    }
    if spec.shape.0.len() != spec.strides.0.len() {
        return Err(RankMismatch {
            dimensions: spec.shape.0.len(),
            strides: spec.strides.0.len(),
        });
    }
    let mut elements = 1u64;
    for (axis, &value) in spec.shape.0.iter().enumerate() {
        if value <= 0 {
            return Err(InvalidDimension { axis, value });
        }
        elements = elements.checked_mul(value as u64).ok_or(SizeOverflow)?;
    }
    let width = spec.dtype.size_bytes();
    let _logical_bytes = elements.checked_mul(width).ok_or(SizeOverflow)?;
    if !spec.byte_offset.is_multiple_of(width) {
        return Err(MisalignedOffset {
            offset: spec.byte_offset,
            alignment: width,
        });
    }
    let mut span = 1u64;
    let mut axes: Vec<_> = spec
        .shape
        .0
        .iter()
        .zip(&spec.strides.0)
        .filter(|(dim, _)| **dim > 1)
        .collect();
    axes.sort_unstable_by_key(|(_, stride)| **stride);
    for (&dim, &stride) in axes {
        if stride < span {
            return Err(AliasingLayout);
        }
        span = span
            .checked_add((dim as u64 - 1).checked_mul(stride).ok_or(SizeOverflow)?)
            .ok_or(SizeOverflow)?;
    }
    let required = span
        .checked_mul(width)
        .and_then(|bytes| spec.byte_offset.checked_add(bytes))
        .ok_or(SizeOverflow)?;
    if spec.layout == Layout::Contiguous {
        let mut expected = 1u64;
        for (&dim, &stride) in spec.shape.0.iter().zip(&spec.strides.0).rev() {
            if dim > 1 && stride != expected {
                return Err(InvalidLayout);
            }
            expected = expected.checked_mul(dim as u64).ok_or(SizeOverflow)?;
        }
    }
    if required > spec.storage_bytes {
        return Err(StorageTooSmall {
            required,
            available: spec.storage_bytes,
        });
    }
    Ok(())
}
