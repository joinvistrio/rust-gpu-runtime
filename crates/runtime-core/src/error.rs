// SPDX-License-Identifier: GPL-2.0-only
use crate::{DType, Device, Layout, Operation};

/// Structured failures at the metadata/backend boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendError {
    InvalidDimension {
        axis: usize,
        value: i64,
    },
    RankMismatch {
        dimensions: usize,
        strides: usize,
    },
    SizeOverflow,
    InvalidLayout,
    /// Includes layouts whose non-overlap cannot be established by this contract.
    AliasingLayout,
    MisalignedOffset {
        offset: u64,
        alignment: u64,
    },
    StorageTooSmall {
        required: u64,
        available: u64,
    },
    InvalidDeviceOrdinal {
        ordinal: i32,
    },
    UnsupportedDevice(Device),
    UnsupportedDType(DType),
    UnsupportedLayout(Layout),
    UnsupportedCapability {
        operation: Operation,
    },
    MemoryLimitExceeded {
        required: u64,
        limit: u64,
    },
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for BackendError {}
