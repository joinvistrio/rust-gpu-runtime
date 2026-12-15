// SPDX-License-Identifier: GPL-2.0-only
use crate::{validate_tensor_spec, BackendError, DType, Device, Layout, TensorSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operation {
    Embedding,
    Linear,
    RmsNorm,
    Rope,
    Attention,
    SwiGlu,
    Residual,
    Logits,
}

/// Declarative capabilities, not a device probe or a guarantee of free memory.
/// Lists are independent filters, not a promise that every combination works.
/// Memory limits bound an individual backing allocation; live aggregate budgets
/// and operation-specific constraints remain the backend session's responsibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub dtypes: Vec<DType>,
    pub layouts: Vec<Layout>,
    pub operations: Vec<Operation>,
    pub max_tensor_bytes: Option<u64>,
    pub memory_limit_bytes: Option<u64>,
    pub nvidia_device_count: u32,
    pub supports_cpu: bool,
    pub deterministic: bool,
    pub supports_streams: bool,
    /// Reporting only: validation never performs a fallback.
    pub allows_cpu_fallback: bool,
}

impl BackendCapabilities {
    /// Metadata is validated before checking backend support. A valid nonnegative
    /// ordinal is only known to exist when checked against this capability report.
    pub fn validate_tensor(&self, spec: &TensorSpec) -> Result<(), BackendError> {
        use BackendError::*;
        validate_tensor_spec(spec)?;
        match spec.device {
            Device::Cpu if !self.supports_cpu => return Err(UnsupportedDevice(spec.device)),
            Device::Nvidia { ordinal } if ordinal as u32 >= self.nvidia_device_count => {
                return Err(InvalidDeviceOrdinal { ordinal })
            }
            _ => {}
        }
        if !self.dtypes.contains(&spec.dtype) {
            return Err(UnsupportedDType(spec.dtype));
        }
        if !self.layouts.contains(&spec.layout) {
            return Err(UnsupportedLayout(spec.layout));
        }
        for limit in [self.max_tensor_bytes, self.memory_limit_bytes]
            .into_iter()
            .flatten()
        {
            if spec.storage_bytes > limit {
                return Err(MemoryLimitExceeded {
                    required: spec.storage_bytes,
                    limit,
                });
            }
        }
        Ok(())
    }

    pub fn require_operation(&self, operation: Operation) -> Result<(), BackendError> {
        if self.operations.contains(&operation) {
            Ok(())
        } else {
            Err(BackendError::UnsupportedCapability { operation })
        }
    }
}
