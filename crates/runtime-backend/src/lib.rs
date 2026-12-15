// SPDX-License-Identifier: GPL-2.0-only
//! Capability selection for the synchronous CPU reference execution path.
use runtime_core::{BackendCapabilities, BackendError, DType, Device, Layout, Operation};

#[derive(Clone, Debug, Default)]
pub struct RequiredCapabilities {
    pub dtypes: Vec<DType>,
    pub layouts: Vec<Layout>,
    pub operations: Vec<Operation>,
}

/// Source-level contract, with no binary compatibility promise.
/// Implementations own their buffers and must retain them through completion.
/// `synchronize` returns only when prior work on this session is complete.
/// The current CPU path is synchronous and owns no foreign device resources.
pub trait Backend {
    fn device(&self) -> Device;
    fn capabilities(&self) -> &BackendCapabilities;
    fn synchronize(&self) -> Result<(), BackendError>;
}

#[derive(Debug)]
pub struct BackendSession {
    capabilities: BackendCapabilities,
}
impl Backend for BackendSession {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn capabilities(&self) -> &BackendCapabilities {
        &self.capabilities
    }
    fn synchronize(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

pub struct BackendSelection;
impl BackendSelection {
    pub fn request(
        device: Device,
        required: &RequiredCapabilities,
    ) -> Result<BackendSession, BackendError> {
        if let Device::Nvidia { ordinal } = device {
            if ordinal < 0 {
                return Err(BackendError::InvalidDeviceOrdinal { ordinal });
            }
            return Err(BackendError::UnsupportedDevice(device));
        }
        let capabilities = BackendCapabilities {
            dtypes: vec![DType::F32],
            layouts: vec![Layout::Contiguous],
            operations: vec![
                Operation::Embedding,
                Operation::Linear,
                Operation::RmsNorm,
                Operation::Rope,
                Operation::Attention,
                Operation::SwiGlu,
                Operation::Residual,
                Operation::Logits,
            ],
            max_tensor_bytes: None,
            memory_limit_bytes: None,
            nvidia_device_count: 0,
            supports_cpu: true,
            deterministic: true,
            supports_streams: false,
            allows_cpu_fallback: false,
        };
        for &dtype in &required.dtypes {
            if !capabilities.dtypes.contains(&dtype) {
                return Err(BackendError::UnsupportedDType(dtype));
            }
        }
        for &layout in &required.layouts {
            if !capabilities.layouts.contains(&layout) {
                return Err(BackendError::UnsupportedLayout(layout));
            }
        }
        for &operation in &required.operations {
            capabilities.require_operation(operation)?;
        }
        Ok(BackendSession { capabilities })
    }
}
