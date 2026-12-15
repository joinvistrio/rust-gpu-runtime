// SPDX-License-Identifier: GPL-2.0-only
//! Backend-independent tensor metadata and capability contracts.
#![forbid(unsafe_code)]

pub mod capability;
pub mod error;
pub mod tensor;

pub use capability::{BackendCapabilities, Operation};
pub use error::BackendError;
pub use tensor::{validate_tensor_spec, DType, Device, Layout, Shape, Strides, TensorSpec};
