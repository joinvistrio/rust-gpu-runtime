// SPDX-License-Identifier: GPL-2.0-only
//! Metadata only; see the crate's NATIVE.md for explicit linking and trust limits.
use crate::{EmbeddingNormError, EmbeddingNormRequest};

#[cfg(ggml_structural_native)]
mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub fn structural_create(
            vocab: i32,
            hidden: i32,
            count: i32,
            epsilon: f32,
            ids: *const i32,
        ) -> *mut c_void;
        pub fn structural_inspect(graph: *mut c_void) -> i32;
        pub fn structural_destroy(graph: *mut c_void);
    }
}

/// Owns native graph metadata, never tensor payload or a numerical executor.
/// The private handle is deliberately not Send/Sync and cannot be cloned.
pub struct StructuralGraph {
    #[cfg(ggml_structural_native)]
    pointer: std::ptr::NonNull<std::ffi::c_void>,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl StructuralGraph {
    pub const fn available() -> bool {
        cfg!(ggml_structural_native)
    }

    pub(crate) fn build(request: &EmbeddingNormRequest<'_>) -> Result<Self, EmbeddingNormError> {
        #[cfg(ggml_structural_native)]
        {
            let (vocab, hidden, count) = request.shape().dimensions();
            // SAFETY: request has validated lengths, IDs, dimensions and epsilon.
            // The synchronous bridge reads IDs only during create and retains
            // no input pointer. Returned metadata is owned exclusively here.
            let raw = unsafe {
                ffi::structural_create(
                    vocab,
                    hidden,
                    count,
                    request.shape().epsilon(),
                    request.ids().as_ptr(),
                )
            };
            let pointer =
                std::ptr::NonNull::new(raw).ok_or(EmbeddingNormError::NativeGraphFailure)?;
            Ok(Self {
                pointer,
                _thread_bound: std::marker::PhantomData,
            })
        }
        #[cfg(not(ggml_structural_native))]
        {
            let _ = request;
            Err(EmbeddingNormError::ExecutorUnavailable)
        }
    }

    pub fn inspect(&self) -> bool {
        #[cfg(ggml_structural_native)]
        // SAFETY: the private native owner is live for this borrow.
        unsafe {
            ffi::structural_inspect(self.pointer.as_ptr()) == 1
        }
        #[cfg(not(ggml_structural_native))]
        {
            false
        }
    }

    pub fn execute(&self) -> Result<Vec<f32>, EmbeddingNormError> {
        Err(EmbeddingNormError::ExecutorUnavailable)
    }
}

#[cfg(ggml_structural_native)]
impl Drop for StructuralGraph {
    fn drop(&mut self) {
        // SAFETY: exclusive handle from create, no Clone or public raw pointer.
        unsafe { ffi::structural_destroy(self.pointer.as_ptr()) }
    }
}
