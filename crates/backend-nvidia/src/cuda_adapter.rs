// SPDX-License-Identifier: GPL-2.0-only
//! Local-only adapter using cudarc's MIT option and NVIDIA cuBLAS. No kernels.
use crate::{GemmShape, NvidiaError};
use cudarc::{
    cublas::{sys::cublasOperation_t::CUBLAS_OP_N, CudaBlas, Gemm, GemmConfig},
    driver::{CudaContext, CudaSlice, CudaStream},
};
use std::{cell::Cell, rc::Rc, sync::Arc};

fn driver(operation: &'static str, error: impl std::fmt::Debug) -> NvidiaError {
    NvidiaError::Driver {
        operation,
        detail: format!("{error:?}"),
    }
}
fn blas(operation: &'static str, error: impl std::fmt::Debug) -> NvidiaError {
    NvidiaError::Blas {
        operation,
        detail: format!("{error:?}"),
    }
}

struct SessionState {
    blas: CudaBlas,
    stream: Arc<CudaStream>,
    resident: Cell<usize>,
    limit: usize,
}

impl Drop for SessionState {
    fn drop(&mut self) {
        // cuBLAS destruction runs before the stream field is released. A second
        // session may have changed this thread's current CUDA context.
        let _ = self.stream.context().bind_to_thread();
    }
}

/// One private stream/cuBLAS handle. Deliberately neither Send nor Sync.
/// Ordinal is CUDA's visible ordinal, not an nvidia-smi index.
pub struct CudaSession {
    state: Rc<SessionState>,
}

/// Opaque F32 allocation retaining its session and context through destruction.
pub struct CudaBuffer {
    data: CudaSlice<f32>,
    state: Rc<SessionState>,
    bytes: usize,
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        self.state
            .resident
            .set(self.state.resident.get() - self.bytes);
    }
}

impl CudaSession {
    pub fn new(ordinal: u32, memory_limit_bytes: usize) -> Result<Self, NvidiaError> {
        if memory_limit_bytes == 0 {
            return Err(NvidiaError::InvalidMemoryLimit);
        }
        if ordinal > i32::MAX as u32 {
            return Err(NvidiaError::InvalidDeviceOrdinal(ordinal));
        }
        // Library discovery/initialization in cudarc can panic on a missing library
        // or symbol. Translate unwinding initialization failures to a Rust error.
        // No SDK is installed or accepted by this operation.
        std::panic::catch_unwind(|| {
            // SAFETY: only checks library availability via cudarc's loader;
            // libraries must come from the caller's trusted loader paths.
            if !unsafe { cudarc::driver::sys::is_culib_present() } {
                return Err(NvidiaError::MissingLibrary("libcuda.so"));
            }
            if !unsafe { cudarc::cublas::sys::is_culib_present() } {
                return Err(NvidiaError::MissingLibrary("libcublas.so"));
            }
            let context = CudaContext::new(ordinal as usize).map_err(|e| driver("context", e))?;
            let stream = context.new_stream().map_err(|e| driver("stream", e))?;
            let handle = CudaBlas::new(stream.clone()).map_err(|e| blas("create", e))?;
            Ok(Self {
                state: Rc::new(SessionState {
                    blas: handle,
                    stream,
                    resident: Cell::new(0),
                    limit: memory_limit_bytes,
                }),
            })
        })
        .map_err(|_| NvidiaError::LibraryLoadFailure)?
    }

    fn check_size(&self, count: usize) -> Result<usize, NvidiaError> {
        if count == 0 {
            return Err(NvidiaError::InvalidBufferLength);
        }
        let bytes = count
            .checked_mul(4)
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or(NvidiaError::SizeOverflow)?;
        let required = self
            .state
            .resident
            .get()
            .checked_add(bytes)
            .ok_or(NvidiaError::SizeOverflow)?;
        if required > self.state.limit {
            return Err(NvidiaError::MemoryLimitExceeded {
                required,
                limit: self.state.limit,
            });
        }
        Ok(bytes)
    }

    fn own(&self, data: CudaSlice<f32>, bytes: usize) -> CudaBuffer {
        self.state.resident.set(self.state.resident.get() + bytes);
        CudaBuffer {
            data,
            state: self.state.clone(),
            bytes,
        }
    }

    fn check_owner(&self, buffer: &CudaBuffer) -> Result<(), NvidiaError> {
        if !Rc::ptr_eq(&self.state, &buffer.state) {
            return Err(NvidiaError::ForeignBuffer);
        }
        Ok(())
    }

    pub fn allocate_zeros(&self, count: usize) -> Result<CudaBuffer, NvidiaError> {
        let bytes = self.check_size(count)?;
        let data = self
            .state
            .stream
            .alloc_zeros::<f32>(count)
            .map_err(|e| driver("allocate", e))?;
        self.synchronize()?;
        Ok(self.own(data, bytes))
    }

    pub fn upload(&self, values: &[f32]) -> Result<CudaBuffer, NvidiaError> {
        let bytes = self.check_size(values.len())?;
        let data = self
            .state
            .stream
            .clone_htod(values)
            .map_err(|e| driver("host_to_device", e))?;
        self.synchronize()?;
        Ok(self.own(data, bytes))
    }

    pub fn download(&self, buffer: &CudaBuffer) -> Result<Vec<f32>, NvidiaError> {
        self.check_owner(buffer)?;
        let values = self
            .state
            .stream
            .clone_dtoh(&buffer.data)
            .map_err(|e| driver("device_to_host", e))?;
        self.synchronize()?;
        Ok(values)
    }

    pub fn synchronize(&self) -> Result<(), NvidiaError> {
        self.state
            .stream
            .synchronize()
            .map_err(|e| driver("synchronize", e))
    }

    pub fn gemm(
        &self,
        shape: GemmShape,
        a: &CudaBuffer,
        b: &CudaBuffer,
    ) -> Result<CudaBuffer, NvidiaError> {
        self.check_owner(a)?;
        self.check_owner(b)?;
        shape.validate_inputs(a.data.len(), b.data.len())?;
        let mut c = self.allocate_zeros(shape.lengths().2)?;
        let cfg = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m: shape.n,
            n: shape.m,
            k: shape.k,
            alpha: 1.0f32,
            beta: 0.0,
            lda: shape.n,
            ldb: shape.k,
            ldc: shape.n,
        };
        self.state
            .stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver("bind_context", e))?;
        // SAFETY: private shape validates positive i32 dimensions and exact
        // allocation lengths; fresh output cannot alias inputs. All buffers
        // belong to this stream/context and remain owned through synchronization.
        // cuBLAS is column-major: C^T = B^T A^T gives our row-major C = A B.
        unsafe { self.state.blas.gemm(cfg, &b.data, &a.data, &mut c.data) }
            .map_err(|e| blas("sgemm", e))?;
        self.synchronize()?;
        Ok(c)
    }
}
