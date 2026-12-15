// SPDX-License-Identifier: GPL-2.0-only
use crate::NvidiaError;

/// Contiguous row-major A[m,k] * B[k,n] = C[m,n], F32 only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmShape {
    pub(crate) m: i32,
    pub(crate) n: i32,
    pub(crate) k: i32,
    lengths: (usize, usize, usize),
}

impl GemmShape {
    pub fn new(m: usize, n: usize, k: usize) -> Result<Self, NvidiaError> {
        if [m, n, k].iter().any(|&d| d == 0 || d > i32::MAX as usize) {
            return Err(NvidiaError::InvalidGemmDimensions);
        }
        let size = |a: usize, b: usize| {
            let count = a.checked_mul(b).ok_or(NvidiaError::SizeOverflow)?;
            count
                .checked_mul(4)
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .ok_or(NvidiaError::SizeOverflow)?;
            Ok(count)
        };
        Ok(Self {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            lengths: (size(m, k)?, size(k, n)?, size(m, n)?),
        })
    }

    pub fn lengths(self) -> (usize, usize, usize) {
        self.lengths
    }

    pub fn validate_inputs(self, a: usize, b: usize) -> Result<(), NvidiaError> {
        if (a, b) != (self.lengths.0, self.lengths.1) {
            return Err(NvidiaError::InvalidBufferLength);
        }
        Ok(())
    }
}
