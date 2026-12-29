//! Reusable numerical kernels for transfer-matrix solvers.
//!
//! This module has no dependency on any solver.

mod inverse4;

pub use inverse4::inverse_4x4;
