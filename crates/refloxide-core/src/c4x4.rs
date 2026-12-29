//! Fixed-size 4x4 complex helpers for the general and R-matrix kernels.
//!
//! Generic over [`Real`] so the same arithmetic can be evaluated in `f32`
//! for precision studies and ported one-to-one to GPU backends.

use num_complex::Complex;

use crate::real::Real;

/// Stack-allocated 4x4 complex matrix in row-major `[row][col]` layout.
pub type Mat4<T> = [[Complex<T>; 4]; 4];

#[inline]
pub fn zero<T: Real>() -> Complex<T> {
    Complex::new(T::zero(), T::zero())
}

#[inline]
pub fn mul<T: Real>(a: &Mat4<T>, b: &Mat4<T>, out: &mut Mat4<T>) {
    for i in 0..4 {
        for j in 0..4 {
            let mut s = zero();
            for k in 0..4 {
                s += a[i][k] * b[k][j];
            }
            out[i][j] = s;
        }
    }
}
