//! Inverse of a 4x4 complex matrix by Laplace expansion in 2x2 minors.

use num_complex::Complex;

use crate::c4x4::Mat4;
use crate::real::Real;

/// Inverse of a row-major 4x4 matrix, generic over precision.
///
/// Expands along the top and bottom row pairs: with `s` the six minors of
/// rows 0-1 and `c` the complementary minors of rows 2-3, the determinant is
/// their signed sum and every cofactor is a sum of three products.
///
/// # Returns
/// `None` when the determinant magnitude is below `T::epsilon()^2`.
pub fn inverse_4x4<T: Real>(m: &Mat4<T>) -> Option<Mat4<T>> {
    // Minor of rows `(r, r + 1)` and columns `(i, j)`.
    let minor = |r: usize, i: usize, j: usize| m[r][i] * m[r + 1][j] - m[r][j] * m[r + 1][i];
    let pairs = |r: usize| {
        [
            minor(r, 0, 1),
            minor(r, 0, 2),
            minor(r, 0, 3),
            minor(r, 1, 2),
            minor(r, 1, 3),
            minor(r, 2, 3),
        ]
    };
    let [s01, s02, s03, s12, s13, s23] = pairs(0);
    let [c01, c02, c03, c12, c13, c23] = pairs(2);
    let det = s01 * c23 - s02 * c13 + s03 * c12 + s12 * c03 - s13 * c02 + s23 * c01;
    if det.norm() < T::epsilon() * T::epsilon() {
        return None;
    }
    let inv = Complex::new(T::one(), T::zero()) / det;
    // Cofactor columns: row `r` of `m` against the minors of the other pair.
    let column = |r: usize, [p01, p02, p03, p12, p13, p23]: [Complex<T>; 6], sign: Complex<T>| {
        let a = &m[r];
        [
            (a[1] * p23 - a[2] * p13 + a[3] * p12) * sign,
            (a[2] * p03 - a[0] * p23 - a[3] * p02) * sign,
            (a[0] * p13 - a[1] * p03 + a[3] * p01) * sign,
            (a[1] * p02 - a[0] * p12 - a[2] * p01) * sign,
        ]
    };
    let (s, c) = (
        [s01, s02, s03, s12, s13, s23],
        [c01, c02, c03, c12, c13, c23],
    );
    let columns = [
        column(1, c, inv),
        column(0, c, -inv),
        column(3, s, inv),
        column(2, s, -inv),
    ];
    let mut out = [[inv; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = columns[j][i];
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c4x4::mul;

    #[test]
    fn inverse_times_matrix_is_identity() {
        let c = Complex::<f64>::new;
        let m = [
            [c(1.2, 0.1), c(0.3, -0.2), c(0.0, 0.5), c(0.7, 0.0)],
            [c(-0.1, 0.4), c(1.0, 0.0), c(0.2, 0.2), c(0.0, -0.3)],
            [c(0.4, -0.1), c(0.1, 0.1), c(1.5, 0.2), c(0.0, 0.1)],
            [c(0.0, 0.2), c(0.3, -0.4), c(-0.2, 0.1), c(0.9, 0.0)],
        ];
        let inv = inverse_4x4(&m).expect("non-singular");
        for (a, b) in [(&m, &inv), (&inv, &m)] {
            let mut p = m;
            mul(a, b, &mut p);
            for (i, row) in p.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((v - want).norm() < 1e-14, "[{i}][{j}] = {v}");
                }
            }
        }
    }

    #[test]
    fn singular_matrix_has_no_inverse() {
        let one = Complex::new(1.0, 0.0);
        assert!(inverse_4x4(&[[one; 4]; 4]).is_none());
    }
}
