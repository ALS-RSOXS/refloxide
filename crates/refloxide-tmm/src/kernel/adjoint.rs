//! Reverse-mode derivative of the decoupled uniaxial recursion.
//!
//! [`solve_point_recursive_vjp`] evaluates [`super::solve_point_recursive`]
//! and the gradient of `L = w_pp R_pp + w_ss R_ss` with respect to `q` and
//! every layer record (a vector-Jacobian product) in two sweeps: the
//! recursion bottom up, storing the amplitudes that enter each interface
//! from below, then the adjoint top down, recomputing each layer's modes.
//! One point costs about two forward evaluations, independent of the number
//! of parameters, and the only storage is two complex numbers per row.
//!
//! Adjoints of complex intermediates are holomorphic: `w_bar = dL/dw` with
//! `dL = 2 Re(w_bar dw)`, so for a complex input `c` the real derivatives are
//! `dL/dRe c = 2 Re(c_bar)` and `dL/dIm c = -2 Im(c_bar)`. Conventions match
//! [`super::solve_point_recursive_jvp`]: no `q` gradient where `|q/2| > k0`
//! (strict), and none through a reflectance clipped at `R > 1` (strict).

use num_complex::Complex;

use super::{clip, csqrt, exp_pair, grazing_reflectance, vanishes, LayerCoeffs, Real};

/// Gradient of `L` with respect to one layer record.
///
/// `chi_o` and `chi_e` hold the holomorphic adjoint `dL/dchi`
/// (`dL = 2 Re(chi_bar dchi)`); `thickness` and `sigma` hold `dL/dd` and
/// `dL/dsigma`. The fronting's thickness and sigma and the backing's
/// thickness do not enter the recursion and stay zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LayerGrad<T: Real> {
    /// `dL/dchi_o`, holomorphic.
    pub chi_o: Complex<T>,
    /// `dL/dchi_e`, holomorphic.
    pub chi_e: Complex<T>,
    /// `dL/dthickness` in `1/Angstrom`.
    pub thickness: T,
    /// `dL/dsigma` in `1/Angstrom`.
    pub sigma: T,
}

/// Mode quantities of one layer at one q-point.
#[derive(Clone, Copy)]
struct Modes<T: Real> {
    e_o: Complex<T>,
    one_nu: Complex<T>,
    k_o: Complex<T>,
    k_e: Complex<T>,
    z: Complex<T>,
    x_e: Complex<T>,
    pi: Complex<T>,
}

/// Holomorphic adjoints of one layer's mode quantities and inputs.
#[derive(Clone, Copy)]
struct ModesAdj<T: Real> {
    k_o: Complex<T>,
    k_e: Complex<T>,
    z: Complex<T>,
    x_e: Complex<T>,
    pi: Complex<T>,
    chi_o: Complex<T>,
    chi_e: Complex<T>,
}

impl<T: Real> ModesAdj<T> {
    fn zero() -> Self {
        let z = Complex::new(T::zero(), T::zero());
        Self {
            k_o: z,
            k_e: z,
            z,
            x_e: z,
            pi: z,
            chi_o: z,
            chi_e: z,
        }
    }
}

/// Interface coefficients and the factors their adjoints reuse.
struct Interface<T: Real> {
    r_s: Complex<T>,
    r_p: Complex<T>,
    /// `r_s / (chi_o[above] - chi_o[below])`.
    c_s: Complex<T>,
    /// `r_p / num`, with `num` the numerator of the `z` difference.
    c_p: Complex<T>,
    /// `k_o[above] + k_o[below]`.
    s: Complex<T>,
    /// `z[above] + z[below]`.
    z: Complex<T>,
}

#[inline(always)]
fn modes<T: Real>(l: &LayerCoeffs<T>, kzv2: T, k0sq: T) -> Modes<T> {
    let one = Complex::new(T::one(), T::zero());
    let e_o = one + l.chi_o;
    let one_nu = one + (l.chi_e - l.chi_o) / e_o;
    let x_e = l.chi_e * k0sq + kzv2;
    let k_o = csqrt(l.chi_o * k0sq + kzv2);
    let k_e = if l.chi_o == l.chi_e {
        k_o
    } else {
        csqrt(one_nu * x_e) / one_nu
    };
    Modes {
        e_o,
        one_nu,
        k_o,
        k_e,
        z: k_e / e_o,
        x_e,
        pi: l.chi_o + l.chi_e + l.chi_o * l.chi_e,
    }
}

/// Fresnel coefficients between row `a` (above) and row `b` (below).
#[inline(always)]
fn interface<T: Real>(
    la: &LayerCoeffs<T>,
    ma: &Modes<T>,
    lb: &LayerCoeffs<T>,
    mb: &Modes<T>,
    k0sq: T,
) -> Interface<T> {
    let one = Complex::new(T::one(), T::zero());
    let s2 = T::lit(-2.0) * lb.sigma * lb.sigma;
    let s = ma.k_o + mb.k_o;
    let (rough_s, rough_p) = exp_pair(ma.k_o * mb.k_o * s2, ma.k_e * mb.k_e * s2);
    let c_s = rough_s * k0sq / (s * s);
    let num = (la.chi_e - lb.chi_e) * k0sq + ma.x_e * mb.pi - mb.x_e * ma.pi;
    let z = ma.z + mb.z;
    let c_p = rough_p / ((one + ma.pi) * (one + mb.pi) * z * z);
    Interface {
        r_s: (la.chi_o - lb.chi_o) * c_s,
        r_p: num * c_p,
        c_s,
        c_p,
        s,
        z,
    }
}

/// `exp(2 i k d)` of both polarizations with `two_d = 2 d`.
#[inline(always)]
fn phases<T: Real>(m: &Modes<T>, two_d: T) -> (Complex<T>, Complex<T>) {
    let turn = |k: Complex<T>| Complex::new(-k.im * two_d, k.re * two_d);
    exp_pair(turn(m.k_o), turn(m.k_e))
}

/// Pulls a finished mode adjoint back to the layer's `chi` and to `kzv2`.
#[inline(always)]
fn finish<T: Real>(
    l: &LayerCoeffs<T>,
    m: &Modes<T>,
    a: &ModesAdj<T>,
    k0sq: T,
    out: &mut LayerGrad<T>,
    kzv2_bar: &mut Complex<T>,
) {
    let one = Complex::new(T::one(), T::zero());
    let two = T::lit(2.0);
    let k_e_bar = a.k_e + a.z / m.e_o;
    let e_o_bar = -a.z * m.z / m.e_o;
    // k_e = sqrt(b) / (1 + nu) with b = (1 + nu) x_e.
    // A root of exactly zero passes no adjoint (`csqrt`'s zero gradient at
    // `z == 0`), so a mode at `kz = 0` (vacuum at `q = 0`) stays finite.
    let zero = Complex::new(T::zero(), T::zero());
    let b_bar = if m.k_e == zero {
        zero
    } else {
        k_e_bar / (m.k_e * m.one_nu * m.one_nu * two)
    };
    let nu_bar = b_bar * m.x_e - k_e_bar * m.k_e / m.one_nu;
    let x_e_bar = a.x_e + b_bar * m.one_nu;
    let a_bar = if m.k_o == zero {
        zero
    } else {
        a.k_o / (m.k_o * two)
    };
    out.chi_o += a.chi_o + a_bar * k0sq - nu_bar / m.e_o + e_o_bar
        - nu_bar * (m.one_nu - one) / m.e_o
        + a.pi * (one + l.chi_e);
    out.chi_e += a.chi_e + x_e_bar * k0sq + nu_bar / m.e_o + a.pi * (one + l.chi_o);
    *kzv2_bar += a_bar + x_e_bar;
}

/// Reflectance and the gradient of its weighted sum at one q-point.
///
/// # Parameters
/// - `q`, `k0`, `layers`: as in [`super::solve_point_recursive`].
/// - `weights`: `[w_pp, w_ss]` in `L = w_pp R_pp + w_ss R_ss`.
/// - `scratch`: amplitude storage, grown to `layers.len()` and reused; one
///   buffer per thread serves any number of points.
/// - `grad`: per-row accumulator, length `layers.len()`; this point's
///   gradient is added to it, so many points reduce into one buffer.
///
/// # Returns
/// `([R_pp, R_ss], dL/dq)`, each `R` clamped to at most one.
///
/// Where the fronting's `kz` is zero (vacuum at `q = 0`), `R = 1` and the
/// gradient is zero. Elsewhere a root of exactly zero passes no adjoint.
/// Panics if `grad` is shorter than `layers`.
pub fn solve_point_recursive_vjp<T: Real>(
    q: T,
    k0: T,
    layers: &[LayerCoeffs<T>],
    weights: [T; 2],
    scratch: &mut Vec<[Complex<T>; 2]>,
    grad: &mut [LayerGrad<T>],
) -> ([T; 2], T) {
    let half = q * T::lit(0.5);
    let kz = half.max(-k0).min(k0);
    let (r, dkz) = solve_kz_recursive_vjp(kz, k0, layers, weights, scratch, grad);
    let dq = if half.abs() > k0 {
        T::zero()
    } else {
        dkz * T::lit(0.5)
    };
    (r, dq)
}

/// [`solve_point_recursive_vjp`] at a given vacuum `kz`, which may exceed `k0`
/// (see [`super::solve_kz_hoisted`]); returns `dL/dkz` instead of `dL/dq`.
pub fn solve_kz_recursive_vjp<T: Real>(
    kz: T,
    k0: T,
    layers: &[LayerCoeffs<T>],
    weights: [T; 2],
    scratch: &mut Vec<[Complex<T>; 2]>,
    grad: &mut [LayerGrad<T>],
) -> ([T; 2], T) {
    let n = layers.len();
    debug_assert!(n >= 2, "at least fronting and backing rows");
    debug_assert!(grad.len() >= n, "grad shorter than layers");
    let zero = Complex::new(T::zero(), T::zero());
    let one = Complex::new(T::one(), T::zero());
    let two = T::lit(2.0);
    if scratch.len() < n {
        scratch.resize(n, [zero; 2]);
    }
    let (kzv2, k0sq) = (kz * kz, k0 * k0);
    // Propagation through row `i`; the backing has none.
    let two_d = |i: usize| {
        if i + 1 < n {
            layers[i].thickness * two
        } else {
            T::zero()
        }
    };

    // Bottom-up recursion; scratch[i] holds the amplitudes entering
    // interface i (between rows i - 1 and i) from below.
    let mut mb = modes(&layers[n - 1], kzv2, k0sq);
    let (mut x_s, mut x_p) = (zero, zero);
    for i in (1..n).rev() {
        let ma = modes(&layers[i - 1], kzv2, k0sq);
        let f = interface(&layers[i - 1], &ma, &layers[i], &mb, k0sq);
        scratch[i] = [x_s, x_p];
        let (u_s, u_p) = if i + 1 < n {
            let (ph_s, ph_p) = phases(&mb, two_d(i));
            (x_s * ph_s, x_p * ph_p)
        } else {
            (zero, zero)
        };
        x_s = (f.r_s + u_s) / (one + f.r_s * u_s);
        x_p = (f.r_p + u_p) / (one + f.r_p * u_p);
        mb = ma;
    }
    // `mb` holds the fronting's modes here. With no normal wavevector there,
    // `R` is constant and the channel passes no gradient.
    let (dead_p, dead_s) = (vanishes(mb.k_e), vanishes(mb.k_o));
    let r_pp = if dead_p {
        grazing_reflectance(layers.iter().map(|l| l.chi_e))
    } else {
        x_p.norm_sqr()
    };
    let r_ss = if dead_s {
        grazing_reflectance(layers.iter().map(|l| l.chi_o))
    } else {
        x_s.norm_sqr()
    };
    if dead_p && dead_s {
        return ([r_pp, r_ss], T::zero());
    }
    let mut xb_s = if dead_s || r_ss > T::one() {
        zero
    } else {
        x_s.conj() * weights[1]
    };
    let mut xb_p = if dead_p || r_pp > T::one() {
        zero
    } else {
        x_p.conj() * weights[0]
    };

    // Top-down adjoint; row i - 1 is finished once interface i is done.
    let mut ma = modes(&layers[0], kzv2, k0sq);
    let mut aa = ModesAdj::zero();
    let mut kzv2_bar = zero;
    for i in 1..n {
        let (la, lb) = (&layers[i - 1], &layers[i]);
        let mb = modes(lb, kzv2, k0sq);
        let mut ab = ModesAdj::zero();
        let f = interface(la, &ma, lb, &mb, k0sq);
        let d2 = two_d(i);
        let (ph_s, ph_p) = if i + 1 < n {
            phases(&mb, d2)
        } else {
            (zero, zero)
        };
        let (u_s, u_p) = (scratch[i][0] * ph_s, scratch[i][1] * ph_p);
        let (den_s, den_p) = (one + f.r_s * u_s, one + f.r_p * u_p);
        let (is, ip) = (xb_s / (den_s * den_s), xb_p / (den_p * den_p));
        let (rb_s, ub_s) = (is * (one - u_s * u_s), is * (one - f.r_s * f.r_s));
        let (rb_p, ub_p) = (ip * (one - u_p * u_p), ip * (one - f.r_p * f.r_p));
        // Phase through row i: d(u)/d(k) = u 2 i d, d(u)/d(d) = u 2 i k.
        let (t_s, t_p) = (ub_s * u_s, ub_p * u_p);
        let i_two_d = Complex::new(T::zero(), d2);
        ab.k_o += t_s * i_two_d;
        ab.k_e += t_p * i_two_d;
        if i + 1 < n {
            grad[i].thickness += T::lit(-4.0) * (t_s * mb.k_o + t_p * mb.k_e).im;
        }
        xb_s = ub_s * ph_s;
        xb_p = ub_p * ph_p;
        // r_s = (chi_o[a] - chi_o[b]) c_s.
        let s2 = T::lit(-2.0) * lb.sigma * lb.sigma;
        let two_over_s = Complex::new(two, T::zero()) / f.s;
        aa.chi_o += rb_s * f.c_s;
        ab.chi_o -= rb_s * f.c_s;
        let rr = rb_s * f.r_s;
        aa.k_o += rr * (mb.k_o * s2 - two_over_s);
        ab.k_o += rr * (ma.k_o * s2 - two_over_s);
        // r_p = num c_p.
        let nb = rb_p * f.c_p;
        aa.chi_e += nb * k0sq;
        ab.chi_e -= nb * k0sq;
        aa.x_e += nb * mb.pi;
        ab.x_e -= nb * ma.pi;
        let rp = rb_p * f.r_p;
        aa.pi -= nb * mb.x_e + rp / (one + ma.pi);
        ab.pi += nb * ma.x_e - rp / (one + mb.pi);
        let two_over_z = Complex::new(two, T::zero()) / f.z;
        aa.z -= rp * two_over_z;
        ab.z -= rp * two_over_z;
        aa.k_e += rp * mb.k_e * s2;
        ab.k_e += rp * ma.k_e * s2;
        grad[i].sigma += T::lit(-8.0) * lb.sigma * (rr * ma.k_o * mb.k_o + rp * ma.k_e * mb.k_e).re;
        finish(la, &ma, &aa, k0sq, &mut grad[i - 1], &mut kzv2_bar);
        ma = mb;
        aa = ab;
    }
    finish(
        &layers[n - 1],
        &ma,
        &aa,
        k0sq,
        &mut grad[n - 1],
        &mut kzv2_bar,
    );
    let dkz = T::lit(4.0) * kzv2_bar.re * kz;
    ([clip(r_pp), clip(r_ss)], dkz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::solve_point_recursive_jvp;

    type C = Complex<f64>;

    /// SplitMix64 draws in `[lo, hi)`.
    fn rng(seed: u64) -> impl FnMut(f64, f64) -> f64 {
        let mut state = seed;
        move |lo, hi| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            lo + (hi - lo) * ((z >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    fn row(chi_o: C, chi_e: C, thickness: f64, sigma: f64) -> LayerCoeffs<f64> {
        LayerCoeffs {
            chi_o,
            chi_e,
            thickness,
            sigma,
        }
    }

    /// Vacuum fronting, `n_film` absorbing uniaxial slabs, isotropic backing.
    fn seeded_stack(n_film: usize, seed: u64) -> Vec<LayerCoeffs<f64>> {
        let mut uniform = rng(seed);
        let chi = |n: C| (n * -2.0).conj();
        let zero = C::new(0.0, 0.0);
        let mut stack = vec![row(zero, zero, 0.0, 0.0)];
        for j in 1..n_film + 2 {
            let n_o = C::new(uniform(1e-4, 5e-3), uniform(1e-5, 3e-3));
            let mut n_e = C::new(uniform(1e-4, 5e-3), uniform(1e-5, 3e-3));
            let backing = j == n_film + 1;
            if backing {
                n_e = n_o;
            }
            let thickness = if backing { 0.0 } else { uniform(10.0, 200.0) };
            stack.push(row(chi(n_o), chi(n_e), thickness, uniform(0.0, 5.0)));
        }
        stack
    }

    /// Reverse pass over `qs` against the JVP contracted with `w`, per parameter kind.
    ///
    /// Returns the reverse-pass `dL/dq` per point.
    fn check_against_jvp(k0: f64, stack: &[LayerCoeffs<f64>], qs: &[f64], w: [f64; 2]) -> Vec<f64> {
        let n = stack.len();
        let mut grad = vec![LayerGrad::default(); n];
        let mut scratch = Vec::new();
        let mut dq = Vec::new();
        for &q in qs {
            let (r, g) = solve_point_recursive_vjp(q, k0, stack, w, &mut scratch, &mut grad);
            let flat = vec![row(C::new(0.0, 0.0), C::new(0.0, 0.0), 0.0, 0.0); n];
            let (r_jvp, _) = solve_point_recursive_jvp(q, 0.0, k0, stack, &flat);
            for c in 0..2 {
                assert!((r[c] - r_jvp[c]).abs() <= 1e-12 * r_jvp[c], "q={q}: value");
            }
            dq.push(g);
        }
        let contract = |dl: &[LayerCoeffs<f64>], dq: f64, qs: &[f64]| -> f64 {
            qs.iter()
                .map(|&q| {
                    let d = solve_point_recursive_jvp(q, dq, k0, stack, dl).1;
                    w[0] * d[0] + w[1] * d[1]
                })
                .sum()
        };
        type Kind = (
            &'static str,
            fn(&mut LayerCoeffs<f64>),
            fn(&LayerGrad<f64>) -> f64,
        );
        let kinds: [Kind; 6] = [
            (
                "chi_o.re",
                |l| l.chi_o = C::new(1.0, 0.0),
                |g| 2.0 * g.chi_o.re,
            ),
            (
                "chi_o.im",
                |l| l.chi_o = C::new(0.0, 1.0),
                |g| -2.0 * g.chi_o.im,
            ),
            (
                "chi_e.re",
                |l| l.chi_e = C::new(1.0, 0.0),
                |g| 2.0 * g.chi_e.re,
            ),
            (
                "chi_e.im",
                |l| l.chi_e = C::new(0.0, 1.0),
                |g| -2.0 * g.chi_e.im,
            ),
            ("thickness", |l| l.thickness = 1.0, |g| g.thickness),
            ("sigma", |l| l.sigma = 1.0, |g| g.sigma),
        ];
        for (name, bump, read) in kinds {
            let mut pairs = Vec::new();
            for j in 0..n {
                let mut dl = vec![row(C::new(0.0, 0.0), C::new(0.0, 0.0), 0.0, 0.0); n];
                bump(&mut dl[j]);
                pairs.push((read(&grad[j]), contract(&dl, 0.0, qs)));
            }
            let scale = pairs.iter().map(|p| p.1.abs()).fold(0.0, f64::max);
            for (j, (got, want)) in pairs.into_iter().enumerate() {
                assert!(got.is_finite(), "{name} layer {j}: {got}");
                assert!(
                    (got - want).abs() <= 1e-9 * scale,
                    "{name} layer {j}: reverse {got:e} jvp {want:e} (scale {scale:e})"
                );
            }
        }
        let flat = vec![row(C::new(0.0, 0.0), C::new(0.0, 0.0), 0.0, 0.0); n];
        let want: Vec<f64> = qs
            .iter()
            .map(|&q| contract(&flat, 1.0, std::slice::from_ref(&q)))
            .collect();
        let scale = want.iter().map(|x| x.abs()).fold(0.0, f64::max);
        for (i, (&got, &want)) in dq.iter().zip(&want).enumerate() {
            assert!(
                (got - want).abs() <= 1e-9 * scale,
                "q[{i}]={}: reverse {got:e} jvp {want:e}",
                qs[i]
            );
        }
        dq
    }

    #[test]
    fn vjp_matches_jvp_contraction() {
        let k0 = refloxide_core::wavenumber(270.0);
        let stack = seeded_stack(6, 0x5EED);
        let mut qs: Vec<f64> = (0..16).map(|i| 0.005 + 0.245 * i as f64 / 15.0).collect();
        qs.push(2.0 * k0);
        qs.push(2.5 * k0);
        let dq = check_against_jvp(k0, &stack, &qs, [0.7, 1.3]);
        assert_eq!(dq[17], 0.0, "q beyond 2 k0 gets no gradient");
        assert_ne!(dq[16], 0.0, "the tie q = 2 k0 passes the gradient");
    }

    #[test]
    fn vjp_edge_stacks_are_finite() {
        let k0 = refloxide_core::wavenumber(285.0);
        let qs: Vec<f64> = (0..8).map(|i| 0.01 + 0.03 * i as f64).collect();
        let full = seeded_stack(4, 7);
        // Two rows: fronting and backing only.
        let two = vec![full[0], full[5]];
        check_against_jvp(k0, &two, &qs, [0.7, 1.3]);
        // Identical neighbours, one `sigma = 0` slab and one `thickness = 0` slab.
        let mut edge = full.clone();
        edge[2] = edge[1];
        edge[3].sigma = 0.0;
        edge[4].thickness = 0.0;
        let mut grad = vec![LayerGrad::default(); edge.len()];
        let mut scratch = Vec::new();
        for &q in &qs {
            let (r, dq) =
                solve_point_recursive_vjp(q, k0, &edge, [1.0, 1.0], &mut scratch, &mut grad);
            assert!(r.iter().all(|x| x.is_finite()) && dq.is_finite(), "q={q}");
        }
        for (j, g) in grad.iter().enumerate() {
            let parts = [
                g.chi_o.re,
                g.chi_o.im,
                g.chi_e.re,
                g.chi_e.im,
                g.thickness,
                g.sigma,
            ];
            assert!(parts.iter().all(|x| x.is_finite()), "layer {j}: {g:?}");
        }
        check_against_jvp(k0, &edge, &qs, [0.7, 1.3]);
        // A point at q = 0 (vacuum fronting has kz = 0): finite, and adding it
        // changes the rows by exactly its own contribution.
        let n = edge.len();
        let run = |qs: &[f64]| {
            let mut grad = vec![LayerGrad::default(); n];
            let mut scratch = Vec::new();
            let dq: Vec<f64> = qs
                .iter()
                .map(|&q| {
                    solve_point_recursive_vjp(q, k0, &edge, [0.7, 1.3], &mut scratch, &mut grad).1
                })
                .collect();
            (grad, dq)
        };
        let (alone, dq0) = run(&[0.0]);
        let (rest, dq_rest) = run(&qs);
        let mut with_zero = vec![0.0];
        with_zero.extend_from_slice(&qs);
        let (both, dq_both) = run(&with_zero);
        assert!(dq0[0].is_finite());
        assert_eq!(dq_both[1..], dq_rest[..], "other points' dL/dq unchanged");
        for j in 0..n {
            let g = alone[j];
            let parts = [
                g.chi_o.re,
                g.chi_o.im,
                g.chi_e.re,
                g.chi_e.im,
                g.thickness,
                g.sigma,
            ];
            assert!(
                parts.iter().all(|x| x.is_finite()),
                "q = 0, layer {j}: {g:?}"
            );
            let sum = |a: f64, b: f64| a + b;
            let want = [
                sum(alone[j].chi_o.re, rest[j].chi_o.re),
                sum(alone[j].chi_o.im, rest[j].chi_o.im),
                sum(alone[j].chi_e.re, rest[j].chi_e.re),
                sum(alone[j].chi_e.im, rest[j].chi_e.im),
                sum(alone[j].thickness, rest[j].thickness),
                sum(alone[j].sigma, rest[j].sigma),
            ];
            let b = both[j];
            let got = [
                b.chi_o.re,
                b.chi_o.im,
                b.chi_e.re,
                b.chi_e.im,
                b.thickness,
                b.sigma,
            ];
            for (k, (x, y)) in got.iter().zip(&want).enumerate() {
                let scale = y.abs().max(f64::MIN_POSITIVE);
                assert!(
                    (x - y).abs() <= 1e-12 * scale,
                    "layer {j} part {k}: {x:e} vs {y:e}"
                );
            }
        }
    }
}
