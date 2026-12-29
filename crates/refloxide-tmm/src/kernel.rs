//! Backend-agnostic uniaxial transfer-matrix core.
//!
//! This module owns the per-(q, stack) inner loop of the uniaxial-z 4x4
//! solver in a form that is portable to accelerator backends: no heap
//! allocation in the per-point solvers, no `nalgebra`, plain `[..; 4]`
//! arrays, and a flat plain-old-data layer description ([`LayerCoeffs`],
//! hoisted to [`RecursiveLayer`] for the recursion). Arithmetic is generic
//! over [`Real`] so the identical code path can be evaluated in `f32` to
//! quantify single-precision error before committing to GPU precision modes.
//!
//! The per-point solvers do no threading; only the `solve_flat*` drivers
//! distribute q-points over rayon. It does not validate shapes or energies
//! or build dielectric tensors; those live in [`crate::uniaxial`]. Callers
//! must pass at least two layers (fronting and backing) and a strictly
//! positive `k0`.

use num_complex::Complex;
use rayon::prelude::*;

use refloxide_core::c4x4::{self, zero, Mat4};
use refloxide_core::error::{RefloxideError, Result};
use refloxide_core::math::exact_inv_4x4_generic;
pub use refloxide_core::{LayerCoeffs, Real};

mod adjoint;
mod general;
mod rmatrix;
mod tangent;

pub use adjoint::{solve_point_recursive_vjp, LayerGrad};
pub use general::{solve_point_general, GeneralLayer};
pub use rmatrix::solve_point_rmatrix;
pub use tangent::solve_point_recursive_jvp;

/// Polarized power reflectance and amplitude transmission at one q-point.
///
/// Index layout follows the Fresnel-validated kernel packing:
/// `(0, 0) = R_pp` and `(1, 1) = R_ss`, with the off-diagonals holding the
/// cross-polarized terms.
pub type PointResult<T> = ([[T; 2]; 2], [[Complex<T>; 2]; 2]);

struct LayerSnapshot<T: Real> {
    kz: [Complex<T>; 4],
    di: Mat4<T>,
}

/// Solves the uniaxial transfer chain for one scattering vector.
///
/// # Parameters
/// - `q`: scattering vector in `1/Angstrom`; clamped so that
///   `|q / (2 k0)| <= 1`.
/// - `k0`: vacuum wavenumber `2 pi / lambda` in `1/Angstrom`, positive.
/// - `layers`: fronting, interior slabs, backing; length at least two.
///
/// # Errors
/// [`RefloxideError::SingularDynamicMatrix`] with the failing layer index and
/// `q_index = usize::MAX`; callers annotate the q and energy indices.
pub fn solve_point<T: Real>(q: T, k0: T, layers: &[LayerCoeffs<T>]) -> Result<PointResult<T>> {
    let nlayers = layers.len();
    let kz_vac = (q * T::lit(0.5)).max(-k0).min(k0);
    let kz_vac_sq = kz_vac * kz_vac;
    let kx = (k0 * k0 - kz_vac_sq).sqrt();
    let wave = Wave { kx, kz_vac_sq, k0 };

    let mut m = c4x4::identity::<T>();
    let mut tmp = c4x4::identity::<T>();
    let mut kernel = c4x4::identity::<T>();
    let mut w = c4x4::identity::<T>();
    let mut p_diag = [zero::<T>(); 4];

    let (kz0, d0) = eigenstructure(&layers[0], &wave);
    let mut prev = LayerSnapshot {
        kz: kz0,
        di: invert_dynamic(0, &d0)?,
    };

    for (j, layer) in layers.iter().enumerate().take(nlayers - 1).skip(1) {
        let (kz, d) = eigenstructure(layer, &wave);
        let di = invert_dynamic(j, &d)?;
        c4x4::fill_w(&prev.kz, &kz, layer.sigma, &mut w);
        c4x4::propagation_diag(&kz, layer.thickness, &mut p_diag);
        c4x4::fused_interface_kernel(&prev.di, &d, &w, Some(&p_diag), &mut tmp, &mut kernel);
        c4x4::mul_assign(&mut m, &kernel);
        prev = LayerSnapshot { kz, di };
    }

    let last = &layers[nlayers - 1];
    let (kz, d) = eigenstructure(last, &wave);
    invert_dynamic(nlayers - 1, &d)?;
    c4x4::fill_w(&prev.kz, &kz, last.sigma, &mut w);
    c4x4::fused_interface_kernel(&prev.di, &d, &w, None, &mut tmp, &mut kernel);
    c4x4::mul_assign(&mut m, &kernel);

    Ok(extract_rt(&m))
}

/// Polarized power reflectance at one q-point via decoupled Parratt recursion.
///
/// For uniaxial-z media at `ky = 0` the 4x4 chain is block-diagonal: s
/// couples only to ordinary modes and p only to extraordinary modes, so
/// `R_sp = R_ps = 0` exactly and each channel reduces to a scalar recursion.
/// Interface coefficients `r_s = (k_i - k_j)/(k_i + k_j)` and
/// `r_p = (z_i - z_j)/(z_i + z_j)` with `z = kz_e / eps_o` are formed from
/// susceptibility differences (for example `k_i - k_j = k0^2 (chi_i - chi_j)
/// / (k_i + k_j)`), so the small quantities that set `R` are never recovered
/// by subtracting `O(1)` numbers. Only decaying propagators
/// `exp(2 i kz d)` enter, which keeps thick absorbing films stable. Nevot-Croce
/// roughness multiplies each `r` by `exp(-2 k_i k_j sigma^2)`.
///
/// This is the preferred reduced-precision and accelerator path. It returns
/// reflectance only; amplitude transmission in the 4x4 normalization comes
/// from [`solve_point`].
///
/// # Parameters
/// Same as [`solve_point`].
///
/// # Returns
/// Reflectance in the [`PointResult`] packing, `[[R_pp, 0], [0, R_ss]]`.
pub fn solve_point_recursive<T: Real>(q: T, k0: T, layers: &[LayerCoeffs<T>]) -> [[T; 2]; 2] {
    let k0sq = k0 * k0;
    let r = recurse(q, k0, layers.len(), |j| {
        RecursiveLayer::new(
            k0sq,
            &layers[j.saturating_sub(1)],
            &layers[j],
            j + 1 == layers.len(),
        )
    });
    [[r[0], T::zero()], [T::zero(), r[1]]]
}

/// Principal complex square root with the branch rule of the GPU kernels.
///
/// With `r = |z|` and `t = sqrt((r + |re|) / 2)`, returns `(t, im / 2t)` for
/// `re >= 0` and `(|im| / 2t, +-t)` for `re < 0`, the sign of the imaginary
/// part following `im >= 0`. A zero imaginary part of either sign counts as
/// `+0`, so a lossless medium (`chi.im = -0`) below the critical angle takes
/// the decaying root `Im >= 0`, the limit of a vanishing positive absorption.
/// `Complex::sqrt` would follow the sign of `-0` onto the growing root.
/// Neither branch subtracts nearly equal numbers. Returns `0` at `z == 0`.
/// Same arithmetic as `csqrt` in `refloxide-gpu`'s `recursive.wgsl`.
#[inline(always)]
pub fn csqrt<T: Real>(z: Complex<T>) -> Complex<T> {
    let r = (z.re * z.re + z.im * z.im).sqrt();
    if r == T::zero() {
        return Complex::new(T::zero(), T::zero());
    }
    let t = (T::lit(0.5) * (r + z.re.abs())).sqrt();
    let two_t = t + t;
    if z.re >= T::zero() {
        Complex::new(t, z.im / two_t)
    } else {
        Complex::new(z.im.abs() / two_t, if z.im >= T::zero() { t } else { -t })
    }
}

/// q-independent quantities of one layer row and the interface above it.
///
/// Built by [`hoist_layers`] once per stack and energy so the per-point
/// recursion ([`solve_point_hoisted`]) is left with two square roots, four
/// exponentials and four divisions per interface. Row `0` (the fronting)
/// has no interface above it; its interface fields are unused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecursiveLayer<T: Real> {
    /// `chi_o k0^2` in `1/Angstrom^2`.
    pub a_o: Complex<T>,
    /// `chi_e k0^2` in `1/Angstrom^2`.
    pub a_e: Complex<T>,
    /// `1 + nu = 1 + (chi_e - chi_o) / (1 + chi_o)`.
    pub one_nu: Complex<T>,
    /// `1 / (1 + nu)`.
    pub inv_one_nu: Complex<T>,
    /// `1 / eps_o = 1 / (1 + chi_o)`.
    pub inv_e_o: Complex<T>,
    /// `pi = chi_o + chi_e + chi_o chi_e = eps_o eps_e - 1`.
    pub pi: Complex<T>,
    /// `(chi_o[above] - chi_o) k0^2` in `1/Angstrom^2`.
    pub d_o: Complex<T>,
    /// `(chi_e[above] - chi_e) k0^2` in `1/Angstrom^2`.
    pub d_e: Complex<T>,
    /// `1 / ((1 + pi[above]) (1 + pi))`.
    pub inv_pp: Complex<T>,
    /// `-2 sigma^2` in `Angstrom^2`, the Nevot-Croce exponent factor.
    pub s2: T,
    /// `2 d` in Angstroms; zero for the backing row, whose thickness is ignored.
    pub two_d: T,
}

impl<T: Real> RecursiveLayer<T> {
    /// Record for row `this` below row `above`; `backing` zeroes the thickness.
    #[inline(always)]
    fn new(k0sq: T, above: &LayerCoeffs<T>, this: &LayerCoeffs<T>, backing: bool) -> Self {
        let one = Complex::new(T::one(), T::zero());
        let pi_of = |l: &LayerCoeffs<T>| l.chi_o + l.chi_e + l.chi_o * l.chi_e;
        let e_o = one + this.chi_o;
        let one_nu = one + (this.chi_e - this.chi_o) / e_o;
        let pi = pi_of(this);
        Self {
            a_o: this.chi_o * k0sq,
            a_e: this.chi_e * k0sq,
            one_nu,
            inv_one_nu: one / one_nu,
            inv_e_o: one / e_o,
            pi,
            d_o: (above.chi_o - this.chi_o) * k0sq,
            d_e: (above.chi_e - this.chi_e) * k0sq,
            inv_pp: one / ((one + pi_of(above)) * (one + pi)),
            s2: T::lit(-2.0) * this.sigma * this.sigma,
            two_d: if backing {
                T::zero()
            } else {
                this.thickness + this.thickness
            },
        }
    }

    /// Mode wavevectors at `kzv2 = (q/2)^2`.
    #[inline(always)]
    fn modes(&self, kzv2: T) -> RecursiveModes<T> {
        let x_e = Complex::new(self.a_e.re + kzv2, self.a_e.im);
        let k_o = csqrt(Complex::new(self.a_o.re + kzv2, self.a_o.im));
        let k_e = csqrt(self.one_nu * x_e) * self.inv_one_nu;
        RecursiveModes {
            k_o,
            k_e,
            z: k_e * self.inv_e_o,
            x_e,
        }
    }
}

/// Hoists the q-independent part of the recursion for one stack.
///
/// # Parameters
/// - `k0`: vacuum wavenumber in `1/Angstrom`, positive.
/// - `layers`: fronting, interior slabs, backing; length at least two.
///
/// # Returns
/// One [`RecursiveLayer`] per row, for [`solve_point_hoisted`].
pub fn hoist_layers<T: Real>(k0: T, layers: &[LayerCoeffs<T>]) -> Vec<RecursiveLayer<T>> {
    let k0sq = k0 * k0;
    let n = layers.len();
    (0..n)
        .map(|j| RecursiveLayer::new(k0sq, &layers[j.saturating_sub(1)], &layers[j], j + 1 == n))
        .collect()
}

/// [`solve_point_recursive`] on records hoisted by [`hoist_layers`].
///
/// # Parameters
/// - `q`: scattering vector in `1/Angstrom`; clamped so that
///   `|q / (2 k0)| <= 1`.
/// - `k0`: the wavenumber the records were hoisted with.
/// - `layers`: hoisted records, length at least two.
///
/// # Returns
/// `[R_pp, R_ss]`, each clamped to at most one.
pub fn solve_point_hoisted<T: Real>(q: T, k0: T, layers: &[RecursiveLayer<T>]) -> [T; 2] {
    recurse(q, k0, layers.len(), |j| layers[j])
}

/// Mode quantities of one layer at one q-point.
struct RecursiveModes<T: Real> {
    k_o: Complex<T>,
    k_e: Complex<T>,
    z: Complex<T>,
    x_e: Complex<T>,
}

/// Whether a fronting mode carries no normal wavevector (vacuum at `q = 0`).
///
/// Tests `|k|^2`, so a `k` whose square underflows counts as zero too: the
/// interface formulas divide by such squares.
#[inline(always)]
fn vanishes<T: Real>(k: Complex<T>) -> bool {
    k.norm_sqr() == T::zero()
}

/// Reflectance of one channel when its fronting wavevector [`vanishes`].
///
/// The top coefficient is then exactly `-1`, so `R = 1` whatever the rows
/// below hold, with zero derivatives; a stack of vacuum alone gives `0`.
/// `chi` yields the channel's susceptibility per row.
#[cold]
fn grazing_reflectance<T: Real>(mut chi: impl Iterator<Item = Complex<T>>) -> T {
    if chi.any(|c| c != Complex::new(T::zero(), T::zero())) {
        T::one()
    } else {
        T::zero()
    }
}

/// `min(r, 1)` that keeps NaN, which `Float::min` would turn into `1`.
#[inline(always)]
fn clip<T: Real>(r: T) -> T {
    if r > T::one() {
        T::one()
    } else {
        r
    }
}

/// Bottom-up Parratt recursion over `n` rows supplied by `row(j)`.
///
/// `row` is called once per row, from the backing up, so callers can either
/// index hoisted records or build them on the fly without allocating.
#[inline(always)]
fn recurse<T: Real, F: Fn(usize) -> RecursiveLayer<T>>(q: T, k0: T, n: usize, row: F) -> [T; 2] {
    let kz = (q * T::lit(0.5)).max(-k0).min(k0);
    let kzv2 = kz * kz;
    let one = Complex::new(T::one(), T::zero());
    // Interface coefficients between row `a` (above) and row `b` (below).
    let fresnel = |la: &RecursiveLayer<T>,
                   ma: &RecursiveModes<T>,
                   lb: &RecursiveLayer<T>,
                   mb: &RecursiveModes<T>| {
        let inv_k = one / (ma.k_o + mb.k_o);
        let r_s = lb.d_o * inv_k * inv_k * (ma.k_o * mb.k_o * lb.s2).exp();
        let num = lb.d_e + ma.x_e * lb.pi - mb.x_e * la.pi;
        let inv_z = one / (ma.z + mb.z);
        let r_p = num * lb.inv_pp * inv_z * inv_z * (ma.k_e * mb.k_e * lb.s2).exp();
        (r_s, r_p)
    };
    // `exp(2 i k d)` for the propagation through row `l`.
    let phase = |k: Complex<T>, two_d: T| Complex::new(-k.im * two_d, k.re * two_d).exp();

    let mut lb = row(n - 1);
    let mut mb = lb.modes(kzv2);
    let mut la = row(n - 2);
    let mut ma = la.modes(kzv2);
    let (mut x_s, mut x_p) = fresnel(&la, &ma, &lb, &mb);
    for j in (1..n - 1).rev() {
        (lb, mb) = (la, ma);
        la = row(j - 1);
        ma = la.modes(kzv2);
        let (r_s, r_p) = fresnel(&la, &ma, &lb, &mb);
        let ys = x_s * phase(mb.k_o, lb.two_d);
        let yp = x_p * phase(mb.k_e, lb.two_d);
        x_s = (r_s + ys) / (one + r_s * ys);
        x_p = (r_p + yp) / (one + r_p * yp);
    }
    let mut r = [clip(x_p.norm_sqr()), clip(x_s.norm_sqr())];
    if vanishes(ma.k_e) {
        r[0] = grazing_reflectance((0..n).map(|j| row(j).a_e));
    }
    if vanishes(ma.k_o) {
        r[1] = grazing_reflectance((0..n).map(|j| row(j).a_o));
    }
    r
}

/// Ordinary and extraordinary `kz` plus `X_e = chi_e k0^2 + (q/2)^2`.
///
/// Roots go through [`csqrt`], so a zero imaginary part of either sign
/// (a lossless medium) takes the decaying branch.
#[inline]
fn mode_kz<T: Real>(
    chi_o: Complex<T>,
    chi_e: Complex<T>,
    k0sq: T,
    neg_kzv2: Complex<T>,
) -> (Complex<T>, Complex<T>, Complex<T>) {
    let one = Complex::new(T::one(), T::zero());
    let one_nu = one + (chi_e - chi_o) / (one + chi_o);
    let x_e = chi_e * k0sq - neg_kzv2;
    let k_o = csqrt(chi_o * k0sq - neg_kzv2);
    let k_e = csqrt(one_nu * x_e) / one_nu;
    (k_o, k_e, x_e)
}

/// Solves many stacks of equal depth against a shared q-grid.
///
/// This is the batched entry point shaped for accelerator dispatch: inputs
/// are flat, row-major buffers and every `(stack, q)` pair is independent.
///
/// # Parameters
/// - `q`: scattering vectors in `1/Angstrom`, length `n_q`.
/// - `k0`: vacuum wavenumber per stack in `1/Angstrom`, length `n_stacks`.
/// - `layers`: row-major `(n_stacks, n_layers)` buffer of layer records.
/// - `n_layers`: depth of every stack, at least two.
/// - `parallel`: distribute `(stack, q)` pairs across rayon when true.
///
/// # Returns
/// Row-major `(n_stacks, n_q)` results.
///
/// # Errors
/// [`RefloxideError::InvalidShape`] when `layers.len() != n_stacks * n_layers`
/// or `n_layers < 2`; [`RefloxideError::SingularDynamicMatrix`] with
/// `energy_index` set to the stack index and `q_index` to the q index.
pub fn solve_flat<T: Real>(
    q: &[T],
    k0: &[T],
    layers: &[LayerCoeffs<T>],
    n_layers: usize,
    parallel: bool,
) -> Result<Vec<PointResult<T>>> {
    check_flat(k0.len(), layers.len(), n_layers)?;
    let n_q = q.len();
    let solve = |idx: usize| {
        let (si, qi) = (idx / n_q, idx % n_q);
        let stack = &layers[si * n_layers..(si + 1) * n_layers];
        solve_point(q[qi], k0[si], stack).map_err(|err| match err {
            RefloxideError::SingularDynamicMatrix { layer, .. } => {
                RefloxideError::SingularDynamicMatrix {
                    layer,
                    q_index: qi,
                    energy_index: Some(si),
                }
            }
            other => other,
        })
    };
    let total = k0.len() * n_q;
    if parallel {
        (0..total).into_par_iter().map(solve).collect()
    } else {
        (0..total).map(solve).collect()
    }
}

/// Batched [`solve_point_recursive`] over equal-depth stacks and a shared q-grid.
///
/// CPU counterpart of the GPU dispatch with identical buffer layout; see
/// [`solve_flat`] for the parameter contract.
///
/// # Returns
/// Row-major `(n_stacks, n_q)` pairs `[R_pp, R_ss]`.
///
/// # Errors
/// [`RefloxideError::InvalidShape`] or [`RefloxideError::InsufficientLayers`]
/// for inconsistent buffer lengths.
pub fn solve_flat_recursive<T: Real>(
    q: &[T],
    k0: &[T],
    layers: &[LayerCoeffs<T>],
    n_layers: usize,
    parallel: bool,
) -> Result<Vec<[T; 2]>> {
    check_flat(k0.len(), layers.len(), n_layers)?;
    let n_q = q.len();
    let mut out = vec![[T::zero(); 2]; k0.len() * n_q];
    if n_q == 0 {
        return Ok(out);
    }
    // Records are hoisted inside each stack's task, so only the stacks being
    // solved at the moment hold them.
    if parallel {
        out.par_chunks_mut(n_q)
            .zip(layers.par_chunks_exact(n_layers).zip(k0))
            .for_each(|(chunk, (stack, &k))| solve_stack_hoisted(q, k, stack, chunk, true));
    } else {
        let stacks = layers.chunks_exact(n_layers).zip(k0);
        for (chunk, (stack, &k)) in out.chunks_mut(n_q).zip(stacks) {
            solve_stack_hoisted(q, k, stack, chunk, false);
        }
    }
    Ok(out)
}

/// Hoists one stack and writes `[R_pp, R_ss]` at `q[i]` into `out[i]`.
///
/// The records live only for this call. With `parallel`, points are spread
/// over rayon, so a single deep stack still uses every core.
pub(crate) fn solve_stack_hoisted<T: Real>(
    q: &[T],
    k0: T,
    stack: &[LayerCoeffs<T>],
    out: &mut [[T; 2]],
    parallel: bool,
) {
    let hoisted = hoist_layers(k0, stack);
    let solve = |(o, &qi): (&mut [T; 2], &T)| *o = solve_point_hoisted(qi, k0, &hoisted);
    if parallel {
        out.par_iter_mut().zip(q).for_each(solve);
    } else {
        out.iter_mut().zip(q).for_each(solve);
    }
}

/// Batched [`solve_point_rmatrix`] over equal-depth stacks and a shared q-grid.
///
/// Same buffer layout as [`solve_flat`]; see it for the parameter contract.
///
/// # Returns
/// Row-major `(n_stacks, n_q)` reflectance blocks in the [`PointResult`]
/// packing.
///
/// # Errors
/// Shape errors as in [`solve_flat`]; [`RefloxideError::SingularDynamicMatrix`]
/// with `energy_index` set to the stack index and `q_index` to the q index.
pub fn solve_flat_rmatrix<T: Real>(
    q: &[T],
    k0: &[T],
    layers: &[LayerCoeffs<T>],
    n_layers: usize,
    parallel: bool,
) -> Result<Vec<[[T; 2]; 2]>> {
    check_flat(k0.len(), layers.len(), n_layers)?;
    let n_q = q.len();
    let solve = |idx: usize| {
        let (si, qi) = (idx / n_q, idx % n_q);
        let stack = &layers[si * n_layers..(si + 1) * n_layers];
        solve_point_rmatrix(q[qi], k0[si], stack).map_err(|err| match err {
            RefloxideError::SingularDynamicMatrix { layer, .. } => {
                RefloxideError::SingularDynamicMatrix {
                    layer,
                    q_index: qi,
                    energy_index: Some(si),
                }
            }
            other => other,
        })
    };
    let total = k0.len() * n_q;
    if parallel {
        (0..total).into_par_iter().map(solve).collect()
    } else {
        (0..total).map(solve).collect()
    }
}

fn check_flat(n_stacks: usize, n_records: usize, n_layers: usize) -> Result<()> {
    if n_layers < 2 {
        return Err(RefloxideError::InsufficientLayers(n_layers));
    }
    if n_records != n_stacks * n_layers {
        return Err(RefloxideError::InvalidShape(format!(
            "layers buffer length {n_records} != n_stacks ({n_stacks}) * n_layers ({n_layers})"
        )));
    }
    Ok(())
}

/// In-plane and vacuum-normal wavevector components shared by every layer.
struct Wave<T: Real> {
    kx: T,
    kz_vac_sq: T,
    k0: T,
}

/// Mode wavevectors and dynamic matrix of one uniaxial-z layer.
///
/// `kz^2` is formed as `chi k0^2 + (q/2)^2` using the identity
/// `kx^2 = k0^2 - (q/2)^2`, which avoids the catastrophic cancellation of
/// `eps k0^2 - kx^2` at grazing incidence.
fn eigenstructure<T: Real>(layer: &LayerCoeffs<T>, wave: &Wave<T>) -> ([Complex<T>; 4], Mat4<T>) {
    let one = Complex::new(T::one(), T::zero());
    let c = |x: T| Complex::new(x, T::zero());
    let (kx, k0) = (wave.kx, wave.k0);
    let k0sq = k0 * k0;
    let neg_kzv2 = c(-wave.kz_vac_sq);
    let e_o = one + layer.chi_o;
    let nu = (layer.chi_e - layer.chi_o) / e_o;
    let (kz_ord, kz_ext, _) = mode_kz(layer.chi_o, layer.chi_e, k0sq, neg_kzv2);
    let kz = [kz_ext, -kz_ext, kz_ord, -kz_ord];

    let optic_z = one;
    let inv_k0 = T::one() / k0;
    let mut d = [[zero::<T>(); 4]; 4];
    for s in 0..4 {
        let k = [c(kx), zero(), kz[s]];
        let kmag = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
        let kn = [k[0] / kmag, k[1] / kmag, k[2] / kmag];
        let kpol = kn[2] * optic_z;

        let dv = if s >= 2 {
            [-kn[1], kn[0], zero()]
        } else {
            let scale = ((one + nu) / (one + nu * kpol * kpol)) * kpol;
            [
                zero::<T>() - kn[0] * scale,
                zero::<T>() - kn[1] * scale,
                optic_z - kn[2] * scale,
            ]
        };
        let mag2 = dv[0].norm_sqr() + dv[1].norm_sqr() + dv[2].norm_sqr();
        let inv_norm = T::one() / (mag2.sqrt() + T::epsilon());
        let dn = [dv[0] * inv_norm, dv[1] * inv_norm, dv[2] * inv_norm];

        let hx = k[1] * dn[2] - k[2] * dn[1];
        let hy = k[2] * dn[0] - k[0] * dn[2];

        d[0][s] = dn[0];
        d[1][s] = hy * inv_k0;
        d[2][s] = dn[1];
        d[3][s] = hx * inv_k0;
    }
    (kz, d)
}

fn invert_dynamic<T: Real>(layer_idx: usize, d: &Mat4<T>) -> Result<Mat4<T>> {
    exact_inv_4x4_generic(d).ok_or(RefloxideError::SingularDynamicMatrix {
        layer: layer_idx,
        q_index: usize::MAX,
        energy_index: None,
    })
}

fn extract_rt<T: Real>(m: &Mat4<T>) -> PointResult<T> {
    let eps = T::epsilon();
    let mut denom = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    if denom.norm() < eps {
        denom += Complex::new(eps, T::zero());
    }
    let r_ss = (m[1][0] * m[2][2] - m[1][2] * m[2][0]) / denom;
    let r_sp = (m[3][0] * m[2][2] - m[3][2] * m[2][0]) / denom;
    let r_ps = (m[0][0] * m[1][2] - m[1][0] * m[0][2]) / denom;
    let r_pp = (m[0][0] * m[3][2] - m[3][0] * m[0][2]) / denom;
    let t_ss = m[2][2] / denom;
    let t_sp = -m[2][0] / denom;
    let t_ps = -m[0][2] / denom;
    let t_pp = m[0][0] / denom;

    let refl = [
        [r_ss.norm_sqr().min(T::one()), r_sp.norm_sqr().min(T::one())],
        [r_ps.norm_sqr().min(T::one()), r_pp.norm_sqr().min(T::one())],
    ];
    (refl, [[t_ss, t_sp], [t_ps, t_pp]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_and_rmatrix_match_4x4_in_packing_order() {
        let l = |co: (f64, f64), ce: (f64, f64), d: f64, s: f64| LayerCoeffs {
            chi_o: Complex::new(co.0, co.1),
            chi_e: Complex::new(ce.0, ce.1),
            thickness: d,
            sigma: s,
        };
        let stack = [
            l((0.0, 0.0), (0.0, 0.0), 0.0, 0.0),
            l((-4e-3, 2e-3), (-2e-3, 5e-3), 180.0, 4.0),
            l((-3e-3, 2e-4), (-3e-3, 2e-4), 15.0, 3.0),
            l((-2.4e-3, 3e-4), (-2.4e-3, 3e-4), 0.0, 2.0),
        ];
        for q in [0.01, 0.05, 0.12, 0.25] {
            let tmm = solve_point(q, 0.144, &stack).unwrap().0;
            let rec = solve_point_recursive(q, 0.144, &stack);
            let rmx = solve_point_rmatrix(q, 0.144, &stack).unwrap();
            for c in 0..2 {
                let rel = ((rec[c][c] - tmm[c][c]) / tmm[c][c]).abs();
                assert!(rel < 1e-9, "q={q} channel {c}: rel err {rel:e}");
                let rel = ((rmx[c][c] - rec[c][c]) / rec[c][c]).abs();
                assert!(rel < 1e-12, "q={q} channel {c}: rmatrix rel err {rel:e}");
            }
            assert_eq!(rmx[0][1], 0.0);
            assert_eq!(rmx[1][0], 0.0);
        }
    }

    /// Vacuum, one absorbing film, and a backing with `chi = conj(-2 (2e-3 + i beta))`.
    fn lossless_backing_stack(backing_im: f64) -> [LayerCoeffs<f64>; 3] {
        let iso = |chi: Complex<f64>, d: f64| LayerCoeffs {
            chi_o: chi,
            chi_e: chi,
            thickness: d,
            sigma: 0.0,
        };
        let film = (Complex::new(3e-3, 1e-3) * -2.0).conj();
        [
            iso(Complex::new(0.0, 0.0), 0.0),
            iso(film, 100.0),
            iso(Complex::new(-4e-3, backing_im), 0.0),
        ]
    }

    #[test]
    fn lossless_backing_takes_decaying_root() {
        let k0 = refloxide_core::wavenumber(270.0);
        let expected = [0.780222, 0.658493, 0.481433];
        let zero_beta = lossless_backing_stack(-0.0);
        let tiny_beta = lossless_backing_stack(2.0 * 1e-12);
        let flat = vec![
            LayerCoeffs::<f64> {
                chi_o: Complex::new(0.0, 0.0),
                chi_e: Complex::new(0.0, 0.0),
                thickness: 0.0,
                sigma: 0.0,
            };
            3
        ];
        for (q, want) in [0.008, 0.012, 0.016].into_iter().zip(expected) {
            let rec = solve_point_recursive(q, k0, &zero_beta)[1][1];
            let rec_tiny = solve_point_recursive(q, k0, &tiny_beta)[1][1];
            assert!(
                (rec - want).abs() < 1e-5,
                "q={q}: recursive R_ss {rec} != {want}"
            );
            assert!(
                (rec - rec_tiny).abs() < 1e-6,
                "q={q}: {rec} vs beta=1e-12 {rec_tiny}"
            );

            let tmm = solve_point(q, k0, &zero_beta).unwrap().0[1][1];
            let tmm_tiny = solve_point(q, k0, &tiny_beta).unwrap().0[1][1];
            assert!((tmm - want).abs() < 1e-5, "q={q}: 4x4 R_ss {tmm} != {want}");
            assert!(
                (tmm - tmm_tiny).abs() < 1e-6,
                "q={q}: 4x4 {tmm} vs {tmm_tiny}"
            );

            let jvp = solve_point_recursive_jvp(q, 0.0, k0, &zero_beta, &flat).0[1];
            assert!((jvp - want).abs() < 1e-5, "q={q}: jvp R_ss {jvp} != {want}");
            assert!(
                (jvp - rec_tiny).abs() < 1e-6,
                "q={q}: jvp {jvp} vs {rec_tiny}"
            );
        }
    }

    /// The recursion as it stood before the hoisted record, with `Complex::sqrt`.
    fn legacy_recursive(q: f64, k0: f64, layers: &[LayerCoeffs<f64>]) -> [f64; 2] {
        type C = Complex<f64>;
        let n = layers.len();
        let kz_vac = (q * 0.5).max(-k0).min(k0);
        let neg_kzv2 = C::new(-(kz_vac * kz_vac), 0.0);
        let k0sq = k0 * k0;
        let one = C::new(1.0, 0.0);
        let two_i = C::new(0.0, 2.0);
        let modes = |l: &LayerCoeffs<f64>| {
            let e_o = one + l.chi_o;
            let one_nu = one + (l.chi_e - l.chi_o) / e_o;
            let x_e = l.chi_e * k0sq - neg_kzv2;
            let k_o = (l.chi_o * k0sq - neg_kzv2).sqrt();
            let k_e = (one_nu * x_e).sqrt() / one_nu;
            let pi = l.chi_o + l.chi_e + l.chi_o * l.chi_e;
            (k_o, k_e, k_e / e_o, x_e, pi)
        };
        let fresnel = |a: &LayerCoeffs<f64>,
                       ma: (C, C, C, C, C),
                       b: &LayerCoeffs<f64>,
                       mb: (C, C, C, C, C),
                       sigma: f64| {
            let s2 = C::new(-2.0 * sigma * sigma, 0.0);
            let dk = (a.chi_o - b.chi_o) * k0sq / (ma.0 + mb.0);
            let r_s = dk / (ma.0 + mb.0) * (s2 * ma.0 * mb.0).exp();
            let num = (a.chi_e - b.chi_e) * k0sq + ma.3 * mb.4 - mb.3 * ma.4;
            let dz = num / ((one + ma.4) * (one + mb.4) * (ma.2 + mb.2));
            let r_p = dz / (ma.2 + mb.2) * (s2 * ma.1 * mb.1).exp();
            (r_s, r_p)
        };
        let mut below = modes(&layers[n - 1]);
        let above = modes(&layers[n - 2]);
        let (mut x_s, mut x_p) = fresnel(
            &layers[n - 2],
            above,
            &layers[n - 1],
            below,
            layers[n - 1].sigma,
        );
        below = above;
        for j in (1..n - 1).rev() {
            let above = modes(&layers[j - 1]);
            let (r_s, r_p) = fresnel(&layers[j - 1], above, &layers[j], below, layers[j].sigma);
            let d = C::new(layers[j].thickness, 0.0);
            let ph_s = (two_i * below.0 * d).exp();
            let ph_p = (two_i * below.1 * d).exp();
            x_s = (r_s + x_s * ph_s) / (one + r_s * x_s * ph_s);
            x_p = (r_p + x_p * ph_p) / (one + r_p * x_p * ph_p);
            below = above;
        }
        [x_p.norm_sqr().min(1.0), x_s.norm_sqr().min(1.0)]
    }

    #[test]
    fn hoisted_matches_previous_kernel() {
        // SplitMix64 draws in the ranges of `bench/reference.py::seeded_problem`.
        let mut state = 0x5EED_u64;
        let mut uniform = |lo: f64, hi: f64| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            lo + (hi - lo) * ((z >> 11) as f64 / (1u64 << 53) as f64)
        };
        let chi = |n: Complex<f64>| (n * -2.0).conj();
        let n_layers = 14;
        let mut stack = vec![LayerCoeffs {
            chi_o: Complex::new(0.0, 0.0),
            chi_e: Complex::new(0.0, 0.0),
            thickness: 0.0,
            sigma: 0.0,
        }];
        for j in 1..n_layers {
            let n_o = Complex::new(uniform(1e-4, 5e-3), uniform(1e-5, 3e-3));
            let mut n_e = Complex::new(uniform(1e-4, 5e-3), uniform(1e-5, 3e-3));
            let backing = j == n_layers - 1;
            if backing {
                n_e = n_o;
            }
            stack.push(LayerCoeffs {
                chi_o: chi(n_o),
                chi_e: chi(n_e),
                thickness: if backing { 0.0 } else { uniform(10.0, 200.0) },
                sigma: uniform(0.0, 5.0),
            });
        }
        let k0 = refloxide_core::wavenumber(uniform(250.0, 290.0));
        let q: Vec<f64> = (0..64).map(|i| 0.005 + 0.245 * i as f64 / 63.0).collect();
        for &qi in &q {
            let want = legacy_recursive(qi, k0, &stack);
            let rec = solve_point_recursive(qi, k0, &stack);
            let hoisted = solve_point_hoisted(qi, k0, &hoist_layers(k0, &stack));
            let flat = solve_flat_recursive(&[qi], &[k0], &stack, n_layers, false).unwrap()[0];
            for (c, got) in [rec[0][0], rec[1][1]].into_iter().enumerate() {
                let rel = ((got - want[c]) / want[c]).abs();
                assert!(rel < 1e-10, "q={qi} channel {c}: rel err {rel:e}");
                assert_eq!(hoisted[c], got, "q={qi} channel {c}: hoisted");
                assert_eq!(flat[c], got, "q={qi} channel {c}: flat");
            }
        }
    }
}
