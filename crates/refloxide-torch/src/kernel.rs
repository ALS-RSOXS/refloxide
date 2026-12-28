//! Uniaxial reflectance recursion on libtorch tensors, one value per point.
//!
//! A transcription of `refloxide_tmm::kernel::solve_point_recursive` (and its
//! `mode_kz`) into tensor operations over points, with the same names so the
//! two read side by side. Every tensor here is one-dimensional over points
//! unless noted; per-stack rows are selected per point with `stack_index`, one
//! layer at a time, so no `(points, layers)` tensor is ever formed. Results
//! stay on the inputs' device and dtype. Square roots go through [`csqrt`]
//! only, which follows the wgpu shader's branch rule rather than the native
//! CPU kernel's (see [`csqrt`]).

use tch::{TchError, Tensor};

/// Principal complex square root with a zero imaginary part of either sign
/// treated as `+0`, computed with real arithmetic.
///
/// This is `csqrt` in `crates/refloxide-gpu/src/recursive.wgsl`: with
/// `r = hypot(x, y)` and `t = sqrt((r + |x|) / 2)`, the root is
/// `(t, y / 2t)` for `x >= 0` and `(|y| / 2t, ±t)` for `x < 0`, the sign
/// taken from `y >= 0` (true for `-0`), and `0` at `z == 0`. For a lossless
/// evanescent medium (`chi.im` of `-0`) it therefore returns the decaying
/// root `+i sqrt(|x|)`, the limit of a vanishing positive absorption. Real
/// operations are used because torch's complex `sqrt` loses about three
/// digits in complex64 on the Apple GPU.
///
/// For autograd, `|x|` and `|y|` are written as products with detached signs
/// that count `0` as positive, so the gradient on the axes is the one-sided
/// limit from the `+0` side rather than `abs`'s zero. At `z == 0` the inputs
/// are replaced by `1` before the root is formed and the output is zeroed, so
/// no branch, selected or not, divides by zero.
///
/// # Errors
/// Any [`TchError`] from libtorch, for example when `z` is not complex.
pub fn csqrt(z: &Tensor) -> Result<Tensor, TchError> {
    let (x, y) = (z.f_real()?, z.f_imag()?);
    let off_origin = x.f_ne(0.0)?.f_logical_or(&y.f_ne(0.0)?)?;
    let x = x.f_where_scalarother(&off_origin, 1.0)?;
    let y = y.f_where_scalarother(&off_origin, 0.0)?;
    // +1 where `c` holds, -1 elsewhere, in the input's real dtype; no gradient.
    let sign = |c: &Tensor| x.f_ones_like()?.f_where_scalarother(c, -1.0);
    let right = x.f_ge(0.0)?;
    let sign_y = sign(&y.f_ge(0.0)?)?;
    let abs_x = x.f_mul(&sign(&right)?)?;
    let t = x.f_hypot(&y)?.f_add(&abs_x)?.f_mul_scalar(0.5)?.f_sqrt()?;
    let y_over = y.f_div(&t.f_mul_scalar(2.0)?)?;
    let re = t.f_where_self(&right, &y_over.f_mul(&sign_y)?)?;
    let im = y_over.f_where_self(&right, &t.f_mul(&sign_y)?)?;
    Tensor::f_complex(
        &re.f_where_scalarother(&off_origin, 0.0)?,
        &im.f_where_scalarother(&off_origin, 0.0)?,
    )
}

/// Per-point vacuum quantities shared by every layer: real tensors.
pub struct Wave {
    /// `k0^2`, with `k0` the vacuum wavenumber in `1/Angstrom`.
    pub k0sq: Tensor,
    /// `-(kz_vac^2)`, with `kz_vac = q / 2` clamped to `[-k0, k0]`.
    pub neg_kzv2: Tensor,
}

/// Builds the [`Wave`] for scattering vectors `q` and vacuum wavenumbers `k0`
/// (both real, per point).
///
/// The clamp is a `where` select on the native predicate `|q/2| > k0`
/// (strict), so `q` gets no gradient beyond the clamp and the full gradient
/// at a tie, as in the native forward-mode derivative.
///
/// # Errors
/// Any [`TchError`] from libtorch.
pub fn wave(q: &Tensor, k0: &Tensor) -> Result<Wave, TchError> {
    let half_q = q.f_mul_scalar(0.5)?;
    let bound = k0.f_mul(&q.f_detach()?.f_sign()?)?;
    let kz_vac = bound.f_where_self(&half_q.f_abs()?.f_gt_tensor(k0)?, &half_q)?;
    Ok(Wave {
        k0sq: k0.f_square()?,
        neg_kzv2: kz_vac.f_square()?.f_neg()?,
    })
}

/// Ordinary and extraordinary modes of one slab at every point: complex tensors.
pub struct Modes {
    /// Ordinary susceptibility `eps_xx - 1`.
    pub chi_o: Tensor,
    /// Extraordinary susceptibility `eps_zz - 1`.
    pub chi_e: Tensor,
    /// Ordinary `kz`.
    pub k_o: Tensor,
    /// Extraordinary `kz`.
    pub k_e: Tensor,
    /// `k_e / eps_o`, the p-channel admittance.
    pub z: Tensor,
    /// `X_e = chi_e k0^2 + (q/2)^2`.
    pub x_e: Tensor,
    /// `chi_o + chi_e + chi_o chi_e`.
    pub pi: Tensor,
}

/// Modes of one slab from its raw `tensor` entries `t_xx` and `t_zz`
/// (complex, per point), with `chi = conj(-2 t)` formed here.
///
/// # Errors
/// Any [`TchError`] from libtorch.
pub fn modes(wave: &Wave, t_xx: &Tensor, t_zz: &Tensor) -> Result<Modes, TchError> {
    let chi_o = t_xx.f_mul_scalar(-2.0)?.f_conj_physical()?;
    let chi_e = t_zz.f_mul_scalar(-2.0)?.f_conj_physical()?;
    let e_o = chi_o.f_add_scalar(1.0)?;
    // mode_kz
    let one_nu = chi_e.f_sub(&chi_o)?.f_div(&e_o)?.f_add_scalar(1.0)?;
    let x_e = chi_e.f_mul(&wave.k0sq)?.f_sub(&wave.neg_kzv2)?;
    let k_o = csqrt(&chi_o.f_mul(&wave.k0sq)?.f_sub(&wave.neg_kzv2)?)?;
    let k_e = csqrt(&one_nu.f_mul(&x_e)?)?.f_div(&one_nu)?;
    let pi = chi_o.f_add(&chi_e)?.f_add(&chi_o.f_mul(&chi_e)?)?;
    Ok(Modes {
        z: k_e.f_div(&e_o)?,
        chi_o,
        chi_e,
        k_o,
        k_e,
        x_e,
        pi,
    })
}

/// s and p reflection amplitudes at every point: complex tensors.
pub struct Amplitudes {
    /// s-polarised amplitude (`x_s`).
    pub s: Tensor,
    /// p-polarised amplitude (`x_p`).
    pub p: Tensor,
}

impl Amplitudes {
    /// A new handle on the same tensors (no copy).
    pub fn shallow_clone(&self) -> Amplitudes {
        Amplitudes {
            s: self.s.shallow_clone(),
            p: self.p.shallow_clone(),
        }
    }
}

/// Fresnel coefficients `(r_s, r_p)` of the interface `above -> below`, with
/// Nevot-Croce roughness `sigma` (real, per point).
fn fresnel(
    wave: &Wave,
    above: &Modes,
    below: &Modes,
    sigma: &Tensor,
) -> Result<Amplitudes, TchError> {
    let s2 = sigma.f_square()?.f_mul_scalar(-2.0)?;
    let sum_k = above.k_o.f_add(&below.k_o)?;
    let dk = above
        .chi_o
        .f_sub(&below.chi_o)?
        .f_mul(&wave.k0sq)?
        .f_div(&sum_k)?;
    let r_s = dk
        .f_div(&sum_k)?
        .f_mul(&s2.f_mul(&above.k_o)?.f_mul(&below.k_o)?.f_exp()?)?;
    let num = above
        .chi_e
        .f_sub(&below.chi_e)?
        .f_mul(&wave.k0sq)?
        .f_add(&above.x_e.f_mul(&below.pi)?)?
        .f_sub(&below.x_e.f_mul(&above.pi)?)?;
    let sum_z = above.z.f_add(&below.z)?;
    let dz = num.f_div(
        &above
            .pi
            .f_add_scalar(1.0)?
            .f_mul(&below.pi.f_add_scalar(1.0)?)?
            .f_mul(&sum_z)?,
    )?;
    let r_p = dz
        .f_div(&sum_z)?
        .f_mul(&s2.f_mul(&above.k_e)?.f_mul(&below.k_e)?.f_exp()?)?;
    Ok(Amplitudes { s: r_s, p: r_p })
}

/// One body of the layer loop, at the interface `above -> below`.
///
/// `sigma` and `thickness` belong to the `below` slab (real, per point). With
/// `x_below` of `None` (the backing interface) it returns the Fresnel
/// coefficients and ignores `thickness`; with `Some` it applies the phase
/// `exp(2 i kz d)` of the `below` slab to the amplitudes below and the
/// recursion `x = (r + x ph) / (1 + r x ph)`.
///
/// # Errors
/// Any [`TchError`] from libtorch.
pub fn step(
    wave: &Wave,
    above: &Modes,
    below: &Modes,
    sigma: &Tensor,
    thickness: &Tensor,
    x_below: Option<&Amplitudes>,
) -> Result<Amplitudes, TchError> {
    let r = fresnel(wave, above, below, sigma)?;
    let Some(x) = x_below else {
        return Ok(r);
    };
    let options = (thickness.kind(), thickness.device());
    let two_i = Tensor::f_complex(
        &Tensor::f_scalar_tensor(0.0, options)?,
        &Tensor::f_scalar_tensor(2.0, options)?,
    )?;
    let update = |r: &Tensor, x: &Tensor, k: &Tensor| -> Result<Tensor, TchError> {
        let ph = two_i.f_mul(k)?.f_mul(thickness)?.f_exp()?;
        let x_ph = x.f_mul(&ph)?;
        r.f_add(&x_ph)?.f_div(&r.f_mul(&x_ph)?.f_add_scalar(1.0)?)
    };
    Ok(Amplitudes {
        s: update(&r.s, &x.s, &below.k_o)?,
        p: update(&r.p, &x.p, &below.k_e)?,
    })
}

/// Reflectance `[|x_p|^2, |x_s|^2]` of the top amplitudes, shape `(n, 2)`,
/// with `|x|^2 = re^2 + im^2` (smooth at 0), clipped to at most 1 by a
/// `where` select on the native predicate `R > 1` (strict): clipped entries get
/// no gradient, and an entry of exactly 1 keeps its gradient, as in the native
/// forward-mode derivative. NaN passes through unchanged.
///
/// # Errors
/// Any [`TchError`] from libtorch.
pub fn reflectance(x_top: &Amplitudes) -> Result<Tensor, TchError> {
    let norm_sqr = |x: &Tensor| -> Result<Tensor, TchError> {
        x.f_real()?.f_square()?.f_add(&x.f_imag()?.f_square()?)
    };
    let r_pp = norm_sqr(&x_top.p)?;
    let r_ss = norm_sqr(&x_top.s)?;
    let refl = Tensor::f_stack(&[r_pp, r_ss], 1)?;
    refl.f_where_scalarother(&refl.f_gt(1.0)?.f_logical_not()?, 1.0)
}

/// Column `c` of layer row `j` of `layers` `(S, N, 4)`, per point.
fn layer_column(layers: &Tensor, stack_index: &Tensor, j: i64, c: i64) -> Result<Tensor, TchError> {
    layers
        .f_select(1, j)?
        .f_select(1, c)?
        .f_index_select(0, stack_index)
}

/// Diagonal entry `(c, c)` of tensor row `j` of `tensor` `(S, N, 3, 3)`, per point.
fn tensor_entry(tensor: &Tensor, stack_index: &Tensor, j: i64, c: i64) -> Result<Tensor, TchError> {
    tensor
        .f_select(1, j)?
        .f_select(1, c)?
        .f_select(1, c)?
        .f_index_select(0, stack_index)
}

/// [`modes`] of layer row `j` at every point.
fn modes_at(wave: &Wave, tensor: &Tensor, stack_index: &Tensor, j: i64) -> Result<Modes, TchError> {
    modes(
        wave,
        &tensor_entry(tensor, stack_index, j, 0)?,
        &tensor_entry(tensor, stack_index, j, 2)?,
    )
}

/// The recursion from the backing up, as in `solve_point_recursive`.
///
/// Shapes: `q` and `stack_index` `(n,)`, `layers` `(S, N, 4)`, `tensor`
/// `(S, N, 3, 3)`, `energies_ev` `(S,)`, `N >= 2`; no validation is done here.
/// Returns the amplitudes at the top interface and, when `keep`, the
/// amplitudes at every interface `1..N-1` in index order (element `0` is the
/// top interface, element `N - 2` the backing interface); otherwise an empty
/// vector.
///
/// # Errors
/// [`TchError::Shape`] when `layers` has fewer than two rows; any other
/// [`TchError`] from libtorch.
pub fn sweep(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
    keep: bool,
) -> Result<(Amplitudes, Vec<Amplitudes>), TchError> {
    let n = match layers.size().as_slice() {
        &[_, n, _] if n >= 2 => n,
        size => {
            return Err(TchError::Shape(format!(
                "layers must be (S, N >= 2, 4), got {size:?}"
            )))
        }
    };
    let k0 = crate::wavenumber(energies_ev)?.f_index_select(0, stack_index)?;
    let wave = wave(q, &k0)?;
    let sigma = |j| layer_column(layers, stack_index, j, 3);
    let thickness = |j| layer_column(layers, stack_index, j, 0);
    let mut kept = Vec::new();

    let mut below = modes_at(&wave, tensor, stack_index, n - 1)?;
    let above = modes_at(&wave, tensor, stack_index, n - 2)?;
    let mut x = step(
        &wave,
        &above,
        &below,
        &sigma(n - 1)?,
        &thickness(n - 1)?,
        None,
    )?;
    below = above;
    for j in (1..n - 1).rev() {
        if keep {
            kept.push(x.shallow_clone());
        }
        let above = modes_at(&wave, tensor, stack_index, j - 1)?;
        x = step(&wave, &above, &below, &sigma(j)?, &thickness(j)?, Some(&x))?;
        below = above;
    }
    if keep {
        kept.push(x.shallow_clone());
        kept.reverse();
    }
    Ok((x, kept))
}
