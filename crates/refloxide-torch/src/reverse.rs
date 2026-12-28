//! Reverse pass of the uniaxial recursion with bounded memory.
//!
//! The layer loop is never recorded on torch's tape as a whole. Per chunk of
//! points the forward sweep is recomputed under no-grad, keeping the
//! amplitudes at every interface, and the interfaces are then walked from the
//! top down: each [`kernel::step`] is re-run with gradient tracking on its own
//! inputs only, contracted with the incoming adjoint, and differentiated by
//! torch's autograd. Peak memory is the stored amplitudes plus the tape of one
//! step, both proportional to the chunk size.

use crate::kernel::{self, Amplitudes};
use tch::{TchError, Tensor};

/// A leaf sharing `t`'s values, with gradient tracking on.
fn leaf(t: &Tensor) -> Result<Tensor, TchError> {
    t.f_detach()?.f_set_requires_grad(true)
}

/// Leaves for both amplitudes of `x`.
fn leaf_amplitudes(x: &Amplitudes) -> Result<Amplitudes, TchError> {
    Ok(Amplitudes {
        s: leaf(&x.s)?,
        p: leaf(&x.p)?,
    })
}

/// Gradients of the real scalar `objective` with respect to `leaves`, each
/// shaped like its leaf. A leaf the graph did not reach (an undefined result
/// from the engine) gets zeros.
fn gradients(objective: &Tensor, leaves: &[&Tensor]) -> Result<Vec<Tensor>, TchError> {
    let grads = Tensor::f_run_backward(&[objective], leaves, false, false)?;
    grads
        .into_iter()
        .zip(leaves)
        .map(|(g, l)| if g.defined() { Ok(g) } else { l.f_zeros_like() })
        .collect()
}

/// `sum(Re(a) Re(x) + Im(a) Im(x))` over both amplitudes: the real scalar
/// whose gradient carries the adjoint `a` through `x`.
fn contract(adjoint: &Amplitudes, x: &Amplitudes) -> Result<Tensor, TchError> {
    let part = |a: &Tensor, x: &Tensor| -> Result<Tensor, TchError> {
        a.f_view_as_real()?
            .f_mul(&x.f_view_as_real()?)?
            .f_sum(None::<tch::Kind>)
    };
    part(&adjoint.s, &x.s)?.f_add(&part(&adjoint.p, &x.p)?)
}

/// Adds `g` into the view `target` in place.
fn accumulate(target: Result<Tensor, TchError>, g: &Tensor) -> Result<(), TchError> {
    let mut target = target?;
    target.f_add_(g).map(|_| ())
}

/// Element `i` of the kept amplitudes (interface `i + 1`).
fn kept_at(kept: &[Amplitudes], i: i64) -> Result<&Amplitudes, TchError> {
    usize::try_from(i)
        .ok()
        .and_then(|i| kept.get(i))
        .ok_or_else(|| TchError::Shape(format!("no amplitudes kept for interface {}", i + 1)))
}

/// Column `c` of layer row `j` of `t` `(S, N, 4)`, per stack.
fn column(t: &Tensor, j: i64, c: i64) -> Result<Tensor, TchError> {
    t.f_select(1, j)?.f_select(1, c)
}

/// Diagonal entry `(c, c)` of tensor row `j` of `t` `(S, N, 3, 3)`, per stack.
fn diagonal(t: &Tensor, j: i64, c: i64) -> Result<Tensor, TchError> {
    t.f_select(1, j)?.f_select(1, c)?.f_select(1, c)
}

/// Gradients `(grad_q, grad_layers, grad_tensor)` of `sum(grad_refl * R)`,
/// with `R = reflectance(sweep(...))` the `(n, 2)` forward result.
///
/// Shapes as in [`kernel::sweep`], plus `grad_refl` `(n, 2)`. Each gradient
/// has the shape, dtype and device of its input; complex gradients follow
/// torch's convention `dL/dRe + i dL/dIm`. Entries the kernel does not read
/// stay exactly zero. Points are handled `chunk_points` at a time (all at
/// once for `None`). Grad mode is managed here, so this may be called with
/// gradient tracking off, as from a `torch.autograd.Function.backward`.
///
/// # Errors
/// [`TchError::Shape`] for `chunk_points < 1` or `layers` not
/// `(S, N >= 2, 4)`; any other [`TchError`] from libtorch.
pub fn vjp(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
    grad_refl: &Tensor,
    chunk_points: Option<i64>,
) -> Result<(Tensor, Tensor, Tensor), TchError> {
    let n_points = q.size().first().copied().unwrap_or(0);
    let chunk = chunk_points.unwrap_or(n_points);
    if chunk_points.is_some_and(|c| c < 1) {
        return Err(TchError::Shape(format!(
            "chunk_points must be >= 1, got {chunk}"
        )));
    }
    tch::no_grad(|| {
        let grad_q = q.f_zeros_like()?;
        let grad_layers = layers.f_zeros_like()?;
        let grad_tensor = tensor.f_zeros_like()?;
        let mut start = 0;
        while start < n_points {
            let len = chunk.min(n_points - start);
            chunk_vjp(
                &q.f_narrow(0, start, len)?,
                &stack_index.f_narrow(0, start, len)?,
                layers,
                tensor,
                energies_ev,
                &grad_refl.f_narrow(0, start, len)?,
                &grad_q.f_narrow(0, start, len)?,
                &grad_layers,
                &grad_tensor,
            )?;
            start += len;
        }
        Ok((grad_q, grad_layers, grad_tensor))
    })
}

/// [`vjp`] for one chunk, adding into the gradient buffers (`grad_q` is the
/// chunk's view). Runs under no-grad, turning tracking on per local step.
#[allow(clippy::too_many_arguments)]
fn chunk_vjp(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
    grad_refl: &Tensor,
    grad_q: &Tensor,
    grad_layers: &Tensor,
    grad_tensor: &Tensor,
) -> Result<(), TchError> {
    // 1. Amplitudes at interfaces 1..N-1 (element i is interface i + 1).
    let (_, kept) = kernel::sweep(q, stack_index, layers, tensor, energies_ev, true)?;
    let n = i64::try_from(kept.len()).map_err(|e| TchError::Shape(e.to_string()))? + 1;
    let k0 = crate::wavenumber(energies_ev)?.f_index_select(0, stack_index)?;
    let gather = |t: &Tensor| t.f_index_select(0, stack_index);

    // 2. Adjoint of the top amplitudes.
    let mut adjoint = tch::with_grad(|| -> Result<Amplitudes, TchError> {
        let x_top = leaf_amplitudes(kept_at(&kept, 0)?)?;
        let objective = kernel::reflectance(&x_top)?
            .f_mul(grad_refl)?
            .f_sum(None::<tch::Kind>)?;
        let g = gradients(&objective, &[&x_top.s, &x_top.p])?;
        let [s, p]: [Tensor; 2] = g
            .try_into()
            .map_err(|_| TchError::Shape("expected two gradients".into()))?;
        Ok(Amplitudes { s, p })
    })?;

    // 3. Interfaces from the top down; interface j lies between rows j-1 and j.
    for j in 1..n {
        let inner = j < n - 1;
        let next = tch::with_grad(|| -> Result<Option<Amplitudes>, TchError> {
            let q_leaf = leaf(q)?;
            let above_xx = leaf(&diagonal(tensor, j - 1, 0)?)?;
            let above_zz = leaf(&diagonal(tensor, j - 1, 2)?)?;
            let below_xx = leaf(&diagonal(tensor, j, 0)?)?;
            let below_zz = leaf(&diagonal(tensor, j, 2)?)?;
            let sigma = leaf(&column(layers, j, 3)?)?;
            // The backing's thickness and amplitudes below are unused by `step`,
            // so they are not leaves there.
            let thickness = if inner {
                leaf(&column(layers, j, 0)?)?
            } else {
                column(layers, j, 0)?.f_detach()?
            };
            let x_below = if inner {
                Some(leaf_amplitudes(kept_at(&kept, j)?)?)
            } else {
                None
            };

            let wave = kernel::wave(&q_leaf, &k0)?;
            let above = kernel::modes(&wave, &gather(&above_xx)?, &gather(&above_zz)?)?;
            let below = kernel::modes(&wave, &gather(&below_xx)?, &gather(&below_zz)?)?;
            let x = kernel::step(
                &wave,
                &above,
                &below,
                &gather(&sigma)?,
                &gather(&thickness)?,
                x_below.as_ref(),
            )?;
            let objective = contract(&adjoint, &x)?;

            let mut leaves = vec![&q_leaf, &above_xx, &above_zz, &below_xx, &below_zz, &sigma];
            if let Some(xb) = &x_below {
                leaves.extend([&thickness, &xb.s, &xb.p]);
            }
            let g = gradients(&objective, &leaves)?;

            tch::no_grad(|| -> Result<Option<Amplitudes>, TchError> {
                let [g_q, g_axx, g_azz, g_bxx, g_bzz, g_sigma, rest @ ..] = g.as_slice() else {
                    return Err(TchError::Shape("missing step gradients".into()));
                };
                accumulate(Ok(grad_q.shallow_clone()), g_q)?;
                accumulate(diagonal(grad_tensor, j - 1, 0), g_axx)?;
                accumulate(diagonal(grad_tensor, j - 1, 2), g_azz)?;
                accumulate(diagonal(grad_tensor, j, 0), g_bxx)?;
                accumulate(diagonal(grad_tensor, j, 2), g_bzz)?;
                accumulate(column(grad_layers, j, 3), g_sigma)?;
                match rest {
                    [g_thickness, s, p] => {
                        accumulate(column(grad_layers, j, 0), g_thickness)?;
                        Ok(Some(Amplitudes {
                            s: s.shallow_clone(),
                            p: p.shallow_clone(),
                        }))
                    }
                    // The backing interface: nothing lies below it.
                    _ => Ok(None),
                }
            })
        })?;
        if let Some(next) = next {
            adjoint = next;
        }
    }
    Ok(())
}
