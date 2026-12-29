//! Uniaxial reflectivity drivers, parallel across q-points via [`rayon`].
//!
//! This module validates inputs and packs tensors into [`LayerCoeffs`]; the
//! per-q recursions live in [`crate::kernel`].

use nalgebra::Matrix3;
use num_complex::Complex;
use rayon::prelude::*;

use crate::parallel::install;

use crate::kernel::{self, LayerCoeffs, LayerGrad, RecursiveLayer};
use refloxide_core::error::{RefloxideError, Result};
pub use refloxide_core::{
    jvp_coeffs, layer_coeffs, validate_batch, validate_points, wavenumber, Layer, PointsJvpOutput,
    PointsTangents, UniaxialBatchOutput, UniaxialOutput,
};

/// Complex alias used throughout the kernel.
type C = Complex<f64>;

/// `([R_pp, R_ss], dL/dq)` for one point of the reverse pass.
type PointVjp = ([f64; 2], f64);

/// One stack's gradient rows: slab columns and tensors.
type StackGrad = (Vec<[f64; 4]>, Vec<Matrix3<C>>);

/// Computes polarized reflectance and transmission for a uniaxial multilayer.
///
/// # Parameters
/// - `q`: scattering wavevectors in `1/Angstrom`.
/// - `layers`: per-slab parameters, length `nlayers`. The first and last
///   entries describe the fronting and the backing.
/// - `tensor`: per-slab 3x3 dispersion tensor, length `nlayers`. The
///   Berreman dielectric is built as `eps = conj(I - 2 * tensor)`.
/// - `energy_ev`: photon energy in eV. Must be strictly positive.
/// - `parallel`: when true, distribute q-points across rayon's global thread
///   pool. When false, run sequentially. Callers driving the kernel from a
///   Python fitting routine that is itself multi-threaded or multi-process
///   should pass `false` to avoid CPU oversubscription. The rayon pool size
///   is controlled by the `RAYON_NUM_THREADS` environment variable when set.
///
/// # Errors
/// Returns [`RefloxideError`] for shape mismatches, fewer than two slabs, and
/// non-finite or non-positive energies.
pub fn uniaxial_reflectivity(
    q: &[f64],
    layers: &[Layer],
    tensor: &[Matrix3<C>],
    energy_ev: f64,
    parallel: bool,
) -> Result<UniaxialOutput> {
    if layers.len() != tensor.len() {
        return Err(RefloxideError::LayerCountMismatch {
            layers: layers.len(),
            tensor: tensor.len(),
        });
    }
    if layers.len() < 2 {
        return Err(RefloxideError::InsufficientLayers(layers.len()));
    }
    if !energy_ev.is_finite() || energy_ev <= 0.0 {
        return Err(RefloxideError::InvalidEnergy(energy_ev));
    }

    let k0 = wavenumber(energy_ev);
    let hoisted = kernel::hoist_layers(k0, &layer_coeffs(layers, tensor));
    let solve = |&qi: &f64| kernel::solve_point_rt(qi, k0, &hoisted);
    let (refl, tran) = if parallel {
        install(|| q.par_iter().map(solve).unzip())
    } else {
        q.iter().map(solve).unzip()
    };
    Ok(UniaxialOutput { refl, tran })
}

/// Polarized reflectance only, for callers that discard transmission.
///
/// Same inputs, validation, and `(0, 0) = R_pp`, `(1, 1) = R_ss` packing as
/// [`uniaxial_reflectivity`], evaluated with the decoupled uniaxial-z
/// recursion ([`crate::kernel::solve_point_recursive`]), without the extra
/// work transmission takes. Cross-polarized entries are exactly zero.
///
/// # Errors
/// Shape and energy errors as for [`uniaxial_reflectivity`].
pub fn uniaxial_reflectance(
    q: &[f64],
    layers: &[Layer],
    tensor: &[Matrix3<C>],
    energy_ev: f64,
    parallel: bool,
) -> Result<Vec<[[f64; 2]; 2]>> {
    if layers.len() != tensor.len() {
        return Err(RefloxideError::LayerCountMismatch {
            layers: layers.len(),
            tensor: tensor.len(),
        });
    }
    if layers.len() < 2 {
        return Err(RefloxideError::InsufficientLayers(layers.len()));
    }
    if !energy_ev.is_finite() || energy_ev <= 0.0 {
        return Err(RefloxideError::InvalidEnergy(energy_ev));
    }
    let k0 = wavenumber(energy_ev);
    let hoisted = kernel::hoist_layers(k0, &layer_coeffs(layers, tensor));
    let solve = |&qi: &f64| {
        let [r_pp, r_ss] = kernel::solve_point_hoisted(qi, k0, &hoisted);
        [[r_pp, 0.0], [0.0, r_ss]]
    };
    Ok(if parallel {
        install(|| q.par_iter().map(solve).collect())
    } else {
        q.iter().map(solve).collect()
    })
}

/// Wavenumber and hoisted records of every stack.
fn hoist_stacks(
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
) -> Vec<(f64, Vec<RecursiveLayer<f64>>)> {
    layers
        .iter()
        .zip(tensor)
        .zip(energies_ev)
        .map(|((l, t), &e)| {
            let k0 = wavenumber(e);
            (k0, kernel::hoist_layers(k0, &layer_coeffs(l, t)))
        })
        .collect()
}

/// Computes polarized reflectance for many energies sharing one q-grid.
///
/// # Parameters
/// - `q`: scattering wavevectors in `1/Angstrom`, length `n_q`.
/// - `layers`: per-energy slab rows with shape conceptually `(n_E, N, 4)`.
/// - `tensor`: per-energy tensors with shape `(n_E, N, 3, 3)`.
/// - `energies_ev`: photon energies in eV, length `n_E`.
/// - `parallel`: distribute flattened `(energy, q)` pairs across rayon.
///
/// # Errors
/// Same contract as [`uniaxial_reflectivity`].
pub fn uniaxial_reflectivity_batch(
    q: &[f64],
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
    parallel: bool,
) -> Result<UniaxialBatchOutput> {
    validate_batch(layers, tensor, energies_ev)?;
    let hoisted = hoist_stacks(layers, tensor, energies_ev);
    let solve_stack = |(k0, stack): &(f64, Vec<RecursiveLayer<f64>>)| {
        let solve = |&qi: &f64| kernel::solve_point_rt(qi, *k0, stack);
        if parallel {
            q.par_iter().map(solve).unzip()
        } else {
            q.iter().map(solve).unzip()
        }
    };
    let (refl, tran) = if parallel {
        install(|| hoisted.par_iter().map(solve_stack).unzip())
    } else {
        hoisted.iter().map(solve_stack).unzip()
    };

    Ok(UniaxialBatchOutput { refl, tran })
}

/// Polarized reflectance and transmission for independent `(q, stack)` points.
///
/// Generalizes [`uniaxial_reflectivity_batch`] to ragged q-grids: point `i`
/// is evaluated at `q[i]` against stack `stack_of[i]`, whose layers, tensors,
/// and photon energy are `layers[s]`, `tensor[s]`, and `energies_ev[s]`.
/// Typical use is one stack per photon energy with each energy's measured
/// q-grid (and per-polarization theta offsets) concatenated into `q`.
///
/// # Parameters
/// - `q`: scattering vector per point in `1/Angstrom`.
/// - `stack_of`: stack index per point, same length as `q`.
/// - `layers`, `tensor`, `energies_ev`: per-stack inputs as in
///   [`uniaxial_reflectivity_batch`].
/// - `parallel`: distribute points across rayon when true.
///
/// # Returns
/// [`UniaxialOutput`] with one entry per point, in input order.
///
/// # Errors
/// Same contract as [`uniaxial_reflectivity_batch`], plus
/// [`RefloxideError::InvalidShape`] for a length mismatch or out-of-range
/// stack index.
pub fn uniaxial_reflectivity_points(
    q: &[f64],
    stack_of: &[usize],
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
    parallel: bool,
) -> Result<UniaxialOutput> {
    validate_points(q, stack_of, layers, tensor, energies_ev)?;
    let hoisted = hoist_stacks(layers, tensor, energies_ev);
    let solve = |(&qi, &si): (&f64, &usize)| {
        let (k0, stack) = &hoisted[si];
        kernel::solve_point_rt(qi, *k0, stack)
    };
    let (refl, tran) = if parallel {
        install(|| q.par_iter().zip(stack_of).map(solve).unzip())
    } else {
        q.iter().zip(stack_of).map(solve).unzip()
    };
    Ok(UniaxialOutput { refl, tran })
}

/// Reflectance and directional derivatives for independent `(q, stack)` points.
///
/// Evaluates the decoupled uniaxial-z recursion (equal to the 4x4 kernel in
/// this scope) with forward-mode derivatives, see
/// [`crate::kernel::solve_point_recursive_jvp`]. Direction `k` moves `q` by
/// `tangents.dq[k]` and the stack inputs by `tangents.dlayers[k]` /
/// `tangents.dtensor[k]`; tangents enter through the same linear packing as
/// the values, so any parameterization whose host-side Jacobian is known
/// (analytically or by finite differences of the `f64` materialization)
/// maps onto exact kernel derivatives.
///
/// # Parameters
/// - `q`, `stack_of`, `layers`, `tensor`, `energies_ev`: as in
///   [`uniaxial_reflectivity_points`].
/// - `tangents`: per-direction tangents with matching shapes.
/// - `parallel`: distribute `(direction, point)` pairs across rayon.
///
/// # Errors
/// Shape and energy errors as for [`uniaxial_reflectivity_points`], plus
/// [`RefloxideError::InvalidShape`] for tangent shape mismatches.
pub fn uniaxial_reflectivity_points_jvp(
    q: &[f64],
    stack_of: &[usize],
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
    tangents: &PointsTangents,
    parallel: bool,
) -> Result<PointsJvpOutput> {
    let (coeffs, dcoeffs) = jvp_coeffs(q, stack_of, layers, tensor, energies_ev, tangents)?;
    let k0: Vec<f64> = energies_ev.iter().map(|&e| wavenumber(e)).collect();
    let n_points = q.len();
    let n_dirs = tangents.dq.len();
    let solve = |idx: usize| {
        let (dir, i) = (idx / n_points, idx % n_points);
        let si = stack_of[i];
        crate::kernel::solve_point_recursive_jvp(
            q[i],
            tangents.dq[dir][i],
            k0[si],
            &coeffs[si],
            &dcoeffs[dir][si],
        )
    };
    let total = n_dirs * n_points;
    let solved: Vec<([f64; 2], [f64; 2])> = if parallel {
        install(|| (0..total).into_par_iter().map(solve).collect())
    } else {
        (0..total).map(solve).collect()
    };
    let refl = if n_dirs == 0 {
        reflectance_by_stack(q, stack_of, &coeffs, &k0, parallel)
    } else {
        solved[..n_points].iter().map(|(r, _)| *r).collect()
    };
    Ok(PointsJvpOutput {
        refl,
        jac: solved.into_iter().map(|(_, d)| d).collect(),
    })
}

/// `[R_pp, R_ss]` per point, in input order, hoisting each stack once.
///
/// Points are grouped by stack (stable, so each group keeps input order);
/// each stack's records live only while its group is solved. Stacks run in
/// parallel and so do the points of each stack.
fn reflectance_by_stack(
    q: &[f64],
    stack_of: &[usize],
    coeffs: &[Vec<LayerCoeffs<f64>>],
    k0: &[f64],
    parallel: bool,
) -> Vec<[f64; 2]> {
    let n_stacks = coeffs.len();
    let (start, order) = group_by_stack(stack_of, n_stacks);
    let q_sorted: Vec<f64> = order.iter().map(|&i| q[i]).collect();
    let mut sorted = vec![[0.0; 2]; q.len()];
    let mut groups = Vec::with_capacity(n_stacks);
    let mut rest = sorted.as_mut_slice();
    for s in 0..n_stacks {
        let (head, tail) = rest.split_at_mut(start[s + 1] - start[s]);
        groups.push((s, head));
        rest = tail;
    }
    let solve = |(s, out): (usize, &mut [[f64; 2]])| {
        let qs = &q_sorted[start[s]..start[s + 1]];
        kernel::solve_stack_hoisted(qs, k0[s], &coeffs[s], out, parallel);
    };
    if parallel {
        install(|| groups.into_par_iter().for_each(solve));
    } else {
        groups.into_iter().for_each(solve);
    }
    let mut refl = vec![[0.0; 2]; q.len()];
    for (k, &i) in order.iter().enumerate() {
        refl[i] = sorted[k];
    }
    refl
}

/// Stable grouping of points by stack.
///
/// Returns `(start, order)`: the points of stack `s` are
/// `order[start[s]..start[s + 1]]`, in input order.
fn group_by_stack(stack_of: &[usize], n_stacks: usize) -> (Vec<usize>, Vec<usize>) {
    let mut start = vec![0usize; n_stacks + 1];
    for &si in stack_of {
        start[si + 1] += 1;
    }
    for s in 0..n_stacks {
        start[s + 1] += start[s];
    }
    let mut order = vec![0usize; stack_of.len()];
    let mut next = start.clone();
    for (i, &si) in stack_of.iter().enumerate() {
        order[next[si]] = i;
        next[si] += 1;
    }
    (start, order)
}

/// Reflectance and the gradient of a weighted sum of it, for `(q, stack)` points.
///
/// Returned by [`uniaxial_reflectivity_points_vjp`]. The gradient is that
/// of `L = sum_i (w_i[0] R_pp,i + w_i[1] R_ss,i)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PointsVjpOutput {
    /// `[R_pp, R_ss]` per point, in input order.
    pub refl: Vec<[f64; 2]>,
    /// `dL/dq` per point, in input order; zero where `|q / 2| > k0`.
    pub grad_q: Vec<f64>,
    /// `(n_stacks, n_layers)` rows `[dL/dthickness, 0, 0, dL/dsigma]` in the
    /// column order of [`Layer`]; zero for the fronting, for the backing's
    /// thickness, and for stacks without points.
    pub grad_layers: Vec<Vec<[f64; 4]>>,
    /// `(n_stacks, n_layers)` tensor gradients `dL/dRe + i dL/dIm` in entries
    /// `[0, 0]` and `[2, 2]` (the entries the packing reads); zero elsewhere.
    pub grad_tensor: Vec<Vec<Matrix3<C>>>,
}

/// Reflectance and the gradient of a weighted sum of it, for `(q, stack)` points.
///
/// Reverse-mode counterpart of [`uniaxial_reflectivity_points_jvp`]: one
/// call returns the full gradient of
/// `L = sum_i (weights[i][0] R_pp,i + weights[i][1] R_ss,i)` with respect to
/// `q`, the slab rows and the tensors, at about twice the cost of the
/// values (see [`crate::kernel::solve_point_recursive_vjp`]).
///
/// Points are grouped by stack. Each stack's task owns that stack's
/// gradient rows; with `parallel`, its points are further split into chunks
/// that each accumulate into their own rows and are summed at the end, so a
/// single stack with many points still uses every core. Scratch is one
/// buffer of two complex numbers per row for each chunk.
///
/// # Parameters
/// - `q`, `stack_of`, `layers`, `tensor`, `energies_ev`: as in
///   [`uniaxial_reflectivity_points`].
/// - `weights`: `[w_pp, w_ss]` per point, same length as `q`.
/// - `parallel`: distribute stacks and their points across rayon.
///
/// # Returns
/// [`PointsVjpOutput`]. With `chi = conj(-2 t)` for a tensor entry
/// `t = delta + i beta`, the tensor gradient is `-4 dL/dchi`.
///
/// # Errors
/// Shape and energy errors as for [`uniaxial_reflectivity_points`], plus
/// [`RefloxideError::InvalidShape`] when `weights` and `q` differ in length.
pub fn uniaxial_reflectivity_points_vjp(
    q: &[f64],
    stack_of: &[usize],
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
    weights: &[[f64; 2]],
    parallel: bool,
) -> Result<PointsVjpOutput> {
    validate_points(q, stack_of, layers, tensor, energies_ev)?;
    if weights.len() != q.len() {
        return Err(RefloxideError::InvalidShape(format!(
            "weights length {} must match q length {}",
            weights.len(),
            q.len()
        )));
    }
    let n_stacks = layers.len();
    let (start, order) = group_by_stack(stack_of, n_stacks);
    let q_sorted: Vec<f64> = order.iter().map(|&i| q[i]).collect();
    let w_sorted: Vec<[f64; 2]> = order.iter().map(|&i| weights[i]).collect();
    let mut sorted: Vec<PointVjp> = vec![([0.0; 2], 0.0); q.len()];
    let mut groups = Vec::with_capacity(n_stacks);
    let mut rest = sorted.as_mut_slice();
    for s in 0..n_stacks {
        let (head, tail) = rest.split_at_mut(start[s + 1] - start[s]);
        groups.push((s, head));
        rest = tail;
    }
    let solve = |(s, out): (usize, &mut [PointVjp])| {
        let coeffs = layer_coeffs(&layers[s], &tensor[s]);
        let span = start[s]..start[s + 1];
        let grad = stack_vjp(
            &q_sorted[span.clone()],
            &w_sorted[span],
            wavenumber(energies_ev[s]),
            &coeffs,
            out,
            parallel,
        );
        pack_stack_grad(&grad)
    };
    let rows: Vec<StackGrad> = if parallel {
        install(|| groups.into_par_iter().map(solve).collect())
    } else {
        groups.into_iter().map(solve).collect()
    };
    let (grad_layers, grad_tensor) = rows.into_iter().unzip();
    let mut refl = vec![[0.0; 2]; q.len()];
    let mut grad_q = vec![0.0; q.len()];
    for (k, &i) in order.iter().enumerate() {
        (refl[i], grad_q[i]) = sorted[k];
    }
    Ok(PointsVjpOutput {
        refl,
        grad_q,
        grad_layers,
        grad_tensor,
    })
}

/// Reverse pass over the points of one stack; returns the summed layer gradient.
///
/// `out[i]` receives `([R_pp, R_ss], dL/dq)` at `q[i]`. With `parallel`,
/// rayon splits the points into chunks, each folding into its own
/// accumulator and scratch, and the chunk accumulators are summed.
fn stack_vjp(
    q: &[f64],
    weights: &[[f64; 2]],
    k0: f64,
    coeffs: &[LayerCoeffs<f64>],
    out: &mut [PointVjp],
    parallel: bool,
) -> Vec<LayerGrad<f64>> {
    let n = coeffs.len();
    type Acc = (Vec<LayerGrad<f64>>, Vec<[C; 2]>);
    let fresh = || -> Acc { (vec![LayerGrad::default(); n], Vec::new()) };
    let step = |(mut grad, mut scratch): Acc,
                (o, (&qi, &wi)): (&mut PointVjp, (&f64, &[f64; 2]))| {
        *o = kernel::solve_point_recursive_vjp(qi, k0, coeffs, wi, &mut scratch, &mut grad);
        (grad, scratch)
    };
    if parallel {
        out.par_iter_mut()
            .zip(q.par_iter().zip(weights))
            .fold(fresh, step)
            .map(|(grad, _)| grad)
            .reduce_with(|mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    x.chi_o += y.chi_o;
                    x.chi_e += y.chi_e;
                    x.thickness += y.thickness;
                    x.sigma += y.sigma;
                }
                a
            })
            .unwrap_or_else(|| vec![LayerGrad::default(); n])
    } else {
        out.iter_mut()
            .zip(q.iter().zip(weights))
            .fold(fresh(), step)
            .0
    }
}

/// Kernel gradient rows to `[dL/dd, 0, 0, dL/dsigma]` and tensor gradients.
///
/// `chi = conj(-2 t)` gives `dL/dRe t + i dL/dIm t = -4 chi_bar`.
fn pack_stack_grad(grad: &[LayerGrad<f64>]) -> StackGrad {
    let n = grad.len();
    let mut layer_rows = Vec::with_capacity(n);
    let mut tensor_rows = Vec::with_capacity(n);
    for (j, g) in grad.iter().enumerate() {
        let thickness = if j == 0 || j + 1 == n {
            0.0
        } else {
            g.thickness
        };
        let sigma = if j == 0 { 0.0 } else { g.sigma };
        layer_rows.push([thickness, 0.0, 0.0, sigma]);
        let mut m = Matrix3::<C>::zeros();
        m[(0, 0)] = g.chi_o * -4.0;
        m[(2, 2)] = g.chi_e * -4.0;
        tensor_rows.push(m);
    }
    (layer_rows, tensor_rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn batch_matches_sequential_uniaxial() {
        use nalgebra::Vector3;

        let q = vec![0.02, 0.05, 0.1];
        let layers_a = vec![
            Layer::new(0.0, 0.0, 0.0, 0.0),
            Layer::new(100.0, 1e-6, 1e-8, 2.0),
            Layer::new(0.0, 2e-6, 0.0, 0.0),
        ];
        let n = Complex::new(1.0 - 1e-6, -1e-8);
        let tensor_a = vec![
            Matrix3::from_diagonal(&Vector3::new(n, n, n)),
            Matrix3::from_diagonal(&Vector3::new(
                Complex::new(1.0 - 2e-6, -2e-8),
                Complex::new(1.0 - 2e-6, -2e-8),
                Complex::new(1.0 - 3e-6, -3e-8),
            )),
            Matrix3::from_diagonal(&Vector3::new(
                Complex::new(1.0 - 2e-6, 0.0),
                Complex::new(1.0 - 2e-6, 0.0),
                Complex::new(1.0 - 2e-6, 0.0),
            )),
        ];
        let energies_ev = [250.0, 284.4];
        let single: Vec<_> = energies_ev
            .iter()
            .map(|&energy_ev| {
                uniaxial_reflectivity(&q, &layers_a, &tensor_a, energy_ev, false).unwrap()
            })
            .collect();
        let batch = uniaxial_reflectivity_batch(
            &q,
            &[layers_a.clone(), layers_a],
            &[tensor_a.clone(), tensor_a],
            &energies_ev,
            false,
        )
        .unwrap();
        for (ei, one) in single.iter().enumerate() {
            for qi in 0..q.len() {
                for r in 0..2 {
                    for c in 0..2 {
                        assert_relative_eq!(
                            batch.refl[ei][qi][r][c],
                            one.refl[qi][r][c],
                            epsilon = 1e-12
                        );
                    }
                }
            }
        }
    }
}
