//! PyO3 bindings for the refloxide kernel.
//!
//! Exposes [`refloxide_tmm::uniaxial::uniaxial_reflectivity`] as a Python function on
//! the `refloxide.rust` module. The GIL is released during the kernel call so
//! that rayon can actually parallelize across the available threads.

mod points;

use nalgebra::Matrix3;
use num_complex::Complex;
use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArrayDyn,
};
use pyo3::prelude::*;

use refloxide_core::error::{RefloxideError, Result};
use refloxide_tmm::bookended::{
    bookended_uniaxial_reflectivity as core_bookended, BookendedParams,
};

use refloxide_optics::optics::{
    interpolate_ooc_linear, isotropic_tensor, lab_diagonal_uniaxial_batch, pack_diagonal_tensors,
};
use refloxide_optics::sld::{
    molecular_index_at_ooc as core_molecular_index_at_ooc,
    tensor_to_slab_row as core_tensor_to_slab_row, uniaxial_lab_tensor as core_uniaxial_lab_tensor,
};
use refloxide_optics::{peak_sum_molecular as core_peak_sum_molecular, LineKind, PeakSpec};
use refloxide_tmm::general_stack::general_reflectivity as core_general_solve;
use refloxide_tmm::uniaxial::{
    uniaxial_reflectivity as core_solve, uniaxial_reflectivity_batch as core_solve_batch, Layer,
};

/// Maps a kernel error to the Python exception type the bindings raise.
fn to_pyerr(err: RefloxideError) -> PyErr {
    match err {
        RefloxideError::InvalidShape(_)
        | RefloxideError::LayerCountMismatch { .. }
        | RefloxideError::InsufficientLayers(_)
        | RefloxideError::InvalidEnergy(_)
        | RefloxideError::InvalidParameter(_) => {
            pyo3::exceptions::PyValueError::new_err(err.to_string())
        }
        RefloxideError::SingularDynamicMatrix { .. }
        | RefloxideError::Gpu(_)
        | RefloxideError::ThreadPool(_) => {
            pyo3::exceptions::PyRuntimeError::new_err(err.to_string())
        }
    }
}

type C = Complex<f64>;

type UniaxialPyArrays<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<C>>);

type UniaxialBatchPyArrays<'py> = (Bound<'py, PyArray4<f64>>, Bound<'py, PyArray4<C>>);

type PointsJvpPyArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<f64>>);

type PeakSumPyArrays<'py> = (Bound<'py, PyArray2<C>>, Bound<'py, PyArray2<C>>);

type PointsVjpPyArrays<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray4<C>>,
);

type UnpackedInputs = (Vec<f64>, Vec<Layer>, Vec<Matrix3<C>>);

type UnpackedBatchInputs = (Vec<f64>, Vec<Vec<Layer>>, Vec<Vec<Matrix3<C>>>, Vec<f64>);

/// Computes uniaxial reflection and transmission.
///
/// See [`refloxide_tmm::uniaxial::uniaxial_reflectivity`] for the contract. The
/// numpy arrays are copied into owned Rust buffers before the kernel runs,
/// after which the GIL is released for the duration of the solve.
///
/// `parallel` defaults to `True`. Callers driving the function from a Python
/// fitting routine that is itself multi-threaded or multi-process (for
/// example refnx fitters with worker pools, emcee with parallel walkers, or
/// `multiprocessing.Pool`) should pass `parallel=False` to keep the rayon
/// pool from oversubscribing the CPU. The same effect can be obtained
/// process-wide by setting the environment variable `RAYON_NUM_THREADS=1`
/// before importing `refloxide`.
///
/// `device` selects `"cpu"` (default; `f64` 4x4 with transmission) or
/// `"gpu"` (`f32` recursion on the shared GPU context, `NaN` transmission);
/// see [`refloxide_gpu::uniaxial_reflectivity_batch`]. `parallel` is ignored on
/// the GPU.
#[pyfunction]
#[pyo3(signature = (q, layers, tensor, energy_ev, parallel = true, device = "cpu"))]
fn uniaxial_reflectivity<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    layers: PyReadonlyArray2<'py, f64>,
    tensor: PyReadonlyArray3<'py, C>,
    energy_ev: f64,
    parallel: bool,
    device: &str,
) -> PyResult<UniaxialPyArrays<'py>> {
    let use_gpu = parse_device(device)?;
    let (q_vec, layers_rust, tensor_rust) =
        unpack_inputs(&q, &layers, &tensor).map_err(to_pyerr)?;

    if use_gpu {
        let out = py
            .detach(|| {
                gpu_batch(
                    &q_vec,
                    std::slice::from_ref(&layers_rust),
                    std::slice::from_ref(&tensor_rust),
                    &[energy_ev],
                )
            })
            .map_err(to_pyerr)?;
        let single = refloxide_tmm::uniaxial::UniaxialOutput {
            refl: out.refl.into_iter().next().unwrap_or_default(),
            tran: out.tran.into_iter().next().unwrap_or_default(),
        };
        return pack_uniaxial_output(py, &single);
    }

    let out = py
        .detach(|| core_solve(&q_vec, &layers_rust, &tensor_rust, energy_ev, parallel))
        .map_err(to_pyerr)?;
    pack_uniaxial_output(py, &out)
}

/// Batched uniaxial reflectivity over shared ``q`` and many energies.
///
/// `device` behaves as in [`uniaxial_reflectivity`].
#[pyfunction]
#[pyo3(signature = (q, layers, tensor, energies_ev, parallel = true, device = "cpu"))]
fn uniaxial_reflectivity_batch<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    layers: PyReadonlyArray3<'py, f64>,
    tensor: PyReadonlyArray4<'py, C>,
    energies_ev: PyReadonlyArray1<'py, f64>,
    parallel: bool,
    device: &str,
) -> PyResult<UniaxialBatchPyArrays<'py>> {
    let use_gpu = parse_device(device)?;
    let (q_vec, layers_rust, tensor_rust, energies_rust) =
        unpack_batch_inputs(&q, &layers, &tensor, &energies_ev).map_err(to_pyerr)?;

    if use_gpu {
        let out = py
            .detach(|| gpu_batch(&q_vec, &layers_rust, &tensor_rust, &energies_rust))
            .map_err(to_pyerr)?;
        return pack_uniaxial_batch_output(py, &out);
    }

    let out = py
        .detach(|| core_solve_batch(&q_vec, &layers_rust, &tensor_rust, &energies_rust, parallel))
        .map_err(to_pyerr)?;
    pack_uniaxial_batch_output(py, &out)
}

/// Uniaxial reflectivity for independent `(q, stack)` points.
///
/// See [`refloxide_tmm::uniaxial::uniaxial_reflectivity_points`]; `stack_index`
/// must be non-negative. `device` behaves as in [`uniaxial_reflectivity`],
/// with the whole call issued as one GPU dispatch.
#[pyfunction]
#[pyo3(signature = (q, stack_index, layers, tensor, energies_ev, parallel = true, device = "cpu"))]
#[allow(clippy::too_many_arguments)]
fn uniaxial_reflectivity_points<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    stack_index: PyReadonlyArray1<'py, i64>,
    layers: PyReadonlyArray3<'py, f64>,
    tensor: PyReadonlyArray4<'py, C>,
    energies_ev: PyReadonlyArray1<'py, f64>,
    parallel: bool,
    device: &str,
) -> PyResult<UniaxialPyArrays<'py>> {
    if parse_device(device)? {
        let inputs = gpu_point_inputs(&q, &stack_index, &layers, &tensor, &energies_ev)?;
        let n_points = inputs.q.len();
        // Same arrays as `refloxide_gpu::uniaxial_reflectivity_points`
        // packed by `pack_uniaxial_output`: zero cross terms, NaN
        // transmission. The output buffers are filled on a second thread
        // while the device runs.
        let (out, mut refl, tran) = py.detach(|| {
            std::thread::scope(|scope| {
                let fill = scope.spawn(|| {
                    (
                        vec![0.0f64; 4 * n_points],
                        Array3::<C>::from_elem((n_points, 2, 2), C::new(f64::NAN, f64::NAN)),
                    )
                });
                let out = if n_points == 0 {
                    Ok(Vec::new())
                } else {
                    refloxide_gpu::shared_context().and_then(|ctx| {
                        ctx.reflectivity_points(
                            &inputs.q,
                            &inputs.stack_of,
                            &inputs.k0,
                            &inputs.records,
                            inputs.n_layers,
                        )
                    })
                };
                let (refl, tran) = fill.join().map_err(|_| {
                    pyo3::exceptions::PyRuntimeError::new_err("output allocation failed")
                })?;
                Ok::<_, PyErr>((out.map_err(to_pyerr)?, refl, tran))
            })
        })?;
        drop(inputs);
        for (cell, r) in refl.as_chunks_mut::<4>().0.iter_mut().zip(&out) {
            cell[0] = f64::from(r[0]);
            cell[3] = f64::from(r[1]);
        }
        let refl = Array3::from_shape_vec((n_points, 2, 2), refl)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        return Ok((refl.into_pyarray(py), tran.into_pyarray(py)));
    }
    let (q_vec, layers_rust, tensor_rust, energies_rust) =
        unpack_batch_inputs(&q, &layers, &tensor, &energies_ev).map_err(to_pyerr)?;
    let stack_of = stack_index
        .as_array()
        .iter()
        .map(|&s| usize::try_from(s))
        .collect::<std::result::Result<Vec<usize>, _>>()
        .map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("stack_index entries must be non-negative")
        })?;

    let out = py
        .detach(|| {
            refloxide_tmm::uniaxial::uniaxial_reflectivity_points(
                &q_vec,
                &stack_of,
                &layers_rust,
                &tensor_rust,
                &energies_rust,
                parallel,
            )
        })
        .map_err(to_pyerr)?;
    pack_uniaxial_output(py, &out)
}

/// Validates point inputs and narrows them for the GPU in one pass.
///
/// Applies the array-shape checks of `unpack_batch_inputs` and the
/// binding's non-negative `stack_index` rule, then hands the numpy views to
/// [`refloxide_gpu::PointInputsF32::new`] (the checks of
/// [`refloxide_core::validate_points`] and the record packing), without
/// the per-stack `Vec<Layer>` and `Matrix3` copies of the CPU entries.
fn gpu_point_inputs(
    q: &PyReadonlyArray1<'_, f64>,
    stack_index: &PyReadonlyArray1<'_, i64>,
    layers: &PyReadonlyArray3<'_, f64>,
    tensor: &PyReadonlyArray4<'_, C>,
    energies_ev: &PyReadonlyArray1<'_, f64>,
) -> PyResult<refloxide_gpu::PointInputsF32> {
    let layers_view = layers.as_array();
    let tensor_view = tensor.as_array();
    let energies = energies_ev.as_array();
    check_batch_shapes(&layers_view, &tensor_view, energies.len()).map_err(to_pyerr)?;
    let stacks = stack_index.as_array();
    if stacks.iter().any(|&s| s < 0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "stack_index entries must be non-negative",
        ));
    }
    let energies_vec: Vec<f64> = energies.iter().copied().collect();
    let rows = layers_view
        .rows()
        .into_iter()
        .zip(tensor_view.slice(numpy::ndarray::s![.., .., 0, 0]))
        .zip(tensor_view.slice(numpy::ndarray::s![.., .., 2, 2]))
        .map(|((row, &t_xx), &t_zz)| (row[0], row[3], t_xx, t_zz));
    refloxide_gpu::PointInputsF32::new(
        q.as_array().iter().copied(),
        // Non-negative, so the cast is exact on 64-bit targets; indices
        // past the stack count are reported as given.
        stacks.iter().map(|&s| s as usize),
        rows,
        layers_view.shape()[1],
        &energies_vec,
    )
    .map_err(to_pyerr)
}

/// Reflectance and Jacobian-vector products for independent `(q, stack)` points.
///
/// See [`refloxide_tmm::uniaxial::uniaxial_reflectivity_points_jvp`]. Returns
/// `(refl, jac)` with `refl` shaped `(n_points, 2)` holding `[R_pp, R_ss]`
/// and `jac` shaped `(n_dirs, n_points, 2)` holding `[dR_pp, dR_ss]`.
#[pyfunction]
#[pyo3(signature = (q, stack_index, layers, tensor, energies_ev, dq, dlayers, dtensor, parallel = true, device = "cpu"))]
#[allow(clippy::too_many_arguments)]
fn uniaxial_reflectivity_points_jvp<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    stack_index: PyReadonlyArray1<'py, i64>,
    layers: PyReadonlyArray3<'py, f64>,
    tensor: PyReadonlyArray4<'py, C>,
    energies_ev: PyReadonlyArray1<'py, f64>,
    dq: PyReadonlyArray2<'py, f64>,
    dlayers: PyReadonlyArray4<'py, f64>,
    dtensor: PyReadonlyArrayDyn<'py, C>,
    parallel: bool,
    device: &str,
) -> PyResult<PointsJvpPyArrays<'py>> {
    let use_gpu = parse_device(device)?;
    let (q_vec, layers_rust, tensor_rust, energies_rust) =
        unpack_batch_inputs(&q, &layers, &tensor, &energies_ev).map_err(to_pyerr)?;
    let stack_of = stack_index
        .as_array()
        .iter()
        .map(|&s| usize::try_from(s))
        .collect::<std::result::Result<Vec<usize>, _>>()
        .map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("stack_index entries must be non-negative")
        })?;
    let tangents = unpack_tangents(&dq, &dlayers, &dtensor, &layers_rust).map_err(to_pyerr)?;
    let n_points = q_vec.len();
    let n_dirs = tangents.dq.len();

    let out = py
        .detach(|| {
            if use_gpu {
                gpu_points_jvp(
                    &q_vec,
                    &stack_of,
                    &layers_rust,
                    &tensor_rust,
                    &energies_rust,
                    &tangents,
                )
            } else {
                refloxide_tmm::uniaxial::uniaxial_reflectivity_points_jvp(
                    &q_vec,
                    &stack_of,
                    &layers_rust,
                    &tensor_rust,
                    &energies_rust,
                    &tangents,
                    parallel,
                )
            }
        })
        .map_err(to_pyerr)?;
    let mut refl = Array2::<f64>::zeros((n_points, 2));
    for (i, r) in out.refl.iter().enumerate() {
        refl[[i, 0]] = r[0];
        refl[[i, 1]] = r[1];
    }
    let mut jac = Array3::<f64>::zeros((n_dirs, n_points, 2));
    for (idx, d) in out.jac.iter().enumerate() {
        let (k, i) = (idx / n_points.max(1), idx % n_points.max(1));
        jac[[k, i, 0]] = d[0];
        jac[[k, i, 1]] = d[1];
    }
    Ok((refl.into_pyarray(py), jac.into_pyarray(py)))
}

/// Reflectance and the full gradient of a weighted sum of it, for `(q, stack)` points.
///
/// See [`refloxide_tmm::uniaxial::uniaxial_reflectivity_points_vjp`].
/// `weights` has shape `(n_points, 2)` (`[w_pp, w_ss]` per point). Returns
/// `(refl, grad_q, grad_layers, grad_tensor)` shaped `(n_points, 2)`,
/// `(n_points,)`, `(n_stacks, N, 4)` and `(n_stacks, N, 3, 3)` (complex,
/// `dL/dRe + i dL/dIm`).
///
/// `device="gpu"` runs the `f32` reverse shader
/// ([`refloxide_gpu::uniaxial_reflectivity_points_vjp`]) and returns `f64`
/// arrays of the same shapes; `parallel` is ignored on the GPU.
#[pyfunction]
#[pyo3(signature = (q, stack_index, layers, tensor, energies_ev, weights, parallel = true, device = "cpu"))]
#[allow(clippy::too_many_arguments)]
fn uniaxial_reflectivity_points_vjp<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    stack_index: PyReadonlyArray1<'py, i64>,
    layers: PyReadonlyArray3<'py, f64>,
    tensor: PyReadonlyArray4<'py, C>,
    energies_ev: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray2<'py, f64>,
    parallel: bool,
    device: &str,
) -> PyResult<PointsVjpPyArrays<'py>> {
    let use_gpu = parse_device(device)?;
    let (q_vec, layers_rust, tensor_rust, energies_rust) =
        unpack_batch_inputs(&q, &layers, &tensor, &energies_ev).map_err(to_pyerr)?;
    let stack_of = stack_index
        .as_array()
        .iter()
        .map(|&s| usize::try_from(s))
        .collect::<std::result::Result<Vec<usize>, _>>()
        .map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("stack_index entries must be non-negative")
        })?;
    let w_view = weights.as_array();
    if w_view.shape() != [q_vec.len(), 2] {
        return Err(to_pyerr(RefloxideError::InvalidShape(format!(
            "weights must have shape (n_points, 2) = ({}, 2), got {:?}",
            q_vec.len(),
            w_view.shape()
        ))));
    }
    let weights_rust: Vec<[f64; 2]> = w_view.rows().into_iter().map(|r| [r[0], r[1]]).collect();
    let (n_stacks, n_layers) = (layers_rust.len(), layers.as_array().shape()[1]);

    let out = py
        .detach(|| {
            if use_gpu {
                refloxide_gpu::uniaxial_reflectivity_points_vjp(
                    &q_vec,
                    &stack_of,
                    &layers_rust,
                    &tensor_rust,
                    &energies_rust,
                    &weights_rust,
                )
            } else {
                refloxide_tmm::uniaxial::uniaxial_reflectivity_points_vjp(
                    &q_vec,
                    &stack_of,
                    &layers_rust,
                    &tensor_rust,
                    &energies_rust,
                    &weights_rust,
                    parallel,
                )
            }
        })
        .map_err(to_pyerr)?;
    let n_points = q_vec.len();
    let mut refl = Array2::<f64>::zeros((n_points, 2));
    for (i, r) in out.refl.iter().enumerate() {
        refl[[i, 0]] = r[0];
        refl[[i, 1]] = r[1];
    }
    let mut grad_layers = Array3::<f64>::zeros((n_stacks, n_layers, 4));
    let mut grad_tensor = Array4::<C>::zeros((n_stacks, n_layers, 3, 3));
    for (si, (lrows, trows)) in out.grad_layers.iter().zip(&out.grad_tensor).enumerate() {
        for (li, (lrow, m)) in lrows.iter().zip(trows).enumerate() {
            for c in 0..4 {
                grad_layers[[si, li, c]] = lrow[c];
            }
            for r in 0..3 {
                for c in 0..3 {
                    grad_tensor[[si, li, r, c]] = m[(r, c)];
                }
            }
        }
    }
    Ok((
        refl.into_pyarray(py),
        Array1::from_vec(out.grad_q).into_pyarray(py),
        grad_layers.into_pyarray(py),
        grad_tensor.into_pyarray(py),
    ))
}

/// Validates tangent shapes against the value stacks and copies them.
fn unpack_tangents(
    dq: &PyReadonlyArray2<'_, f64>,
    dlayers: &PyReadonlyArray4<'_, f64>,
    dtensor: &PyReadonlyArrayDyn<'_, C>,
    layers: &[Vec<Layer>],
) -> Result<refloxide_tmm::uniaxial::PointsTangents> {
    let dq_view = dq.as_array();
    let dl_view = dlayers.as_array();
    let dt_view = dtensor.as_array();
    let n_dirs = dq_view.shape()[0];
    let n_stacks = layers.len();
    let n_layers = layers.first().map_or(0, Vec::len);
    if dl_view.shape() != [n_dirs, n_stacks, n_layers, 4] {
        return Err(RefloxideError::InvalidShape(format!(
            "dlayers must have shape (n_dirs, n_stacks, N, 4) = ({n_dirs}, {n_stacks}, {n_layers}, 4), got {:?}",
            dl_view.shape()
        )));
    }
    if dt_view.shape() != [n_dirs, n_stacks, n_layers, 3, 3] {
        return Err(RefloxideError::InvalidShape(format!(
            "dtensor must have shape (n_dirs, n_stacks, N, 3, 3), got {:?}",
            dt_view.shape()
        )));
    }
    let dq_rows = (0..n_dirs).map(|k| dq_view.row(k).to_vec()).collect();
    let mut dlayers_rust = Vec::with_capacity(n_dirs);
    let mut dtensor_rust = Vec::with_capacity(n_dirs);
    for k in 0..n_dirs {
        let mut ls = Vec::with_capacity(n_stacks);
        let mut ts = Vec::with_capacity(n_stacks);
        for si in 0..n_stacks {
            let mut lrow = Vec::with_capacity(n_layers);
            let mut trow = Vec::with_capacity(n_layers);
            for li in 0..n_layers {
                lrow.push(Layer::new(
                    dl_view[[k, si, li, 0]],
                    dl_view[[k, si, li, 1]],
                    dl_view[[k, si, li, 2]],
                    dl_view[[k, si, li, 3]],
                ));
                let mut m = Matrix3::<C>::zeros();
                for r in 0..3 {
                    for c in 0..3 {
                        m[(r, c)] = dt_view[[k, si, li, r, c]];
                    }
                }
                trow.push(m);
            }
            ls.push(lrow);
            ts.push(trow);
        }
        dlayers_rust.push(ls);
        dtensor_rust.push(ts);
    }
    Ok(refloxide_tmm::uniaxial::PointsTangents {
        dq: dq_rows,
        dlayers: dlayers_rust,
        dtensor: dtensor_rust,
    })
}

fn gpu_points_jvp(
    q: &[f64],
    stack_of: &[usize],
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
    tangents: &refloxide_tmm::uniaxial::PointsTangents,
) -> Result<refloxide_tmm::uniaxial::PointsJvpOutput> {
    refloxide_gpu::uniaxial_reflectivity_points_jvp(
        q,
        stack_of,
        layers,
        tensor,
        energies_ev,
        tangents,
    )
}

/// Maps the `device` keyword to `true` for GPU and `false` for CPU.
fn parse_device(device: &str) -> PyResult<bool> {
    match device {
        "cpu" => Ok(false),
        "gpu" => Ok(true),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "device must be 'cpu' or 'gpu', got {other:?}"
        ))),
    }
}

fn gpu_batch(
    q: &[f64],
    layers: &[Vec<Layer>],
    tensor: &[Vec<Matrix3<C>>],
    energies_ev: &[f64],
) -> Result<refloxide_tmm::uniaxial::UniaxialBatchOutput> {
    refloxide_gpu::uniaxial_reflectivity_batch(q, layers, tensor, energies_ev)
}

/// Checks `layers` `(n_E, N, 4)`, `tensor` `(n_E, N, 3, 3)` and the
/// energy count against each other.
fn check_batch_shapes(
    layers: &numpy::ndarray::ArrayView3<'_, f64>,
    tensor: &numpy::ndarray::ArrayView4<'_, C>,
    n_energies: usize,
) -> Result<()> {
    let (n_e, nlayers) = (layers.shape()[0], layers.shape()[1]);
    if layers.shape()[2] != 4 {
        return Err(RefloxideError::InvalidShape(format!(
            "layers must have shape (n_E, N, 4), got {:?}",
            layers.shape()
        )));
    }
    if tensor.shape() != [n_e, nlayers, 3, 3] {
        return Err(RefloxideError::InvalidShape(format!(
            "tensor must have shape (n_E, N, 3, 3), got {:?}",
            tensor.shape()
        )));
    }
    if n_energies != n_e {
        return Err(RefloxideError::InvalidShape(format!(
            "energies_ev length {n_energies} must match layers batch {n_e}"
        )));
    }
    Ok(())
}

/// Validates batch input shapes and copies them into owned Rust buffers.
fn unpack_batch_inputs(
    q: &PyReadonlyArray1<'_, f64>,
    layers: &PyReadonlyArray3<'_, f64>,
    tensor: &PyReadonlyArray4<'_, C>,
    energies_ev: &PyReadonlyArray1<'_, f64>,
) -> Result<UnpackedBatchInputs> {
    let layers_view = layers.as_array();
    let tensor_view = tensor.as_array();
    let (n_e, nlayers) = (layers_view.shape()[0], layers_view.shape()[1]);
    let energies_vec: Vec<f64> = energies_ev.as_array().iter().copied().collect();
    check_batch_shapes(&layers_view, &tensor_view, energies_vec.len())?;

    let q_vec: Vec<f64> = q.as_array().iter().copied().collect();
    let mut layers_rust: Vec<Vec<Layer>> = Vec::with_capacity(n_e);
    let mut tensor_rust: Vec<Vec<Matrix3<C>>> = Vec::with_capacity(n_e);
    for ei in 0..n_e {
        let mut layer_rows = Vec::with_capacity(nlayers);
        let mut tensor_rows = Vec::with_capacity(nlayers);
        for li in 0..nlayers {
            layer_rows.push(Layer::new(
                layers_view[[ei, li, 0]],
                layers_view[[ei, li, 1]],
                layers_view[[ei, li, 2]],
                layers_view[[ei, li, 3]],
            ));
            let mut matrix = Matrix3::<C>::zeros();
            for r in 0..3 {
                for c in 0..3 {
                    matrix[(r, c)] = tensor_view[[ei, li, r, c]];
                }
            }
            tensor_rows.push(matrix);
        }
        layers_rust.push(layer_rows);
        tensor_rust.push(tensor_rows);
    }

    Ok((q_vec, layers_rust, tensor_rust, energies_vec))
}

/// Validates input shapes and copies them into owned Rust buffers.
fn unpack_inputs(
    q: &PyReadonlyArray1<'_, f64>,
    layers: &PyReadonlyArray2<'_, f64>,
    tensor: &PyReadonlyArray3<'_, C>,
) -> Result<UnpackedInputs> {
    let layers_view = layers.as_array();
    let tensor_view = tensor.as_array();
    let nlayers = layers_view.nrows();

    if layers_view.ncols() != 4 {
        return Err(RefloxideError::InvalidShape(format!(
            "layers must have shape (N, 4), got (N, {})",
            layers_view.ncols()
        )));
    }
    if tensor_view.shape() != [nlayers, 3, 3] {
        return Err(RefloxideError::InvalidShape(format!(
            "tensor must have shape (N, 3, 3) matching layers, got {:?}",
            tensor_view.shape()
        )));
    }

    let q_vec: Vec<f64> = q.as_array().iter().copied().collect();
    let layers_rust: Vec<Layer> = (0..nlayers)
        .map(|i| {
            Layer::new(
                layers_view[[i, 0]],
                layers_view[[i, 1]],
                layers_view[[i, 2]],
                layers_view[[i, 3]],
            )
        })
        .collect();
    let tensor_rust: Vec<Matrix3<C>> = (0..nlayers)
        .map(|i| {
            let mut m = Matrix3::<C>::zeros();
            for r in 0..3 {
                for c in 0..3 {
                    m[(r, c)] = tensor_view[[i, r, c]];
                }
            }
            m
        })
        .collect();

    Ok((q_vec, layers_rust, tensor_rust))
}

/// Linear OOC interpolation at one photon energy (eV).
#[pyfunction]
fn interp_ooc_linear<'py>(
    py: Python<'py>,
    energy_ev: PyReadonlyArray1<'py, f64>,
    n_xx: PyReadonlyArray1<'py, f64>,
    n_ixx: PyReadonlyArray1<'py, f64>,
    n_zz: PyReadonlyArray1<'py, f64>,
    n_izz: PyReadonlyArray1<'py, f64>,
    query_ev: f64,
) -> [f64; 4] {
    let _ = py;
    interpolate_ooc_linear(
        &energy_ev.as_array().to_vec(),
        &n_xx.as_array().to_vec(),
        &n_ixx.as_array().to_vec(),
        &n_zz.as_array().to_vec(),
        &n_izz.as_array().to_vec(),
        query_ev,
    )
}

/// Batch laboratory `(n_o, n_o, n_e)` diagonals from uniaxial molecular constants.
#[pyfunction]
fn lab_tensor_diagonals_batch<'py>(
    py: Python<'py>,
    n_mol_xx: C,
    n_mol_zz: C,
    orientations_rad: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray3<C>> {
    let diags =
        lab_diagonal_uniaxial_batch(n_mol_xx, n_mol_zz, &orientations_rad.as_array().to_vec());
    let packed = pack_diagonal_tensors(&diags);
    let n = packed.len();
    let mut arr = Array3::<C>::zeros((n, 3, 3));
    for (i, layer) in packed.iter().enumerate() {
        for r in 0..3 {
            for c in 0..3 {
                arr[[i, r, c]] = layer[r][c];
            }
        }
    }
    arr.into_pyarray(py)
}

/// Isotropic `(3, 3)` tensor for one scalar index of refraction.
#[pyfunction]
fn isotropic_lab_tensor(n: C) -> [[C; 3]; 3] {
    isotropic_tensor(n)
}

/// Density-scaled molecular indices from a linear OOC table at one energy (eV).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn molecular_index_at_ooc<'py>(
    py: Python<'py>,
    energy_ev: PyReadonlyArray1<'py, f64>,
    n_xx: PyReadonlyArray1<'py, f64>,
    n_ixx: PyReadonlyArray1<'py, f64>,
    n_zz: PyReadonlyArray1<'py, f64>,
    n_izz: PyReadonlyArray1<'py, f64>,
    query_ev: f64,
    density: f64,
) -> (C, C) {
    let _ = py;
    core_molecular_index_at_ooc(
        &energy_ev.as_array().to_vec(),
        &n_xx.as_array().to_vec(),
        &n_ixx.as_array().to_vec(),
        &n_zz.as_array().to_vec(),
        &n_izz.as_array().to_vec(),
        query_ev,
        density,
    )
}

/// Molecular `(n_xx, n_zz)` peak sums, each `(n_slices, n_E)` complex, from lineshapes.
///
/// `kinds[i]` names peak `i`: `"gaussian"`, `"lorentzian"`, `"voigt"` or `"pseudo_voigt"`.
/// `shapes[i]` is 1-D: one row broadcast to every slice, or `n_slices` rows in
/// row-major `(slice, parameter)` order. `heights[i]`, `f_xx[i]` and `f_zz[i]` have
/// length 1 or `n_slices`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn peak_sum_molecular<'py>(
    py: Python<'py>,
    kinds: Vec<String>,
    shapes: Vec<PyReadonlyArray1<'py, f64>>,
    heights: Vec<PyReadonlyArray1<'py, f64>>,
    f_xx: Vec<PyReadonlyArray1<'py, f64>>,
    f_zz: Vec<PyReadonlyArray1<'py, f64>>,
    energies_ev: PyReadonlyArray1<'py, f64>,
    n_slices: i64,
) -> PyResult<PeakSumPyArrays<'py>> {
    let n_slices = usize::try_from(n_slices).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "n_slices must be non-negative, got {n_slices}"
        ))
    })?;
    let n_peaks = kinds.len();
    let lengths = [shapes.len(), heights.len(), f_xx.len(), f_zz.len()];
    if lengths.iter().any(|&n| n != n_peaks) {
        return Err(to_pyerr(RefloxideError::InvalidShape(format!(
            "kinds, shapes, heights, f_xx and f_zz must have equal length, got {n_peaks} kinds \
             and {lengths:?} for the other sequences"
        ))));
    }
    let kinds: Vec<LineKind> = kinds
        .iter()
        .map(|name| {
            LineKind::parse(name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown peak kind {name:?}; expected 'gaussian', 'lorentzian', \
                     'voigt' or 'pseudo_voigt'"
                ))
            })
        })
        .collect::<PyResult<_>>()?;
    let shapes: Vec<Vec<f64>> = shapes.iter().map(|a| a.as_array().to_vec()).collect();
    let heights: Vec<Vec<f64>> = heights.iter().map(|a| a.as_array().to_vec()).collect();
    let f_xx: Vec<Vec<f64>> = f_xx.iter().map(|a| a.as_array().to_vec()).collect();
    let f_zz: Vec<Vec<f64>> = f_zz.iter().map(|a| a.as_array().to_vec()).collect();
    let energies = energies_ev.as_array().to_vec();

    let peaks: Vec<PeakSpec> = (0..n_peaks)
        .map(|i| PeakSpec {
            kind: kinds[i],
            shape: &shapes[i],
            height: &heights[i],
            f_xx: &f_xx[i],
            f_zz: &f_zz[i],
        })
        .collect();
    let n_e = energies.len();
    let total = n_slices.checked_mul(n_e).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "n_slices * n_energies overflows (n_slices={n_slices}, n_energies={n_e})"
        ))
    })?;
    // Reserve fallibly so an absurd `n_slices` raises ValueError instead of
    // panicking (capacity overflow) or aborting on allocation failure.
    let too_large = || {
        pyo3::exceptions::PyValueError::new_err(format!(
            "n_slices * n_energies is too large to allocate (n_slices={n_slices}, n_energies={n_e})"
        ))
    };
    let mut out_xx: Vec<C> = Vec::new();
    out_xx.try_reserve_exact(total).map_err(|_| too_large())?;
    out_xx.resize(total, C::new(0.0, 0.0));
    let mut out_zz: Vec<C> = Vec::new();
    out_zz.try_reserve_exact(total).map_err(|_| too_large())?;
    out_zz.resize(total, C::new(0.0, 0.0));
    core_peak_sum_molecular(&peaks, n_slices, &energies, &mut out_xx, &mut out_zz)
        .map_err(to_pyerr)?;

    let to_array = |data: Vec<C>| {
        Array2::from_shape_vec((n_slices, n_e), data)
            .map(|arr| arr.into_pyarray(py))
            .map_err(|err| to_pyerr(RefloxideError::InvalidShape(err.to_string())))
    };
    Ok((to_array(out_xx)?, to_array(out_zz)?))
}

/// Laboratory `(3, 3)` tensor for one uniaxial orientation (radians).
#[pyfunction]
fn uniaxial_lab_tensor(n_mol_xx: C, n_mol_zz: C, orientation_rad: f64) -> [[C; 3]; 3] {
    core_uniaxial_lab_tensor(n_mol_xx, n_mol_zz, orientation_rad)
}

/// Refnx slab row ``[d, delta, beta, sigma]`` from a laboratory `(3, 3)` tensor.
#[pyfunction]
fn tensor_to_slab_row(thickness: f64, roughness: f64, tensor: [[C; 3]; 3]) -> [f64; 4] {
    core_tensor_to_slab_row(thickness, roughness, &tensor)
}

/// Fused book-ended graded film + substrate stack reflectivity (GIL released).
#[pyfunction]
#[pyo3(signature = (
    q,
    energy_ev,
    n_xx,
    n_ixx,
    n_zz,
    n_izz,
    query_ev,
    wavelength_ev,
    total_thick,
    surface_roughness,
    tau_si,
    tau_vac,
    alpha_bulk,
    alpha_si,
    alpha_vac,
    density_bulk,
    density_si,
    density_vac,
    num_slabs,
    mesh_constant,
    fronting,
    backing,
    parallel = false,
    with_transmission = true,
))]
#[allow(clippy::too_many_arguments)]
fn bookended_uniaxial_reflectivity<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    energy_ev: PyReadonlyArray1<'py, f64>,
    n_xx: PyReadonlyArray1<'py, f64>,
    n_ixx: PyReadonlyArray1<'py, f64>,
    n_zz: PyReadonlyArray1<'py, f64>,
    n_izz: PyReadonlyArray1<'py, f64>,
    query_ev: f64,
    wavelength_ev: f64,
    total_thick: f64,
    surface_roughness: f64,
    tau_si: f64,
    tau_vac: f64,
    alpha_bulk: f64,
    alpha_si: f64,
    alpha_vac: f64,
    density_bulk: f64,
    density_si: f64,
    density_vac: f64,
    num_slabs: usize,
    mesh_constant: f64,
    fronting: [f64; 4],
    backing: PyReadonlyArray2<'py, f64>,
    parallel: bool,
    with_transmission: bool,
) -> PyResult<UniaxialPyArrays<'py>> {
    let backing_view = backing.as_array();
    if backing_view.ncols() != 4 {
        return Err(to_pyerr(RefloxideError::InvalidShape(format!(
            "backing must have shape (N, 4), got (N, {})",
            backing_view.ncols()
        ))));
    }
    let backing_rows: Vec<[f64; 4]> = (0..backing_view.nrows())
        .map(|i| {
            [
                backing_view[[i, 0]],
                backing_view[[i, 1]],
                backing_view[[i, 2]],
                backing_view[[i, 3]],
            ]
        })
        .collect();
    let params = BookendedParams {
        total_thick,
        surface_roughness,
        tau_si,
        tau_vac,
        alpha_bulk,
        alpha_si,
        alpha_vac,
        density_bulk,
        density_si,
        density_vac,
        num_slabs,
        mesh_constant,
    };
    let q_vec: Vec<f64> = q.as_array().iter().copied().collect();
    let e_vec = energy_ev.as_array().to_vec();
    let n_xx_v = n_xx.as_array().to_vec();
    let n_ixx_v = n_ixx.as_array().to_vec();
    let n_zz_v = n_zz.as_array().to_vec();
    let n_izz_v = n_izz.as_array().to_vec();

    let out = py
        .detach(|| {
            if with_transmission {
                return core_bookended(
                    &q_vec,
                    &e_vec,
                    &n_xx_v,
                    &n_ixx_v,
                    &n_zz_v,
                    &n_izz_v,
                    query_ev,
                    wavelength_ev,
                    &params,
                    fronting,
                    &backing_rows,
                    parallel,
                );
            }
            let refl = refloxide_tmm::bookended::bookended_uniaxial_reflectance(
                &q_vec,
                &e_vec,
                &n_xx_v,
                &n_ixx_v,
                &n_zz_v,
                &n_izz_v,
                query_ev,
                wavelength_ev,
                &params,
                fronting,
                &backing_rows,
                parallel,
            )?;
            let nan = C::new(f64::NAN, f64::NAN);
            let tran = vec![[[nan; 2]; 2]; refl.len()];
            Ok(refloxide_tmm::uniaxial::UniaxialOutput { refl, tran })
        })
        .map_err(to_pyerr)?;

    pack_uniaxial_output(py, &out)
}

fn pack_uniaxial_output<'py>(
    py: Python<'py>,
    out: &refloxide_tmm::uniaxial::UniaxialOutput,
) -> PyResult<UniaxialPyArrays<'py>> {
    let numpnts = out.refl.len();
    let mut refl_arr = Array3::<f64>::zeros((numpnts, 2, 2));
    let mut tran_arr = Array3::<C>::zeros((numpnts, 2, 2));
    for i in 0..numpnts {
        for r in 0..2 {
            for c in 0..2 {
                refl_arr[[i, r, c]] = out.refl[i][r][c];
                tran_arr[[i, r, c]] = out.tran[i][r][c];
            }
        }
    }
    Ok((refl_arr.into_pyarray(py), tran_arr.into_pyarray(py)))
}

fn pack_uniaxial_batch_output<'py>(
    py: Python<'py>,
    out: &refloxide_tmm::uniaxial::UniaxialBatchOutput,
) -> PyResult<UniaxialBatchPyArrays<'py>> {
    let n_e = out.refl.len();
    let n_q = if n_e == 0 { 0 } else { out.refl[0].len() };
    let mut refl_arr = Array4::<f64>::zeros((n_e, n_q, 2, 2));
    let mut tran_arr = Array4::<C>::zeros((n_e, n_q, 2, 2));
    for ei in 0..n_e {
        for qi in 0..n_q {
            for r in 0..2 {
                for c in 0..2 {
                    refl_arr[[ei, qi, r, c]] = out.refl[ei][qi][r][c];
                    tran_arr[[ei, qi, r, c]] = out.tran[ei][qi][r][c];
                }
            }
        }
    }
    Ok((refl_arr.into_pyarray(py), tran_arr.into_pyarray(py)))
}

/// General anisotropic reflectivity (includes cross-polarized channels).
///
/// See [`refloxide_tmm::general_stack::general_reflectivity`]. Returns power
/// reflectance only (no transmission), shape ``(n_q, 2, 2)`` with
/// ``[:,0,0]=R_pp``, ``[:,0,1]=R_sp``, ``[:,1,0]=R_ps``, ``[:,1,1]=R_ss``.
#[pyfunction]
#[pyo3(signature = (q, layers, tensor, energy_ev, parallel = true))]
fn general_reflectivity<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f64>,
    layers: PyReadonlyArray2<'py, f64>,
    tensor: PyReadonlyArray3<'py, C>,
    energy_ev: f64,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (q_vec, layers_rust, tensor_rust) =
        unpack_inputs(&q, &layers, &tensor).map_err(to_pyerr)?;
    let refl = py
        .detach(|| core_general_solve(&q_vec, &layers_rust, &tensor_rust, energy_ev, parallel))
        .map_err(to_pyerr)?;
    let numpnts = refl.len();
    let mut refl_arr = Array3::<f64>::zeros((numpnts, 2, 2));
    for i in 0..numpnts {
        for r in 0..2 {
            for c in 0..2 {
                refl_arr[[i, r, c]] = refl[i][r][c];
            }
        }
    }
    Ok(refl_arr.into_pyarray(py))
}

/// Registers the Python-facing module `refloxide.rust`.
#[pymodule]
pub fn rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HC_EV_ANGSTROM", refloxide_core::HC_EV_ANGSTROM)?;
    m.add_function(wrap_pyfunction!(uniaxial_reflectivity, m)?)?;
    m.add_function(wrap_pyfunction!(uniaxial_reflectivity_batch, m)?)?;
    m.add_function(wrap_pyfunction!(uniaxial_reflectivity_points, m)?)?;
    m.add_function(wrap_pyfunction!(uniaxial_reflectivity_points_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(uniaxial_reflectivity_points_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(points::points_reflectance_f32, m)?)?;
    m.add_function(wrap_pyfunction!(points::points_reflectance_f64, m)?)?;
    m.add_function(wrap_pyfunction!(points::points_gradient_f32, m)?)?;
    m.add_function(wrap_pyfunction!(points::points_gradient_f64, m)?)?;
    m.add_function(wrap_pyfunction!(general_reflectivity, m)?)?;
    m.add_function(wrap_pyfunction!(bookended_uniaxial_reflectivity, m)?)?;
    m.add_function(wrap_pyfunction!(interp_ooc_linear, m)?)?;
    m.add_function(wrap_pyfunction!(lab_tensor_diagonals_batch, m)?)?;
    m.add_function(wrap_pyfunction!(isotropic_lab_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(molecular_index_at_ooc, m)?)?;
    m.add_function(wrap_pyfunction!(peak_sum_molecular, m)?)?;
    m.add_function(wrap_pyfunction!(uniaxial_lab_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_to_slab_row, m)?)?;
    Ok(())
}
