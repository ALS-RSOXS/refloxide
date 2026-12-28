//! Reflectivity physics on libtorch tensors, exposed to Python as `refloxide_torch._rust`.

pub mod fused;
pub mod kernel;
pub mod reverse;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_tch::{wrap_tch_err, PyTensor};
use refloxide_core::HC_EV_ANGSTROM;

/// Vacuum wavenumber `2 * pi * E / hc` in inverse angstroms for photon energies in eV.
///
/// The result keeps the input's shape, dtype and device.
pub(crate) fn wavenumber(energies_ev: &tch::Tensor) -> Result<tch::Tensor, tch::TchError> {
    energies_ev.f_mul_scalar(2.0 * std::f64::consts::PI / HC_EV_ANGSTROM)
}

/// Maps a libtorch failure (`TchError::Torch`, for example a device out of
/// memory) to `RuntimeError` with torch's message, and every other
/// [`tch::TchError`] through `pyo3_tch::wrap_tch_err` (`ValueError`).
fn to_py_err(err: tch::TchError) -> PyErr {
    match err {
        tch::TchError::Torch(msg) => PyRuntimeError::new_err(msg),
        other => wrap_tch_err(other),
    }
}

/// Which implementation a `kernel` argument selects for a tensor's device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Engine {
    /// [`fused`]: the native per-point kernels on CPU tensor memory.
    Fused,
    /// [`kernel`] and [`reverse`]: the torch-op kernel, on any device.
    Ops,
}

/// Parses `kernel`: `"auto"` selects [`Engine::Fused`] for CPU tensors and
/// [`Engine::Ops`] elsewhere, `"ops"` always [`Engine::Ops`].
///
/// # Errors
/// `ValueError` for any other string.
fn engine(kernel: &str, q: &tch::Tensor) -> PyResult<Engine> {
    match kernel {
        "auto" if q.device() == tch::Device::Cpu => Ok(Engine::Fused),
        "auto" | "ops" => Ok(Engine::Ops),
        other => Err(PyValueError::new_err(format!(
            "kernel must be \"auto\" or \"ops\", got {other:?}"
        ))),
    }
}

/// Private Python helper for [`wavenumber`]; not part of the package's public
/// names (an integer input is promoted to the default float dtype).
#[pyfunction]
#[pyo3(name = "wavenumber")]
fn py_wavenumber(energies_ev: PyTensor) -> PyResult<PyTensor> {
    wavenumber(&energies_ev.0).map(PyTensor).map_err(to_py_err)
}

/// Reflectance `[R_pp, R_ss]`, shape `(n_points, 2)`, of the uniaxial recursion.
///
/// Arguments as in `refloxide_torch.uniaxial_reflectance`, plus `kernel`
/// (see [`engine`]). Performs no validation beyond what each kernel needs to
/// stay in bounds. The torch-op kernel runs under the caller's grad mode:
/// with gradient tracking on, the whole layer loop is recorded on torch's
/// tape. The fused kernel records nothing. The GIL is released while either
/// runs (grad mode is per thread, and the thread does not change).
#[pyfunction]
#[pyo3(name = "forward", signature = (q, stack_index, layers, tensor, energies_ev, kernel="auto"))]
fn py_forward(
    py: Python<'_>,
    q: PyTensor,
    stack_index: PyTensor,
    layers: PyTensor,
    tensor: PyTensor,
    energies_ev: PyTensor,
    kernel: &str,
) -> PyResult<PyTensor> {
    let engine = engine(kernel, &q.0)?;
    // Tensors are `Send` but not `Sync`: move them into the detached closure.
    let (q, stack_index, layers, tensor) = (q.0, stack_index.0, layers.0, tensor.0);
    let energies_ev = energies_ev.0;
    py.detach(move || match engine {
        Engine::Fused => fused::forward(&q, &stack_index, &layers, &tensor, &energies_ev),
        Engine::Ops => kernel::sweep(&q, &stack_index, &layers, &tensor, &energies_ev, false)
            .and_then(|(x_top, _)| kernel::reflectance(&x_top)),
    })
    .map(PyTensor)
    .map_err(to_py_err)
}

/// Gradients `(grad_q, grad_layers, grad_tensor)` of `sum(grad_refl * R)`
/// for the reflectance `R` of [`py_forward`]; see [`reverse::vjp`].
///
/// Each gradient has the shape, dtype and device of its input. Works with
/// grad mode disabled. `kernel` as in [`py_forward`]. `chunk_points` caps
/// the points the torch-op kernel handles at once ([`fused::vjp`] validates
/// it but needs no cap). The GIL is released while it runs: torch's
/// autograd engine refuses to run while it is held.
#[pyfunction]
#[pyo3(name = "vjp", signature = (q, stack_index, layers, tensor, energies_ev, grad_refl, chunk_points=None, kernel="auto"))]
#[allow(clippy::too_many_arguments)]
fn py_vjp(
    py: Python<'_>,
    q: PyTensor,
    stack_index: PyTensor,
    layers: PyTensor,
    tensor: PyTensor,
    energies_ev: PyTensor,
    grad_refl: PyTensor,
    chunk_points: Option<i64>,
    kernel: &str,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let vjp = match engine(kernel, &q.0)? {
        Engine::Fused => fused::vjp,
        Engine::Ops => reverse::vjp,
    };
    // Tensors are `Send` but not `Sync`: move them into the detached closure.
    let (q, stack_index, layers, tensor) = (q.0, stack_index.0, layers.0, tensor.0);
    let (energies_ev, grad_refl) = (energies_ev.0, grad_refl.0);
    py.detach(move || {
        vjp(
            &q,
            &stack_index,
            &layers,
            &tensor,
            &energies_ev,
            &grad_refl,
            chunk_points,
        )
    })
    .map(|(g_q, g_layers, g_tensor)| (PyTensor(g_q), PyTensor(g_layers), PyTensor(g_tensor)))
    .map_err(to_py_err)
}

/// Extension module `refloxide_torch._rust`.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_wavenumber, m)?)?;
    m.add_function(wrap_pyfunction!(py_forward, m)?)?;
    m.add_function(wrap_pyfunction!(py_vjp, m)?)?;
    Ok(())
}
