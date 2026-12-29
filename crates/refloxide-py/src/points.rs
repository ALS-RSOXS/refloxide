//! Zero-copy bindings of [`refloxide_tmm::points`] for the PyTorch operation.
//!
//! Private to `refloxide.torch`, which validates shapes, dtypes and energies
//! and passes C-contiguous arrays. One function per precision; the GIL is
//! released while they run.

use num_complex::Complex;
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use refloxide_tmm::points::{gradient, reflectance, PointGrads, PointInputs};

use crate::to_pyerr;

macro_rules! bind {
    ($t:ty, $forward:ident, $vjp:ident) => {
        /// `[R_pp, R_ss]` per point, shape `(P, 2)`.
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        pub fn $forward<'py>(
            py: Python<'py>,
            q: PyReadonlyArray1<'py, $t>,
            stack_index: PyReadonlyArray1<'py, i64>,
            layers: PyReadonlyArray3<'py, $t>,
            tensor: PyReadonlyArray4<'py, Complex<$t>>,
            energies_ev: PyReadonlyArray1<'py, $t>,
            clamp: bool,
            parallel: bool,
        ) -> PyResult<Bound<'py, PyArray2<$t>>> {
            let inputs = PointInputs {
                q: q.as_slice()?,
                stack_index: stack_index.as_slice()?,
                layers: layers.as_slice()?,
                tensor: tensor.as_slice()?,
                energies_ev: energies_ev.as_slice()?,
                n_rows: layers.shape()[1],
                clamp,
                parallel,
            };
            let out = PyArray2::<$t>::zeros(py, [inputs.q.len(), 2], false);
            {
                let mut out = out.readwrite();
                let refl = out.as_slice_mut()?;
                py.detach(|| reflectance(inputs, refl)).map_err(to_pyerr)?;
            }
            Ok(out)
        }

        /// Gradients of `sum(weights * R)` with respect to `q`, `layers` and `tensor`.
        #[pyfunction]
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        pub fn $vjp<'py>(
            py: Python<'py>,
            q: PyReadonlyArray1<'py, $t>,
            stack_index: PyReadonlyArray1<'py, i64>,
            layers: PyReadonlyArray3<'py, $t>,
            tensor: PyReadonlyArray4<'py, Complex<$t>>,
            energies_ev: PyReadonlyArray1<'py, $t>,
            weights: PyReadonlyArray2<'py, $t>,
            clamp: bool,
            parallel: bool,
        ) -> PyResult<(
            Bound<'py, PyArray1<$t>>,
            Bound<'py, PyArray3<$t>>,
            Bound<'py, PyArray4<Complex<$t>>>,
        )> {
            let inputs = PointInputs {
                q: q.as_slice()?,
                stack_index: stack_index.as_slice()?,
                layers: layers.as_slice()?,
                tensor: tensor.as_slice()?,
                energies_ev: energies_ev.as_slice()?,
                n_rows: layers.shape()[1],
                clamp,
                parallel,
            };
            let weights = weights.as_slice()?;
            let (n_stacks, n) = (layers.shape()[0], layers.shape()[1]);
            let grad_q = PyArray1::<$t>::zeros(py, [inputs.q.len()], false);
            let grad_layers = PyArray3::<$t>::zeros(py, [n_stacks, n, 4], false);
            let grad_tensor = PyArray4::<Complex<$t>>::zeros(py, [n_stacks, n, 3, 3], false);
            {
                let mut g_q = grad_q.readwrite();
                let mut g_layers = grad_layers.readwrite();
                let mut g_tensor = grad_tensor.readwrite();
                let grads = PointGrads {
                    q: g_q.as_slice_mut()?,
                    layers: g_layers.as_slice_mut()?,
                    tensor: g_tensor.as_slice_mut()?,
                };
                py.detach(|| gradient(inputs, weights, grads))
                    .map_err(to_pyerr)?;
            }
            Ok((grad_q, grad_layers, grad_tensor))
        }
    };
}

bind!(f32, points_reflectance_f32, points_gradient_f32);
bind!(f64, points_reflectance_f64, points_gradient_f64);
