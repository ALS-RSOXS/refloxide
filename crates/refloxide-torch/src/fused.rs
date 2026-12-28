//! The native per-point kernels of `refloxide-tmm` on CPU tensor memory.
//!
//! [`forward`] and [`vjp`] compute what [`crate::kernel`] and
//! [`crate::reverse`] compute, but read the tensors' memory directly and run
//! `refloxide_tmm::kernel::solve_point_hoisted` and
//! `solve_point_recursive_vjp` per point on rayon's global pool, in the
//! tensors' own precision (`f32` for float32, `f64` for float64). Points are
//! grouped by stack (a stable counting sort); each stack's kernel records are
//! built inside its task and live only while its points are solved. Per-point
//! scratch is one buffer per task, and gradient rows are summed per chunk of
//! a stack's points in a fixed order, so results do not depend on scheduling
//! and no memory grows as points times layers.
//!
//! Inputs must be CPU tensors with the shapes and dtypes of
//! `refloxide_torch.uniaxial_reflectance`; already contiguous inputs are read
//! in place, others are made contiguous first (same dtype and device).

use num_complex::Complex;
use rayon::prelude::*;
use refloxide_core::{LayerCoeffs, Real, HC_EV_ANGSTROM};
use refloxide_tmm::kernel::{
    hoist_layers, solve_point_hoisted, solve_point_recursive_vjp, LayerGrad,
};
use tch::kind::Element;
use tch::{Device, Kind, TchError, Tensor};

/// Real element types the fused kernels are instantiated in.
pub trait Float: Real + Element + Default {
    /// The complex kind whose parts are `Self`.
    const COMPLEX: Kind;
}

impl Float for f32 {
    const COMPLEX: Kind = Kind::ComplexFloat;
}

impl Float for f64 {
    const COMPLEX: Kind = Kind::ComplexDouble;
}

/// Smallest number of points one task of a stack's reverse pass handles.
const MIN_CHUNK: usize = 16;

/// `t` as a contiguous CPU tensor without lazy conjugate or negative bits,
/// sharing `t`'s memory when it already is one.
fn prepare(t: &Tensor) -> Result<Tensor, TchError> {
    if t.device() != Device::Cpu {
        return Err(TchError::Kind(format!(
            "the fused kernel needs CPU tensors, got {:?}",
            t.device()
        )));
    }
    t.f_resolve_conj()?.f_resolve_neg()?.f_contiguous()
}

/// Checks that `t` is a contiguous CPU tensor of `T::KIND` with `len` elements.
fn check_memory<T: Element>(t: &Tensor, len: usize) -> Result<(), TchError> {
    let kind = t.f_kind()?;
    if kind != T::KIND {
        return Err(TchError::Kind(format!(
            "expected {:?}, got {kind:?}",
            T::KIND
        )));
    }
    if t.device() != Device::Cpu || !t.is_contiguous() || t.numel() != len {
        return Err(TchError::Shape(format!(
            "expected a contiguous CPU tensor of {len} elements, got {:?} on {:?}",
            t.size(),
            t.device()
        )));
    }
    Ok(())
}

/// Elements of `t`, a contiguous CPU tensor of `T::KIND` with `len` elements.
///
/// The slice lives as long as the borrow of `t`, which keeps the storage alive.
fn elements<T: Element>(t: &Tensor, len: usize) -> Result<&[T], TchError> {
    check_memory::<T>(t, len)?;
    if len == 0 {
        return Ok(&[]);
    }
    let ptr = t.data_ptr().cast::<T>().cast_const();
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(TchError::Shape(
            "tensor memory is null or misaligned".into(),
        ));
    }
    // SAFETY: `t` is a contiguous CPU tensor of `len` elements of `T::KIND`
    // (checked above), so `data_ptr` (which includes the storage offset)
    // addresses `len` initialised, aligned `T`s, kept alive by the borrow of
    // `t`. The kernels only read them.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Mutable elements of `t`, a contiguous CPU tensor of `T::KIND` with `len`
/// elements that this module allocated and nothing else reads while the
/// slice lives.
fn elements_mut<T: Element>(t: &mut Tensor, len: usize) -> Result<&mut [T], TchError> {
    check_memory::<T>(t, len)?;
    if len == 0 {
        return Ok(&mut []);
    }
    let ptr = t.data_ptr().cast::<T>();
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(TchError::Shape(
            "tensor memory is null or misaligned".into(),
        ));
    }
    // SAFETY: as in `elements`; in addition the tensor was freshly allocated
    // by the caller and no other handle reads or writes it while this
    // exclusive borrow lives.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

/// `(P, S, N)` from the input shapes, or a shape error.
fn dims(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
) -> Result<(usize, usize, usize), TchError> {
    let to_usize = |v: i64| usize::try_from(v).map_err(|e| TchError::Shape(e.to_string()));
    let (p, s, n) = match (q.size().as_slice(), layers.size().as_slice()) {
        (&[p], &[s, n, 4]) => (p, s, n),
        (q_size, l_size) => {
            return Err(TchError::Shape(format!(
                "expected q (P,) and layers (S, N, 4), got {q_size:?} and {l_size:?}"
            )))
        }
    };
    if n < 2
        || stack_index.size() != [p]
        || tensor.size() != [s, n, 3, 3]
        || energies_ev.size() != [s]
    {
        return Err(TchError::Shape(format!(
            "inconsistent shapes: q {:?}, stack_index {:?}, layers {:?}, tensor {:?}, \
             energies_ev {:?} (N >= 2 rows needed)",
            q.size(),
            stack_index.size(),
            layers.size(),
            tensor.size(),
            energies_ev.size()
        )));
    }
    Ok((to_usize(p)?, to_usize(s)?, to_usize(n)?))
}

/// The inputs prepared for reading: contiguous CPU tensors, `tensor` as its
/// real view `(S, N, 3, 3, 2)`.
struct Prepared {
    q: Tensor,
    stack_index: Tensor,
    layers: Tensor,
    tensor: Tensor,
    energies_ev: Tensor,
    n_points: usize,
    n_stacks: usize,
    n_rows: usize,
}

impl Prepared {
    fn new<T: Float>(
        q: &Tensor,
        stack_index: &Tensor,
        layers: &Tensor,
        tensor: &Tensor,
        energies_ev: &Tensor,
    ) -> Result<Self, TchError> {
        let (n_points, n_stacks, n_rows) = dims(q, stack_index, layers, tensor, energies_ev)?;
        let kind = tensor.f_kind()?;
        if kind != T::COMPLEX {
            return Err(TchError::Kind(format!(
                "tensor must be {:?}, got {kind:?}",
                T::COMPLEX
            )));
        }
        Ok(Self {
            q: prepare(q)?,
            stack_index: prepare(stack_index)?,
            layers: prepare(layers)?,
            tensor: prepare(tensor)?.f_view_as_real()?,
            energies_ev: prepare(energies_ev)?,
            n_points,
            n_stacks,
            n_rows,
        })
    }

    fn views<T: Float>(&self) -> Result<Views<'_, T>, TchError> {
        let (p, s, n) = (self.n_points, self.n_stacks, self.n_rows);
        let stack_index = elements::<i64>(&self.stack_index, p)?;
        let (start, order) = group_by_stack(stack_index, s)?;
        Ok(Views {
            q: elements(&self.q, p)?,
            layers: elements(&self.layers, s * n * 4)?,
            tensor: elements(&self.tensor, s * n * 18)?,
            energies_ev: elements(&self.energies_ev, s)?,
            n_rows: n,
            start,
            order,
        })
    }
}

/// Slices of the prepared inputs and the points grouped by stack: the
/// points of stack `s` are `order[start[s]..start[s + 1]]`, in input order.
struct Views<'a, T> {
    q: &'a [T],
    layers: &'a [T],
    tensor: &'a [T],
    energies_ev: &'a [T],
    n_rows: usize,
    start: Vec<usize>,
    order: Vec<usize>,
}

impl<T: Float> Views<'_, T> {
    /// Vacuum wavenumber of stack `s`, `E * 2 pi / hc` as in
    /// [`crate::wavenumber`], so `q / 2 == k0` ties agree with it exactly.
    fn k0(&self, s: usize) -> T {
        self.energies_ev[s] * T::lit(2.0 * std::f64::consts::PI / HC_EV_ANGSTROM)
    }

    /// Kernel records of stack `s`, with `chi = conj(-2 t)` from the `xx`
    /// and `zz` tensor entries as in `refloxide_core::layer_coeffs`.
    fn coeffs(&self, s: usize) -> Vec<LayerCoeffs<T>> {
        let n = self.n_rows;
        let chi = |row: usize, entry: usize| {
            let at = (row * 9 + entry) * 2;
            let t = Complex::new(self.tensor[at], self.tensor[at + 1]);
            (t * Complex::new(T::lit(-2.0), T::zero())).conj()
        };
        (s * n..(s + 1) * n)
            .map(|row| LayerCoeffs {
                chi_o: chi(row, 0),
                chi_e: chi(row, 8),
                thickness: self.layers[row * 4],
                sigma: self.layers[row * 4 + 3],
            })
            .collect()
    }

    /// Indices of the points of stack `s`, in input order.
    fn points(&self, s: usize) -> &[usize] {
        &self.order[self.start[s]..self.start[s + 1]]
    }
}

/// Stable grouping of points by stack, rejecting an index outside `[0, S)`.
///
/// Returns `(start, order)` as described on [`Views`].
fn group_by_stack(
    stack_index: &[i64],
    n_stacks: usize,
) -> Result<(Vec<usize>, Vec<usize>), TchError> {
    let mut start = vec![0usize; n_stacks + 1];
    for &si in stack_index {
        match usize::try_from(si) {
            Ok(s) if s < n_stacks => start[s + 1] += 1,
            _ => {
                return Err(TchError::Shape(format!(
                    "stack_index entry {si} outside [0, {n_stacks})"
                )))
            }
        }
    }
    for s in 0..n_stacks {
        start[s + 1] += start[s];
    }
    let mut next = start.clone();
    let mut order = vec![0usize; stack_index.len()];
    for (i, &si) in stack_index.iter().enumerate() {
        // In range: checked in the first pass.
        let s = si as usize;
        order[next[s]] = i;
        next[s] += 1;
    }
    Ok((start, order))
}

/// Splits `sorted` (one entry per point, grouped by stack) into the stacks'
/// runs, paired with the stack index.
fn runs<'a, U>(sorted: &'a mut [U], start: &[usize]) -> Vec<(usize, &'a mut [U])> {
    let mut groups = Vec::with_capacity(start.len().saturating_sub(1));
    let mut rest = sorted;
    for (s, w) in start.windows(2).enumerate() {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(w[1] - w[0]);
        groups.push((s, head));
        rest = tail;
    }
    groups
}

/// Reflectance `[R_pp, R_ss]`, shape `(P, 2)`, of the uniaxial recursion.
///
/// Shapes and conventions as in [`crate::kernel::sweep`] followed by
/// [`crate::kernel::reflectance`]; float32 inputs run the kernel in `f32`,
/// float64 in `f64`. The result is a CPU tensor of the inputs' dtype.
///
/// # Errors
/// [`TchError::Kind`] for a dtype other than float32 or float64 (with the
/// matching complex `tensor` and int64 `stack_index`) or a non-CPU tensor;
/// [`TchError::Shape`] for inconsistent shapes or a `stack_index` entry
/// outside `[0, S)`; any other [`TchError`] from libtorch.
pub fn forward(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
) -> Result<Tensor, TchError> {
    match q.f_kind()? {
        Kind::Double => forward_in::<f64>(q, stack_index, layers, tensor, energies_ev),
        Kind::Float => forward_in::<f32>(q, stack_index, layers, tensor, energies_ev),
        kind => Err(TchError::Kind(format!(
            "q must be float32 or float64, got {kind:?}"
        ))),
    }
}

fn forward_in<T: Float>(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
) -> Result<Tensor, TchError> {
    let prepared = Prepared::new::<T>(q, stack_index, layers, tensor, energies_ev)?;
    let v = prepared.views::<T>()?;
    let n_points = prepared.n_points;
    let mut sorted = vec![[T::zero(); 2]; n_points];
    runs(&mut sorted, &v.start)
        .into_par_iter()
        .filter(|(_, out)| !out.is_empty())
        .for_each(|(s, out)| {
            let k0 = v.k0(s);
            let hoisted = hoist_layers(k0, &v.coeffs(s));
            out.par_iter_mut()
                .zip(v.points(s).par_iter())
                .for_each(|(o, &i)| *o = solve_point_hoisted(v.q[i], k0, &hoisted));
        });
    let p = i64::try_from(n_points).map_err(|e| TchError::Shape(e.to_string()))?;
    let mut refl = Tensor::f_empty([p, 2], (T::KIND, Device::Cpu))?;
    let out = elements_mut::<T>(&mut refl, 2 * n_points)?;
    for (r, &i) in sorted.iter().zip(&v.order) {
        out[2 * i..2 * i + 2].copy_from_slice(r);
    }
    Ok(refl)
}

/// Gradients `(grad_q, grad_layers, grad_tensor)` of `sum(grad_refl * R)`
/// for the reflectance `R` of [`forward`].
///
/// Same contract and conventions as [`crate::reverse::vjp`]; each gradient is
/// a CPU tensor shaped like its input, in the inputs' dtype. `chunk_points`
/// is validated as there but has no effect: scratch is one buffer of two
/// complex numbers per row for each rayon task, and gradient rows are summed
/// per chunk of a stack's points.
///
/// # Errors
/// As [`forward`], plus [`TchError::Shape`] for `grad_refl` not `(P, 2)` or
/// `chunk_points < 1`.
pub fn vjp(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
    grad_refl: &Tensor,
    chunk_points: Option<i64>,
) -> Result<(Tensor, Tensor, Tensor), TchError> {
    if let Some(chunk) = chunk_points.filter(|&c| c < 1) {
        return Err(TchError::Shape(format!(
            "chunk_points must be >= 1, got {chunk}"
        )));
    }
    match q.f_kind()? {
        Kind::Double => vjp_in::<f64>(q, stack_index, layers, tensor, energies_ev, grad_refl),
        Kind::Float => vjp_in::<f32>(q, stack_index, layers, tensor, energies_ev, grad_refl),
        kind => Err(TchError::Kind(format!(
            "q must be float32 or float64, got {kind:?}"
        ))),
    }
}

/// Adds `b` into `a` row by row.
fn add_rows<T: Float>(a: &mut [LayerGrad<T>], b: &[LayerGrad<T>]) {
    for (x, y) in a.iter_mut().zip(b) {
        x.chi_o += y.chi_o;
        x.chi_e += y.chi_e;
        x.thickness += y.thickness;
        x.sigma += y.sigma;
    }
}

fn vjp_in<T: Float>(
    q: &Tensor,
    stack_index: &Tensor,
    layers: &Tensor,
    tensor: &Tensor,
    energies_ev: &Tensor,
    grad_refl: &Tensor,
) -> Result<(Tensor, Tensor, Tensor), TchError> {
    let prepared = Prepared::new::<T>(q, stack_index, layers, tensor, energies_ev)?;
    let (n_points, n) = (prepared.n_points, prepared.n_rows);
    let p = i64::try_from(n_points).map_err(|e| TchError::Shape(e.to_string()))?;
    if grad_refl.size() != [p, 2] {
        return Err(TchError::Shape(format!(
            "grad_refl must be (P, 2) = ({n_points}, 2), got {:?}",
            grad_refl.size()
        )));
    }
    let grad_refl = prepare(grad_refl)?;
    let w = elements::<T>(&grad_refl, 2 * n_points)?;
    let v = prepared.views::<T>()?;

    let options = (T::KIND, Device::Cpu);
    let mut grad_q = Tensor::f_empty(q.size(), options)?;
    let mut grad_layers = Tensor::f_zeros(layers.size(), options)?;
    let grad_tensor = Tensor::f_zeros(tensor.size(), (T::COMPLEX, Device::Cpu))?;
    let mut tensor_parts = grad_tensor.f_view_as_real()?;
    let n_stacks = prepared.n_stacks;
    let layer_rows = elements_mut::<T>(&mut grad_layers, n_stacks * n * 4)?;
    let tensor_rows = elements_mut::<T>(&mut tensor_parts, n_stacks * n * 18)?;

    let mut sorted = vec![T::zero(); n_points];
    let threads = rayon::current_num_threads().max(1);
    runs(&mut sorted, &v.start)
        .into_par_iter()
        .zip(layer_rows.par_chunks_mut(n * 4))
        .zip(tensor_rows.par_chunks_mut(n * 18))
        .filter(|(((_, out), _), _)| !out.is_empty())
        .for_each(|(((s, out), layer_row), tensor_row)| {
            let k0 = v.k0(s);
            let coeffs = v.coeffs(s);
            let points = v.points(s);
            let chunk = points.len().div_ceil(4 * threads).max(MIN_CHUNK);
            let partial: Vec<Vec<LayerGrad<T>>> = out
                .par_chunks_mut(chunk)
                .zip(points.par_chunks(chunk))
                .map(|(out, points)| {
                    let mut grad = vec![LayerGrad::default(); n];
                    let mut scratch = Vec::with_capacity(n);
                    for (o, &i) in out.iter_mut().zip(points) {
                        let weights = [w[2 * i], w[2 * i + 1]];
                        let (_, dq) = solve_point_recursive_vjp(
                            v.q[i],
                            k0,
                            &coeffs,
                            weights,
                            &mut scratch,
                            &mut grad,
                        );
                        *o = dq;
                    }
                    grad
                })
                .collect();
            let mut parts = partial.into_iter();
            let Some(mut total) = parts.next() else {
                return;
            };
            for part in parts {
                add_rows(&mut total, &part);
            }
            let minus4 = T::lit(-4.0);
            for (j, g) in total.iter().enumerate() {
                let row = &mut layer_row[j * 4..j * 4 + 4];
                if j != 0 && j + 1 != n {
                    row[0] = g.thickness;
                }
                if j != 0 {
                    row[3] = g.sigma;
                }
                let entries = &mut tensor_row[j * 18..j * 18 + 18];
                let (xx, zz) = (g.chi_o * minus4, g.chi_e * minus4);
                entries[..2].copy_from_slice(&[xx.re, xx.im]);
                entries[16..].copy_from_slice(&[zz.re, zz.im]);
            }
        });

    let out = elements_mut::<T>(&mut grad_q, n_points)?;
    for (&g, &i) in sorted.iter().zip(&v.order) {
        out[i] = g;
    }
    Ok((grad_q, grad_layers, grad_tensor))
}
