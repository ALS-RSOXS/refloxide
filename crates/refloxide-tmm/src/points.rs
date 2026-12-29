//! Uniaxial reflectance and its gradient on flat arrays, in `f32` or `f64`.
//!
//! The entry points for callers that own contiguous buffers, such as the
//! PyTorch operation. Unlike [`crate::uniaxial`], nothing is converted: inputs
//! are read in place, the recursion runs in their precision and results are
//! written to the caller's buffers.
//!
//! Points are grouped by stack (a stable counting sort) and run on
//! [`PointInputs::threads`] threads: the calling thread alone for one, else a
//! pool of this module's own. A pool belongs to the process that made it, so a
//! forked child (a PyTorch data-loading worker) builds its own instead of
//! waiting for threads that did not survive the fork. Each stack's kernel records are built inside its task and live
//! only while its points are solved; the reverse pass sums gradient rows per
//! chunk of a stack's points in a fixed order, so results do not depend on
//! scheduling and no memory grows as points times layers.

use std::sync::Mutex;

use num_complex::Complex;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use refloxide_core::error::{RefloxideError, Result};
use refloxide_core::{LayerCoeffs, Real, HC_EV_ANGSTROM};

use crate::kernel::{
    hoist_layers, solve_kz_hoisted, solve_kz_recursive_vjp, solve_point_hoisted,
    solve_point_recursive_vjp, LayerGrad,
};

/// Smallest number of points one task of a stack's reverse pass handles.
const MIN_CHUNK: usize = 16;

/// Row-major inputs for `P` points on `S` stacks of `n_rows` layers.
#[derive(Debug, Clone, Copy)]
pub struct PointInputs<'a, T: Real> {
    /// Vacuum scattering vector per point in `1/Angstrom`, length `P`.
    pub q: &'a [T],
    /// Stack of each point, in `[0, S)`, length `P`.
    pub stack_index: &'a [i64],
    /// Rows `[thickness, delta, beta, sigma]`, length `S * n_rows * 4`.
    pub layers: &'a [T],
    /// Dispersion tensors, length `S * n_rows * 9`; `xx` and `zz` are read.
    pub tensor: &'a [Complex<T>],
    /// Photon energy per stack in eV, length `S`.
    pub energies_ev: &'a [T],
    /// Layers per stack, fronting and backing included; at least two.
    pub n_rows: usize,
    /// Whether `|q / 2|` is limited to `k0`. If not, points past it get the
    /// analytic continuation of the recursion.
    pub clamp: bool,
    /// Threads to run on; `0` for rayon's default (`RAYON_NUM_THREADS`, else
    /// every core).
    pub threads: usize,
}

/// The pool of `threads` threads of this process, made on first use.
///
/// Pools are never dropped: joining the threads of a pool inherited through a
/// fork would block.
fn pool(threads: usize) -> Result<&'static ThreadPool> {
    static POOLS: Mutex<Vec<(u32, usize, &'static ThreadPool)>> = Mutex::new(Vec::new());
    let pid = std::process::id();
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(.., pool)) = pools.iter().find(|p| (p.0, p.1) == (pid, threads)) {
        return Ok(pool);
    }
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| RefloxideError::ThreadPool(e.to_string()))?;
    let pool: &'static ThreadPool = Box::leak(Box::new(pool));
    pools.push((pid, threads, pool));
    Ok(pool)
}

impl<'a, T: Real> PointInputs<'a, T> {
    /// Checks the lengths and groups the points by stack.
    fn group(self) -> Result<Grouped<'a, T>> {
        let (p, s, n) = (self.q.len(), self.energies_ev.len(), self.n_rows);
        if n < 2 {
            return Err(RefloxideError::InsufficientLayers(n));
        }
        if self.stack_index.len() != p
            || self.layers.len() != s * n * 4
            || self.tensor.len() != s * n * 9
        {
            return Err(RefloxideError::InvalidShape(format!(
                "{p} points, {s} stacks and {n} rows do not match stack_index ({}), \
                 layers ({}) and tensor ({})",
                self.stack_index.len(),
                self.layers.len(),
                self.tensor.len()
            )));
        }
        let (start, order) = group_by_stack(self.stack_index, s)?;
        Ok(Grouped {
            inputs: self,
            start,
            order,
        })
    }
}

/// `InvalidShape` unless an output buffer has the expected length.
fn check_len(name: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        return Ok(());
    }
    Err(RefloxideError::InvalidShape(format!(
        "{name} has {got} elements, expected {want}"
    )))
}

/// The inputs and the points grouped by stack: the
/// points of stack `s` are `order[start[s]..start[s + 1]]`, in input order.
struct Grouped<'a, T: Real> {
    inputs: PointInputs<'a, T>,
    start: Vec<usize>,
    order: Vec<usize>,
}

impl<T: Real> Grouped<'_, T> {
    /// Vacuum wavenumber of stack `s`, `E * 2 pi / hc` in
    /// the inputs' precision.
    fn k0(&self, s: usize) -> T {
        self.inputs.energies_ev[s] * T::lit(2.0 * std::f64::consts::PI / HC_EV_ANGSTROM)
    }

    /// Kernel records of stack `s`, with `chi = conj(-2 t)` from the `xx`
    /// and `zz` tensor entries as in `refloxide_core::layer_coeffs`.
    fn coeffs(&self, s: usize) -> Vec<LayerCoeffs<T>> {
        let n = self.inputs.n_rows;
        let chi = |row: usize, entry: usize| {
            (self.inputs.tensor[row * 9 + entry] * Complex::new(T::lit(-2.0), T::zero())).conj()
        };
        (s * n..(s + 1) * n)
            .map(|row| LayerCoeffs {
                chi_o: chi(row, 0),
                chi_e: chi(row, 8),
                thickness: self.inputs.layers[row * 4],
                sigma: self.inputs.layers[row * 4 + 3],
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
/// Returns `(start, order)` as described on [`Grouped`].
fn group_by_stack(stack_index: &[i64], n_stacks: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut start = vec![0usize; n_stacks + 1];
    for &si in stack_index {
        match usize::try_from(si) {
            Ok(s) if s < n_stacks => start[s + 1] += 1,
            _ => {
                return Err(RefloxideError::InvalidShape(format!(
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

/// Adds `b` into `a` row by row.
fn add_rows<T: Real>(a: &mut [LayerGrad<T>], b: &[LayerGrad<T>]) {
    for (x, y) in a.iter_mut().zip(b) {
        x.chi_o += y.chi_o;
        x.chi_e += y.chi_e;
        x.thickness += y.thickness;
        x.sigma += y.sigma;
    }
}

/// Writes `[R_pp, R_ss]` of every point to `refl`, length `2 P`.
///
/// # Errors
/// [`RefloxideError::InvalidShape`] for inconsistent lengths or a stack index
/// out of range, [`RefloxideError::InsufficientLayers`] for `n_rows < 2`.
pub fn reflectance<T: Real>(inputs: PointInputs<'_, T>, refl: &mut [T]) -> Result<()> {
    check_len("refl", refl.len(), 2 * inputs.q.len())?;
    let v = inputs.group()?;
    let mut sorted = vec![[T::zero(); 2]; inputs.q.len()];
    let solve = |(s, out): (usize, &mut [[T; 2]])| {
        let k0 = v.k0(s);
        let hoisted = hoist_layers(k0, &v.coeffs(s));
        let point = |(o, &i): (&mut [T; 2], &usize)| {
            *o = if inputs.clamp {
                solve_point_hoisted(inputs.q[i], k0, &hoisted)
            } else {
                solve_kz_hoisted(inputs.q[i] * T::lit(0.5), &hoisted)
            };
        };
        if inputs.threads != 1 {
            out.par_iter_mut()
                .zip(v.points(s).par_iter())
                .for_each(point);
        } else {
            out.iter_mut().zip(v.points(s)).for_each(point);
        }
    };
    let stacks = runs(&mut sorted, &v.start)
        .into_iter()
        .filter(|(_, out)| !out.is_empty());
    if inputs.threads != 1 {
        let stacks: Vec<_> = stacks.collect();
        pool(inputs.threads)?.install(|| stacks.into_par_iter().for_each(solve));
    } else {
        stacks.for_each(solve);
    }
    for (r, &i) in sorted.iter().zip(&v.order) {
        refl[2 * i..2 * i + 2].copy_from_slice(r);
    }
    Ok(())
}

/// Gradient buffers of [`gradient`], each shaped like its input.
#[derive(Debug)]
pub struct PointGrads<'a, T: Real> {
    /// `dL/dq`, length `P`; zero where a clamp acts.
    pub q: &'a mut [T],
    /// Columns 0 (thickness) and 3 (sigma) are written, length `S * n_rows * 4`.
    pub layers: &'a mut [T],
    /// `dL/dRe + i dL/dIm` in `xx` and `zz`, length `S * n_rows * 9`.
    pub tensor: &'a mut [Complex<T>],
}

/// Writes the gradient of `L = sum(weights * R)` to `grads`.
///
/// `weights` holds `[w_pp, w_ss]` per point. Entries the kernel does not read,
/// and rows of stacks without points, are left untouched: pass zeroed buffers.
/// See [`solve_point_recursive_vjp`] for the conventions.
///
/// # Errors
/// As [`reflectance`].
pub fn gradient<T: Real + Default>(
    inputs: PointInputs<'_, T>,
    weights: &[T],
    grads: PointGrads<'_, T>,
) -> Result<()> {
    let (n_points, n) = (inputs.q.len(), inputs.n_rows);
    check_len("weights", weights.len(), 2 * n_points)?;
    check_len("q gradient", grads.q.len(), n_points)?;
    check_len("layers gradient", grads.layers.len(), inputs.layers.len())?;
    check_len("tensor gradient", grads.tensor.len(), inputs.tensor.len())?;
    let v = inputs.group()?;
    let (layer_rows, tensor_rows) = (grads.layers, grads.tensor);
    let mut sorted = vec![T::zero(); n_points];
    let threads = match inputs.threads {
        1 => 1,
        threads => pool(threads)?.current_num_threads(),
    };
    type Item<'s, T> = (((usize, &'s mut [T]), &'s mut [T]), &'s mut [Complex<T>]);
    let solve = |(((s, out), layer_row), tensor_row): Item<'_, T>| {
        let k0 = v.k0(s);
        let coeffs = v.coeffs(s);
        let points = v.points(s);
        let chunk = points.len().div_ceil(4 * threads).max(MIN_CHUNK);
        let part = |(out, points): (&mut [T], &[usize])| {
            let mut grad = vec![LayerGrad::default(); n];
            let mut scratch = Vec::with_capacity(n);
            for (o, &i) in out.iter_mut().zip(points) {
                let (q, w) = (inputs.q[i], [weights[2 * i], weights[2 * i + 1]]);
                *o = if inputs.clamp {
                    solve_point_recursive_vjp(q, k0, &coeffs, w, &mut scratch, &mut grad).1
                } else {
                    let half = T::lit(0.5);
                    let kz = q * half;
                    solve_kz_recursive_vjp(kz, k0, &coeffs, w, &mut scratch, &mut grad).1 * half
                };
            }
            grad
        };
        let partial: Vec<Vec<LayerGrad<T>>> = if threads > 1 {
            out.par_chunks_mut(chunk)
                .zip(points.par_chunks(chunk))
                .map(part)
                .collect()
        } else {
            out.chunks_mut(chunk)
                .zip(points.chunks(chunk))
                .map(part)
                .collect()
        };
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
            tensor_row[j * 9] = g.chi_o * minus4;
            tensor_row[j * 9 + 8] = g.chi_e * minus4;
        }
    };
    let stacks = runs(&mut sorted, &v.start)
        .into_iter()
        .zip(layer_rows.chunks_mut(n * 4))
        .zip(tensor_rows.chunks_mut(n * 9))
        .filter(|(((_, out), _), _)| !out.is_empty());
    if threads > 1 {
        let stacks: Vec<_> = stacks.collect();
        pool(inputs.threads)?.install(|| stacks.into_par_iter().for_each(solve));
    } else {
        stacks.for_each(solve);
    }

    for (&g, &i) in sorted.iter().zip(&v.order) {
        grads.q[i] = g;
    }
    Ok(())
}
