# refloxide-torch (evaluation build)

`refloxide-torch` runs refloxide's uniaxial reflectance recursion on libtorch
tensors through [`tch`](https://crates.io/crates/tch), on the tensors' own
device (CPU or the Apple GPU through `mps`). It exposes one differentiable
operation:

```python
from refloxide_torch import uniaxial_reflectance

refl = uniaxial_reflectance(q, stack_index, layers, tensor, energies_ev, chunk_points=None)
# refl: (P, 2), columns [R_pp, R_ss]
```

The arguments follow the layout of `refloxide.rust.uniaxial_reflectivity_points`.
The operation is one opaque `torch.autograd.Function` node: the forward
computes values only, and the backward recomputes the first sweep and runs a
hand-written reverse pass. Nothing is recorded on torch's tape. The kernel is
chosen by the tensors' device:

- **CPU** (float32 or float64): the fused per-point kernels of
  `refloxide-tmm` (`solve_point_hoisted` and `solve_point_recursive_vjp`),
  run on the tensors' memory, float32 in float32.
- **`mps`** (float32): two Metal compute kernels, compiled once on first use
  through `torch.mps.compile_shader`, on torch's own tensors.
- **Any other device**: the torch-op kernel, the layer loop written as torch
  operations (about 330 torch calls per interface in the forward), with a
  custom reverse pass of the same kind.

The crate exists to be measured against the native engine (`bench/evaluate.py`).
It is not wired into the `refloxide` package, its CI or its releases.
`import refloxide` never imports torch.

## Limits

- **Gradients** reach `q`, thickness `layers[..., 0]`, roughness
  `layers[..., 3]`, `tensor[..., 0, 0]` and `tensor[..., 2, 2]`. Every other
  entry gets exact zeros, and `energies_ev` must not require a gradient.
  - `q` gets a zero gradient where `|q/2| > k0`.
  - An entry clipped because `R > 1` gets a zero gradient.
  - At a tie (`|q/2| == k0` or `R == 1`) the gradient passes, as in the native
    forward-mode derivative.
  - At exactly `q = 0`, where a mode's `kz` is exactly 0, the reverse pass
    takes a zero adjoint through that square root, so every output is
    finite. In float32, whether that point's gradient survives the `R > 1`
    clip depends on rounding.
- **Lossless layers.** For a backing (or any layer) with `beta` exactly 0
  below its critical angle, every engine takes the decaying wave: this crate
  on every device, the native recursion, the uniaxial 4x4 and R-matrix
  kernels, the forward-mode derivative and wgpu.
- **Depth.** There is no layer cap on any device: a stack of 10,000 film
  slabs runs value and gradient on CPU, `mps` and the torch-op kernel.
- **`chunk_points`** has no effect on CPU (it is validated and otherwise
  ignored; the CPU reverse pass holds one scratch buffer and one set of
  gradient rows per task). On `mps` it caps the points per kernel dispatch in
  the forward and the backward; small values are slow (value plus gradient
  at 819,200 points and 100 slabs: 190 ms with `None`, 230 ms at 100,000,
  1.7 s at 1,000). Whatever its value, the `mps` reverse pass keeps scratch
  plus block gradient rows under 256 MiB per dispatch. On the torch-op kernel
  it caps the points of one backward chunk; with `None` that backward's
  memory grows as points times layers.
- **Threads.** The CPU kernels run on rayon's global thread pool, not
  torch's: `torch.set_num_threads` has no effect on them (rayon reads
  `RAYON_NUM_THREADS`). For a fixed thread count the CPU gradients are
  deterministic: chunk accumulators are summed in a fixed order.
- **Apple GPU.** `mps` runs float32 only. The worst elementwise value error
  against native float64 is about 5e-3 at 100 film slabs (about 3e-5 at 5),
  the same as float32 on the CPU. The Metal kernels are compiled with
  torch's default (safe) math. If the environment variable
  `PYTORCH_MPS_FAST_MATH` is set, torch compiles them with fast math instead;
  this package does not control that.
- **Half precision** is rejected, so under autocast pass `.float()` inputs.

## Versions and why they are pinned

- `torch==2.15.*`, `tch = "0.27.0"` and `pyo3-tch = "0.27.0"`. `tch` binds
  one libtorch release, and 0.27 targets libtorch 2.15.0. A different torch
  fails to link or load.
- `pyo3 = "0.30"`, which `pyo3-tch` 0.27 requires. The main workspace pins
  `pyo3` 0.28.3, and two `pyo3` versions cannot share one Cargo lockfile. So
  this crate has its own empty `[workspace]` table, its own `Cargo.lock` and
  its own uv environment. It depends on `refloxide-core` and `refloxide-tmm`
  by path.
- Python >= 3.12.

## Build

From `crates/refloxide-torch/`:

```sh
uv sync                                             # first time only
LIBTORCH_USE_PYTORCH=1 uv run maturin develop --release
```

`LIBTORCH_USE_PYTORCH=1` makes `torch-sys` link against the libtorch that ships
inside the installed `torch` wheel. After the first sync, use `uv run`, not
`uv sync`: an exact sync removes the extension that `maturin develop`
installed.

Lints (Rust lints also need the variable so that `torch-sys` finds torch):

```sh
cargo fmt --check
LIBTORCH_USE_PYTORCH=1 uv run cargo clippy --all-targets -- -D warnings
```

Python lints run from the repository root, which holds the ruff configuration:

```sh
uv run ruff check crates/refloxide-torch
uv run ruff format --check crates/refloxide-torch
```

## Tests

```sh
uv run pytest
```

`tests/test_parity.py` checks values and gradients against the native engine
(`bench/reference.py`) on CPU, and on the Apple GPU when `mps` is available,
and the fused kernels against the torch-op kernel on both.

The environment installs the root `refloxide` package from its path. After a
change to the native crates, rebuild it here with
`uv run --reinstall-package refloxide python -c "import refloxide"`.

## Evaluation

```sh
uv run python bench/evaluate.py                  # all four sizes, 5 repeats
uv run python bench/evaluate.py --sizes small --repeats 3
uv run python bench/evaluate.py --worker torch-cpu-f64 medium grad   # one cell
```

The driver builds `bench/native_recursion`, a small Rust harness that times
`refloxide_tmm::kernel::solve_flat_recursive` on rayon. It then runs every
contender and mode in a fresh process, one at a time: the native CPU kernels
(4x4, recursion, forward-mode derivative, reverse pass), wgpu (forward,
forward-mode derivative, reverse pass), this crate's public entry on CPU and
`mps`, and the torch-op kernel called directly, on four sizes (`small`,
`medium`, `large` and `10k`, the last one stack of 10,000 film slabs at
1,000 points). It writes `tmp/refloxide-torch/evaluation.md` at the
repository root, which is gitignored. The report states its method and has no
verdict. The full run takes about an hour and uses several GiB of memory at
the `large` and `10k` sizes.

## Non-goals

- The book-ended kernel, the general 4x4 kernel and amplitude transmission.
  They follow only if the evaluation favours this engine.
- Changing the NumPy API or the wgpu path.
- CI, release, PyPI and docs-site wiring for this crate.
- A CUDA kernel. CUDA tensors would run the torch-op kernel, which is not
  exercised there; only CPU and the Apple GPU are tested.
- Double backward, `torch.func` transforms (`vmap`, `jacfwd`), and gradients
  with respect to photon energy.
- A grid-shaped convenience API (stacks by q). Callers build `stack_index`
  themselves.
