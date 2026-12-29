"""Seeded problems and native reference values shared by the tests and the evaluation.

Arrays follow the layout of ``refloxide.rust.uniaxial_reflectivity_points``:
``layers`` rows are ``[thickness, delta, beta, sigma]``, ``tensor`` holds
``delta + i beta`` on its diagonal, row 0 is the fronting and row ``N - 1``
the backing.
"""

from __future__ import annotations

import numpy as np
import torch

from refloxide import rust

COMPLEX_OF = {torch.float32: torch.complex64, torch.float64: torch.complex128}


def seeded_problem(
    n_stacks: int, n_film: int, n_q: int, seed: int
) -> dict[str, np.ndarray]:
    """Random soft-X-ray-like stacks, each with its own energy and q-grid.

    Each stack has a vacuum fronting, ``n_film`` uniaxial film slabs and an
    isotropic backing; every stack shares the grid ``linspace(0.005, 0.25,
    n_q)``, and the points are the stacks' grids concatenated in order.
    """
    rng = np.random.default_rng(seed)
    n_rows = n_film + 2
    layers = np.zeros((n_stacks, n_rows, 4))
    tensor = np.zeros((n_stacks, n_rows, 3, 3), dtype=np.complex128)
    for s in range(n_stacks):
        for j in range(1, n_rows):
            n_o = complex(rng.uniform(1e-4, 5e-3), rng.uniform(1e-5, 3e-3))
            n_e = complex(rng.uniform(1e-4, 5e-3), rng.uniform(1e-5, 3e-3))
            if j == n_rows - 1:
                n_e = n_o
            thickness = rng.uniform(10.0, 200.0) if j < n_rows - 1 else 0.0
            layers[s, j] = [thickness, n_o.real, n_o.imag, rng.uniform(0.0, 5.0)]
            tensor[s, j] = np.diag([n_o, n_o, n_e])
    q_grid = np.linspace(0.005, 0.25, n_q)
    return {
        "q": np.tile(q_grid, n_stacks),
        "stack_index": np.repeat(np.arange(n_stacks, dtype=np.int64), n_q),
        "layers": layers,
        "tensor": tensor,
        "energies_ev": rng.uniform(250.0, 290.0, n_stacks),
    }


def native_reflectance(
    problem: dict[str, np.ndarray], parallel: bool = True
) -> np.ndarray:
    """``[R_pp, R_ss]`` per point from the native recursion, shape ``(n_points, 2)``.

    ``parallel`` is passed to ``refloxide.rust.uniaxial_reflectivity_points_jvp``;
    the values do not depend on it.
    """
    n_points = problem["q"].size
    n_stacks, n_rows = problem["layers"].shape[:2]
    refl, _jac = rust.uniaxial_reflectivity_points_jvp(
        problem["q"],
        problem["stack_index"],
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        np.zeros((0, n_points)),
        np.zeros((0, n_stacks, n_rows, 4)),
        np.zeros((0, n_stacks, n_rows, 3, 3), dtype=np.complex128),
        parallel=parallel,
    )
    return refl


def to_torch(
    problem: dict[str, np.ndarray], dtype: torch.dtype, device: str
) -> dict[str, torch.Tensor]:
    """The problem as torch tensors of ``dtype`` (``tensor`` complex) on ``device``."""
    return {
        "q": torch.tensor(problem["q"], dtype=dtype, device=device),
        "stack_index": torch.tensor(
            problem["stack_index"], dtype=torch.int64, device=device
        ),
        "layers": torch.tensor(problem["layers"], dtype=dtype, device=device),
        "tensor": torch.tensor(
            problem["tensor"], dtype=COMPLEX_OF[dtype], device=device
        ),
        "energies_ev": torch.tensor(problem["energies_ev"], dtype=dtype, device=device),
    }


# (array, column, tangent) per kind: thickness, sigma, Re/Im t_xx, Re/Im t_zz.
_GRADIENT_KINDS = (
    ("layers", 0, 1.0),
    ("layers", 3, 1.0),
    ("tensor", 0, 1.0),
    ("tensor", 0, 1j),
    ("tensor", 2, 1.0),
    ("tensor", 2, 1j),
)


def native_gradient(
    problem: dict[str, np.ndarray],
    weights: np.ndarray,
    directions: slice | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Gradient of ``L = sum(weights * R)`` from the native forward-mode derivative.

    One direction per layer row and kind (thickness, sigma, ``Re t_xx``,
    ``Im t_xx``, ``Re t_zz``, ``Im t_zz``), each perturbing that entry in every
    stack at once, then one direction with ``dq = 1``; ``directions`` selects a
    subset of that list, and entries of unselected directions stay zero.
    ``weights`` has the shape of ``R``, ``(n_points, 2)``; ``device`` is passed
    to ``refloxide.rust.uniaxial_reflectivity_points_jvp``.

    Returns ``q`` ``(P,)``, ``layers`` ``(S, N, 4)`` and ``tensor``
    ``(S, N, 3, 3)``, the last complex in torch's convention ``dL/dRe + 1j dL/dIm``.
    """
    q, stack_index = problem["q"], problem["stack_index"]
    n_stacks, n_rows = problem["layers"].shape[:2]
    every = [(j, kind) for j in range(n_rows) for kind in _GRADIENT_KINDS]
    every.append(None)
    chosen = every if directions is None else every[directions]
    n_dirs = len(chosen)
    dq = np.zeros((n_dirs, q.size))
    dlayers = np.zeros((n_dirs, n_stacks, n_rows, 4))
    dtensor = np.zeros((n_dirs, n_stacks, n_rows, 3, 3), dtype=np.complex128)
    for d, direction in enumerate(chosen):
        if direction is None:
            dq[d] = 1.0
            continue
        j, (array, c, tangent) = direction
        if array == "layers":
            dlayers[d, :, j, c] = tangent
        else:
            dtensor[d, :, j, c, c] = tangent
    _refl, jac = rust.uniaxial_reflectivity_points_jvp(
        q,
        stack_index,
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        dq,
        dlayers,
        dtensor,
        device=device,
    )
    contracted = (jac * weights).sum(axis=-1)
    grad = {
        "q": np.zeros(q.size),
        "layers": np.zeros((n_stacks, n_rows, 4)),
        "tensor": np.zeros((n_stacks, n_rows, 3, 3), dtype=np.complex128),
    }
    for d, direction in enumerate(chosen):
        if direction is None:
            grad["q"] += contracted[d]
            continue
        j, (array, c, tangent) = direction
        per_stack = np.bincount(stack_index, weights=contracted[d], minlength=n_stacks)
        if array == "layers":
            grad["layers"][:, j, c] += per_stack
        else:
            grad["tensor"][:, j, c, c] += tangent * per_stack
    return grad


def native_reverse_gradient(
    problem: dict[str, np.ndarray], weights: np.ndarray, device: str = "cpu"
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Values and gradient of ``L = sum(weights * R)`` from the native reverse pass.

    Calls ``refloxide.rust.uniaxial_reflectivity_points_vjp`` once; ``device``
    is passed to it (``"gpu"`` runs the wgpu shader in float32). Returns
    ``[R_pp, R_ss]`` ``(P, 2)`` and a dict in the layout of ``native_gradient``.
    """
    refl, grad_q, grad_layers, grad_tensor = rust.uniaxial_reflectivity_points_vjp(
        problem["q"],
        problem["stack_index"],
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        weights,
        device=device,
    )
    return refl, {"q": grad_q, "layers": grad_layers, "tensor": grad_tensor}
