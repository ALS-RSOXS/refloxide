"""Rust batch kernel parity tests."""

from __future__ import annotations

import numpy as np

from refloxide.python import tmm as python_tmm
from refloxide.rust import (
    HC_EV_ANGSTROM,
    uniaxial_reflectivity,
    uniaxial_reflectivity_batch,
    uniaxial_reflectivity_points_jvp,
    uniaxial_reflectivity_points_vjp,
)


def _stack_arrays() -> tuple[np.ndarray, np.ndarray]:
    layers = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [100.0, 1e-6, 1e-8, 2.0],
            [0.0, 2e-6, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    n_o = complex(1.0 - 2e-6, -2e-8)
    n_e = complex(1.0 - 3e-6, -3e-8)
    n_b = complex(1.0 - 2e-6, 0.0)
    tensor = np.array(
        [
            np.diag([1.0, 1.0, 1.0]),
            np.diag([n_o, n_o, n_e]),
            np.diag([n_b, n_b, n_b]),
        ],
        dtype=np.complex128,
    )
    return layers, tensor


def test_hc_is_the_exact_si_value_everywhere() -> None:
    exact = 6.62607015e-34 * 299792458 / 1.602176634e-19 * 1e10
    assert abs(HC_EV_ANGSTROM / exact - 1.0) < 1e-15
    assert python_tmm.hc == HC_EV_ANGSTROM


def test_batch_matches_sequential() -> None:
    q = np.linspace(0.02, 0.2, 12)
    layers, tensor = _stack_arrays()
    energies = np.array([250.0, 284.4], dtype=np.float64)
    sequential = [
        uniaxial_reflectivity(q, layers, tensor, float(e), parallel=False)[0]
        for e in energies
    ]
    batch_refl, _batch_tran = uniaxial_reflectivity_batch(
        q,
        np.stack([layers, layers], axis=0),
        np.stack([tensor, tensor], axis=0),
        energies,
        parallel=False,
    )
    assert batch_refl.shape == (2, q.size, 2, 2)
    for idx, one in enumerate(sequential):
        np.testing.assert_allclose(batch_refl[idx], one, rtol=0.0, atol=0.0)


def _vjp_problem(counts: list[int], n_film: int, seed: int) -> dict[str, np.ndarray]:
    """Stacks as in ``refloxide-torch``'s ``seeded_problem``, with shuffled points."""
    rng = np.random.default_rng(seed)
    n_stacks, n_rows = len(counts), n_film + 2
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
    stack_index = np.repeat(np.arange(n_stacks, dtype=np.int64), counts)
    perm = rng.permutation(stack_index.size)
    return {
        "q": rng.uniform(0.005, 0.25, stack_index.size),
        "stack_index": stack_index[perm],
        "layers": layers,
        "tensor": tensor,
        "energies_ev": rng.uniform(250.0, 290.0, n_stacks),
    }


def _jvp_gradient(
    problem: dict[str, np.ndarray], weights: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``refl`` and the JVP contracted with ``weights``, one direction per entry."""
    q, stack_index = problem["q"], problem["stack_index"]
    n_stacks, n_rows = problem["layers"].shape[:2]
    kinds = (
        ("layers", 0, 1.0),
        ("layers", 3, 1.0),
        ("tensor", 0, 1.0),
        ("tensor", 0, 1j),
        ("tensor", 2, 1.0),
        ("tensor", 2, 1j),
    )
    chosen = [(j, kind) for j in range(n_rows) for kind in kinds] + [None]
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
    refl, jac = uniaxial_reflectivity_points_jvp(
        q,
        stack_index,
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        dq,
        dlayers,
        dtensor,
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
    return refl, grad


def _assert_close_to_max(got: np.ndarray, want: np.ndarray) -> None:
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-9 * np.abs(want).max())


def test_points_vjp_matches_jvp() -> None:
    problem = _vjp_problem([7, 0, 4], n_film=5, seed=3)
    rng = np.random.default_rng(4)
    weights = rng.uniform(0.5, 1.5, (problem["q"].size, 2))
    refl, grad_q, grad_layers, grad_tensor = uniaxial_reflectivity_points_vjp(
        problem["q"],
        problem["stack_index"],
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        weights,
    )
    refl_jvp, want = _jvp_gradient(problem, weights)
    n_stacks, n_rows = problem["layers"].shape[:2]
    assert refl.shape == (problem["q"].size, 2)
    assert grad_q.shape == (problem["q"].size,)
    assert grad_layers.shape == (n_stacks, n_rows, 4)
    assert grad_tensor.shape == (n_stacks, n_rows, 3, 3)
    assert grad_tensor.dtype == np.complex128
    np.testing.assert_allclose(refl, refl_jvp, rtol=1e-12, atol=0.0)
    _assert_close_to_max(grad_q, want["q"])
    for c in (0, 3):
        _assert_close_to_max(grad_layers[..., c], want["layers"][..., c])
    for c in (0, 2):
        _assert_close_to_max(grad_tensor[..., c, c], want["tensor"][..., c, c])
    assert np.all(grad_layers[..., 1:3] == 0.0)
    off = np.ones((3, 3), dtype=bool)
    off[0, 0] = off[2, 2] = False
    assert np.all(grad_tensor[..., off] == 0.0)
    assert np.all(grad_layers[1] == 0.0)
    assert np.all(grad_tensor[1] == 0.0)

    empty = uniaxial_reflectivity_points_vjp(
        np.zeros(0),
        np.zeros(0, dtype=np.int64),
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        np.zeros((0, 2)),
    )
    assert empty[0].shape == (0, 2)
    assert empty[1].shape == (0,)
    assert empty[2].shape == (n_stacks, n_rows, 4)
    assert empty[3].shape == (n_stacks, n_rows, 3, 3)
    assert np.all(empty[2] == 0.0)
    assert np.all(empty[3] == 0.0)
