"""Reflectance and its derivatives at ``q = 0``, where the vacuum ``kz`` is 0."""

from __future__ import annotations

import numpy as np
import pytest

from refloxide.rust import (
    uniaxial_reflectivity_points,
    uniaxial_reflectivity_points_jvp,
    uniaxial_reflectivity_points_vjp,
)

FILM = (2e-3, 1e-3)
BACKING = (4e-3, 1e-3)
VACUUM = (0.0, 0.0)
STACKS = {
    "film": [VACUUM, FILM, BACKING],
    "vacuum film": [VACUUM, VACUUM, BACKING],
    "vacuum gap": [VACUUM, FILM, VACUUM, BACKING],
    "bare backing": [VACUUM, BACKING],
}


def _gpu_available() -> bool:
    try:
        _run_vjp("film", "gpu")
    except RuntimeError:
        return False
    return True


def _problem(name: str) -> tuple[np.ndarray, ...]:
    rows = STACKS[name]
    layers = np.zeros((1, len(rows), 4))
    layers[0, 1:-1, 0] = 150.0
    layers[0, 1:, 3] = 3.0
    tensor = np.array([[np.diag([complex(d, b)] * 3) for d, b in rows]])
    q = np.array([0.0, 0.05])
    return q, np.zeros(2, dtype=np.int64), layers, tensor, np.array([284.4])


def _run_vjp(name: str, device: str) -> tuple[np.ndarray, ...]:
    return uniaxial_reflectivity_points_vjp(
        *_problem(name),
        np.array([[1.0, 1.0], [0.0, 0.0]]),
        device=device,  # ty: ignore[invalid-argument-type]
    )


@pytest.fixture(params=["cpu", "gpu"])
def device(request: pytest.FixtureRequest) -> str:
    if request.param == "gpu" and not _gpu_available():
        pytest.skip("no GPU adapter")
    return request.param


@pytest.mark.parametrize("name", list(STACKS))
def test_zero_q_is_total_reflection_with_zero_gradient(name: str, device: str) -> None:
    q, index, layers, tensor, energies = _problem(name)

    refl, grad_q, grad_layers, grad_tensor = _run_vjp(name, device)
    np.testing.assert_array_equal(refl[0], [1.0, 1.0])
    assert np.all((refl[1] > 0.0) & (refl[1] < 1.0))
    for grad in (grad_q, grad_layers, grad_tensor):
        assert np.all(grad == 0.0)

    # One direction per parameter: q, then thickness, sigma, delta, beta of all rows.
    dq = np.zeros((5, 2))
    dlayers = np.zeros((5, *layers.shape))
    dtensor = np.zeros((5, *tensor.shape), dtype=np.complex128)
    dq[0] = 1.0
    dlayers[1, ..., 0] = 1.0
    dlayers[2, ..., 3] = 1.0
    dtensor[3, 0, 1:] = np.eye(3)
    dtensor[4, 0, 1:] = 1j * np.eye(3)
    refl, jac = uniaxial_reflectivity_points_jvp(
        q,
        index,
        layers,
        tensor,
        energies,
        dq,
        dlayers,
        dtensor,
        device=device,  # ty: ignore[invalid-argument-type]
    )
    np.testing.assert_array_equal(refl[0], [1.0, 1.0])
    assert np.all(jac[:, 0] == 0.0)
    assert np.all(np.isfinite(jac))

    refl, tran = uniaxial_reflectivity_points(
        q,
        index,
        layers,
        tensor,
        energies,
        device=device,  # ty: ignore[invalid-argument-type]
    )
    np.testing.assert_array_equal(refl[0], np.eye(2))
    if device == "cpu":
        np.testing.assert_array_equal(tran[0], 0.0)
        assert np.all(np.isfinite(tran))


def test_all_vacuum_stack_reflects_nothing_at_zero_q(device: str) -> None:
    q, index, layers, tensor, energies = _problem("film")
    refl, *grads = uniaxial_reflectivity_points_vjp(
        q,
        index,
        layers,
        np.zeros_like(tensor),
        energies,
        np.ones((2, 2)),
        device=device,  # ty: ignore[invalid-argument-type]
    )
    np.testing.assert_array_equal(refl, 0.0)
    assert all(np.all(np.isfinite(g)) for g in grads)


def test_nan_tensor_is_not_reported_as_total_reflection() -> None:
    q, index, layers, tensor, energies = _problem("film")
    tensor[0, 1, 0, 0] = tensor[0, 1, 2, 2] = np.nan
    refl, *_ = uniaxial_reflectivity_points_vjp(
        q, index, layers, tensor, energies, np.ones((2, 2))
    )
    assert np.all(np.isnan(refl[1]))
