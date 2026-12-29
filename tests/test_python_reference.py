"""The Rust uniaxial kernel against the independent pure-Python 4x4 reference."""

from __future__ import annotations

import numpy as np
import pytest

from refloxide.pxr.plugin.model import reflectivity
from refloxide.python.tmm import uniaxial_reflectivity as reference
from refloxide.rust import HC_EV_ANGSTROM, uniaxial_reflectivity


def _stack(n_film: int, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(n_film)
    layers = np.zeros((n_film + 2, 4))
    tensor = np.zeros((n_film + 2, 3, 3), dtype=np.complex128)
    for j in range(1, n_film + 2):
        n_o, n_e = (
            complex(rng.uniform(-2e-3, 5e-3), rng.uniform(1e-5, 3e-3)) for _ in range(2)
        )
        layers[j] = [thickness, n_o.real, n_o.imag, rng.uniform(0.0, 6.0)]
        tensor[j] = np.diag([n_o, n_o, n_e])
    return layers, tensor


@pytest.mark.parametrize(
    ("n_film", "thickness", "energy"),
    [
        (0, 0.0, 284.4),
        (1, 80.0, 284.4),
        (20, 40.0, 250.0),
        # Growing exponentials in this stack overflow a plain matrix product.
        (20, 150.0, 8000.0),
        (400, 100.0, 8000.0),
    ],
)
def test_rust_matches_python_reference(
    n_film: int, thickness: float, energy: float
) -> None:
    layers, tensor = _stack(n_film, thickness)
    two_k0 = 4.0 * np.pi * energy / HC_EV_ANGSTROM
    # Up to and beyond normal incidence, where q is clamped to 2 k0.
    q = np.append(np.linspace(1e-3, 0.3, 80), [two_k0, 1.5 * two_k0])
    refl, tran = uniaxial_reflectivity(q, layers, tensor, energy)
    want_refl, want_tran = reference(q, layers, tensor, energy)
    np.testing.assert_allclose(refl, want_refl, rtol=1e-8, atol=1e-30)
    np.testing.assert_allclose(tran, want_tran, rtol=1e-8, atol=1e-30)


def test_plugin_runs_on_the_rust_kernel() -> None:
    layers, tensor = _stack(5, 60.0)
    q = np.linspace(0.01, 0.25, 40)
    refl, tran, components = reflectivity(q, layers, tensor, energy=284.4, dq=0.0)
    want_refl, want_tran = uniaxial_reflectivity(q, layers, tensor, 284.4)
    np.testing.assert_array_equal(refl, want_refl)
    np.testing.assert_array_equal(tran, want_tran)
    assert components == []
