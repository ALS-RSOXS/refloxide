"""GPU vs CPU reflectance precision for the uniaxial recursion path.

Hardware-dependent cases skip when the extension lacks the ``gpu`` feature
or when no wgpu adapter can be acquired. Timing is never asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

from refloxide.rust import uniaxial_reflectivity


def _stack_arrays() -> tuple[np.ndarray, np.ndarray]:
    layers = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [100.0, 1e-6, 1e-8, 2.0],
            [50.0, 1.5e-6, 1.2e-8, 1.0],
            [0.0, 2e-6, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    vac = complex(0.0, 0.0)
    n_o = complex(1e-6, 1e-8)
    n_e = complex(1.5e-6, 1.2e-8)
    n_mid_o = complex(1.2e-6, 0.9e-8)
    n_mid_e = complex(1.8e-6, 1.4e-8)
    n_b = complex(2e-6, 0.0)
    tensor = np.array(
        [
            np.diag([vac, vac, vac]),
            np.diag([n_o, n_o, n_e]),
            np.diag([n_mid_o, n_mid_o, n_mid_e]),
            np.diag([n_b, n_b, n_b]),
        ],
        dtype=np.complex128,
    )
    return layers, tensor


def _gpu_available() -> bool:
    layers, tensor = _stack_arrays()
    q = np.array([0.05], dtype=np.float64)
    try:
        uniaxial_reflectivity(q, layers, tensor, 284.0, parallel=False, device="gpu")
    except RuntimeError as exc:
        message = str(exc).lower()
        if "gpu" in message or "adapter" in message or "device" in message:
            return False
        raise
    return True


@pytest.fixture(scope="module")
def require_gpu() -> None:
    if not _gpu_available():
        pytest.skip("GPU feature or adapter unavailable")


def test_gpu_reflectance_matches_cpu(require_gpu: None) -> None:
    layers, tensor = _stack_arrays()
    q = np.linspace(0.02, 0.25, 64)
    energy_ev = 284.4
    cpu_refl, _cpu_tran = uniaxial_reflectivity(
        q, layers, tensor, energy_ev, parallel=False, device="cpu"
    )
    gpu_refl, gpu_tran = uniaxial_reflectivity(
        q, layers, tensor, energy_ev, parallel=False, device="gpu"
    )

    assert gpu_refl.shape == cpu_refl.shape == (q.size, 2, 2)
    np.testing.assert_allclose(
        gpu_refl[:, 0, 0], cpu_refl[:, 0, 0], rtol=1e-3, atol=1e-12
    )
    np.testing.assert_allclose(
        gpu_refl[:, 1, 1], cpu_refl[:, 1, 1], rtol=1e-3, atol=1e-12
    )
    np.testing.assert_allclose(gpu_refl[:, 0, 1], 0.0, atol=0.0)
    np.testing.assert_allclose(gpu_refl[:, 1, 0], 0.0, atol=0.0)
    assert np.all(np.isnan(gpu_tran.real)) and np.all(np.isnan(gpu_tran.imag))


def test_gpu_batch_matches_cpu_single(require_gpu: None) -> None:
    from refloxide.rust import uniaxial_reflectivity_batch

    layers, tensor = _stack_arrays()
    q = np.linspace(0.03, 0.2, 32)
    energies = np.array([250.0, 284.4], dtype=np.float64)
    cpu_batch, _ = uniaxial_reflectivity_batch(
        q,
        np.stack([layers, layers], axis=0),
        np.stack([tensor, tensor], axis=0),
        energies,
        parallel=False,
        device="cpu",
    )
    gpu_batch, _ = uniaxial_reflectivity_batch(
        q,
        np.stack([layers, layers], axis=0),
        np.stack([tensor, tensor], axis=0),
        energies,
        parallel=False,
        device="gpu",
    )
    np.testing.assert_allclose(gpu_batch, cpu_batch, rtol=1e-3, atol=1e-12)


def _seeded_points(counts: list[int], n_film: int, seed: int) -> dict[str, np.ndarray]:
    """Seeded soft-X-ray stacks with ``counts[s]`` shuffled points on stack ``s``.

    Stacks follow ``seeded_problem`` of ``crates/refloxide-torch/bench``:
    vacuum fronting, ``n_film`` uniaxial slabs, isotropic backing.
    """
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
    q = rng.uniform(0.005, 0.25, stack_index.size)
    order = rng.permutation(stack_index.size)
    return {
        "q": q[order],
        "stack_index": stack_index[order],
        "layers": layers,
        "tensor": tensor,
        "energies_ev": rng.uniform(250.0, 290.0, n_stacks),
    }


def _vjp_both(
    problem: dict[str, np.ndarray], weights: np.ndarray
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    from refloxide.rust import uniaxial_reflectivity_points_vjp

    args = (
        problem["q"],
        problem["stack_index"],
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        weights,
    )
    cpu = uniaxial_reflectivity_points_vjp(*args, parallel=False, device="cpu")
    gpu = uniaxial_reflectivity_points_vjp(*args, device="gpu")
    return cpu, gpu


def _assert_vjp_close(
    cpu: tuple[np.ndarray, ...], gpu: tuple[np.ndarray, ...], rel: float
) -> None:
    for c, g in zip(cpu, gpu, strict=True):
        assert g.shape == c.shape
        assert g.dtype == c.dtype
    np.testing.assert_allclose(gpu[0], cpu[0], rtol=1e-3, atol=1e-12)
    for name, c, g in zip(("q", "layers", "tensor"), cpu[1:], gpu[1:], strict=True):
        assert np.all(np.isfinite(g)), name
        scale = np.abs(c).max()
        assert np.abs(g - c).max() <= rel * scale, (
            f"{name}: max diff {np.abs(g - c).max():.3e}, scale {scale:.3e}"
        )
    # Exact zeros where the CPU pass has them by convention.
    assert np.all(gpu[2][..., 1:3] == 0.0)
    assert np.all(gpu[2][:, 0] == 0.0)
    assert np.all(gpu[2][:, -1, 0] == 0.0)
    off = np.ones((3, 3), dtype=bool)
    off[0, 0] = off[2, 2] = False
    assert np.all(gpu[3][..., off] == 0.0)


def test_gpu_points_vjp_matches_cpu(require_gpu: None) -> None:
    counts = [30, 5, 0, 17, 40, 1, 22, 9]
    problem = _seeded_points(counts, n_film=20, seed=11)
    weights = np.random.default_rng(12).uniform(0.5, 1.5, (problem["q"].size, 2))
    cpu, gpu = _vjp_both(problem, weights)
    _assert_vjp_close(cpu, gpu, 1e-3)
    assert np.all(gpu[2][2] == 0.0) and np.all(gpu[3][2] == 0.0)

    # A point at q = 0 (kz = 0 in the vacuum fronting) stays finite. There
    # R = 1 exactly, so whether its gradient passes the R > 1 clip is decided
    # by rounding; only the fronting's tensor row depends on it.
    problem["q"][0] = 0.0
    cpu, gpu = _vjp_both(problem, weights)
    assert all(np.all(np.isfinite(g)) for g in gpu)
    front_cpu, front_gpu = cpu[3][:, 0].copy(), gpu[3][:, 0].copy()
    cpu[3][:, 0] = gpu[3][:, 0] = 0.0
    _assert_vjp_close(cpu, gpu, 1e-3)
    others = np.arange(len(counts)) != problem["stack_index"][0]
    np.testing.assert_allclose(
        front_gpu[others],
        front_cpu[others],
        rtol=0,
        atol=1e-3 * np.abs(front_cpu).max(),
    )

    # Two rows: fronting and backing only.
    two = _seeded_points([6, 3], n_film=0, seed=13)
    w_two = np.random.default_rng(14).uniform(0.5, 1.5, (two["q"].size, 2))
    _assert_vjp_close(*_vjp_both(two, w_two), 1e-3)

    # Zero points is not an error.
    empty = dict(problem, q=np.zeros(0), stack_index=np.zeros(0, dtype=np.int64))
    cpu0, gpu0 = _vjp_both(empty, np.zeros((0, 2)))
    for c, g in zip(cpu0, gpu0, strict=True):
        assert g.shape == c.shape
        assert np.all(g == 0.0)

    # One stack of 10,000 film slabs: no layer cap on the GPU path. 512
    # one-point blocks exceed the 419 blocks one 256 MiB dispatch holds at
    # this depth, so the run crosses a dispatch boundary.
    deep = _seeded_points([512], n_film=10_000, seed=15)
    w_deep = np.random.default_rng(16).uniform(0.5, 1.5, (512, 2))
    _assert_vjp_close(*_vjp_both(deep, w_deep), 1e-2)
