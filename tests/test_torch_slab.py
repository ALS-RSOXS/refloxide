"""``refloxide.torch.reflectivity``, the torch-operation kernel and data workers.

The reference is a textbook Parratt recursion written out here in complex128.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch
from reference import seeded_problem, to_torch

from refloxide.torch import _points, _slab, reflectivity, uniaxial_reflectance

MPS = torch.backends.mps.is_available()
NAMES = ("q", "thickness", "roughness", "sld_re", "sld_im")


@pytest.fixture(params=["compiled", "operations"])
def kernel(request, monkeypatch) -> str:
    """Runs a test on the device's compiled kernel and on torch operations."""
    if request.param == "operations":
        monkeypatch.setattr(_points, "compiled", lambda _device: False)
        monkeypatch.setattr(_slab, "compiled", lambda _device: False)
    return request.param


def _model(batch: int, n_layers: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random slab models in nm; ``q`` runs to 1.4 times the horizon at 284.4 eV."""
    rng = np.random.default_rng(seed)
    arrays = {
        "q": np.linspace(0.02, 1.4 * 4 * np.pi / 4.36, 90),
        "thickness": rng.uniform(2, 22, (batch, n_layers)),
        "roughness": rng.uniform(0.1, 0.9, (batch, n_layers + 1)),
        "sld_re": rng.uniform(4e-4, 3.4e-3, (batch, n_layers + 1)),
        "sld_im": rng.uniform(2e-5, 1e-3, (batch, n_layers + 1)),
    }
    return {name: torch.from_numpy(a) for name, a in arrays.items()}


def _parratt(model, wavelength: float, s_fraction: float, ambient: float = 0.0):
    """Reflectivity of each model from ``kz`` in every medium, top interface last."""
    q, d, sigma, re, im = (model[name].double().numpy() for name in NAMES)
    out = np.empty((re.shape[0], q.size))
    for b in range(re.shape[0]):
        rho = np.concatenate([[ambient], re[b] - 1j * im[b]])
        n = 1 - wavelength**2 * rho / (2 * np.pi)
        k0 = 2 * np.pi / wavelength
        kz = np.sqrt((k0**2 * (n**2 - n[0] ** 2))[:, None] + q**2 / 4 + 0j)
        out[b] = 0.0
        for weight, eta in ((s_fraction, kz), (1 - s_fraction, kz / n[:, None] ** 2)):
            x = np.zeros(q.size, dtype=complex)
            for j in range(len(rho) - 2, -1, -1):
                r = (eta[j] - eta[j + 1]) / (eta[j] + eta[j + 1])
                r = r * np.exp(-2 * kz[j] * kz[j + 1] * sigma[b, j] ** 2)
                if j < d.shape[1]:
                    x = x * np.exp(2j * kz[j + 1] * d[b, j])
                x = (r + x) / (1 + r * x)
            out[b] += weight * np.abs(x) ** 2
    return out


@pytest.mark.parametrize("n_layers", [0, 1, 6])
@pytest.mark.parametrize("ambient", [0.0, 1e-3, -1e-3])
@pytest.mark.parametrize(
    ("polarization", "fraction"), [("s", 1.0), ("p", 0.0), ("unpolarized", 0.5)]
)
def test_matches_textbook_parratt(
    kernel, n_layers, ambient, polarization, fraction
) -> None:
    model = _model(4, n_layers)
    refl = reflectivity(
        **model, wavelength=4.36, polarization=polarization, ambient_sld_re=ambient
    )
    want = _parratt(model, 4.36, fraction, ambient)
    np.testing.assert_allclose(refl.numpy(), want, rtol=1e-8, atol=1e-22)


@pytest.mark.skipif(not MPS, reason="Apple GPU (mps) unavailable")
def test_mps_matches_textbook_parratt(kernel) -> None:
    model = _model(4, 5)
    single = {name: t.float().to("mps") for name, t in model.items()}
    refl = reflectivity(**single, wavelength=4.36, polarization=0.3)
    assert refl.device.type == "mps"
    want = _parratt(model, 4.36, 0.3)
    np.testing.assert_allclose(refl.cpu().numpy(), want, rtol=1e-2, atol=1e-9)


@pytest.mark.parametrize("polarization", ["s", "p", "mixed"])
def test_gradcheck_in_every_argument(kernel, polarization) -> None:
    model = _model(2, 2)
    model["q"] = torch.tensor([0.4, 1.5, 3.5], dtype=torch.float64)
    inputs = [t.clone().requires_grad_() for t in model.values()]
    inputs.append(torch.tensor([4.36, 3.1], dtype=torch.float64, requires_grad=True))
    inputs.append(torch.tensor([1e-3, 0.0], dtype=torch.float64, requires_grad=True))
    if polarization == "mixed":
        inputs.append(torch.tensor([0.2, 0.9], dtype=torch.float64, requires_grad=True))

    def run(*args):
        fraction = args[7] if polarization == "mixed" else polarization
        refl = reflectivity(*args[:5], args[5], fraction, ambient_sld_re=args[6])
        return refl.clamp_min(1e-30).log()

    assert torch.autograd.gradcheck(run, inputs, eps=1e-7, atol=1e-4, rtol=1e-4)


def test_any_length_unit() -> None:
    model = _model(3, 4)
    angstrom = {
        "q": model["q"] / 10,
        "thickness": model["thickness"] * 10,
        "roughness": model["roughness"] * 10,
        "sld_re": model["sld_re"] / 100,
        "sld_im": model["sld_im"] / 100,
    }
    np.testing.assert_allclose(
        reflectivity(**angstrom, wavelength=43.6).numpy(),
        reflectivity(**model, wavelength=4.36).numpy(),
        rtol=1e-9,
        atol=1e-22,
    )


def test_batch_arguments_and_dtypes(kernel) -> None:
    model = _model(3, 2)
    lam = torch.tensor([[4.36], [3.0], [1.2]], dtype=torch.float64)
    fraction = torch.tensor([1.0, 0.0, 0.25], dtype=torch.float64)
    refl = reflectivity(**model, wavelength=lam, polarization=fraction)
    for b in range(3):
        one = {n: t if n == "q" else t[b : b + 1] for n, t in model.items()}
        want = _parratt(one, float(lam[b]), float(fraction[b]))
        np.testing.assert_allclose(refl[b : b + 1].numpy(), want, rtol=1e-8, atol=1e-22)
    half = {name: t.half() for name, t in model.items()}
    assert reflectivity(**half, wavelength=4.36).dtype == torch.float32
    mixed = {**model, "q": model["q"].float()}
    assert reflectivity(**mixed, wavelength=4.36).dtype == torch.float64


def test_zero_q_is_total_reflection_with_zero_gradient(kernel) -> None:
    model = _model(2, 2)
    model["q"] = torch.zeros(1, dtype=torch.float64)
    leaves = [t.clone().requires_grad_() for t in model.values()]
    refl = reflectivity(*leaves, wavelength=4.36, polarization=0.5)
    refl.sum().backward()
    assert refl.tolist() == [[1.0], [1.0]]
    for leaf in leaves:
        assert leaf.grad is not None
        assert torch.all(leaf.grad == 0)


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"wavelength": None}, "requires wavelength"),
        ({"wavelength": -1.0}, "finite and positive"),
        ({"wavelength": torch.ones(5)}, "expected 2 or 1"),
        ({"polarization": "x"}, "'unpolarized'"),
        ({"polarization": 1.5}, r"\[0, 1\]"),
        ({"ambient_sld_im": 1e-4}, "absorbing ambient"),
        ({"thickness": torch.ones(2, 5)}, "thickness has 5 columns, expected 3"),
        ({"roughness": torch.ones(3, 4)}, "roughness has batch 3"),
        ({"sld_im": torch.ones(4)}, "sld_im must be 2-D"),
        ({"q": torch.ones(3, 7)}, r"q must be \(n_q,\) or \(2, n_q\)"),
    ],
)
def test_contract_errors(change, fragment) -> None:
    args = {**_model(2, 3), "wavelength": 4.36, **change}
    with pytest.raises(ValueError, match=fragment):
        reflectivity(**args)


@pytest.mark.parametrize("clamp", [True, False])
@pytest.mark.parametrize("chunk_points", [None, 7])
def test_operations_match_compiled_on_uniaxial_stacks(
    monkeypatch, clamp, chunk_points
) -> None:
    problem = to_torch(seeded_problem(3, 6, 40, seed=2), torch.float64, "cpu")
    problem["q"][::5] *= 30.0  # past the horizon
    problem["q"][1] = 0.0

    def run():
        leaves = {n: problem[n].clone().requires_grad_() for n in ("q", "layers")}
        leaves["tensor"] = problem["tensor"].clone().requires_grad_()
        refl = uniaxial_reflectance(
            **{**problem, **leaves}, clamp=clamp, chunk_points=chunk_points
        )
        (refl * torch.arange(refl.numel()).reshape(refl.shape)).sum().backward()
        return refl.detach(), [leaf.grad for leaf in leaves.values()]

    refl, grads = run()
    monkeypatch.setattr(_points, "compiled", lambda _device: False)
    other, other_grads = run()
    np.testing.assert_allclose(other.numpy(), refl.numpy(), rtol=1e-8, atol=1e-20)
    for got, want in zip(other_grads, grads, strict=True):
        assert (got - want).abs().max() <= 1e-8 * want.abs().max()


def test_one_thread_gives_the_same_values() -> None:
    model = _model(6, 5)
    many = reflectivity(**model, wavelength=4.36)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = reflectivity(**model, wavelength=4.36)
    finally:
        torch.set_num_threads(threads)
    assert torch.equal(one, many)


# torch refuses autograd in a fork once the parent ran a backward pass, and macOS
# refuses to start its engine there at all.
_FORK = """
import multiprocessing, os, sys, torch
from refloxide.torch import reflectivity

def run():
    x = torch.full((8, 3), 1e-3, requires_grad=True)
    d = torch.full((8, 2), 9.0)
    return reflectivity(torch.linspace(0.1, 4, 200), d, x * 100, x, x / 9, 4.36)

def child(threads):
    torch.set_num_threads(threads)
    refl = run()
    if sys.platform == "linux":
        refl.sum().backward()
    os._exit(0 if torch.equal(refl, want) else 3)

torch.set_num_threads(2)
want = run().detach()
for threads in (1, 2):
    p = multiprocessing.get_context("fork").Process(target=child, args=(threads,))
    p.start()
    p.join(30)
    if p.is_alive():
        p.kill()
    assert p.exitcode == 0, (threads, p.exitcode)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not fork")
def test_forked_worker_does_not_hang() -> None:
    subprocess.run([sys.executable, "-c", _FORK], check=True, timeout=90)
