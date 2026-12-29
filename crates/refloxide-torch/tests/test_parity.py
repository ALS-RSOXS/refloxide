"""Parity of ``refloxide_torch`` with the native recursion, and its public contract.

The native engine (``refloxide.rust``) is the reference on CPU in float64.
Apple GPU cases skip when ``mps`` is unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from reference import native_gradient, native_reflectance, seeded_problem, to_torch
from refloxide_torch import _rust, uniaxial_reflectance
from refloxide_torch._rust import wavenumber

MPS = torch.backends.mps.is_available()
requires_mps = pytest.mark.skipif(not MPS, reason="Apple GPU (mps) unavailable")


def _branch_problem(backing_beta: float) -> dict[str, np.ndarray]:
    """Absorbing film over a lossless backing, below the backing's critical angle."""
    rows = [
        (0.0, 0.0, 0.0, 0.0),
        (150.0, 2e-3, 1e-3, 0.0),
        (0.0, 4e-3, backing_beta, 0.0),
    ]
    layers = np.array([rows], dtype=np.float64)
    tensor = np.array(
        [[np.diag([complex(d, b)] * 3) for _, d, b, _ in rows]], dtype=np.complex128
    )
    q = np.linspace(0.004, 0.035, 32)
    return {
        "q": q,
        "stack_index": np.zeros(q.size, dtype=np.int64),
        "layers": layers,
        "tensor": tensor,
        "energies_ev": np.array([284.4]),
    }


def _gpu_precision_problem() -> dict[str, np.ndarray]:
    """The four-row stack of ``tests/test_gpu_precision.py::_stack_arrays``."""
    layers = np.array(
        [
            [
                [0.0, 0.0, 0.0, 0.0],
                [100.0, 1e-6, 1e-8, 2.0],
                [50.0, 1.5e-6, 1.2e-8, 1.0],
                [0.0, 2e-6, 0.0, 0.0],
            ]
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
            [
                np.diag([vac, vac, vac]),
                np.diag([n_o, n_o, n_e]),
                np.diag([n_mid_o, n_mid_o, n_mid_e]),
                np.diag([n_b, n_b, n_b]),
            ]
        ],
        dtype=np.complex128,
    )
    q = np.linspace(0.02, 0.25, 64)
    return {
        "q": q,
        "stack_index": np.zeros(q.size, dtype=np.int64),
        "layers": layers,
        "tensor": tensor,
        "energies_ev": np.array([284.4]),
    }


def _two_row_problem() -> dict[str, np.ndarray]:
    """Fronting directly on an absorbing, anisotropic backing (``N == 2``)."""
    layers = np.array([[[0.0, 0.0, 0.0, 0.0], [0.0, 3e-3, 1e-3, 4.0]]])
    tensor = np.zeros((1, 2, 3, 3), dtype=np.complex128)
    tensor[0, 1] = np.diag([3e-3 + 1e-3j, 3e-3 + 1e-3j, 2e-3 + 2e-3j])
    q = np.linspace(0.005, 0.25, 30)
    return {
        "q": q,
        "stack_index": np.zeros(q.size, dtype=np.int64),
        "layers": layers,
        "tensor": tensor,
        "energies_ev": np.array([270.0]),
    }


def test_values_match_native_cpu_f64() -> None:
    problem = seeded_problem(3, 6, 40, seed=0)
    result = uniaxial_reflectance(**to_torch(problem, torch.float64, "cpu"))
    assert result.dtype == torch.float64
    assert result.device.type == "cpu"
    np.testing.assert_allclose(
        result.numpy(), native_reflectance(problem), rtol=1e-9, atol=0
    )


@pytest.mark.parametrize(
    ("dtype", "device"),
    [
        (torch.float64, "cpu"),
        pytest.param(torch.float32, "mps", marks=requires_mps),
    ],
)
@pytest.mark.parametrize("beta", [0.0, -0.0], ids=["+0", "-0"])
def test_branch_lossless_evanescent_backing(
    beta: float, dtype: torch.dtype, device: str
) -> None:
    reference = native_reflectance(_branch_problem(1e-12))
    problem = _branch_problem(beta)
    result = uniaxial_reflectance(**to_torch(problem, dtype, device))
    assert result.device.type == device
    values = result.cpu().double().numpy()
    if device == "cpu":
        np.testing.assert_allclose(values, reference, rtol=1e-6)
    else:
        np.testing.assert_allclose(values, reference, rtol=1e-3, atol=1e-12)
    guard = int(np.argmin(np.abs(problem["q"] - 0.008)))
    assert np.isclose(problem["q"][guard], 0.008)
    assert abs(values[guard, 1] - 0.693) < 1e-3


@pytest.mark.parametrize("beta", [0.0, -0.0], ids=["+0", "-0"])
def test_branch_gradient_matches_native_limit(beta: float) -> None:
    reference = _branch_problem(1e-12)
    weights = _weights(reference["q"].size)
    native = native_gradient(reference, weights)
    grads = _torch_gradient(_branch_problem(beta), weights)
    for name in _GRAD_NAMES:
        diff = np.max(np.abs(grads[name].numpy() - native[name]))
        assert diff <= 1e-5 * np.max(np.abs(native[name])), name


@requires_mps
def test_mps_f32_matches_cpu_f64() -> None:
    problem = _gpu_precision_problem()
    cpu = uniaxial_reflectance(**to_torch(problem, torch.float64, "cpu"))
    gpu = uniaxial_reflectance(**to_torch(problem, torch.float32, "mps"))
    assert gpu.device.type == "mps"
    assert gpu.dtype == torch.float32
    np.testing.assert_allclose(
        gpu.cpu().double().numpy(), cpu.numpy(), rtol=1e-3, atol=1e-12
    )


@requires_mps
def test_mps_f32_matches_native_on_seeded_problem() -> None:
    problem = seeded_problem(1, 5, 200, seed=0)
    reference = native_reflectance(problem)
    for device in ("mps", "cpu"):
        result = uniaxial_reflectance(**to_torch(problem, torch.float32, device))
        assert result.device.type == device
        values = result.cpu().double().numpy()
        worst = np.max(np.abs(values - reference) / np.abs(reference))
        assert worst <= 1e-3, device


def _valid() -> dict[str, object]:
    return dict(to_torch(seeded_problem(2, 2, 5, seed=3), torch.float64, "cpu"))


def _with(**changes: object) -> dict[str, object]:
    args = _valid()
    args.update(changes)
    return args


def _half() -> dict[str, object]:
    args = _valid()
    for name in ("q", "layers", "energies_ev"):
        args[name] = args[name].half()
    return args


def _grad_energies() -> dict[str, object]:
    args = _valid()
    args["energies_ev"] = args["energies_ev"].clone().requires_grad_(True)
    return args


def _row(name: str, change) -> dict[str, object]:
    args = _valid()
    args[name] = change(args[name])
    return args


CONTRACT_CASES = [
    (
        "numpy-q",
        lambda: _row("q", lambda t: t.numpy()),
        TypeError,
        r"q.*refloxide\.tmm",
    ),
    (
        "list-energies",
        lambda: _row("energies_ev", lambda t: t.tolist()),
        TypeError,
        r"energies_ev.*refloxide\.tmm",
    ),
    ("device", lambda: _row("layers", lambda t: t.to("meta")), ValueError, "device"),
    ("dtype-mixed", lambda: _row("q", lambda t: t.float()), TypeError, "dtype"),
    ("dtype-half", _half, TypeError, "dtype"),
    (
        "tensor-dtype",
        lambda: _row("tensor", lambda t: t.to(torch.complex64)),
        TypeError,
        "tensor",
    ),
    (
        "tensor-real",
        lambda: _row("tensor", lambda t: t.real.contiguous()),
        TypeError,
        "tensor",
    ),
    (
        "stack-index-dtype",
        lambda: _row("stack_index", lambda t: t.int()),
        TypeError,
        "stack_index",
    ),
    ("shape-q", lambda: _row("q", lambda t: t[None, :]), ValueError, "shape"),
    (
        "shape-stack-index",
        lambda: _row("stack_index", lambda t: t[:-1]),
        ValueError,
        "shape",
    ),
    ("shape-layers", lambda: _row("layers", lambda t: t[..., :3]), ValueError, "shape"),
    (
        "shape-tensor",
        lambda: _row("tensor", lambda t: t[:, :-1]),
        ValueError,
        "shape",
    ),
    (
        "shape-energies",
        lambda: _row("energies_ev", lambda t: t[:1]),
        ValueError,
        "shape",
    ),
    (
        "shape-one-row",
        lambda: _with(
            layers=_valid()["layers"][:, :1], tensor=_valid()["tensor"][:, :1]
        ),
        ValueError,
        "shape",
    ),
    (
        "stack-index-high",
        lambda: _row("stack_index", lambda t: torch.full_like(t, 2)),
        ValueError,
        "stack_index",
    ),
    (
        "stack-index-negative",
        lambda: _row("stack_index", lambda t: torch.full_like(t, -1)),
        ValueError,
        "stack_index",
    ),
    (
        "energies-zero",
        lambda: _row("energies_ev", lambda t: torch.zeros_like(t)),
        ValueError,
        "energies_ev",
    ),
    (
        "energies-nan",
        lambda: _row("energies_ev", lambda t: torch.full_like(t, float("nan"))),
        ValueError,
        "energies_ev",
    ),
    (
        "energies-inf",
        lambda: _row("energies_ev", lambda t: torch.full_like(t, float("inf"))),
        ValueError,
        "energies_ev",
    ),
    ("energies-grad", _grad_energies, ValueError, "gradient"),
    ("chunk-zero", lambda: _with(chunk_points=0), ValueError, "chunk_points"),
    ("chunk-float", lambda: _with(chunk_points=2.0), ValueError, "chunk_points"),
    ("chunk-bool", lambda: _with(chunk_points=True), ValueError, "chunk_points"),
]


@pytest.mark.parametrize(
    ("build", "exc", "fragment"),
    [pytest.param(b, e, f, id=i) for i, b, e, f in CONTRACT_CASES],
)
def test_contract_errors(build, exc: type[Exception], fragment: str) -> None:
    args = build()
    with pytest.raises(exc, match=fragment):
        uniaxial_reflectance(**args)


def test_edge_inputs_forward() -> None:
    empty = _valid()
    empty["q"] = empty["q"][:0]
    empty["stack_index"] = empty["stack_index"][:0]
    assert uniaxial_reflectance(**empty).shape == (0, 2)

    two_rows = _two_row_problem()
    np.testing.assert_allclose(
        uniaxial_reflectance(**to_torch(two_rows, torch.float64, "cpu")).numpy(),
        native_reflectance(two_rows),
        rtol=1e-9,
        atol=0,
    )

    problem = seeded_problem(3, 4, 20, seed=1)
    expected = native_reflectance(problem)
    perm = np.random.default_rng(7).permutation(problem["q"].size)
    shuffled = dict(problem)
    shuffled["q"] = problem["q"][perm]
    shuffled["stack_index"] = problem["stack_index"][perm]
    extra = seeded_problem(1, 4, 1, seed=2)
    for name in ("layers", "tensor", "energies_ev"):
        shuffled[name] = np.concatenate([problem[name], extra[name]])
    np.testing.assert_allclose(
        uniaxial_reflectance(**to_torch(shuffled, torch.float64, "cpu")).numpy(),
        expected[perm],
        rtol=1e-9,
        atol=0,
    )

    contiguous = to_torch(problem, torch.float64, "cpu")
    strided = {
        name: torch.stack([t, torch.zeros_like(t)], dim=-1)[..., 0]
        for name, t in contiguous.items()
    }
    assert not any(t.is_contiguous() for t in strided.values())
    assert torch.equal(
        uniaxial_reflectance(**strided), uniaxial_reflectance(**contiguous)
    )


_GRAD_NAMES = ("q", "layers", "tensor")


def _weights(n_points: int, seed: int = 5) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.5, 1.5, (n_points, 2))


def _torch_gradient(
    problem: dict[str, np.ndarray],
    weights: np.ndarray,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    chunk_points: int | None = None,
) -> dict[str, torch.Tensor]:
    """Gradient of ``sum(weights * R)`` by the autograd Function."""
    args = to_torch(problem, dtype, device)
    for name in _GRAD_NAMES:
        args[name].requires_grad_(True)
    refl = uniaxial_reflectance(**args, chunk_points=chunk_points)
    (torch.tensor(weights, dtype=dtype, device=device) * refl).sum().backward()
    return {name: args[name].grad for name in _GRAD_NAMES}


def _assert_matches_native(
    grads: dict[str, torch.Tensor], native: dict[str, np.ndarray]
) -> None:
    for name in _GRAD_NAMES:
        diff = np.max(np.abs(grads[name].numpy() - native[name]))
        assert diff <= 1e-8 * np.max(np.abs(native[name])), name


def test_gradcheck_cpu_f64() -> None:
    problem = seeded_problem(2, 2, 3, seed=4)
    base = to_torch(problem, torch.float64, "cpu")
    q_scale = 0.1
    layer_scale = torch.tensor([100.0, 1e-3, 1e-3, 1.0], dtype=torch.float64)
    tensor_scale = 1e-3

    def fn(q_s, layers_s, tensor_s):
        return uniaxial_reflectance(
            q_s * q_scale,
            base["stack_index"],
            layers_s * layer_scale,
            tensor_s * tensor_scale,
            base["energies_ev"],
        )

    inputs = (
        (base["q"] / q_scale).requires_grad_(True),
        (base["layers"] / layer_scale).requires_grad_(True),
        (base["tensor"] / tensor_scale).requires_grad_(True),
    )
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-7, rtol=1e-5)


def test_gradient_matches_native_forward_mode() -> None:
    problem = seeded_problem(3, 4, 20, seed=1)
    weights = _weights(problem["q"].size)
    grads = _torch_gradient(problem, weights)
    _assert_matches_native(grads, native_gradient(problem, weights))


def test_chunked_gradient_equals_unchunked() -> None:
    problem = seeded_problem(3, 4, 20, seed=1)
    weights = _weights(problem["q"].size)
    whole = _torch_gradient(problem, weights)
    chunked = _torch_gradient(problem, weights, chunk_points=7)
    for name in _GRAD_NAMES:
        reference = whole[name].numpy()
        np.testing.assert_allclose(
            chunked[name].numpy(),
            reference,
            rtol=1e-12,
            atol=1e-14 * np.max(np.abs(reference)),
            err_msg=name,
        )


def _lossless_interface(q: np.ndarray, beta: float) -> dict[str, np.ndarray]:
    """Vacuum on a smooth isotropic backing (``N == 2``) with absorption ``beta``."""
    backing = complex(4e-3, beta)
    return {
        "q": q,
        "stack_index": np.zeros(q.size, dtype=np.int64),
        "layers": np.array([[[0.0, 0.0, 0.0, 0.0], [0.0, 4e-3, beta, 0.0]]]),
        "tensor": np.array([[np.zeros((3, 3)), np.diag([backing] * 3)]]),
        "energies_ev": np.array([284.4]),
    }


def test_clamp_conventions() -> None:
    problem = seeded_problem(3, 4, 20, seed=1)
    k0 = wavenumber(torch.tensor(problem["energies_ev"])).numpy()
    above, tie = 5, 6
    problem["q"][above] = 2.5 * k0[problem["stack_index"][above]]
    problem["q"][tie] = 2.0 * k0[problem["stack_index"][tie]]
    assert problem["q"][tie] / 2 == k0[problem["stack_index"][tie]]
    weights = _weights(problem["q"].size)
    grads = _torch_gradient(problem, weights)
    native = native_gradient(problem, weights)
    assert grads["q"][above].item() == 0.0
    bound = 1e-8 * np.max(np.abs(native["q"]))
    assert abs(grads["q"][tie].item() - native["q"][tie]) <= bound
    assert abs(grads["q"][tie].item() - native["q"][tie] / 2) > bound
    _assert_matches_native(grads, native)

    # Total reflection on a lossless interface: R_ss is 1 analytically. At this
    # q the kernel's R_ss before the clip is exactly 1.0 (a tie); at many other
    # q of the same scan it rounds above 1 and is clipped, which the returned
    # value (also 1.0) cannot show. The tie was found offline as R == 1.0 with
    # a gradient that is not zeroed. The reference is native at beta = 1e-12:
    # the native kernel takes the growing root at beta = 0, while at 1e-12
    # R < 1 is not clipped and dR/dbeta is continuous in beta, its limit being
    # the derivative of the decaying root this kernel takes at beta = 0. dR/dq
    # is 0 at beta = 0 but O(1e-8) at 1e-12, so q is not compared.
    q_tie = np.linspace(0.004, 0.024, 2001)[16:17]
    point = _lossless_interface(q_tie, 0.0)
    refl = uniaxial_reflectance(**to_torch(point, torch.float64, "cpu"))
    assert refl[0, 1].item() == 1.0
    weights = np.array([[0.0, 1.0]])
    grads = _torch_gradient(point, weights)
    assert grads["tensor"][0, 1, 0, 0].item() != 0
    native = native_gradient(_lossless_interface(q_tie, 1e-12), weights)
    for name in ("layers", "tensor"):
        diff = np.max(np.abs(grads[name].numpy() - native[name]))
        assert diff <= 1e-8 * np.max(np.abs(native[name])), name


def test_unread_entries_get_zero_gradient() -> None:
    problem = seeded_problem(3, 4, 20, seed=1)
    grads = _torch_gradient(problem, _weights(problem["q"].size))
    layers, tensor = grads["layers"], grads["tensor"]
    assert torch.all(layers[..., 1:3] == 0)
    read = torch.zeros(3, 3, dtype=torch.bool)
    read[0, 0] = read[2, 2] = True
    assert torch.all(tensor[..., ~read] == 0)
    assert torch.all(layers[:, 0, 0] == 0)
    assert torch.all(layers[:, 0, 3] == 0)
    assert torch.all(layers[:, -1, 0] == 0)


def test_partial_grad_and_no_grad() -> None:
    args = to_torch(seeded_problem(2, 3, 10, seed=6), torch.float64, "cpu")
    args["tensor"].requires_grad_(True)
    uniaxial_reflectance(**args).sum().backward()
    assert args["tensor"].grad is not None
    assert torch.any(args["tensor"].grad != 0)
    assert args["q"].grad is None
    assert args["layers"].grad is None

    for name in _GRAD_NAMES:
        args[name].requires_grad_(True)
    with torch.no_grad():
        assert uniaxial_reflectance(**args).grad_fn is None


def test_edge_inputs_backward() -> None:
    empty = to_torch(seeded_problem(2, 2, 5, seed=3), torch.float64, "cpu")
    empty["q"] = empty["q"][:0].clone()
    empty["stack_index"] = empty["stack_index"][:0]
    for name in _GRAD_NAMES:
        empty[name].requires_grad_(True)
    uniaxial_reflectance(**empty).sum().backward()
    for name in _GRAD_NAMES:
        assert empty[name].grad.shape == empty[name].shape
        assert torch.all(empty[name].grad == 0)

    two_rows = _two_row_problem()
    weights = _weights(two_rows["q"].size)
    _assert_matches_native(
        _torch_gradient(two_rows, weights), native_gradient(two_rows, weights)
    )

    problem = seeded_problem(2, 3, 10, seed=8)
    extra = seeded_problem(1, 3, 1, seed=9)
    for name in ("layers", "tensor", "energies_ev"):
        problem[name] = np.concatenate([problem[name], extra[name]])
    grads = _torch_gradient(problem, _weights(problem["q"].size))
    assert torch.all(grads["layers"][-1] == 0)
    assert torch.all(grads["tensor"][-1] == 0)


@pytest.mark.parametrize(
    ("dtype", "device"),
    [
        (torch.float64, "cpu"),
        (torch.float32, "cpu"),
        pytest.param(torch.float32, "mps", marks=requires_mps),
    ],
)
def test_fused_matches_ops_kernel(dtype: torch.dtype, device: str) -> None:
    problem = seeded_problem(4, 6, 40, seed=0)
    perm = np.random.default_rng(11).permutation(problem["q"].size)
    shuffled = dict(problem)
    shuffled["q"] = problem["q"][perm]
    shuffled["stack_index"] = problem["stack_index"][perm]
    tol = 1e-9 if (dtype, device) == (torch.float64, "cpu") else 1e-3
    names = ("q", "stack_index", "layers", "tensor", "energies_ev")
    cases = [(shuffled, None), (_two_row_problem(), None)]
    if device == "mps":
        # Unequal point counts per stack (40, 7, 0, 33), stack 2 empty, shuffled.
        keep = np.concatenate([np.arange(40), 40 + np.arange(7), 120 + np.arange(33)])
        keep = keep[np.random.default_rng(12).permutation(keep.size)]
        unequal = dict(problem)
        unequal["q"] = problem["q"][keep]
        unequal["stack_index"] = problem["stack_index"][keep]
        cases += [(unequal, None), (problem, 64)]
    for case, chunk_points in cases:
        weights = _weights(case["q"].size)
        args = to_torch(case, dtype, device)
        for name in _GRAD_NAMES:
            args[name].requires_grad_(True)
        refl = uniaxial_reflectance(**args, chunk_points=chunk_points)
        w = torch.tensor(weights, dtype=dtype, device=device)
        (w * refl).sum().backward()
        plain = [args[name].detach() for name in names]
        with torch.no_grad():
            ops_refl = _rust.forward(*plain, kernel="ops")
        ops_grads = _rust.vjp(*plain, w, None, kernel="ops")
        pairs = [(refl.detach(), ops_refl)]
        pairs += [
            (args[name].grad, g) for name, g in zip(_GRAD_NAMES, ops_grads, strict=True)
        ]
        for got, want in pairs:
            assert got.device.type == device
            assert got.dtype == want.dtype
            scale = want.abs().max().item()
            assert (got - want).abs().max().item() <= tol * scale

    if device == "mps":
        # One stack of 10,000 film slabs against the CPU float64 fused kernel.
        deep = seeded_problem(1, 10_000, 16, seed=0)
        weights = _weights(deep["q"].size)
        got = _torch_gradient(deep, weights, dtype, device)
        want = _torch_gradient(deep, weights)
        with torch.no_grad():
            got["refl"] = uniaxial_reflectance(**to_torch(deep, dtype, device))
            want["refl"] = uniaxial_reflectance(**to_torch(deep, torch.float64, "cpu"))
        for name, value in got.items():
            assert value.device.type == device, name
            values = value.cpu().to(want[name].dtype)
            scale = want[name].abs().max().item()
            assert (values - want[name]).abs().max().item() <= 1e-2 * scale, name

    empty = to_torch(problem, dtype, device)
    empty["q"] = empty["q"][:0]
    empty["stack_index"] = empty["stack_index"][:0]
    assert uniaxial_reflectance(**empty).shape == (0, 2)
    for kernel in ("auto", "ops"):
        assert _rust.forward(*empty.values(), kernel=kernel).shape == (0, 2)
    with pytest.raises(ValueError, match="kernel"):
        _rust.forward(*empty.values(), kernel="fused")
    plain = [empty[name] for name in names]
    w = torch.zeros(0, 2, dtype=dtype, device=device)
    ops_grads = _rust.vjp(*plain, w, None, kernel="ops")
    empty["q"] = empty["q"].clone()
    for name in _GRAD_NAMES:
        empty[name].requires_grad_(True)
    refl = uniaxial_reflectance(**empty)
    assert refl.shape == (0, 2)
    assert refl.device.type == device
    refl.sum().backward()
    for name, want in zip(_GRAD_NAMES, ops_grads, strict=True):
        got = empty[name].grad
        assert got.device.type == device, name
        assert got.dtype == want.dtype, name
        assert got.shape == empty[name].shape, name
        assert torch.all(got == 0), name
        assert torch.equal(got, want), name


@requires_mps
def test_mps_backward() -> None:
    problem = _gpu_precision_problem()
    weights = _weights(problem["q"].size)
    cpu = _torch_gradient(problem, weights)
    gpu = _torch_gradient(problem, weights, torch.float32, "mps")
    for name in _GRAD_NAMES:
        assert gpu[name].device.type == "mps", name
        values = gpu[name].cpu().to(cpu[name].dtype)
        assert torch.all(torch.isfinite(values)), name
        scale = cpu[name].abs().max()
        assert (values - cpu[name]).abs().max() <= 1e-4 * scale, name


@pytest.mark.parametrize(
    ("dtype", "device"),
    [
        (torch.float64, "cpu"),
        (torch.float32, "cpu"),
        pytest.param(torch.float32, "mps", marks=requires_mps),
    ],
)
@pytest.mark.parametrize("gap", [False, True], ids=["vacuum film", "vacuum gap"])
def test_zero_q_is_total_reflection_with_zero_gradient(
    gap: bool, dtype: torch.dtype, device: str
) -> None:
    chi = [0.0, 2e-3 + 1e-3j, 0.0, 4e-3 + 1e-3j] if gap else [0.0, 0.0, 4e-3 + 1e-3j]
    layers = np.zeros((1, len(chi), 4))
    layers[0, 1:-1, 0] = 150.0
    problem = {
        "q": np.array([0.0]),
        "stack_index": np.zeros(1, dtype=np.int64),
        "layers": layers,
        "tensor": np.array([[np.diag([c] * 3) for c in chi]], dtype=np.complex128),
        "energies_ev": np.array([284.4]),
    }
    inputs = to_torch(problem, dtype, device)
    leaves = [inputs[k].requires_grad_() for k in ("q", "layers", "tensor")]
    refl = uniaxial_reflectance(**inputs)
    refl.sum().backward()
    assert refl.tolist() == [[1.0, 1.0]]
    for leaf in leaves:
        assert leaf.grad is not None
        assert torch.all(leaf.grad == 0)
