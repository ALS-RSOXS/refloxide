"""Reflectance at independent ``(q, stack)`` points, with one kernel per device."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from refloxide import rust
from refloxide.torch import _metal, _ops

_COMPLEX_OF = {torch.float32: torch.complex64, torch.float64: torch.complex128}
_NAMES = ("q", "stack_index", "layers", "tensor", "energies_ev")


def compiled(device: torch.device) -> bool:
    """Whether ``device`` has a compiled kernel; others run torch operations."""
    if device.type == "mps":
        return hasattr(torch.mps, "compile_shader")
    return device.type == "cpu"


def _threads() -> int:
    """One if torch is limited to one thread, else 0 for rayon's default."""
    return 1 if torch.get_num_threads() == 1 else 0


def _arrays(*tensors: torch.Tensor) -> list:
    """NumPy views of CPU tensors, sharing memory where they are contiguous."""
    return [
        t.detach().resolve_conj().resolve_neg().contiguous().numpy() for t in tensors
    ]


def _validate(
    q: torch.Tensor,
    stack_index: torch.Tensor,
    layers: torch.Tensor,
    tensor: torch.Tensor,
    energies_ev: torch.Tensor,
    chunk_points: int | None,
) -> None:
    args = dict(zip(_NAMES, (q, stack_index, layers, tensor, energies_ev), strict=True))
    for name, value in args.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(value).__name__}; "
                "for NumPy arrays use refloxide.tmm"
            )
    devices = {name: value.device for name, value in args.items()}
    if len(set(devices.values())) > 1:
        raise ValueError(f"all tensors must be on one device, got {devices}")
    floats = {name: args[name].dtype for name in ("q", "layers", "energies_ev")}
    dtype = q.dtype
    if dtype not in _COMPLEX_OF or any(d != dtype for d in floats.values()):
        raise TypeError(
            "q, layers and energies_ev must share one dtype, float32 or float64; "
            f"got {floats}"
        )
    if tensor.dtype != _COMPLEX_OF[dtype]:
        raise TypeError(
            f"tensor must be {_COMPLEX_OF[dtype]} to match {dtype}, got {tensor.dtype}"
        )
    if stack_index.dtype != torch.int64:
        raise TypeError(f"stack_index must be torch.int64, got {stack_index.dtype}")
    n_points = q.shape[0] if q.dim() == 1 else -1
    n_stacks, n_rows = layers.shape[:2] if layers.dim() == 3 else (-1, -1)
    expected = {
        "q": (n_points,),
        "stack_index": (n_points,),
        "layers": (n_stacks, n_rows, 4),
        "tensor": (n_stacks, n_rows, 3, 3),
        "energies_ev": (n_stacks,),
    }
    for name, shape in expected.items():
        if -1 in shape or tuple(args[name].shape) != shape:
            raise ValueError(
                f"{name} has shape {tuple(args[name].shape)}; expected shapes are "
                "q (P,), stack_index (P,), layers (S, N, 4), tensor (S, N, 3, 3), "
                "energies_ev (S,)"
            )
    if n_rows < 2:
        raise ValueError(
            f"layers and tensor need N >= 2 rows (fronting and backing), "
            f"got shape {tuple(layers.shape)}"
        )
    if stack_index.numel() and not bool(
        ((stack_index >= 0) & (stack_index < n_stacks)).all()
    ):
        raise ValueError(f"stack_index entries must lie in [0, {n_stacks})")
    if not bool((torch.isfinite(energies_ev) & (energies_ev > 0)).all()):
        raise ValueError("energies_ev must be finite and strictly positive")
    if energies_ev.requires_grad:
        raise ValueError(
            "energies_ev must not require a gradient; photon energy is held fixed"
        )
    if chunk_points is not None and (
        not isinstance(chunk_points, int)
        or isinstance(chunk_points, bool)
        or chunk_points < 1
    ):
        raise ValueError(
            f"chunk_points must be None or an int >= 1, got {chunk_points!r}"
        )


class _UniaxialReflectance(torch.autograd.Function):
    """One opaque autograd node: fused forward, fused reverse pass.

    ``mps`` tensors run the Metal kernels of ``_metal``, CPU tensors the Rust
    kernels on the tensors' memory.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        stack_index: torch.Tensor,
        layers: torch.Tensor,
        tensor: torch.Tensor,
        energies_ev: torch.Tensor,
        chunk_points: int | None,
        clamp: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, stack_index, layers, tensor, energies_ev)
        ctx.chunk_points = chunk_points
        ctx.clamp = clamp
        if q.device.type == "mps":
            return _metal.forward(
                q, stack_index, layers, tensor, energies_ev, chunk_points, clamp
            )
        run = (
            rust.points_reflectance_f32
            if q.dtype == torch.float32
            else rust.points_reflectance_f64
        )
        return torch.from_numpy(
            run(
                *_arrays(q, stack_index, layers, tensor, energies_ev),
                clamp=clamp,
                threads=_threads(),
            )
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_refl: torch.Tensor):
        saved = ctx.saved_tensors
        if saved[0].device.type == "mps":
            q, index, layers, tensor, energies = saved
            grads = _metal.vjp(
                q,
                index,
                layers,
                tensor,
                energies,
                grad_refl,
                ctx.chunk_points,
                ctx.clamp,
            )
        else:
            run = (
                rust.points_gradient_f32
                if saved[0].dtype == torch.float32
                else rust.points_gradient_f64
            )
            grads = [
                torch.from_numpy(g)
                for g in run(
                    *_arrays(*saved, grad_refl), clamp=ctx.clamp, threads=_threads()
                )
            ]
        grad_q, grad_layers, grad_tensor = grads
        needs = ctx.needs_input_grad
        return (
            grad_q if needs[0] else None,
            None,
            grad_layers if needs[2] else None,
            grad_tensor if needs[3] else None,
            None,
            None,
            None,
        )


def uniaxial_reflectance(
    q: torch.Tensor,
    stack_index: torch.Tensor,
    layers: torch.Tensor,
    tensor: torch.Tensor,
    energies_ev: torch.Tensor,
    *,
    chunk_points: int | None = None,
    clamp: bool = True,
) -> torch.Tensor:
    """Uniaxial reflectance ``[R_pp, R_ss]`` for independent ``(q, stack)`` points.

    The argument layout is that of ``refloxide.rust.uniaxial_reflectivity_points``.
    Point ``i`` is evaluated at ``q[i]`` against stack ``stack_index[i]``.

    Parameters
    ----------
    q
        Scattering vector per point in ``1/Angstrom``, shape ``(P,)``, float32
        or float64.
    stack_index
        Stack of each point, shape ``(P,)``, int64, each entry in ``[0, S)``.
    layers
        Slab rows ``[thickness, delta, beta, sigma]``, shape ``(S, N, 4)``, the
        float dtype of ``q``. Row 0 is the fronting, row ``N - 1`` the backing,
        ``N >= 2``; ``sigma`` belongs to the interface above its slab.
    tensor
        Per-slab tensors, shape ``(S, N, 3, 3)``, complex64 or complex128 to
        match the float dtype; ``eps = conj(I - 2 * tensor)`` and only the
        ``xx`` and ``zz`` entries are read.
    energies_ev
        Photon energy per stack in eV, shape ``(S,)``, finite and positive.
    chunk_points
        Cap on points per kernel dispatch on ``mps`` (forward and backward) or
        per pass of torch operations; no effect on CPU. ``None`` for no cap. A
        Python ``int`` is required; NumPy integers are not accepted.
    clamp
        Limit ``|q/2|`` to ``k0``, as every other refloxide function does. With
        ``False`` a point past it, which no real angle of incidence reaches,
        gets the analytic continuation of the recursion and its gradient.

    Returns
    -------
    torch.Tensor
        Shape ``(P, 2)``, columns ``[R_pp, R_ss]``, on the inputs' device with
        the inputs' float dtype.

    Raises
    ------
    TypeError
        For a non-tensor argument or an unsupported or mismatched dtype.
    ValueError
        For tensors on different devices, wrong shapes, ``stack_index`` out of
        range, non-positive or non-finite energies, ``energies_ev`` requiring a
        gradient, or an invalid ``chunk_points``.
    RuntimeError
        For a failure inside torch, such as a device out of memory.

    Notes
    -----
    - The kernel follows the device: CPU tensors run the Rust kernels on the
      tensors' memory and ``mps`` tensors run Metal kernels (torch >= 2.7).
      Neither has a layer cap; a 10,000-slab stack runs value and gradient.
      Every other device, such as ``cuda``, runs torch operations with
      autograd, whose memory grows as points times layers. ``q`` is the vacuum
      value, see :func:`refloxide.rust.uniaxial_reflectivity`.
    - Gradients reach ``q``, thickness ``layers[..., 0]``, roughness
      ``layers[..., 3]``, ``tensor[..., 0, 0]`` and ``tensor[..., 2, 2]``;
      every other entry gets exact zeros, and ``energies_ev`` must not require
      a gradient. ``q`` gets a zero gradient where ``|q/2| > k0``, and an entry
      clipped because ``R > 1`` gets a zero gradient; at a tie
      (``|q/2| == k0`` or ``R == 1``) the gradient passes, as in the native
      forward-mode derivative. At ``q = 0`` under a vacuum fronting ``R`` is
      1 (0 for vacuum alone) with zero gradient.
    - For a layer with ``beta`` exactly 0 below its critical angle every
      device takes the decaying wave, as do the native CPU kernels and wgpu.
    - On CPU the kernels use every core, or ``RAYON_NUM_THREADS`` if set, except
      where torch is limited to one thread: a data-loading worker runs them on
      its own thread. They are safe to use in a forked worker. Gradients are
      deterministic for a fixed thread count.
    - The Apple GPU (``mps``) runs float32 only. The worst elementwise value
      error against native float64 is about 5e-3 at 100 film slabs (about 3e-5
      at 5), the same as float32 on the CPU. The Metal kernels compile with
      torch's default (safe) math; with the environment variable
      ``PYTORCH_MPS_FAST_MATH`` set, torch compiles them with fast math, which
      this package does not control.
    - On ``mps``, small ``chunk_points`` values are slow (value plus gradient
      at 819,200 points and 100 slabs: 190 ms with ``None``, 1.7 s at 1,000);
      the reverse pass keeps scratch plus block gradient rows under 256 MiB per
      dispatch whatever its value.
    - Half precision is rejected, so under autocast pass ``.float()`` inputs.
    """
    _validate(q, stack_index, layers, tensor, energies_ev, chunk_points)
    if not compiled(q.device):
        return _ops.points(
            q, stack_index, layers, tensor, energies_ev, chunk_points, clamp
        )
    return _UniaxialReflectance.apply(
        q, stack_index, layers, tensor, energies_ev, chunk_points, clamp
    )
