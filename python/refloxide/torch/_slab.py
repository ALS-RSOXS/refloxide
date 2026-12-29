"""Reflectivity of slab models given by scattering length densities."""

from __future__ import annotations

import math

import torch

from refloxide.rust import HC_EV_ANGSTROM
from refloxide.torch import _ops
from refloxide.torch._points import compiled, uniaxial_reflectance

_FRACTIONS = {"s": 1.0, "p": 0.0, "unpolarized": 0.5}


def _per_sample(
    value: torch.Tensor | float, name: str, batch: int, like: torch.Tensor
) -> torch.Tensor:
    """``value`` as a column ``(1 or batch, 1)`` in the dtype and device of ``like``."""
    t = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if t.dim() > 2 or (t.dim() == 2 and t.shape[1] != 1):
        raise ValueError(f"{name} must be scalar, (batch,) or (batch, 1)")
    if t.numel() not in (1, batch):
        raise ValueError(f"{name} has {t.numel()} entries, expected {batch} or 1")
    return t.reshape(-1, 1)


def reflectivity(
    q: torch.Tensor,
    thickness: torch.Tensor,
    roughness: torch.Tensor,
    sld_re: torch.Tensor,
    sld_im: torch.Tensor,
    wavelength: torch.Tensor | float | None = None,
    polarization: str | float | torch.Tensor = "s",
    ambient_sld_re: torch.Tensor | float = 0.0,
    ambient_sld_im: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Specular reflectivity of a batch of isotropic slab models.

    The model has the refractive index ``n = 1 - wavelength**2 / (2 pi) *
    (sld_re - 1j * sld_im)`` in each medium, Nevot-Croce interfaces and no
    small-angle approximation. Any length unit works as long as every argument
    uses it: nm with ``1/nm`` and ``1/nm^2``, or Angstrom with ``1/Angstrom``
    and ``1/Angstrom^2``.

    Parameters
    ----------
    q
        Momentum transfer in the ambient medium, shape ``(n_q,)`` or
        ``(batch, n_q)``. Values with no real angle of incidence
        (``q > 4 pi / wavelength``) give the analytic continuation, so curves
        stay smooth where a grid runs past the reachable range.
    thickness
        Layer thicknesses from the top, shape ``(batch, n_layers)``;
        ``n_layers`` may be 0.
    roughness
        Interface widths, shape ``(batch, n_layers + 1)``; column 0 is the
        ambient interface.
    sld_re, sld_im
        Real and absorptive (``>= 0``) scattering length density of the layers
        and the substrate, shape ``(batch, n_layers + 1)``.
    wavelength
        Vacuum wavelength: scalar, ``(batch,)`` or ``(batch, 1)``. Required.
    polarization
        ``"s"``, ``"p"``, ``"unpolarized"``, or the s-polarized intensity
        fraction in ``[0, 1]`` as a number or per sample.
    ambient_sld_re
        Real scattering length density of the ambient medium.
    ambient_sld_im
        Must be 0: ``q`` in an absorbing ambient is not defined here.

    Returns
    -------
    torch.Tensor
        Shape ``(batch, n_q)`` on the inputs' device, float64 if any input
        tensor is float64 (or none is floating point), else float32.

    Raises
    ------
    ValueError
        For inconsistent shapes, a missing, non-finite or non-positive
        wavelength, a polarization outside its range or an absorbing ambient.

    Notes
    -----
    - Differentiable in every tensor argument. ``q``, thickness, roughness and
      the densities of one dimension of size 1 broadcast over the batch.
    - CPU tensors run on the compiled Rust kernels, ``mps`` tensors on Metal
      kernels (torch >= 2.7) and any other device on torch operations; see
      :func:`uniaxial_reflectance` for threads and data-loading workers.
    """
    columns = {
        "thickness": thickness,
        "roughness": roughness,
        "sld_re": sld_re,
        "sld_im": sld_im,
    }
    for name, t in columns.items():
        if t.dim() != 2:
            raise ValueError(f"{name} must be 2-D (batch, n), got {tuple(t.shape)}")
    if wavelength is None:
        raise ValueError("reflectivity requires wavelength for every polarization")
    batch, n_media = sld_re.shape
    for name, t in columns.items():
        if t.shape[0] not in (1, batch):
            raise ValueError(f"{name} has batch {t.shape[0]}, expected {batch} or 1")
        want = n_media - 1 if name == "thickness" else n_media
        if t.shape[1] != want:
            raise ValueError(
                f"{name} has {t.shape[1]} columns, expected {want} "
                f"for {n_media - 1} layers and a substrate"
            )
    if q.dim() == 1:
        q = q.unsqueeze(0)
    if q.dim() != 2 or q.shape[0] not in (1, batch):
        raise ValueError(
            f"q must be (n_q,) or ({batch}, n_q), got shape {tuple(q.shape)}"
        )

    dtype = q.dtype
    for t in columns.values():
        dtype = torch.promote_types(dtype, t.dtype)
    single = dtype.is_floating_point and dtype != torch.float64
    dtype = torch.float32 if single else torch.float64
    q, thickness, roughness, sld_re, sld_im = (
        t.to(dtype).expand(batch, -1) for t in (q, thickness, roughness, sld_re, sld_im)
    )
    lam = _per_sample(wavelength, "wavelength", batch, sld_re)
    ambient = _per_sample(ambient_sld_re, "ambient_sld_re", batch, sld_re)
    absorbing = _per_sample(ambient_sld_im, "ambient_sld_im", batch, sld_re)
    fraction = _per_sample(_named_fraction(polarization), "polarization", batch, sld_re)
    checks = torch.stack(
        [
            (torch.isfinite(lam) & (lam > 0)).all(),
            (absorbing == 0).all(),
            ((fraction >= 0) & (fraction <= 1)).all(),
            (fraction == 1).all(),
            (fraction == 0).all(),
        ]
    ).tolist()
    if not checks[0]:
        raise ValueError("wavelength must be finite and positive")
    if not checks[1]:
        raise ValueError("an absorbing ambient medium is not supported")
    if not checks[2]:
        raise ValueError("polarization fractions must lie in [0, 1]")

    # Dividing every index by the ambient's, and every length by the wavelength
    # in the ambient, gives the same reflectivity under vacuum at wavelength 1.
    c_scale = lam**2 / (2.0 * math.pi)
    c_ambient = ambient * c_scale
    n_ambient = 1.0 - c_ambient
    # n = 1 - c; (n^2 - n_ambient^2) / n_ambient^2 without cancellation.
    c = torch.complex(sld_re * c_scale, -(sld_im * c_scale))
    chi = (c_ambient - c) * (1.0 + n_ambient - c) / n_ambient**2
    scale = n_ambient / lam
    q = q / scale
    zero = thickness.new_zeros((batch, 1))
    d = torch.cat([zero, thickness * scale, zero], dim=1)
    sigma = torch.cat([zero, roughness * scale], dim=1)
    chi = torch.cat([torch.zeros_like(chi[:, :1]), chi], dim=1)

    if compiled(q.device):
        unused = torch.zeros_like(d)
        layers = torch.stack([d, unused, unused, sigma], dim=-1)
        tensor = torch.diag_embed((-0.5 * chi.conj()).unsqueeze(-1).expand(-1, -1, 3))
        n_q = q.shape[1]
        stack = torch.arange(batch, device=q.device).repeat_interleave(n_q)
        energies = q.new_full((batch,), HC_EV_ANGSTROM)
        both = uniaxial_reflectance(
            q.reshape(-1), stack, layers, tensor, energies, clamp=False
        ).reshape(batch, n_q, 2)
    else:
        media = (chi.unsqueeze(1), d.unsqueeze(1), sigma.unsqueeze(1))
        kz = 0.5 * q.unsqueeze(-1)
        if checks[3] and not fraction.requires_grad:
            return _ops.isotropic(kz, *media, "s")[..., 0]
        if checks[4] and not fraction.requires_grad:
            return _ops.isotropic(kz, *media, "p")[..., 0]
        both = _ops.isotropic(kz, *media, "ps")
    return fraction * both[..., 1] + (1.0 - fraction) * both[..., 0]


def _named_fraction(polarization: str | float | torch.Tensor) -> torch.Tensor | float:
    if not isinstance(polarization, str):
        return polarization
    if polarization not in _FRACTIONS:
        raise ValueError(
            "polarization must be 's', 'p', 'unpolarized', a number or a tensor, "
            f"got {polarization!r}"
        )
    return _FRACTIONS[polarization]
