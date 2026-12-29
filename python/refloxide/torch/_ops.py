"""The uniaxial recursion in torch operations, for devices without a compiled kernel.

Private to ``refloxide.torch``. The formulas are those of
``refloxide_tmm::kernel`` (difference-form Fresnel numerators, decaying
roots); gradients come from autograd. Mode quantities and interface
coefficients are computed for all layers at once and only the recursion itself
loops over layers, with both polarizations in one tensor.
"""

from __future__ import annotations

import math

import torch

from refloxide.rust import HC_EV_ANGSTROM


def _root(z: torch.Tensor) -> torch.Tensor:
    """Square root on the decaying branch, with zero gradient at zero.

    A zero imaginary part of either sign (a lossless layer) gives ``+i |z|^(1/2)``
    for negative ``z``.
    """
    zero = z == 0
    k = torch.sqrt(torch.where(zero, torch.ones_like(z), z))
    k = torch.where((z.imag == 0) & (k.imag < 0), -k, k)
    return torch.where(zero, torch.zeros_like(k), k)


def reflectance(
    kz: torch.Tensor,
    k0: torch.Tensor,
    chi_o: torch.Tensor,
    chi_e: torch.Tensor,
    thickness: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """``[R_pp, R_ss]`` in a new last dimension.

    ``kz`` (the vacuum value) has shape ``(..., 1)``; ``k0`` broadcasts against
    it and the layer arrays, ``(..., N)`` with the fronting first, broadcast
    against both.
    """
    kz_sq, k0_sq = kz * kz, k0 * k0
    e_o = 1.0 + chi_o
    one_nu = 1.0 + (chi_e - chi_o) / e_o
    x_e = chi_e * k0_sq + kz_sq
    k_o = _root(chi_o * k0_sq + kz_sq)
    k_e = _root(one_nu * x_e) / one_nu
    pi = chi_o + chi_e + chi_o * chi_e

    dead = torch.stack([k_e[..., 0].abs() ** 2 == 0, k_o[..., 0].abs() ** 2 == 0], -1)
    # A fronting without a normal wavevector gives R = 1 below; one stands in
    # for its zero wavevectors so that nothing divides by zero.
    stand_in = torch.zeros_like(k_o.real)
    stand_in[..., 0] = dead.any(-1).to(stand_in.dtype)
    k_o, k_e = k_o + stand_in, k_e + stand_in
    z = k_e / e_o

    rough = -2.0 * sigma[..., 1:] ** 2
    above, below = slice(None, -1), slice(1, None)
    r_s = (
        (chi_o[..., above] - chi_o[..., below])
        * k0_sq
        / (k_o[..., above] + k_o[..., below]) ** 2
        * torch.exp(k_o[..., above] * k_o[..., below] * rough)
    )
    r_p = (
        (
            (chi_e[..., above] - chi_e[..., below]) * k0_sq
            + x_e[..., above] * pi[..., below]
            - x_e[..., below] * pi[..., above]
        )
        / ((1.0 + pi[..., above]) * (1.0 + pi[..., below]))
        / (z[..., above] + z[..., below]) ** 2
        * torch.exp(k_e[..., above] * k_e[..., below] * rough)
    )
    r = torch.stack([r_p, r_s], -1)
    phase = torch.exp(
        2j * torch.stack([k_e, k_o], -1)[..., 1:-1, :] * thickness[..., 1:-1, None]
    )
    refl = _recurse(r, phase)
    if bool(dead.any()):
        filled = torch.stack([(chi_e != 0).any(-1), (chi_o != 0).any(-1)], -1)
        refl = torch.where(dead, filled.to(refl.dtype), refl)
    return refl


def isotropic(
    kz: torch.Tensor,
    chi: torch.Tensor,
    thickness: torch.Tensor,
    sigma: torch.Tensor,
    channels: str,
) -> torch.Tensor:
    """:func:`reflectance` of isotropic layers under vacuum at wavelength 1.

    One entry of the last dimension per letter of ``channels``, ``"s"`` or
    ``"p"``. Both share the wavevectors and every exponential.
    """
    k0_sq = 4.0 * math.pi**2
    k_sq = chi * k0_sq + kz * kz
    k = _root(k_sq)
    dead = kz[..., 0] ** 2 == 0
    # As in `reflectance`: one stands in for a zero wavevector of the fronting.
    stand_in = torch.zeros_like(k.real)
    stand_in[..., 0] = dead.to(stand_in.dtype)
    k = k + stand_in
    above, below = slice(None, -1), slice(1, None)
    rough = torch.exp(-2.0 * k[..., above] * k[..., below] * sigma[..., 1:] ** 2)
    step = (chi[..., above] - chi[..., below]) * k0_sq
    r = []
    for channel in channels:
        if channel == "s":
            r.append(step / (k[..., above] + k[..., below]) ** 2 * rough)
            continue
        eps = 1.0 + chi
        pi = chi * (2.0 + chi)
        num = (
            step + k_sq[..., above] * pi[..., below] - k_sq[..., below] * pi[..., above]
        )
        den = eps[..., below] * k[..., above] + eps[..., above] * k[..., below]
        r.append(num / den**2 * rough)
    phase = torch.exp(2j * k[..., 1:-1] * thickness[..., 1:-1])
    refl = _recurse(torch.stack(r, -1), phase.unsqueeze(-1))
    if bool(dead.any()):
        filled = (chi != 0).any(-1, keepdim=True).to(refl.dtype)
        refl = torch.where(dead.unsqueeze(-1), filled, refl)
    return refl


def _recurse(r: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Reflectance ``(..., channels)`` from interface coefficients and phases.

    ``r`` is ``(..., N - 1, channels)`` and ``phase`` ``(..., N - 2, channels)``,
    both from the top; ``R`` is clipped at 1 with zero gradient above it.
    """
    x = r[..., -1, :]
    for r_j, phase_j in zip(
        reversed(r[..., :-1, :].unbind(-2)), reversed(phase.unbind(-2)), strict=True
    ):
        u = x * phase_j
        x = (r_j + u) / (1.0 + r_j * u)
    refl = x.real**2 + x.imag**2
    return torch.where(refl > 1.0, torch.ones_like(refl), refl)


def points(
    q: torch.Tensor,
    stack_index: torch.Tensor,
    layers: torch.Tensor,
    tensor: torch.Tensor,
    energies_ev: torch.Tensor,
    chunk_points: int | None,
    clamp: bool,
) -> torch.Tensor:
    """Reflectance ``(P, 2)`` of ``refloxide.torch.uniaxial_reflectance`` inputs."""
    chi_o = -2.0 * tensor[..., 0, 0].conj().resolve_conj()
    chi_e = -2.0 * tensor[..., 2, 2].conj().resolve_conj()
    k0 = (energies_ev * (2.0 * math.pi / HC_EV_ANGSTROM)).unsqueeze(-1)
    if not q.shape[0]:
        return q.new_zeros((0, 2)) + 0.0 * q.sum()
    out = []
    for q_part, stack in zip(
        q.split(chunk_points or q.shape[0]),
        stack_index.split(chunk_points or q.shape[0]),
        strict=True,
    ):
        kz, k0_part = 0.5 * q_part.unsqueeze(-1), k0[stack]
        if clamp:
            limited = torch.where(kz > 0, k0_part, -k0_part)
            kz = torch.where(kz.abs() > k0_part, limited, kz)
        out.append(
            reflectance(
                kz,
                k0_part,
                chi_o[stack],
                chi_e[stack],
                layers[..., 0][stack],
                layers[..., 3][stack],
            )
        )
    return torch.cat(out)
