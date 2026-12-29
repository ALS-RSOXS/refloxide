"""Pure-Python uniaxial 4x4 transfer-matrix kernel, kept as a reference.

Nothing in refloxide computes with this module: the models run on the Rust
kernels in :mod:`refloxide.tmm`. It is an independent NumPy implementation to
benchmark and cross-check them against. Import it by name::

    from refloxide.python.tmm import uniaxial_reflectivity

Method: tangential fields ``(Ex, Hy, Ey, Hx)`` of the four plane waves in each
layer form a dynamical matrix ``D``, and matching them at every interface gives
the transfer matrix of P. Yeh, *Surf. Sci.* 96, 41 (1980), with the interface
roughness factors of L. Nevot and P. Croce, *Rev. Phys. Appl.* 15, 761 (1980).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from refloxide.rust import HC_EV_ANGSTROM

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: Smallest vacuum ``kz / k0``: at exactly 0 up- and down-going waves coincide.
_MIN_KZ = 1e-12


def _layer_modes(
    chi_o: complex, chi_e: complex, kx: NDArray, kz_vac: NDArray
) -> tuple[NDArray, NDArray]:
    """``kz / k0`` and dynamical matrices of the waves ``[p+, p-, s+, s-]``.

    ``+`` waves travel towards the backing. ``kx`` and ``kz_vac`` are in units of
    ``k0``; columns are normalized to unit ``|E|``.
    """
    eps_o, eps_e = 1.0 + chi_o, 1.0 + chi_e
    # kx^2 = 1 - kz_vac^2, so eps - kx^2 = chi + kz_vac^2 without cancellation.
    k_s = np.sqrt(chi_o + kz_vac**2 + 0j)
    k_p = np.sqrt((chi_e + kz_vac**2) * eps_o / eps_e + 0j)
    k_s, k_p = (np.where(k.imag < 0, -k, k) for k in (k_s, k_p))
    kz = np.stack([k_p, -k_p, k_s, -k_s], axis=-1)

    dyn = np.zeros((kx.size, 4, 4), dtype=np.complex128)
    # p waves: for Hy = 1, Ex = kz / eps_o and Ez = -kx / eps_e.
    norm = np.sqrt(np.abs(k_p / eps_o) ** 2 + np.abs(kx / eps_e) ** 2)
    dyn[:, 0, 0] = k_p / eps_o / norm
    dyn[:, 0, 1] = -k_p / eps_o / norm
    dyn[:, 1, 0] = dyn[:, 1, 1] = 1.0 / norm
    # s waves: Hx = -kz Ey, with the phase of kx / |k| on Ey as in the Rust kernel.
    ey = np.abs(np.sqrt(eps_o)) / np.sqrt(eps_o)
    dyn[:, 2, 2] = dyn[:, 2, 3] = ey
    dyn[:, 3, 2] = -k_s * ey
    dyn[:, 3, 3] = k_s * ey
    return kz, dyn


def uniaxial_reflectivity(
    q: NDArray[np.float64],
    layers: NDArray[np.float64],
    tensor: NDArray[np.complex128],
    energy: float,
    phi: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Polarized reflectance and transmission of a uniaxial multilayer.

    Parameters
    ----------
    q
        Scattering vectors in 1/angstrom, shape ``(n,)``; clamped to ``2 k0``.
    layers
        Rows ``[thickness, delta, beta, roughness]`` in angstroms, shape
        ``(N, 4)``, fronting first. The optical constants are taken from
        ``tensor``; fronting and backing thicknesses are ignored.
    tensor
        Dispersion tensors, shape ``(N, 3, 3)``, diagonal with the optic axis
        along ``z``: ``eps = conj(1 - 2 tensor)``.
    energy
        Photon energy in eV.
    phi
        Azimuth. No effect: the medium is isotropic in the film plane.

    Returns
    -------
    refl, tran
        Shapes ``(n, 2, 2)``, laid out as in
        :func:`refloxide.tmm.uniaxial_reflectivity`: ``[0, 0]`` is pp and
        ``[1, 1]`` is ss.
    """
    del phi
    k0 = 2.0 * np.pi * float(energy) / HC_EV_ANGSTROM
    kz_vac = np.clip(np.abs(np.asarray(q, dtype=np.float64)) / (2 * k0), _MIN_KZ, 1.0)
    kx = np.sqrt(1.0 - kz_vac**2)
    chi = np.conj(-2.0 * np.asarray(tensor)[:, [0, 2], [0, 2]])

    # `waves` holds the amplitudes at the current depth for unit transmitted p
    # and s waves, propagated from the backing up. Rescaling each step keeps
    # thick absorbing stacks finite; `scale` is what was divided out.
    n_rows = len(layers)
    kz_b, dyn_b = _layer_modes(*chi[-1], kx, kz_vac)
    waves = np.zeros((kx.size, 4, 2), dtype=np.complex128)
    waves[:, 0, 0] = waves[:, 2, 1] = 1.0
    log_scale = np.zeros((kx.size, 1, 2))
    for j in range(n_rows - 1, 0, -1):
        thickness, sigma = layers[j][0], layers[j][3]
        if j < n_rows - 1:
            waves = np.exp(-1j * kz_b * k0 * thickness)[..., None] * waves
        kz_a, dyn_a = _layer_modes(*chi[j - 1], kx, kz_vac)
        # Roughness: exp(-(k_b -+ k_a)^2 sigma^2 / 2) for waves travelling the
        # same (-) or opposite (+) way, with each pair's own signed kz.
        dk = kz_b[:, None, :] - kz_a[:, :, None]
        rough = np.exp(-0.5 * (dk * k0 * sigma) ** 2)
        waves = (np.linalg.solve(dyn_a, dyn_b) * rough) @ waves
        size = np.abs(waves).max(axis=1, keepdims=True)
        waves /= size
        log_scale += np.log(size)
        kz_b, dyn_b = kz_a, dyn_a

    # Down-going rows (0, 2) are incident, up-going rows (1, 3) reflected.
    inverse = np.linalg.inv(waves[:, [0, 2], :])
    amplitude = waves[:, [1, 3], :] @ inverse
    refl = np.minimum(np.abs(amplitude) ** 2, 1.0)
    tran = np.exp(-log_scale).transpose(0, 2, 1) * inverse
    return refl, tran
