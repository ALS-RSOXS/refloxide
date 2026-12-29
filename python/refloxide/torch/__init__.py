"""Differentiable reflectance on torch tensors, on the tensors' own device.

Needs the ``refloxide[torch]`` extra; nothing else in refloxide imports torch.
:func:`reflectivity` takes slab models as scattering length densities,
:func:`uniaxial_reflectance` optical tensors per slab::

    from refloxide.torch import reflectivity

    refl = reflectivity(q, thickness, roughness, sld_re, sld_im, wavelength)
    refl.sum().backward()
"""

from __future__ import annotations

try:
    import torch  # noqa: F401
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "refloxide.torch needs PyTorch: install refloxide[torch]", name=exc.name
    ) from exc

from refloxide.torch._points import uniaxial_reflectance
from refloxide.torch._slab import reflectivity

__all__ = ["reflectivity", "uniaxial_reflectance"]
