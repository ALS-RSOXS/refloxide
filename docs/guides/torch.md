# PyTorch

`refloxide.torch` evaluates reflectance on torch tensors and propagates
gradients through it. Install the extra:

```bash
uv add "refloxide[torch]"
```

## Slab models

`reflectivity` takes a batch of isotropic slab models as scattering length
densities, in any one length unit (nm here):

```python
import torch
from refloxide.torch import reflectivity

q = torch.linspace(0.1, 3.0, 256)  # 1/nm
thickness = torch.tensor([[15.0], [22.0]], requires_grad=True)
roughness = torch.tensor([[0.4, 0.3], [0.5, 0.3]])
sld_re = torch.tensor([[7.0e-4, 1.2e-3], [6.0e-4, 1.2e-3]])
sld_im = torch.tensor([[3.0e-5, 2.0e-4], [2.0e-5, 2.0e-4]])

refl = reflectivity(
    q, thickness, roughness, sld_re, sld_im, wavelength=4.36, polarization=0.5
)  # (2, 256)
refl.log().sum().backward()
print(thickness.grad)
```

`q` is defined in the ambient medium. A grid may run past the largest `q` the
wavelength reaches: the curve continues smoothly there instead of raising.

In a training loop, call it in the loss on the training device, or in a
`DataLoader` worker to simulate curves. torch limits a worker to one thread and
the kernels follow; forked workers are safe.

## Anisotropic stacks

```python
import torch
from refloxide.torch import uniaxial_reflectance

delta = torch.tensor([0.0, 2.0e-3, 4.0e-3], dtype=torch.float64, requires_grad=True)
beta = torch.tensor([0.0, 1.0e-3, 1.0e-3], dtype=torch.float64)
index = torch.complex(delta, beta)
# Isotropic media: 1 - conj(n^2) = 2 t with n = 1 - delta - i beta.
tensor = torch.diag_embed((index - index**2 / 2)[:, None].expand(-1, 3))[None]
layers = torch.zeros(1, 3, 4, dtype=torch.float64)
layers[0, 1, 0] = 150.0  # film thickness in angstrom
q = torch.linspace(0.01, 0.2, 100, dtype=torch.float64)

refl = uniaxial_reflectance(
    q, torch.zeros(100, dtype=torch.int64), layers, tensor,
    torch.tensor([284.4], dtype=torch.float64),
)  # (100, 2): [R_pp, R_ss]
refl.log().sum().backward()
print(delta.grad)
```

Points are independent: `q[i]` is evaluated on stack `stack_index[i]`, so
stacks may have different q-grids and energies.

## Devices

| Device | Kernel | Precision |
| --- | --- | --- |
| `cpu` | Rust, on the tensors' memory | float32, float64 |
| `mps` (torch 2.7 or newer) | Metal | float32 |
| any other, such as `cuda` | torch operations | as the device allows |

Gradients reach every tensor argument of `reflectivity`, and `q`, thickness,
roughness and the `xx` / `zz` tensor entries of `uniaxial_reflectance`. The
compiled kernels do not support double backward or `torch.func` transforms. See
the docstrings for the conventions at clamped and grazing points.

`bench/torch/evaluate.py` compares it with the native entry points.
