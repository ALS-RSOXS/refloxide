# PyTorch

`refloxide.torch` evaluates uniaxial reflectance on torch tensors and
propagates gradients through it. Install the extra:

```bash
uv add "refloxide[torch]"
```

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

| Device | Kernel | Precision |
| --- | --- | --- |
| `cpu` | Rust, on the tensors' memory | float32, float64 |
| `mps` (torch 2.7 or newer) | Metal | float32 |

Any other device raises `NotImplementedError`. Gradients reach `q`, thickness,
roughness and the `xx` / `zz` tensor entries; double backward and
`torch.func` transforms are not supported. See the function's docstring for
the conventions at clamped and grazing points.

`bench/torch/evaluate.py` compares it with the native entry points.
