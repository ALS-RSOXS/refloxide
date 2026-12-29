# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-10-09

### Changed

- Single `refloxide` wheel again (Maturin features `python` + `gpu`); no
  separate `refloxide-gpu` PyPI project.

## [Unreleased]

### Changed

- The license is BSD-3-Clause instead of GPL-3.0. Code derived from GPL projects was
  replaced; `THIRD_PARTY_NOTICES.md` credits NIST P-RSoXR

### Features

- **tmm:** Add `uniaxial_reflectivity_points_vjp`, values plus the gradient of
  a weighted reflectance sum with respect to `q`, thickness, roughness and the
  `xx`/`zz` tensor entries in one reverse pass
- **torch:** Add `refloxide.torch.uniaxial_reflectance`, a differentiable
  reflectance on PyTorch tensors, with Rust kernels on the CPU (float32 and
  float64), Metal kernels on `mps` and torch operations on any other device.
  Install with `refloxide[torch]`
- **torch:** Add `refloxide.torch.reflectivity` for batches of isotropic slab
  models given as scattering length densities, in any length unit, with `q` in
  the ambient medium and defined past the largest reachable `q`
- **gpu:** Add the same reverse pass as a wgpu shader
  (`device="gpu"`, float32), with no layer cap

### Bug Fixes

- Parallel functions no longer hang in a forked process (`multiprocessing` with
  `fork`, PyTorch data-loading workers) whose parent had used them
- **tmm:** A lossless layer (`beta` exactly 0) below its critical angle now
  gives the decaying wave in the uniaxial recursion, the uniaxial 4x4 and
  R-matrix kernels and the forward-mode derivative (JVP), matching wgpu and
  the general 4x4 kernel
- **tmm:** At `q = 0` under vacuum the uniaxial recursion, its forward- and
  reverse-mode derivatives and the wgpu shaders give `R = 1` with zero
  derivatives, where a vacuum film or gap gave NaN
- **tmm:** The CPU recursion returns NaN for a NaN layer or tensor entry
  instead of `R = 1`
- One exact `hc` (12398.419843... eV angstrom, 2019 SI) replaces three rounded
  values, and is importable as `refloxide.rust.HC_EV_ANGSTROM`. The kernel's
  wavelength moves by 4.4e-8 relative, so reflectance shifts slightly: most
  near interference minima

- **tmm:** `uniaxial_reflectivity`, its batch and its points form gave a wrong
  `R` (tens of percent) for stacks absorbing enough to overflow the 4x4 product,
  and raised at `q = 0` and `q >= 2 k0`. They now run a decaying recursion that
  also carries transmission, and have no singular case

### Documentation

- `q` is the vacuum value and is clamped to `2 k0`; how to convert a `q` defined
  inside a non-vacuum fronting
- Third-party notice for the NIST P-RSoXR code under `refloxide.pxr.plugin`

### Changed

- `refloxide.pxr` and `refloxide.python.model` compute on the Rust kernel and
  honour `parallel`
- `refloxide.python.tmm` is a new NumPy implementation, kept as a reference to
  benchmark and check against. Only `uniaxial_reflectivity` remains, returning
  `(refl, tran)`; the `calculate_*` helpers are gone

### Performance

- **tmm:** `uniaxial_reflectivity` on the CPU is about 6x faster for multilayers
- **tmm:** Uniaxial recursion about 2x faster (one square-root rule, layer
  records hoisted out of the per-point loop)

## [0.3.0] - 2026-10-25

### Features

- **lineshapes:** `PeakSumSLD`, a peak-sum optical source built from
  `lineshapes` peaks, added beside the tabulated `UniTensorSLD` (nothing
  removed). Evaluated by the new Rust `peak_sum_molecular` kernel
  (`refloxide.optics.peak_sum_molecular`, Cargo feature `lineshapes`).
- **fields:** composable depth channels (`refloxide.fields`): `TransitionShape`,
  `SplineShape` (fittable knot positions), `PolynomialShape`, `SinusoidShape`,
  `LocalizedShape`, `LevelField`, `Derived`, `cos2_of`. Any peak or structure
  parameter can be a scalar or follow a depth field.
- **profiles:** `DepthProfile` gains `density_scale` and works with `PeakSumSLD`
  in single-material profiles and N-material `Mix`.
- **docs:** new "Lineshapes integration" section with a three-material film
  and a surface-diffusion example.

### Notes

- `PeakSumSLD` may be slower than the tabulated uniaxial tensor (about 1.2x
  for one uniform slab with five scalar peaks over 200 energies).
- Lockfile bumped to `pillow` 13.0.0 and `gitpython` 3.2.1 (security scan).

## [0.2.0] - 2026-10-09

### Features

- **gpu:** Wgpu uniaxial backend, docs, tests, and CI (#8)

### Miscellaneous Tasks

- Stop re-running CI and Pre-merge on push to main
- **release:** Add Prepare and Finalize manual release workflows


## [0.1.7] - 2026-10-09

### Added

- Optional wgpu GPU path for uniaxial 4x4 TMM (`device="gpu"`, Cargo feature
  `gpu`)
- GPU guide, backend bench script, and README performance charts
- Pre-merge workflow for bench / pysentry / semgrep with
  `github-action-benchmark` regression watching

### Changed

- CI no longer re-runs on push to `main` (PR + merge queue only); docs still
  deploy on main
- Raised transitive `anyio` / `tornado` floors for pysentry

## [0.1.6] - 2026-09-09

### Added

- Per-energy experiment correction channels (`refloxide.instrument`)
- `FreeTensorSLD`, batch materialize paths, and instrument wiring on `ReflectModel`
- Nevot-Croce prior and `thread_workers` on `Objective`
- Examples: Brewster ZnPc/Si REPL, bookended and real-data fitting workflows,
  DFT / free-tensor comparison REPLs

### Changed

- Dropped `pyref` integration; pure-Python modeling lives under
  `refloxide.python.model` / `refloxide.python.tmm`
- Cached `OpticalConstants` OOC lookups per energy
- Raised transitive `gitpython` / `tornado` / `pymdown-extensions` floors for
  pysentry

### Fixed

- `Reflectivity.s` / `.p` map to physical `R_ss` / `R_pp` (Fresnel-validated
  kernel layout); fused bookended path separates wavelength from OC query
  energy

## [0.1.5] - 2026-07-13

### Added

- Initial project structure
- Basic package setup with refloxide
- Documentation with MkDocs
- GitHub Actions CI/CD pipelines
- Prek hooks for code quality
