"""Evaluation of refloxide-torch against the native engine.

Driver: ``uv run python bench/evaluate.py [--sizes small,medium,large,10k]
[--repeats 5] [--out PATH]`` runs every contender and mode in a fresh worker
process, one at a time, and writes a markdown report (default
``tmp/refloxide-torch/evaluation.md`` at the repository root).

Worker: ``uv run python bench/evaluate.py --worker CONTENDER SIZE MODE
[--repeats 5]`` measures one cell and prints one JSON line with the keys
``contender``, ``size``, ``mode``, ``seconds_median``, ``peak_bytes``,
``memory_kind``, ``max_rel_err_value``, ``max_rel_err_grad``,
``extrapolated`` and ``skipped``, plus ``baseline_bytes`` (the memory reading
the peak is measured from; ``null`` for the Rust harness) and ``repeats`` (the
number of timed runs the median is taken over).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from reference import (
    native_gradient,
    native_reflectance,
    native_reverse_gradient,
    seeded_problem,
    to_torch,
)
from refloxide_torch import _rust, uniaxial_reflectance

from refloxide import rust

if TYPE_CHECKING:
    from collections.abc import Callable

CRATE = Path(__file__).resolve().parent.parent
REPO = CRATE.parent.parent
HARNESS_MANIFEST = CRATE / "bench" / "native_recursion" / "Cargo.toml"
HARNESS_BIN = (
    CRATE / "bench" / "native_recursion" / "target" / "release" / "native_recursion"
)
DEFAULT_OUT = REPO / "tmp" / "refloxide-torch" / "evaluation.md"

SIZES = {
    "small": (1, 5, 200),
    "medium": (256, 20, 200),
    "large": (4096, 100, 200),
    "10k": (1, 10000, 1000),
}
FULL_JVP_SIZES = ("small", "medium")  # gradient reference: full forward mode
SEED = 0
WEIGHT_SEED = 5
MODES = ("forward", "grad")
CONTENDERS = {
    "native-cpu-f64-4x4": ("forward",),
    "native-cpu-f64-recursion-serial": ("forward",),
    "native-cpu-f64-recursion-rayon": ("forward",),
    "native-cpu-f64-jvp": ("grad",),
    "native-cpu-f64-vjp": ("grad",),
    "wgpu-f32": MODES,
    "wgpu-f32-vjp": ("grad",),
    "torch-cpu-f64": MODES,
    "torch-cpu-f32": MODES,
    "torch-mps-f32": MODES,
    "torch-cpu-f64-ops": MODES,
    "torch-mps-f32-ops": MODES,
    "torch-cpu-f64-chunk65536": ("grad",),
    "torch-mps-f32-chunk65536": ("grad",),
    "torch-cpu-f64-taped": ("grad",),
    "torch-mps-f32-taped": ("grad",),
}
GRAD_NAMES = ("q", "layers", "tensor")
CHUNK_POINTS = 65536
FORWARD_MODE_LIMIT = 2e8  # directions * points above which directions are subset
TANGENT_ROW_LIMIT = 1e6  # directions * stacks * rows above which directions are subset
SUBSET_DIRECTIONS = 8
TAPE_LIMIT_BYTES = 4e9
BYTES_PER_COMPLEX = {torch.float32: 8, torch.float64: 16}
WORKER_TIMEOUT_S = 900
SLOW_WARMUP_S = 60.0  # a warm-up longer than this is followed by one timed run
RSS_CAP_BYTES = 8 * 1024**3  # the driver kills a worker above this resident size
CRITICAL_PRESSURE = 4  # kern.memorystatus_vm_pressure_level for "critical"


# ---------------------------------------------------------------- worker


def _max_rss_bytes() -> int:
    """Peak resident memory of this process so far (macOS: bytes, Linux: KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _result(contender: str, size: str, mode: str, **fields) -> dict:
    out = {
        "contender": contender,
        "size": size,
        "mode": mode,
        "seconds_median": None,
        "peak_bytes": None,
        "memory_kind": None,
        "max_rel_err_value": None,
        "max_rel_err_grad": None,
        "extrapolated": False,
        "skipped": None,
        "baseline_bytes": None,
        "repeats": None,
    }
    out.update(fields)
    return out


def _value_error(values: np.ndarray, reference: np.ndarray) -> float:
    """Largest elementwise relative difference of ``[R_pp, R_ss]``."""
    return float(np.max(np.abs(values - reference) / np.abs(reference)))


def _grad_error(
    grads: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> float:
    """Largest ``max|a - b| / max|b|`` over ``q``, ``layers`` and ``tensor``."""
    return max(
        float(np.max(np.abs(grads[n] - reference[n])) / np.max(np.abs(reference[n])))
        for n in GRAD_NAMES
    )


def _timed(run: Callable[[], object], repeats: int, sync: Callable[[], None]):
    """One warm-up, then the median wall time of ``repeats`` runs.

    Returns ``(median, last output, runs timed)``; one run is timed when the
    warm-up took longer than ``SLOW_WARMUP_S``.
    """
    start = time.perf_counter()
    run()
    sync()
    if time.perf_counter() - start > SLOW_WARMUP_S:
        repeats = 1
    times, out = [], None
    for _ in range(repeats):
        out = None
        start = time.perf_counter()
        out = run()
        sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times), out, repeats


def _reference_gradient(size, problem, weights) -> dict[str, np.ndarray]:
    """Full forward mode at ``FULL_JVP_SIZES``, the native reverse pass elsewhere."""
    if size in FULL_JVP_SIZES:
        return native_gradient(problem, weights)
    return native_reverse_gradient(problem, weights)[1]


def _torch_contender(name: str) -> tuple[torch.dtype, str, int | None, str]:
    """``(dtype, device, chunk_points, variant)`` from a ``torch-*`` contender name.

    ``variant`` is ``"auto"`` (public entry), ``"ops"`` (torch-op kernel called
    directly) or ``"taped"`` (torch-op forward recorded on torch's tape).
    """
    parts = name.split("-")
    dtype = torch.float64 if parts[2] == "f64" else torch.float32
    chunk = CHUNK_POINTS if "chunk65536" in parts else None
    variant = next((v for v in ("ops", "taped") if v in parts), "auto")
    return dtype, parts[1], chunk, variant


def _run_torch(contender, size, mode, repeats, problem, weights) -> dict:
    dtype, device, chunk, variant = _torch_contender(contender)
    n_points = problem["q"].size
    n_film = SIZES[size][1]
    if variant == "taped":
        estimate = n_points * n_film * 30 * BYTES_PER_COMPLEX[dtype]
        if estimate > TAPE_LIMIT_BYTES:
            return _result(
                contender,
                size,
                mode,
                skipped=(
                    f"tape estimate n_points * n_film * 30 * {BYTES_PER_COMPLEX[dtype]}"
                    f" B = {estimate / 1e9:.1f} GB > 4 GB"
                ),
            )
    if device == "mps" and not torch.backends.mps.is_available():
        return _result(contender, size, mode, skipped="mps unavailable")
    args = to_torch(problem, dtype, device)
    w = torch.tensor(weights, dtype=dtype, device=device)

    plain = [args[n] for n in ("q", "stack_index", "layers", "tensor", "energies_ev")]

    def forward():
        with torch.no_grad():
            if variant == "ops":
                return _rust.forward(*plain, kernel="ops"), None
            return uniaxial_reflectance(**args), None

    def grad():
        if variant == "ops":
            refl = _rust.forward(*plain, kernel="ops")
            grads = _rust.vjp(*plain, w, chunk, kernel="ops")
            return refl, dict(zip(GRAD_NAMES, grads, strict=True))
        leaves = {n: args[n].detach().requires_grad_(True) for n in GRAD_NAMES}
        full = {**args, **leaves}
        if variant == "taped":
            refl = _rust.forward(
                full["q"],
                full["stack_index"],
                full["layers"],
                full["tensor"],
                full["energies_ev"],
                kernel="ops",
            )
        else:
            refl = uniaxial_reflectance(**full, chunk_points=chunk)
        (w * refl).sum().backward()
        return refl.detach(), {n: leaves[n].grad for n in GRAD_NAMES}

    if device == "mps":
        sync, kind = torch.mps.synchronize, "mps_driver"
        torch.mps.synchronize()
        before = torch.mps.driver_allocated_memory()
    else:
        sync, kind = (lambda: None), "rss"
        before = _max_rss_bytes()
    seconds, (refl, grads), runs = _timed(
        forward if mode == "forward" else grad, repeats, sync
    )
    if device == "mps":
        peak = torch.mps.driver_allocated_memory() - before
    else:
        peak = _max_rss_bytes() - before
    values = refl.cpu().double().numpy()
    err_grad = None
    if grads is not None:
        host = {n: grads[n].cpu().numpy() for n in GRAD_NAMES}
        host = {
            n: v.astype(np.complex128 if np.iscomplexobj(v) else np.float64)
            for n, v in host.items()
        }
        err_grad = _grad_error(host, _reference_gradient(size, problem, weights))
    return _result(
        contender,
        size,
        mode,
        seconds_median=seconds,
        peak_bytes=int(peak),
        baseline_bytes=int(before),
        memory_kind=kind,
        max_rel_err_value=_value_error(values, native_reflectance(problem)),
        max_rel_err_grad=err_grad,
        repeats=runs,
    )


def _jvp_values(problem: dict[str, np.ndarray]) -> np.ndarray:
    """Values from the forward-mode kernel with one ``dq`` direction (untimed)."""
    n_points = problem["q"].size
    n_stacks, n_rows = problem["layers"].shape[:2]
    refl, _jac = rust.uniaxial_reflectivity_points_jvp(
        problem["q"],
        problem["stack_index"],
        problem["layers"],
        problem["tensor"],
        problem["energies_ev"],
        np.ones((1, n_points)),
        np.zeros((1, n_stacks, n_rows, 4)),
        np.zeros((1, n_stacks, n_rows, 3, 3), dtype=np.complex128),
    )
    return refl


def _subset(problem: dict[str, np.ndarray]) -> bool:
    """Whether forward mode runs a subset of its ``6 N + 1`` directions."""
    n_points = problem["q"].size
    n_stacks, n_rows = problem["layers"].shape[:2]
    n_dirs = 6 * n_rows + 1
    return (
        n_dirs * n_points > FORWARD_MODE_LIMIT
        or n_dirs * n_stacks * n_rows > TANGENT_ROW_LIMIT
    )


def _run_native(contender, size, mode, repeats, problem, weights) -> dict:
    device = "gpu" if contender.startswith("wgpu-") else "cpu"
    reverse = contender.endswith("-vjp")
    inputs = [
        problem[k] for k in ("q", "stack_index", "layers", "tensor", "energies_ev")
    ]
    n_dirs = 6 * problem["layers"].shape[1] + 1
    directions, scale = None, 1.0
    if mode == "grad" and not reverse and _subset(problem):
        directions, scale = slice(0, SUBSET_DIRECTIONS), n_dirs / SUBSET_DIRECTIONS

    if contender == "native-cpu-f64-recursion-serial":

        def run():
            return native_reflectance(problem, parallel=False)
    elif reverse:

        def run():
            return native_reverse_gradient(problem, weights, device=device)
    elif mode == "forward":

        def run():
            refl, _tran = rust.uniaxial_reflectivity_points(
                *inputs, parallel=True, device=device
            )
            return np.stack([refl[:, 0, 0], refl[:, 1, 1]], axis=-1)
    else:

        def run():
            return native_gradient(problem, weights, directions, device=device)

    before = _max_rss_bytes()
    try:
        seconds, out, runs = _timed(run, repeats, lambda: None)
    except RuntimeError as exc:
        if device == "gpu":
            return _result(contender, size, mode, skipped=f"wgpu unavailable: {exc}")
        raise
    peak = _max_rss_bytes() - before
    reference = native_reflectance(problem)
    if mode == "forward":
        err_value, err_grad = _value_error(out, reference), None
    elif reverse:
        values, grads = out
        err_value = _value_error(values, reference)
        err_grad = None
        if device == "gpu" or size in FULL_JVP_SIZES:
            err_grad = _grad_error(grads, _reference_gradient(size, problem, weights))
    else:
        values = _jvp_values(problem) if device == "cpu" else None
        err_value = None if values is None else _value_error(values, reference)
        err_grad = None
        if directions is None:
            err_grad = _grad_error(out, _reference_gradient(size, problem, weights))
    return _result(
        contender,
        size,
        mode,
        seconds_median=seconds * scale,
        peak_bytes=int(peak),
        baseline_bytes=int(before),
        memory_kind="rss",
        max_rel_err_value=err_value,
        max_rel_err_grad=err_grad,
        extrapolated=directions is not None,
        repeats=runs,
    )


def _run_harness(contender, size, mode, repeats) -> dict:
    if not HARNESS_BIN.exists():
        raise FileNotFoundError(f"{HARNESS_BIN} missing; the driver builds it")
    n_stacks, n_film, n_q = SIZES[size]
    line = subprocess.run(
        [str(HARNESS_BIN), str(n_stacks), str(n_film), str(n_q), str(repeats)],
        check=True,
        capture_output=True,
        text=True,
        timeout=WORKER_TIMEOUT_S,
    ).stdout.strip()
    measured = json.loads(line)
    return _result(
        contender,
        size,
        mode,
        seconds_median=measured["seconds_median"],
        peak_bytes=measured["peak_bytes"],
        memory_kind="rss",
        repeats=repeats,
    )


def worker(contender: str, size: str, mode: str, repeats: int) -> dict:
    """Measure one cell in this process."""
    if contender not in CONTENDERS or mode not in CONTENDERS[contender]:
        raise ValueError(f"{contender} has no {mode} mode")
    if contender == "native-cpu-f64-recursion-rayon":
        return _run_harness(contender, size, mode, repeats)
    problem = seeded_problem(*SIZES[size], seed=SEED)
    weights = np.random.default_rng(WEIGHT_SEED).uniform(
        0.5, 1.5, (problem["q"].size, 2)
    )
    run = _run_torch if contender.startswith("torch-") else _run_native
    return run(contender, size, mode, repeats, problem, weights)


# ---------------------------------------------------------------- driver


def _pressure_level() -> int | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return int(out.strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def _rss_of(pid: int) -> int | None:
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return int(out) * 1024 if out.isdigit() else None


def run_cell(contender: str, size: str, mode: str, repeats: int) -> dict:
    """Run one worker in a fresh process with a timeout and a memory guard."""
    cmd = [sys.executable, __file__, "--worker", contender, size, mode]
    cmd += ["--repeats", str(repeats)]
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(
            cmd, cwd=CRATE, stdout=out, stderr=err, start_new_session=True
        )
        start, reason = time.monotonic(), None
        while proc.poll() is None:
            time.sleep(0.5)
            if time.monotonic() - start > WORKER_TIMEOUT_S:
                reason = f"timeout after {WORKER_TIMEOUT_S} s"
            elif (rss := _rss_of(proc.pid)) is not None and rss > RSS_CAP_BYTES:
                reason = f"killed: worker resident memory {rss / 2**30:.1f} GiB > 8 GiB"
            elif _pressure_level() == CRITICAL_PRESSURE:
                reason = "killed: system memory pressure reached critical"
            if reason is not None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return _result(contender, size, mode, skipped=reason)
        out.seek(0)
        err.seek(0)
        lines = out.read().strip().splitlines()
        if proc.returncode != 0 or not lines:
            tail = (err.read().strip().splitlines() or ["no stderr"])[-1]
            return _result(
                contender,
                size,
                mode,
                skipped=f"worker failed (exit {proc.returncode}): {tail}",
            )
        return json.loads(lines[-1])


def _command(*cmd: str) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=True, cwd=REPO
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable ({exc})"


def _machine() -> list[str]:
    def sysctl(key: str) -> str:
        return _command("sysctl", "-n", key)

    memory = sysctl("hw.memsize")
    memory = f"{int(memory) / 2**30:.0f} GiB" if memory.isdigit() else memory
    cores = (
        f"{sysctl('hw.ncpu')} cores ({sysctl('hw.perflevel0.physicalcpu')} "
        f"performance, {sysctl('hw.perflevel1.physicalcpu')} efficiency)"
    )
    status = _command("git", "status", "--short")
    dirty = "; working tree has uncommitted or untracked changes" if status else ""
    return [
        f"- Start: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"- Machine: {sysctl('machdep.cpu.brand_string')}, {cores}, {memory} memory",
        f"- OS: macOS {_command('sw_vers', '-productVersion')} ({platform.platform()})",
        f"- Python {platform.python_version()}, torch {torch.__version__} "
        f"({torch.get_num_threads()} intra-op threads), numpy {np.__version__}; "
        f"mps available: {torch.backends.mps.is_available()}",
        f"- Commit: `{_command('git', 'rev-parse', '--short', 'HEAD')}`{dirty}",
        f"- Load average (1, 5, 15 min) at the start: {sysctl('vm.loadavg')}",
        "- Other programs may have been running on this machine during the run.",
    ]


def _seconds(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 1e-3:
        return f"{value * 1e6:.1f} us"
    if value < 1.0:
        return f"{value * 1e3:.2f} ms"
    return f"{value:.2f} s"


def _bytes(value: int | None) -> str:
    if value is None:
        return "-"
    return f"{value / 2**20:.1f} MiB"


def _cell(row: dict | None, field: str) -> str:
    if row is None:
        return "n/a"
    if row["skipped"]:
        return "skipped"
    if field == "time":
        text = _seconds(row["seconds_median"])
        return f"~{text} (extrapolated)" if row["extrapolated"] else text
    kind = {"rss": "rss", "mps_driver": "mps driver"}[row["memory_kind"]]
    text = f"{_bytes(row['peak_bytes'])} ({kind})"
    if row["memory_kind"] == "mps_driver" and row["baseline_bytes"] is not None:
        total = _bytes(row["baseline_bytes"] + row["peak_bytes"])
        text = f"{_bytes(row['peak_bytes'])} growth ({total} total) ({kind})"
    return f">= {text}" if row["extrapolated"] else text


def _error(rows: list[dict], field: str) -> str:
    values = [r[field] for r in rows if r and not r["skipped"] and r[field] is not None]
    return f"{max(values):.1e}" if values else "-"


def _notes(contender: str, size: str, rows: dict[str, dict], repeats: int) -> str:
    notes = []
    n_stacks, n_film, n_q = SIZES[size]
    n_points = n_stacks * n_q
    for mode, row in rows.items():
        if row["skipped"]:
            notes.append(f"{mode} skipped: {row['skipped']}")
        runs = row.get("repeats")
        if runs is not None and runs < repeats:
            notes.append(
                f"{mode}: time from {runs} run (warm-up took > {SLOW_WARMUP_S:.0f} s)"
            )
        if row["extrapolated"]:
            n_dirs = 6 * (n_film + 2) + 1
            notes.append(
                f"{mode}: {SUBSET_DIRECTIONS} of {n_dirs} directions run, time "
                f"scaled by {n_dirs}/{SUBSET_DIRECTIONS}, memory as measured "
                "(lower bound)"
            )
        if row["memory_kind"] == "mps_driver" and row["baseline_bytes"] is not None:
            notes.append(
                f"{mode}: driver memory {_bytes(row['baseline_bytes'])} after setup, "
                f"{_bytes(row['baseline_bytes'] + row['peak_bytes'])} after the runs"
            )
    if contender == "native-cpu-f64-4x4":
        notes.append("also computes transmission")
        errors = [r["max_rel_err_value"] for r in rows.values()]
        if any(e is not None and e > 1 for e in errors):
            notes.append(
                "values clipped to R = 1 where the 4x4 transfer product loses "
                "precision in this deep stack (refloxide 0.2.1 gives the same)"
            )
    if contender == "native-cpu-f64-recursion-serial":
        notes.append("one thread; is the value reference")
    if contender == "native-cpu-f64-recursion-rayon":
        notes.append(
            "Rust harness, own seeded values in the same ranges; no agreement figure"
        )
    if contender == "native-cpu-f64-jvp":
        reference = "is the gradient reference; " if size in FULL_JVP_SIZES else ""
        notes.append(
            f"forward mode; {reference}value agreement from one extra untimed "
            "one-direction call"
        )
    if contender == "native-cpu-f64-vjp":
        notes.append("reverse pass")
        if size not in FULL_JVP_SIZES:
            notes.append("is the gradient reference")
    if contender == "wgpu-f32":
        notes.append("gradient by forward mode; device memory not visible, rss only")
    if contender == "wgpu-f32-vjp":
        notes.append("reverse pass; device memory not visible, rss only")
    if contender.startswith("torch-") and _torch_contender(contender)[3] == "auto":
        cpu = contender.startswith("torch-cpu")
        notes.append("fused Rust kernels" if cpu else "Metal kernels")
    if contender.endswith("-ops"):
        notes.append("torch-op kernel, called directly")
    if "chunk65536" in contender:
        if contender.startswith("torch-cpu"):
            notes.append("chunk_points has no effect on the CPU kernels")
        elif n_points <= CHUNK_POINTS:
            notes.append(f"{n_points} points <= chunk cap, so one dispatch")
    if "taped" in contender:
        notes.append("torch-op kernel; whole layer loop on torch's tape")
    return "; ".join(notes)


METHOD = """\
## Method

- Problems: `bench/reference.py::seeded_problem(n_stacks, n_film, n_q, seed=0)`
  with the sizes in the section titles (`n_q` is 200, and 1,000 at `10k`).
  Weights for the gradient workload are
  `np.random.default_rng(5).uniform(0.5, 1.5, (n_points, 2))`.
- Modes: `forward` is values only. `grad` is values plus the gradient of
  `sum(weights * R)` with respect to `q`, thickness, sigma, `t_xx` and `t_zz`.
- Kernels behind the contenders:
  - `torch-cpu-*` and `torch-mps-f32` (with or without `chunk65536`) call the
    public `uniaxial_reflectance`: a forward under `torch.no_grad()`, or a
    forward with grad tracking and `.backward()`. On CPU tensors that runs the
    fused Rust kernels (value, and a reverse pass that recomputes the first
    sweep); on `mps` it runs the Metal kernels.
  - `*-ops` call the torch-op kernel directly through the private
    `refloxide_torch._rust.forward(..., kernel="ops")`, and for `grad` that
    forward followed by `_rust.vjp(..., weights, None, kernel="ops")` (the two
    calls the autograd node makes, without the autograd node itself).
  - `*-taped` record the torch-op forward (`_rust.forward(..., kernel="ops")`)
    on torch's tape and call `.backward()`. They are skipped when
    `n_points * n_film * 30 * bytes_per_complex` (8 B for complex64, 16 B for
    complex128) exceeds 4 GB (4e9 B).
  - `native-cpu-f64-vjp` and `wgpu-f32-vjp` call
    `refloxide.rust.uniaxial_reflectivity_points_vjp` once (`device="cpu"`,
    f64, or `device="gpu"`, f32 on the device), which returns the values and
    the gradient.
  - The forward-mode contenders (`native-cpu-f64-jvp`, `wgpu-f32` in `grad`)
    use `bench/reference.py::native_gradient` with `6 N + 1` directions
    (`N = n_film + 2`); the time includes building the tangents and
    contracting the Jacobian in NumPy.
- Forward mode is subset when `directions * n_points > 2e8` or
  `directions * n_stacks * N > 1e6` (the tangent inputs): the first 8
  directions of `native_gradient`'s list are run (row 0's six kinds, then row
  1's thickness and sigma), the time is scaled by `(6 N + 1) / 8` and marked
  `~ ... (extrapolated)`, and the memory is reported as measured and marked
  `>=` (a lower bound). The scaling multiplies the whole measured time,
  including its fixed parts (the value pass, the NumPy tangent construction
  and the Jacobian contraction), so it overstates those parts. Extrapolated
  rows carry no gradient agreement.
- Each cell runs in a fresh process, one process at a time, with a
  {timeout} s timeout. The driver also kills a worker whose resident memory
  passes 8 GiB or when the system memory pressure level reaches critical, and
  records the cell as skipped with that reason.
- Timing: one warm-up run (which also pays one-off costs such as `mps` shader
  compilation and wgpu device creation), then the median of {repeats} runs of
  `time.perf_counter`; `torch.mps.synchronize()` runs before the clock stops on
  `mps`. When the warm-up takes longer than {slow:.0f} s, one run is timed
  instead, and the row's notes say so.
- Timed region: torch rows start with the inputs already on their device and
  leave the results there (the copy to the host for the agreement check is
  untimed). The wgpu rows go through the NumPy entry points, so every timed
  call includes packing the inputs, the host-to-device upload and the
  readback. The Python-driven native CPU rows include the PyO3 conversion of
  NumPy inputs and outputs (and, for the 4x4 row, building the result arrays
  with transmission); the Rust harness row times only the kernel call on
  prepared buffers. The gap between the serial and rayon recursion rows
  therefore mixes thread scaling with that conversion overhead.
- Memory, `rss`: `resource.getrusage(RUSAGE_SELF).ru_maxrss` after the runs
  minus its value after imports and input creation, read before the warm-up
  (macOS reports bytes; on Linux the value is read as KiB). It is the growth
  of the process high-water mark, so it misses reuse of memory freed during
  setup and includes allocator caches. The Rust harness takes the same two
  readings itself through `libc::getrusage`.
- Memory, `mps driver`: `torch.mps.driver_allocated_memory()` after the
  synchronised runs minus its value after input creation, read before the
  warm-up, without `empty_cache`. Process CPU memory is not reported for
  these rows. The cell shows that difference as growth together with the
  absolute driver figure after the runs, `X growth (Y total)`, and each row's
  notes give both absolute figures. The
  allocator reserves Metal heaps in blocks: 8 MiB for allocations up to 1 MiB,
  32 MiB for medium ones, and 1 GiB once an allocation between 8 and 16 MiB
  or larger appears (measured on this machine). At `large` the 28 MiB `tensor`
  input alone opens a 1 GiB heap during input creation, so work that fits in
  that heap's free space does not show in the difference: the figure is heap
  growth, not live bytes. wgpu device memory is not visible, so its rows
  report `rss` only.
- Value agreement: the largest elementwise relative difference
  `|R - R_ref| / |R_ref|` against `native_reflectance` (native recursion, f64),
  at every size; where a contender ran both modes, the larger of the two.
- Gradient agreement: `max |g - g_ref| / max |g_ref|` per input (`q`, `layers`,
  `tensor`), the largest of the three. The reference is `native_gradient`
  (native CPU forward mode, every direction) at `small` and `medium`, and the
  native CPU reverse pass (`native-cpu-f64-vjp`'s call, untimed) at `large`
  and `10k`, where full forward mode is too costly.
- The rayon recursion row comes from `bench/native_recursion`, a Rust harness on
  `refloxide_tmm::kernel::solve_flat_recursive::<f64>`, with its own seeded
  values in the same ranges; it carries no agreement figure.
- Threads: the native rayon contenders, the harness and the fused CPU kernels
  of `refloxide-torch` use rayon's default pool (one thread per logical core);
  the torch-op kernel on CPU uses torch's default intra-op thread count, given
  above. The serial recursion row runs with `parallel=False`. Nothing was
  pinned or tuned.
- `n/a`: the contender has no such mode. `-`: no figure for this cell.
"""

HEADER = (
    "| Contender | Forward time | Gradient time | Forward peak memory "
    "| Gradient peak memory | Value agreement | Gradient agreement | Notes |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- |"
)


def write_report(
    results: list[dict],
    sizes: list[str],
    repeats: int,
    out: Path,
    header: list[str] | None = None,
):
    """Machine description, method, then one table per size; no verdict."""
    index = {(r["contender"], r["size"], r["mode"]): r for r in results}
    lines = ["# refloxide-torch evaluation", "", *(header or _machine()), ""]
    lines.append(
        METHOD.format(timeout=WORKER_TIMEOUT_S, repeats=repeats, slow=SLOW_WARMUP_S)
    )
    for size in sizes:
        n_stacks, n_film, n_q = SIZES[size]
        lines += [
            f"## {size}: {n_stacks} stacks, {n_film} film slabs, "
            f"{n_stacks * n_q:,} points",
            "",
            HEADER,
        ]
        for contender in CONTENDERS:
            rows = {
                m: index[(contender, size, m)]
                for m in MODES
                if (contender, size, m) in index
            }
            fwd, grd = rows.get("forward"), rows.get("grad")
            lines.append(
                f"| {contender} | {_cell(fwd, 'time')} | {_cell(grd, 'time')} "
                f"| {_cell(fwd, 'memory')} | {_cell(grd, 'memory')} "
                f"| {_error([fwd, grd], 'max_rel_err_value')} "
                f"| {_error([grd], 'max_rel_err_grad')} "
                f"| {_notes(contender, size, rows, repeats)} |"
            )
        lines.append("")
    lines += ["## Raw worker output", "", "```"]
    lines += [json.dumps(r) for r in results]
    lines += ["```", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))


def driver(sizes: list[str], repeats: int, out: Path) -> None:
    """Build the Rust harness, run every cell one at a time, write the report."""
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(HARNESS_MANIFEST)],
        check=True,
    )
    header, results = _machine(), []
    for size in sizes:
        for contender, modes in CONTENDERS.items():
            for mode in modes:
                start = time.monotonic()
                row = run_cell(contender, size, mode, repeats)
                print(
                    f"[{time.monotonic() - start:7.1f} s] {json.dumps(row)}",
                    flush=True,
                )
                results.append(row)
    write_report(results, sizes, repeats, out, header)
    print(f"wrote {out}")


def render_from_raw(report: Path, out: Path) -> None:
    """Re-render a report from the header and raw worker lines of an earlier one."""
    text = report.read_text().splitlines()
    header = []
    for line in text[2:]:
        if not line.startswith("- "):
            break
        header.append(line)
    header.append(
        f"- Re-rendered on {datetime.datetime.now().isoformat(timespec='seconds')} "
        "from the stored worker output of the run above; nothing was re-measured."
    )
    start = text.index("## Raw worker output") + 3
    results = [json.loads(line) for line in text[start : text.index("```", start)]]
    sizes = list(dict.fromkeys(r["size"] for r in results))
    match = re.search(r"the median of (\d+) runs", " ".join(text))
    if match is None:
        raise ValueError(f"{report} does not state its repeat count")
    write_report(results, sizes, int(match.group(1)), out, header)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default=",".join(SIZES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--worker", nargs=3, metavar=("CONTENDER", "SIZE", "MODE"), default=None
    )
    parser.add_argument(
        "--from-raw",
        type=Path,
        default=None,
        metavar="REPORT",
        help="re-render --out from the raw worker output of an earlier report",
    )
    args = parser.parse_args()
    if args.from_raw is not None:
        render_from_raw(args.from_raw, args.out)
        return
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.worker is not None:
        contender, size, mode = args.worker
        if size not in SIZES:
            parser.error(f"unknown size {size!r}")
        print(json.dumps(worker(contender, size, mode, args.repeats)))
        return
    sizes = args.sizes.split(",")
    unknown = [s for s in sizes if s not in SIZES]
    if unknown:
        parser.error(f"unknown sizes {unknown}")
    driver(sizes, args.repeats, args.out)


if __name__ == "__main__":
    main()
