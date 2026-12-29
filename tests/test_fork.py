"""Parallel CPU functions run in a child forked after the parent used them."""

from __future__ import annotations

import subprocess
import sys

import pytest

_SCRIPT = """
import multiprocessing, os
import numpy as np
from refloxide import rust

q = np.linspace(0.01, 0.2, 64)
layers = np.zeros((4, 4))
layers[1:3, 0] = 50.0
tensor = np.zeros((4, 3, 3), complex)
tensor[1:] = np.eye(3) * (1e-3 + 1e-4j)
index = np.repeat(np.arange(8), 64)
points = (np.tile(q, 8), index, np.stack([layers] * 8), np.stack([tensor] * 8))
energies = np.full(8, 500.0)

def run():
    single = rust.uniaxial_reflectivity(q, layers, tensor, 500.0)
    many = rust.uniaxial_reflectivity_points(*points, energies)
    vjp = rust.uniaxial_reflectivity_points_vjp(*points, energies, np.ones((512, 2)))
    general = rust.general_reflectivity(q, layers, tensor, 500.0)
    return np.concatenate([np.ravel(a) for a in (*single, many, vjp[0], *general)])

def child():
    os._exit(0 if np.array_equal(run(), want) else 3)

want = run()
p = multiprocessing.get_context("fork").Process(target=child)
p.start()
p.join(30)
if p.is_alive():
    p.kill()
assert p.exitcode == 0, p.exitcode
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not fork")
def test_forked_child_does_not_hang() -> None:
    subprocess.run([sys.executable, "-c", _SCRIPT], check=True, timeout=60)
