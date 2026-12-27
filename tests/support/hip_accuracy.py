"""Record the existing HIP versus CPU fp64 checks on a shared graph in pytest's JUnit output."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from support.tolerances import FP32_CONTRACT

LIMIT = 1e-9


def cpu_reference():
    """Describe the CPU code loaded by the pytest worker, including any ISA fallback."""
    from turbomace import _isa

    image = Path(_isa.cpu.__file__)
    return dict(isa=_isa.name, file=image.name, sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                compile_features=getattr(_isa.cpu, "cpu_compile_features", None))


def worst_component(key, gpu, cpu):
    """Signed pair at the largest absolute error. Normalize by the whole reference array."""
    assert gpu.shape == cpu.shape and cpu.size, (key, gpu.shape, cpu.shape)
    assert np.isfinite(cpu).all() and np.isfinite(gpu).all(), f"non-finite {key} in HIP/CPU comparison"
    diff = np.abs(gpu - cpu)
    index = tuple(map(int, np.unravel_index(diff.argmax(), diff.shape)))
    scale = max(1.0, float(np.abs(cpu).max()))
    absolute = float(diff[index])
    assert math.isfinite(absolute), f"non-finite {key} error"
    return dict(index=index, cpu=float(cpu[index]), hip=float(gpu[index]),
                absolute=absolute, scale=scale, scaled=absolute / scale)


def compare_fp64(actual, reference, *, radial, variant, head, tables, record):
    """Keep the worst component per observable, including on a failed comparison."""
    errors = {}
    for key in ("energy", "forces", "stress"):
        gpu, cpu = actual[key], reference[key]
        errors[key] = worst_component(key, gpu, cpu)
    row = dict(variant=variant, head=head, radial_bytes=tables, errors=errors, limit=LIMIT)
    record("turbomace.hip.fp64." + radial, json.dumps(row, allow_nan=False))
    for key, item in errors.items():
        if item["scaled"] > LIMIT:
            raise AssertionError(f"{key}{item['index']} relative error {item['scaled']}, "
                                 f"HIP {item['hip']}, CPU {item['cpu']}, radial modes and bytes {tables}")


def polar_shapes(counts, mode):
    n, b = int(np.sum(counts)), len(counts)
    shapes = dict(energy=(b,), charges=(n,), dipoles=(n, 3), dipole=(b, 3), spins=(n,),
                  spin_charge_density=(n, 2, 4))
    if mode != "graph":
        shapes["node_energy"] = (n,)
    if mode != "energy":
        shapes["forces"] = (n, 3)
    if mode == "stress":
        shapes["stress"] = (b, 3, 3)
    return shapes


def compare_polar(result, ref, counts, precision, mode, record=None):
    """Use the polar reference gates, including energy per atom and the spin difference allowance."""
    e, f, s = (1.e-10, 1.e-9, 1.e-10) if precision == "fp64" else FP32_CONTRACT
    q = 1.e-10 if precision == "fp64" else 5.e-5
    spin = q if precision == "fp64" else 4 * q
    tolerances = dict(energy=e, forces=f, stress=s, node_energy=f, spins=spin, spin_charge_density=spin)
    shapes = polar_shapes(counts, mode)
    assert result.keys() == ref.keys() == shapes.keys()
    errors = {}
    for key, shape in shapes.items():
        a, b = np.asarray(result[key]), np.asarray(ref[key])
        assert a.shape == b.shape == shape, (key, a.shape, b.shape, shape)
        if key == "energy":
            a, b = a / counts, b / counts
        errors[key] = dict(worst_component(key, a, b), limit=tolerances.get(key, q))
    if record is not None:
        record(errors)
    for key, err in errors.items():
        assert err["scaled"] <= err["limit"], (key, err)
