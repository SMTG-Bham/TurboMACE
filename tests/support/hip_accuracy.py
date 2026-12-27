"""Record the existing HIP versus CPU fp64 checks on a shared graph in pytest's JUnit output."""

import json
import math

import numpy as np

LIMIT = 1e-9


def compare_fp64(actual, reference, *, radial, variant, head, tables, record):
    """Keep the worst component per observable, including on a failed comparison."""
    errors = {}
    for key in ("energy", "forces", "stress"):
        gpu, cpu = actual[key], reference[key]
        assert gpu.shape == cpu.shape and cpu.size, (key, gpu.shape, cpu.shape)
        assert np.isfinite(cpu).all() and np.isfinite(gpu).all(), f"non-finite {key} in HIP/CPU comparison"
        diff = np.abs(gpu - cpu)
        index = tuple(map(int, np.unravel_index(diff.argmax(), diff.shape)))
        scale = max(1.0, float(np.abs(cpu).max()))
        absolute = float(diff[index])
        assert math.isfinite(absolute), f"non-finite {key} error"
        errors[key] = dict(index=index, cpu=float(cpu[index]), hip=float(gpu[index]),
                           absolute=absolute, scale=scale, scaled=absolute / scale)
    row = dict(variant=variant, head=head, radial_bytes=tables, errors=errors, limit=LIMIT)
    record("turbomace.hip.fp64." + radial, json.dumps(row, allow_nan=False))
    for key, item in errors.items():
        if item["scaled"] > LIMIT:
            raise AssertionError(f"{key}{item['index']} relative error {item['scaled']}, "
                                 f"HIP {item['hip']}, CPU {item['cpu']}, radial modes and bytes {tables}")
