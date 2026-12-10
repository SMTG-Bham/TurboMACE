"""Tolerances shared by the parity tests."""

import sys

import numpy as np

# The fp32 contract: an fp32 engine against the fp64 mace-torch (or reference executor) oracle, energy per atom (eV),
# forces (eV/A) and stress (eV/A^3), as model_cases.check and polar_cases.check apply them (scaled by the reference
# magnitudes above 1). bench.suite's accuracy gate keeps its own copy: it is part of the report schema.
FP32_CONTRACT = (2e-5, 2e-4, 2e-5)

# Batch independence. On Linux a structure gets the same bits whatever else is in its batch. On macOS it gets
# them to rounding only: Accelerate, the BLAS of TurboMACE's macOS builds and of PyTorch's macOS wheels, rounds a row
# of a matrix product differently with the number of rows in the call (an M1 Max: a 16x16 float64 product differed
# from the same rows of a larger call in 15 of 30 sub-batches, OpenBLAS in none), and clang on arm64 contracts to
# FMA. The tests of batch independence then compare to these tolerances: (rtol, atol) per engine precision.
BATCH_BITS = sys.platform != "darwin"
BATCH_ROUNDING = {"fp64": (1e-12, 1e-12), "fp32": (1e-5, 1e-6)}


def assert_batch_equal(actual, desired, precision="fp64", err_msg="", bits=None):
    """``actual`` (a structure's results from one batch) equals ``desired`` (from another) bit for bit where the
    results do not depend on the batch (:data:`BATCH_BITS`, or ``bits`` given directly), else to
    :data:`BATCH_ROUNDING` of ``precision``, or ``(rtol, atol)`` given directly. Structured arrays (logs) are compared
    field by field."""
    actual, desired = np.asarray(actual), np.asarray(desired)
    if BATCH_BITS if bits is None else bits:
        np.testing.assert_array_equal(actual, desired, err_msg=err_msg)
        return
    rtol, atol = BATCH_ROUNDING[precision] if isinstance(precision, str) else precision
    if actual.dtype.names:
        assert actual.dtype == desired.dtype and actual.shape == desired.shape, err_msg
        for name in actual.dtype.names:
            np.testing.assert_allclose(actual[name], desired[name], rtol=rtol, atol=atol, err_msg=f"{err_msg} {name}")
    else:
        np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol, err_msg=err_msg)
