"""Direct spherical-harmonic rows must match the general angular sum exactly."""

import copy

import numpy as np
import pytest

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("case", ["identity", "coefficient", "permutation", "repeated"])
def test_direct_harmonic_gradient(case, precision):
    program = variant_export("density")
    conv = [op for op in program.ops if op.op == "conv"][1]
    # The scalar sender contributes one unit-weight term for each l=3 component.
    i = next(i for i, t in enumerate(conv.attrs["instructions"])
             if t["in_block"] == 0 and t["sh_l"] == 3)
    idx, val = conv.params[f"cg_idx{i}"], conv.params[f"cg_val{i}"]
    rows, weights = program.tensors[idx], program.tensors[val]
    np.testing.assert_array_equal(rows[:, 2], np.arange(7))
    assert np.all(weights == 1)
    if case == "coefficient":
        weights[3] = 0.75
    elif case == "permutation":
        rows[[0, 1], 2] = [1, 0]
    elif case == "repeated":
        program.tensors[idx] = np.vstack((rows, rows[0]))
        program.tensors[val] = np.append(weights, 0.25)

    # An extra zero term on an existing pair forces the general path
    # without changing the finite sums or their channel reduction order.
    reference = copy.deepcopy(program)
    reference.tensors[idx] = np.vstack((program.tensors[idx], rows[0]))
    reference.tensors[val] = np.append(program.tensors[val], 0.0)
    atoms = sample_structures()[0]
    got, ref = (load(p, precision=precision, radial="exact").compute(atoms)
                for p in (program, reference))
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(got[key], ref[key])
