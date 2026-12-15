"""The #807 large-system experiment must preserve every radial reader."""

from copy import deepcopy

import numpy as np
import pytest

from bench.spline_shells import hermite_error
from bench.split_radial import split_program
from turbomace.program import Program


def example():
    p = Program({}, [], {})
    groups = [{"col": i, "ncol": n} for i, n in [(0, 512), (512, 1), (513, 1280), (1793, 1)]]
    params = {f"g{i}_w0": p.add_tensor("w", np.array([i])) for i in range(4)}
    p.add_op("radial", ["r"], "R", {"n_out": 1794, "groups": groups, "transform": {"type": "agnesi"}}, params)
    for j, (start, end) in enumerate([(0, 512), (513, 1793)]):
        ins = [{"w_off": i} for i in reversed(range(start, end, 128))]
        p.add_op("conv", ["x", "Y", "R"], f"conv{j}", {"irreps_in": [[128, 0, 1]], "instructions": ins})
        p.add_op("edge_sum", ["R"], f"rho{j}", {"col": end})
    return p


def test_split_roundtrip(tmp_path):
    p = example()
    original = deepcopy(p.ops)
    split = split_program(p)
    assert p.ops == original
    file = str(tmp_path / "split.tmace")
    split.save(file)
    loaded = Program.load(file)
    left, right, c0, rho0, c1, rho1 = loaded.ops
    assert [left.attrs["n_out"], right.attrs["n_out"]] == [514, 1280]
    assert c0.inputs[2] == rho0.inputs[0] == rho1.inputs[0] == left.output
    assert c1.inputs[2] == right.output
    assert [rho0.attrs["col"], rho1.attrs["col"]] == [512, 513]
    assert [i["w_off"] for i in c1.attrs["instructions"]] == list(reversed(range(0, 1280, 128)))
    for op, expected in [(left, [0, 1, 3]), (right, [2])]:
        assert [loaded.tensors[op.params[f"g{i}_w0"]].item() for i in range(len(expected))] == expected


@pytest.mark.parametrize("invalid", ["reader", "collision", "width", "slice", "missing", "density", "second_split"])
def test_reject_unrecognised_layout(invalid):
    p = example()
    if invalid == "reader":
        p.add_op("copy", ["R"], "other")
    elif invalid == "collision":
        p.add_op("copy", ["x"], "R_last_conv")
    elif invalid == "width":
        p.ops[1].attrs["irreps_in"][0][0] = 64
    elif invalid == "slice":
        p.ops[3].attrs["instructions"][0]["w_off"] -= 1
    elif invalid == "density":
        p.ops[1] = deepcopy(p.ops[2])
        p.ops[1].attrs["col"] = 0
    elif invalid == "missing":
        p.ops.pop()
    else:
        p = split_program(p)
    with pytest.raises(ValueError):
        split_program(p)


# ----------------------------------------------------------------------------------------------------
# Numerical checks for the #807 spline search diagnostic.
# (was test_spline_shells.py)

@pytest.mark.parametrize("mapped", [False, True])
def test_cubic_in_interpolation_coordinate(mapped):
    r = np.array([[1.0, 2.0, 1.25, 1.5, 1.75], [2.0, 3.0, 2.25, 2.5, 2.75]])
    x, dx = (1 / r, -1 / r**2) if mapped else (r, np.ones_like(r))
    y = np.stack((x**3, 1 + x), axis=-1)
    dy = np.stack((3 * x**2 * dx, dx), axis=-1)
    scale = np.array([2.0, 4.0])
    valid = r >= 1.5

    np.testing.assert_allclose(hermite_error(x, dx, y, dy, scale, valid), 0, atol=1e-14)
    y[0, 2, 1] += 10  # below the lower bound
    y[1, 3, 0] += 2
    dy[1, 4, 1] -= 4
    np.testing.assert_allclose(hermite_error(x, dx, y, dy, scale, valid), [1, 0.1], atol=1e-14)
