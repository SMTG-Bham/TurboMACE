"""Moment products can share a prefix without changing the trained polynomial."""

from copy import deepcopy

import numpy as np
import pytest

from turbomace.export import factor_symcon
from turbomace.export._moments import _factor_blocks


def test_factor_shared_pair():
    # abc and bbc can both reuse bc from the second output block.
    mono = np.array([[0, -1, -1], [1, -1, -1], [0, 1, -1], [1, 1, -1],
                     [0, 1, 2], [1, 1, 2]], np.int32)
    idx = np.array([[0, 4, 1], [1, 4, 2], [1, 5, 1]], np.int32)
    bc = np.array([[1, -1, -1], [1, 2, -1]], np.int32)
    other = np.array([[0, 1, 0]], np.int32)
    for array in (mono, idx, bc, other):
        array.setflags(write=False)
    result = _factor_blocks([(mono, idx), (bc, other)])
    a, b = result[0]
    np.testing.assert_array_equal(a, [[1, -1, -1], [1, 2, -1], [1, 2, 0], [1, 2, 1]])
    np.testing.assert_array_equal(b, [[0, 2, 1], [1, 2, 2], [1, 3, 1]])
    assert a.dtype == mono.dtype and b.dtype == idx.dtype
    assert _factor_blocks(result) is None
    assert _factor_blocks([(bc, other)]) is None
    assert _factor_blocks([(np.pad(mono, ((0, 0), (0, 1)), constant_values=-1), idx)]) is None
    # With no required quadratic, greedy selection also finds bc.
    np.testing.assert_array_equal(_factor_blocks([(mono, idx)])[0][0], a)


def test_shared_tables_unchanged():
    from turbomace import Program

    p = Program({}, [], {})
    for name in ("a", "b"):
        p.add_op("symcon", ["x"], name, {"blocks": [{}]}, {"mono0": "m", "uidx0": "u"})
    p.tensors.update(m=np.array([[0, -1], [0, 0]], np.int32), u=np.array([[0, 1, 0]], np.int32))
    assert factor_symcon(p).tensors["m"] is p.tensors["m"]


@pytest.mark.parametrize("merge", [False, True])
def test_moment_export(merge, tmp_path):
    import torch
    from support.helpers import sample_structures
    from support.model_cases import variant_model
    from turbomace import Program, load
    from turbomace.export.cli import main

    source, base, output = (tmp_path / name for name in ("input.model", "base.tmace", "factored.tmace"))
    torch.save(variant_model("residual"), source)
    flags = ["--merge-symcon", "fp64"] if merge else []
    main([str(source), "-o", str(base), *flags])
    main([str(source), "-o", str(output), *flags, "--factor-symcon"])
    before, after = [Program.load(str(path)) for path in (base, output)]
    original = deepcopy(before)
    expected = factor_symcon(before)
    assert before.ops == original.ops and after.ops == expected.ops
    assert after.ops != before.ops
    again = factor_symcon(after)
    assert after.ops == again.ops
    for k, array in before.tensors.items():
        assert array.tobytes() == original.tensors[k].tobytes()
        assert after.tensors[k].tobytes() == expected.tensors[k].tobytes() == again.tensors[k].tobytes()
    for op in after.ops:
        if op.op != "symcon":
            continue
        for b, block in enumerate(op.attrs["blocks"]):
            m, u, v, w = [op.params[f"{role}{b}"] for role in ("mono", "uidx", "uval", "w")]
            assert after.tensors[v].tobytes() == before.tensors[v].tobytes()
            assert after.tensors[w].tobytes() == before.tensors[w].tobytes()
            assert len(after.tensors[m]) == block["n_mono"]
            i, j = before.tensors[u], after.tensors[u]
            np.testing.assert_array_equal(i[:, [0, 2]], j[:, [0, 2]])
            np.testing.assert_array_equal(np.sort(before.tensors[m][i[:, 1]], axis=1),
                                          np.sort(after.tensors[m][j[:, 1]], axis=1))

    atoms = sample_structures()[:2]
    for precision, tol in (("fp64", 1e-10), ("fp32", 2e-5)):
        a, b = [load(p, radial="exact", precision=precision).compute(atoms) for p in (before, after)]
        for k in ("energy", "forces", "stress"):
            np.testing.assert_allclose(a[k], b[k], atol=tol, rtol=tol)
