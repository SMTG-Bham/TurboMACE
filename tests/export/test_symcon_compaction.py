"""Structural and end-to-end checks of symmetric contraction compaction."""

import numpy as np
import pytest

from turbomace.export._symcon import compact_symcon


@pytest.mark.parametrize("drop_mono,drop_weight", [(True, True), (True, False), (False, True), (False, False)])
def test_compact_preserves_ordered_lookups(drop_mono, drop_weight):
    # Two levels of parents without coefficients. The middle root has a
    # dead subtree. Keep repeated entries and a referenced zero weight.
    mono = np.array([[0, -1, -1], [1, -1, -1], [2, -1, -1],
                     [1, 2, -1], [2, 2, -1], [2, 2, 2]], np.int32)
    weights = np.arange(24, dtype=np.float64).reshape(2, 4, 3)
    weights[:, 3] = -0.0
    terms = [[1, 0, 3], [0, 5, 1], [0, 5, 1], [2, 5, 3]]
    if not drop_mono:
        terms.append([0, 3, 1])
    if not drop_weight:
        terms.extend([[1, 0, 0], [1, 0, 2]])
    index = np.array(terms, np.int32)
    for array in (mono, index, weights):
        array.setflags(write=False)

    m, idx, w, ms, ks = compact_symcon(mono, index, weights)
    assert ms.tolist() == ([0, 2, 4, 5] if drop_mono else list(range(6)))
    assert ks.tolist() == ([1, 3] if drop_weight else list(range(4)))
    assert idx.dtype == np.int32
    np.testing.assert_array_equal(idx[:, 0], index[:, 0])
    np.testing.assert_array_equal(ms[idx[:, 1]], index[:, 1])
    np.testing.assert_array_equal(ks[idx[:, 2]], index[:, 2])
    assert m.tobytes() == mono[ms].tobytes()
    assert w.tobytes() == weights[:, ks, :].tobytes()
    again = compact_symcon(m, idx, w)
    assert again[0] is m and again[1] is idx and again[2] is w


def test_export_compact_roundtrip(monkeypatch, tmp_path):
    from support.helpers import sample_structures
    from support.model_cases import variant_model
    from turbomace import Program, load
    from turbomace.export import mace_export

    model = variant_model("residual")
    with monkeypatch.context() as patch:
        patch.setattr(mace_export, "compact_symcon", lambda m, i, w: (m, i, w, None, None))
        baseline = mace_export.export_model(model)
    path = tmp_path / "compact.tmace"
    mace_export.export_model(model).save(str(path))
    compact = Program.load(str(path))
    assert sum(t.nbytes for t in compact.tensors.values()) < sum(t.nbytes for t in baseline.tensors.values())
    for op in compact.ops:
        if op.op != "symcon":
            continue
        for b, block in enumerate(op.attrs["blocks"]):
            m, idx, w = (compact.tensors[op.params[f"{key}{b}"]] for key in ("mono", "uidx", "w"))
            assert len(m) == block["n_mono"]
            assert set(idx[:, 2]) == set(range(w.shape[1]))
            assert compact_symcon(m, idx, w)[0] is m
            key = op.params[f"uval{b}"]
            assert compact.tensors[key].tobytes() == baseline.tensors[key].tobytes()

    structures = sample_structures()[:2]
    for precision in ("fp64", "fp32"):
        old, new = (load(p, precision=precision, radial="exact").compute(structures)
                    for p in (baseline, compact))
        for key in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(new[key], old[key])
