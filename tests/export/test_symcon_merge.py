"""Only complete equal or opposite symmetric contraction columns may merge."""

import numpy as np
import pytest

from turbomace.export import merge_symcon
from turbomace.export._symcon import merge_columns


def test_signed_groups_and_sparse_remap():
    # 0 = -2 = 3. A single differing coefficient or component rules out
    # columns 1 and 4. Column 5 has only a partial match.
    idx = np.array([[0, 0, k] for k in range(6)] +
                   [[int(k != 4), 1, k] for k in range(5)], np.int32)
    v = np.array([1., 1., -1., 1., 1., 1., 2., np.nextafter(2., 3.), -2., 2., 2.])
    w = np.arange(24., dtype=float).reshape(2, 6, 2)
    for a in (idx, v, w):
        a.setflags(write=False)
    new, values, packed, steps = merge_columns(idx, v, w, exact=True)
    assert steps == [(0, 2, True), (0, 3, False)]
    assert new.dtype == idx.dtype
    np.testing.assert_array_equal(new, [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3],
                                        [1, 1, 0], [1, 1, 1], [0, 1, 2]])
    np.testing.assert_array_equal(values, v[[0, 1, 4, 5, 6, 7, 10]])
    np.testing.assert_array_equal(packed[:, 0], w[:, 0] - w[:, 2] + w[:, 3])
    np.testing.assert_array_equal(packed[:, 1:], w[:, [1, 4, 5]])
    assert not merge_columns(new, values, packed, exact=True)[3]


@pytest.mark.parametrize("a,b,exact_ok,fp64_ok", [
    (1., 2.**-52, True, True),
    (1., 2.**-53, False, True),
    (2.**-53, 1., False, True),
    (1., -1., True, True),
    (np.finfo(float).max, np.finfo(float).max, False, False),
    (np.inf, 1., False, False),
    (np.nan, 1., False, False),
    (np.finfo(float).tiny, 1., False, False),
    (np.nextafter(0., 1.), 1., False, False),
])
def test_all_species_and_channels_must_pass(a, b, exact_ok, fp64_ok):
    idx = np.array([[0, 0, 0], [0, 0, 1]], np.int32)
    values = np.ones(2)
    weights = np.ones((2, 2, 3))
    weights[-1, :, -1] = [a, b]
    for exact, expected in ((True, exact_ok), (False, fp64_ok)):
        i, v, w, steps = merge_columns(idx, values, weights, exact=exact)
        assert bool(steps) == expected
        if not expected:
            assert i is idx and v is values and w is weights


def test_shared_parameters_and_invalid_mode():
    from turbomace.program import Program

    p = Program({}, [], {"i": np.array([[0, 0, 0], [0, 0, 1]], np.int32),
                         "v": np.ones(2), "w": np.ones((1, 2, 1))})
    for name in ("a", "b"):
        p.add_op("symcon", ["x"], name, {"blocks": [{}]}, {"uidx0": "i", "uval0": "v", "w0": "w"})
    assert merge_symcon(p).tensors["w"] is p.tensors["w"]
    with pytest.raises(ValueError, match="mode"):
        merge_symcon(p, mode="approximate")


@pytest.mark.parametrize("mode", ["exact", "fp64"])
def test_export_cli_and_cpu_parity(mode, tmp_path, capsys):
    import torch
    from support.helpers import sample_structures
    from support.model_cases import variant_model
    from turbomace import Program, load
    from turbomace.export.cli import main

    model = variant_model("residual")
    if mode == "exact":
        model.float()  # float32 inputs normally leave room for exact binary64 addition
    source = tmp_path / "model.model"
    torch.save(model, source)
    base, output = tmp_path / "base.tmace", tmp_path / "merged.tmace"
    main([str(source), "-o", str(base)])
    main([str(source), "-o", str(output), "--merge-symcon", mode])
    assert f"symcon merge ({mode}): saved " in capsys.readouterr().out
    assert output.stat().st_size < base.stat().st_size
    p = Program.load(str(base))
    before = {k: t.tobytes() for k, t in p.tensors.items()}
    merged = merge_symcon(p, mode=mode)
    assert before == {k: t.tobytes() for k, t in p.tensors.items()}
    saved = Program.load(str(output))
    for k, t in merged.tensors.items():
        np.testing.assert_array_equal(t, saved.tensors[k])
    structures = sample_structures()[:2]
    for precision, limits in (("fp64", (1e-10, 1e-9, 1e-10)), ("fp32", (2e-5, 2e-4, 2e-5))):
        a, b = [load(q, radial="exact", precision=precision).compute(structures) for q in (p, saved)]
        for key, tol in zip(("energy", "forces", "stress"), limits):
            np.testing.assert_allclose(a[key], b[key], atol=tol, rtol=tol)
