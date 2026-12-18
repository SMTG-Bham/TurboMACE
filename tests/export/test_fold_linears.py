"""Check saved CPU compositions against the native in-memory lowering."""

import copy
import json

import numpy as np
import pytest
import torch

from support.helpers import sample_structures
from support.model_cases import variant_export, variant_model
from turbomace import Program, _core, load
from turbomace.export import fold_linears
from turbomace.export.cli import main


def _calls(program, fold):
    spec = json.dumps({"meta": program.meta, "ops": [op.to_json() for op in program.ops]})
    lowered, _, ids = _core._lower_program(spec, program.tensors, False, fold)
    names = {i: name for name, i in ids.items()}
    for kind, inputs, output, ints, reals in _core._lowered_calls(lowered):
        yield (kind, [names[i] for i in inputs], names[output]), ints, reals


@pytest.mark.parametrize("name", ["density", "three_layers", "nonlinear_mixed", "att", "hidden_l2"])
def test_saved_compositions_match_native_lowering(name, tmp_path):
    p = variant_export(name)
    extra = p.add_tensor("folded_w", np.arange(3))
    before = copy.deepcopy(p)
    folded = fold_linears(p)
    assert p.ops == before.ops and p.meta == before.meta and p.tensors.keys() == before.tensors.keys()
    for key, data in p.tensors.items():
        np.testing.assert_array_equal(data, before.tensors[key])
    used = {key for op in folded.ops for key in op.params.values()}
    assert folded.tensors.keys() == used | {extra}
    assert folded.tensors[extra] is p.tensors[extra]
    path = tmp_path / "folded.tmace"
    folded.save(path)
    q = Program.load(path)
    assert fold_linears(q).ops == q.ops
    if name == "hidden_l2":  # No eligible chain or narrowing readout.
        assert q.ops == p.ops
    else:
        assert len(q.ops) < len(p.ops)
    expected = list(_calls(p, True))
    actual = list(_calls(q, False))
    assert len(actual) == len(expected)
    for (op, ints, reals), (ref, ri, rr) in zip(actual, expected):
        assert op == ref
        for values, reference in ((ints, ri), (reals, rr)):
            assert values.keys() == reference.keys()
            for key in values:
                np.testing.assert_array_equal(values[key].ravel(), reference[key].ravel())


@pytest.mark.parametrize("name, kwargs", [
    ("embedding", {}),
    ("bias_readout_multihead", {"head": "a"}),
    ("bias_readout_multihead", {"heads": "all"}),
])
def test_preserve_programs_with_host_inputs_or_multiple_heads(name, kwargs):
    p = variant_export(name, **kwargs)
    q = fold_linears(p)
    assert q is not p and q.ops == p.ops
    assert q.tensors.keys() == p.tensors.keys()
    assert all(data is p.tensors[key] for key, data in q.tensors.items())


def test_cli_precomputes_all_four_density_folds(tmp_path, monkeypatch):
    source = tmp_path / "density.model"
    torch.save(variant_model("density"), source)
    base, saved = tmp_path / "base.tmace", tmp_path / "saved.tmace"
    monkeypatch.setenv("TM_LIN_FOLD", "0")
    main([str(source), "-o", str(base)])
    main([str(source), "-o", str(saved), "--fold-linears"])
    assert len(Program.load(base).ops) - len(Program.load(saved).ops) == 4
    atoms = sample_structures()[0]
    plain = load(base, precision="fp64", radial="exact").compute(atoms)
    for precision in ("fp64", "fp32"):
        monkeypatch.setenv("TM_LIN_FOLD", "0")
        got = load(saved, precision=precision, radial="exact").compute(atoms)
        monkeypatch.setenv("TM_LIN_FOLD", "1")
        ref = load(base, precision=precision, radial="exact").compute(atoms)
        for key in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(got[key], ref[key])
            if precision == "fp64":
                np.testing.assert_allclose(got[key], plain[key], rtol=1e-11, atol=1e-11)
