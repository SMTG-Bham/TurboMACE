"""Member outputs, eligibility and stopping decisions for affine readouts."""
from unittest.mock import patch

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace import Committee, Program, load
from turbomace._committee_affine import certified_basis
from turbomace.export.mace_export import export_model
from turbomace.md import MD, NVE


@pytest.fixture(scope="module")
def models():
    p = export_model(make_model(seed=792))
    energy = next(op for op in p.ops if op.op == "energy")
    readout = next(op for op in p.ops if op.op == "linear" and op.output in energy.inputs)
    key = readout.params["w0"]
    members = []
    for param in (0.125, 0.235687, -3.125, 12.5, 0.6875):
        w = p.tensors[key].copy()
        w.flat[0] = param
        members.append(load(Program(dict(p.meta), p.ops, {**p.tensors, key: w})))
    return members


def test_exact_rank_and_conditioning():
    rng = np.random.default_rng(792)
    assert certified_basis(rng.normal(size=(6, 6))) is None
    rows = [[0., 0.], [1., 1.], [2., 2.], [3., 3.]]
    assert len(certified_basis(rows)[0]) == 2
    rows[1][0] = np.nextafter(1., 2.)
    assert certified_basis(rows) is None
    assert certified_basis([[0, 0], [1, 1], [2, 2 + 1e-9], [3, 3 + 1e-9]]) is None
    assert certified_basis([[0.], [np.nan]]) is None


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [3, 1, 4, 2, 0]])
def test_all_member_outputs_and_call_count(models, order):
    members = [models[i] for i in order]
    compressed = Committee(members, affine=True)
    assert len(compressed._basis[0]) == 2
    atoms = sample_structures()
    reference = Committee(members).compute(atoms, node_energy=True)
    skipped = next(m for i, m in enumerate(members) if i not in compressed._basis[0])
    with patch.object(skipped, "_compute_built", side_effect=AssertionError("unexpected evaluation")):
        result = compressed.compute(atoms, node_energy=True)
    assert result.keys() == reference.keys()
    for key in reference:
        np.testing.assert_allclose(result[key], reference[key], rtol=1e-11, atol=1e-11)


def test_md_force_variance_and_threshold_decisions(models):
    atoms = sample_structures()[0]
    atoms.rattle(0.05, seed=792)

    def run(affine, threshold=None):
        comm = Committee(models, affine=affine, max_force_dev=threshold)
        return MD(comm, ensemble=NVE(), timestep=0.2, seed=792, log_interval=1).run(
            [atoms.copy()], steps=4, temperature=200)[0]

    reference, compressed = run(False), run(True)
    assert not reference.failed and not compressed.failed
    for key in ("force_dev", "energy"):
        np.testing.assert_allclose(compressed.log[key], reference.log[key], atol=1e-10, rtol=0)
    peak = reference.log["force_dev"].max()
    for threshold in (np.nextafter(peak, 0.), peak, np.nextafter(peak, np.inf)):
        a, b = run(False, threshold), run(True, threshold)
        assert (a.failed, a.steps) == (b.failed, b.steps)
        np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)


def test_duplicate_members_and_nonlinear_mismatch(models):
    atoms = sample_structures()[0]
    same = Committee([models[0]] * 3, affine=True)
    assert len(same._basis[0]) == 1
    assert not same.compute(atoms)["force_dev"].any()
    different = load(export_model(make_model(seed=129)))
    assert Committee([*models, different], affine=True)._basis is None


def test_extreme_common_energy_offset_falls_back(models):
    from copy import deepcopy

    members = []
    for model in models:
        p = Program(dict(model.program.meta), deepcopy(model.program.ops), dict(model.program.tensors))
        end = next(op for op in p.ops if op.op == "energy")
        end.attrs["shift"] = 1e14
        members.append(load(p))
    fast = Committee(members, affine=True)
    atoms = sample_structures()[0]
    expected = Committee(members).compute(atoms, node_energy=True)
    skipped = next(m for i, m in enumerate(members) if i not in fast._basis[0])
    with patch.object(skipped, "_compute_built", wraps=skipped._compute_built) as call:
        result = fast.compute(atoms, node_energy=True)
        assert call.call_count == 1
    for k in expected:
        np.testing.assert_array_equal(result[k], expected[k])


def test_fp32_member_errors(models):
    members = [load(m.program, precision="fp32") for m in models]
    # The second member's non-dyadic weight rounds off the common line in the
    # joint export/engine coordinates. Its nearly dependent direction is rejected.
    assert Committee(members, affine=True)._basis is None
    members = [members[i] for i in (0, 2, 3, 4)]
    fast = Committee(members, affine=True)
    assert len(fast._basis[0]) == 2
    for at in sample_structures():
        direct = Committee(members).compute(at, forces=True, stress=True, node_energy=True)
        actual = fast.compute(at, forces=True, stress=True, node_energy=True)
        for k in direct:
            np.testing.assert_allclose(actual[k], direct[k], atol=2e-5, rtol=2e-5, err_msg=k)
