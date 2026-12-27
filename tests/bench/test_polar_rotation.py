"""Checks for the benchmark-only analytic limit of the open-boundary dipole stencils."""

import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.build import molecule

from bench import polar_rotation as study
from support.synthetic_polar import make_synthetic_polar_program


@pytest.mark.parametrize("width", [.8, 1.5, 2.5])
@pytest.mark.parametrize("components", [1, 4])
def test_kernel_derivatives_against_autograd(components, width):
    rng = np.random.default_rng(5)
    xyz = torch.tensor(rng.normal(size=(4, 3)), dtype=torch.float64)
    q = torch.tensor(rng.normal(size=(4, components)), dtype=torch.float64)
    scalar, vector = study._potential(xyz, q, width, 9.)
    for i, target in enumerate(xyz):
        target = target.clone().requires_grad_()
        keep = np.arange(len(xyz)) != i
        sources = xyz[keep].requires_grad_()
        r = (target - sources).norm(dim=1)
        kernel = 9. / (4 * math.pi) * torch.erf(r / (2 * width)) / (r + 1.e-6)
        potential = (q[keep, 0] * kernel).sum()
        if components == 4:
            derivative, = torch.autograd.grad(kernel.sum(), sources, create_graph=True)
            potential = potential + (q[keep][:, [3, 1, 2]] * derivative).sum()
        field, = torch.autograd.grad(potential, target)
        torch.testing.assert_close(scalar[i], potential, rtol=1.e-13, atol=1.e-14)
        torch.testing.assert_close(vector[i], field, rtol=1.e-13, atol=1.e-14)


def test_distinct_positions_and_diagonal_gradients():
    xyz = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    q = xyz.new_ones(1, 4)
    scalar, vector = study._potential(xyz, q, 1., 10.)
    grad, = torch.autograd.grad(scalar.sum() + vector.sum(), xyz)
    assert not scalar.any() and not vector.any() and not grad.any()
    with pytest.raises(ValueError, match="distinct"):
        study._potential(xyz.repeat(2, 1), q.repeat(2, 1), 1., 10.)
    with pytest.raises(ValueError, match="charge and dipole"):
        study._potential(xyz, q[:, :2], 1., 10.)


def test_gradients_of_pair_contractions_match_finite_differences():
    p = make_synthetic_polar_program()
    ex = study._Limit(p)
    feat, energy = (next(op.attrs for op in p.ops if op.op == kind) for kind in ("lr_feat", "lr_energy"))
    rng = np.random.default_rng(44)
    pos = torch.tensor(rng.normal(size=(3, 3)), dtype=torch.float64, requires_grad=True)
    q = torch.tensor(rng.normal(size=(3, 4)), dtype=torch.float64, requires_grad=True)
    for op, attrs in (("_rs_features", feat), ("_rs_energy", energy)):
        exact = getattr(ex, op)
        assert torch.autograd.gradcheck(lambda x, z: exact(attrs, x, z), (pos, q), rtol=1.e-5, atol=1.e-7)
        expected = exact(attrs, pos, q)
        errors = []
        for h in (1., .5, .25, .125):
            legacy = study._Limit(p, feature_scale=h, energy_scale=h)
            errors.append(float((getattr(legacy, op)(attrs, pos, q) - expected).detach().abs().max()))
        assert errors[3] < .16 * errors[0] and errors[0] > 1.e-8


def _isotropic_program():
    p = make_synthetic_polar_program()
    # The layout fixture intentionally uses independent random normalisations
    # and a Cartesian backbone. For rotation checks use the polar y,z,x frame
    # and one scale for all three components of a vector, as in the real export.
    p.meta["sh_frame"] = "yzx"
    for op in p.ops:
        if op.op == "lr_feat":
            op.attrs["norms"] = [1.] * 8
            # The fixture's random external-field projection is also anisotropic.
            # Map [V, Ez, Ex, Ey] to two scalars and two y,z,x vectors.
            op.attrs["ext_matrix"] = np.eye(4)[[0, 0, 3, 1, 2, 3, 1, 2]].tolist()
    return p


def test_report_and_released_control(tmp_path):
    from pathlib import Path

    from turbomace_doctor import benchmarks

    root = Path(__file__).resolve().parents[2]
    assert benchmarks.resolve("polar", ["--open-limit", "--help"], root) == ("bench.polar_rotation", ["--help"])
    p = _isotropic_program()
    path, out = tmp_path / "polar.tmace", tmp_path / "report.json"
    p.save(str(path))
    study.main(["--model", str(path), "--structures", "H2O", "C2H5OH+", "--output", str(out)])
    report = json.loads(out.read_text())
    assert max(report["native_max_error"].values()) < 1.e-8
    assert report["feature_offsets_A"] == [.1, .1] and report["energy_offsets_A"] == [.02]
    assert report["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        study.main(["--model", str(path), "--output", str(path)])
    assert report["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    for label in ("H2O", "C2H5OH+"):
        rows = [r for r in report["rows"] if r["structure"] == label]
        assert len(rows) == 7
        assert rows[0]["released_force_gap_eV_A"] == 0. and rows[-1]["limit_energy_gap_eV"] == 0.
        assert rows[3]["limit_force_gap_eV_A"] < .3 * rows[0]["limit_force_gap_eV_A"]
        assert rows[0]["rotation_force_eV_A"] > 1.e-10
        assert rows[-1]["rotation_force_eV_A"] < 1.e-9
        assert rows[-1]["rotation_energy_eV"] < 1.e-10
        assert rows[-1]["torque_eV"] < 1.e-9


def test_reject_non_open_studies_and_bad_fractions():
    a = molecule("H2O")
    for fractions in ([0.], [1.], [np.nan], [.5, .5]):
        with pytest.raises(ValueError, match="fractions"):
            study.run(None, {}, fractions)
    with pytest.raises(ValueError, match="polar"):
        study._inputs(SimpleNamespace(ops=[]), [a])
    bad = SimpleNamespace(op="lr_feat", attrs={"mode": "pbc"})
    with pytest.raises(ValueError, match="boundaries"):
        study._inputs(SimpleNamespace(ops=[bad]), [a])
    bad.attrs.update(mode="auto", multipoles_l=2)
    with pytest.raises(ValueError, match="charges"):
        study._inputs(SimpleNamespace(ops=[bad]), [a])
    a.pbc = True
    with pytest.raises(ValueError, match="isolated"):
        study._inputs(None, [a])


def test_negative_control_and_model_selection():
    # This fixture has an unrelated orientation dependence from the Cartesian
    # frame and component scales. The analytic comparison must report it.
    p = make_synthetic_polar_program()
    report = study.run(p, {"water": molecule("H2O")}, fractions=[.5])
    assert report["rows"][-1]["rotation_force_eV_A"] > 1.e-6
    with pytest.raises(ValueError, match="atomic numbers"):
        study._inputs(p, [molecule("SO2")])


def test_scalar_receivers_and_zero_external_input():
    p = make_synthetic_polar_program()
    feat, energy = (next(op.attrs for op in p.ops if op.op == kind) for kind in ("lr_feat", "lr_energy"))
    positions = torch.tensor([[.2, .1, 0.], [1.4, 0., .3]], dtype=torch.float64)
    charges = torch.tensor([[.5], [-.5]], dtype=torch.float64)
    feat = dict(feat, multipoles_l=0, field_l=0)
    energy = dict(energy, multipoles_l=0)
    for method, a in (("_rs_features", feat), ("_rs_energy", energy)):
        actual = getattr(study._Limit(p), method)(a, positions, charges)
        released = getattr(study.ReferenceExecutor(p), method)(a, positions, charges)
        torch.testing.assert_close(actual, released, rtol=1.e-13, atol=1.e-14)



def test_atom_budget_and_rotating_external_field():
    water = molecule("H2O")
    water.info["external_field"] = [.005, .003, -.002]
    structures = {"water": water, "methane": molecule("CH4")}
    groups = list(study._batches([water, water, structures["methane"], water], 4))
    assert [[len(at) for at in g] for g in groups] == [[3], [3], [5], [3]]
    p = _isotropic_program()
    split = study.run(p, structures, fractions=[], batch_atoms=1)
    joint = study.run(p, structures, fractions=[], batch_atoms=100)
    for x, y in zip(split["rows"], joint["rows"]):
        assert x == pytest.approx(y, abs=1.e-10)
    assert split["rows"][-2]["rotation_force_eV_A"] < 1.e-9
    assert water.info["external_field"] == [.005, .003, -.002]
    for cases, budget in ((structures, 0), ({}, 5)):
        with pytest.raises(ValueError, match="atom budget"):
            study.run(p, cases, batch_atoms=budget)


def test_disagreeing_control_stops_comparison(monkeypatch):
    original = study._predict

    def perturbed(ex, data):
        energy, forces = original(ex, data)
        return energy + .001, forces

    monkeypatch.setattr(study, "_predict", perturbed)
    with pytest.raises(ValueError, match="fp64 control"):
        study.run(make_synthetic_polar_program(), {"water": molecule("H2O")})
