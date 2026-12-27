"""Contraction and restart must keep the potential and its walker-specific inputs."""

import json
from importlib.resources import files

import numpy as np
import pytest
from ase.build import molecule

from turbomace import Dispersion, _core, load
from turbomace.pimd import checkpoint, pimd


@pytest.fixture
def doctor():
    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("requires native host dispersion")
    program = files("turbomace_doctor").joinpath("data/doctor.tmace")

    def build(model=None, **options):
        disp = None if model is None else Dispersion(model=model, method="pbe", **options)
        return load(program, device="cpu", radial="exact", dispersion=disp)

    return build


def _make_legacy(path):
    meta = json.loads(path.read_text())
    cfg = meta["config"]
    cfg["version"] = 1
    del cfg["dispersion"], cfg["walker_inputs"]
    path.write_text(json.dumps(meta))


@pytest.mark.parametrize("legacy", [False, True])
def test_changed_dispersion_rejected_before_outputs_and_unchanged_run_continues(tmp_path, doctor, legacy):
    atoms = molecule("H2")
    plain, corrected = doctor(), doctor("d3")
    options = dict(beads=2, log_interval=1, trajectory_interval=1, checkpoint_dir=tmp_path)
    pimd(atoms, corrected, steps=1, **options)
    meta_path = checkpoint.latest(tmp_path) / "meta.json"
    if legacy:
        _make_legacy(meta_path)

    log = tmp_path / "walker_0" / "log.csv"
    with log.open("a") as stream:
        stream.write("interrupted output\n")  # only a valid restart may truncate this tail
    original = log.read_bytes()
    with pytest.raises(ValueError, match="legacy checkpoint|different dispersion"):
        pimd(atoms, plain, steps=2, **options)
    assert log.read_bytes() == original
    assert checkpoint.latest(tmp_path) / "meta.json" == meta_path
    if not legacy:
        with pytest.raises(ValueError, match="different dispersion"):
            pimd(atoms, doctor("d3", cutoff={"disp2": 10.}), steps=2, **options)
        assert log.read_bytes() == original

    continued = pimd(atoms, corrected, steps=2, **options)
    direct = pimd(atoms, corrected, steps=2, **dict(options, checkpoint_dir=None))
    np.testing.assert_array_equal(continued.beads, direct.beads)
    cfg = json.loads((checkpoint.latest(tmp_path) / "meta.json").read_text())["config"]
    assert cfg["version"] == 2 and cfg["dispersion"]["model"] == "d3"


def test_d4_charge_is_checked_per_walker(tmp_path, doctor):
    model = doctor("d4")
    walkers = [molecule("H2O"), molecule("H2O")]
    for atoms, charge in zip(walkers, [-1., 1.]):
        atoms.info["total_charge"] = charge
    options = dict(beads=2, log_interval=1, checkpoint_dir=tmp_path, structure_ids=[9, 2])
    results = pimd(walkers, model, steps=1, **options)
    left, right = results[0].config["walker_inputs"]
    assert left["charges"] != right["charges"]
    walkers[1].info["total_charge"] = 0.
    with pytest.raises(ValueError, match="walker_inputs"):
        pimd(walkers, model, steps=2, **options)


def test_legacy_skew_cell_endpoint_replay_with_periodic_images(tmp_path, doctor):
    atoms = molecule("H2O")
    atoms.set_cell([[8., 0., 0.], [2., 9., 0.], [1., .7, 8.]])
    atoms.pbc = True
    atoms.positions[1] += atoms.cell[1]
    corrected = doctor("d3", cutoff={"cn": 6., "disp2": 6., "disp3": 6.})
    options = dict(beads=2, init="free", log_interval=1, log_stress=True, checkpoint_dir=tmp_path)
    pimd(atoms, corrected, steps=2, **options)
    path = checkpoint.latest(tmp_path) / "meta.json"
    _make_legacy(path)
    continued = pimd(atoms, corrected, steps=3, **options)
    direct = pimd(atoms, corrected, steps=3, **dict(options, checkpoint_dir=None))
    np.testing.assert_allclose(continued.beads, direct.beads, atol=1e-12, rtol=0)


def _potential(budget, radial="spline"):
    program = files("turbomace_doctor").joinpath("data/doctor.tmace")
    return load(program, device="cpu", radial=radial, spline_mem_budget=budget)


@pytest.mark.parametrize("from_path", [False, True])
def test_identical_contracted_potentials_cancel_with_tiny_spline_budget(from_path):
    from turbomace.pimd.forces import Contraction, _twin, resolve_contraction

    base = _potential(1)
    full = files("turbomace_doctor").joinpath("data/doctor.tmace") if from_path else _potential(1)
    correction = Contraction(full, beads=2)
    resolved, _, _ = resolve_contraction(base, correction, 4)
    assert resolved.spline_mem_budget == _twin(base).spline_mem_budget == 1

    # This budget forces exact evaluation. Using the default on just the contracted beads changes the force.
    atoms = molecule("H2O")
    options = dict(beads=4, steps=4, init="free", log_interval=1)
    plain = pimd(atoms, base, **options)
    split = pimd(atoms, base, **options, contraction=correction)
    np.testing.assert_array_equal(split.beads, plain.beads)
    np.testing.assert_array_equal(split.bead_momenta, plain.bead_momenta)
    np.testing.assert_array_equal(split.log["potential"], plain.log["potential"])
