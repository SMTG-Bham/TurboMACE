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


def test_force_matching_checks_sampled_potential_before_replacing_labels(tmp_path, doctor):
    from turbomace.pimd.coarse_graining import export_centroid_forces, replica_force_series

    corrected = doctor("d3")
    result = pimd(molecule("H2O"), corrected, beads=1, steps=2, timestep=.25,
                  trajectory_interval=1, beads_in_trajectory=True)
    path = tmp_path / "labels.xyz"
    assert export_centroid_forces(path, result, corrected) == 3
    original = path.read_bytes()
    np.testing.assert_allclose(replica_force_series(result, corrected, [1.]), result.centroid_forces, atol=1e-12)
    for model in (doctor(), doctor("d3", cutoff={"disp2": 10.})):
        with pytest.raises(ValueError, match="dispersion"):
            export_centroid_forces(path, result, model)
        with pytest.raises(ValueError, match="dispersion"):
            replica_force_series(result, model, [1.])
        assert path.read_bytes() == original


def test_force_matching_checks_inputs_in_walker_order(tmp_path, doctor):
    from turbomace.pimd.coarse_graining import export_centroid_forces, replica_force_series

    tm = doctor("d4")
    walkers = [molecule("H2O"), molecule("H2O")]
    for atoms, charge in zip(walkers, [-1., 1.]):
        atoms.info["total_charge"] = charge
    results = pimd(walkers, tm, beads=2, steps=1, trajectory_interval=1, beads_in_trajectory=True,
                   structure_ids=[8, 4])
    path = tmp_path / "labels.xyz"
    assert export_centroid_forces(path, reversed(results), tm) == 4
    original = path.read_bytes()
    results[1].atoms.info["total_charge"] = 0.
    with pytest.raises(ValueError, match="inputs.*walker 4"):
        export_centroid_forces(path, results, tm)
    with pytest.raises(ValueError, match="inputs.*walker 4"):
        replica_force_series(results[1], tm, np.ones(2))
    assert path.read_bytes() == original


def test_force_matching_allows_other_radial_settings_but_checks_program(tmp_path):
    from turbomace.pimd.coarse_graining import export_centroid_forces, replica_force_series

    program = files("turbomace_doctor").joinpath("data/doctor.tmace")
    tm = load(program, device="cpu", radial="exact")
    result = pimd(molecule("H2O"), tm, beads=2, steps=1, trajectory_interval=1, beads_in_trajectory=True)
    spline = load(program, device="cpu", radial="spline")
    path = tmp_path / "labels.xyz"
    assert export_centroid_forces(path, result, spline) == 2
    assert replica_force_series(result, spline, np.ones(2)).shape == (2, 3, 3)
    result.config["model"]["program_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sampled potential"):
        export_centroid_forces(path, result, spline)
    with pytest.raises(ValueError, match="sampled potential"):
        replica_force_series(result, spline, np.ones(2))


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
    assert cfg["version"] == 3 and cfg["dispersion"]["model"] == "d3"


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
    # coarse tables, so that the forces show whether the budget left room for them
    return load(program, device="cpu", radial=radial, spline_mem_budget=budget, spline_tol=1e-6)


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


def _older_spline_checkpoint(directory, version):
    path = checkpoint.latest(directory) / "meta.json"
    meta = json.loads(path.read_text())
    cfg = meta["config"]
    cfg["version"] = version
    del cfg["model"]["spline_mem_budget"]
    if cfg["contraction"]:
        del cfg["contraction"]["full"]["spline_mem_budget"]
    if version == 1:
        del cfg["dispersion"], cfg["walker_inputs"]
    path.write_text(json.dumps(meta))


@pytest.mark.parametrize("version", [1, 2, 3])
def test_spline_restart_verifies_model_before_truncating_output(tmp_path, version):
    atoms = molecule("H2O")
    original = _potential(512 << 20)
    opts = dict(beads=4, mode_state=True, log_interval=1, checkpoint_dir=tmp_path, seed=1)
    pimd(atoms, original, steps=2, **opts)
    if version < 3:
        _older_spline_checkpoint(tmp_path, version)
    log = tmp_path / "walker_0" / "log.csv"
    with log.open("a") as stream:
        stream.write("interrupted output\n")
    tail = log.read_bytes()
    path = checkpoint.latest(tmp_path)
    with pytest.raises(ValueError, match="legacy checkpoint" if version < 3 else "different model"):
        pimd(atoms, _potential(1), steps=4, **opts)
    assert log.read_bytes() == tail
    assert checkpoint.latest(tmp_path) == path
    continued = pimd(atoms, _potential(512 << 20), steps=4, **opts)
    direct = pimd(atoms, original, steps=4, **dict(opts, checkpoint_dir=None))
    np.testing.assert_array_equal(continued.beads, direct.beads)
    np.testing.assert_array_equal(continued.bead_momenta, direct.bead_momenta)
    cfg = checkpoint.read_meta(checkpoint.latest(tmp_path))["config"]
    assert cfg["version"] == 3 and cfg["model"]["spline_mem_budget"] == 512 << 20


def test_exact_radial_restart_ignores_unused_spline_budget(tmp_path):
    atoms = molecule("H2O")
    opts = dict(beads=2, log_interval=1, checkpoint_dir=tmp_path)
    pimd(atoms, _potential(1, "exact"), steps=1, **opts)
    continued = pimd(atoms, _potential(None, "exact"), steps=2, **opts)
    assert "spline_mem_budget" not in continued.config["model"]


@pytest.mark.parametrize("version", [2, 3])
def test_contracted_restart_checks_full_budget_and_correction_step(tmp_path, version):
    from turbomace.pimd.forces import Contraction

    atoms = molecule("H2O")
    base = _potential(1)
    correction = Contraction(_potential(512 << 20), beads=2, interval=2)
    opts = dict(beads=4, log_interval=2, seed=1, init="free", checkpoint_interval=1, keep=2,
                checkpoint_dir=tmp_path)
    pimd(atoms, base, steps=2, contraction=correction, **opts)
    if version == 2:
        # At an intervening step the saved forces contain no evidence for the full model's old budget.
        pointer = tmp_path / "latest"
        final = pointer.read_text()
        pointer.write_text("step0000000001")
        _older_spline_checkpoint(tmp_path, version)
        with pytest.raises(ValueError, match="between contracted corrections"):
            pimd(atoms, base, steps=4, contraction=correction, **opts)
        pointer.write_text(final)
        _older_spline_checkpoint(tmp_path, version)
    changed = Contraction(_potential(1), beads=2, interval=2)
    with pytest.raises(ValueError, match="legacy checkpoint" if version == 2 else "different contraction"):
        pimd(atoms, base, steps=4, contraction=changed, **opts)
    with pytest.raises(ValueError, match="different contraction"):
        pimd(atoms, base, steps=4, contraction=Contraction(correction.full, beads=1, interval=2), **opts)
    continued = pimd(atoms, base, steps=4, contraction=correction, **opts)
    direct = pimd(atoms, base, beads=4, log_interval=2, seed=1, init="free", steps=4, contraction=correction)
    np.testing.assert_array_equal(continued.beads, direct.beads)
    np.testing.assert_array_equal(continued.bead_momenta, direct.bead_momenta)


def test_budget_is_required_on_current_spline_records():
    from turbomace.pimd.config import PIMDConfig

    config = pimd(molecule("H2"), _potential(1), steps=1, beads=2).config
    for version in (2, 3):
        bad = dict(config, version=version)
        del bad["dispersion"]
        with pytest.raises(ValueError, match="dispersion"):
            PIMDConfig.from_dict(bad)
    del config["model"]["spline_mem_budget"]
    with pytest.raises(ValueError, match="spline memory budget"):
        PIMDConfig.from_dict(config)


def test_spline_policy_distinguishes_automatic_metal_limits():
    from turbomace.pimd.config import model_identity

    tm = _potential(1 << 30)
    explicit = model_identity(tm)
    tm._metal_auto_budget = True
    assert model_identity(tm) != explicit


def test_hma_checks_spline_policy_and_keeps_version_two_input_checks():
    from support.crystal_helpers import crystal

    from turbomace.pimd.hma import HMA

    reference = crystal()
    hma, model = HMA(reference), _potential(1)
    sample = pimd(reference.atoms, model, beads=2, steps=1, trajectory_interval=1, beads_in_trajectory=True)
    with pytest.raises(ValueError, match="sampled potential"):
        hma.analyze(sample, _potential(None))
    new = hma.analyze(sample, model)
    sample.config["version"] = 2
    del sample.config["model"]["spline_mem_budget"]
    np.testing.assert_array_equal(hma.analyze(sample, model).energy_hma, new.energy_hma)
    sample.config["walker_inputs"] = [{"charge": 1.}]
    with pytest.raises(ValueError, match="inputs differ"):
        hma.analyze(sample, model)
    sample.config["walker_inputs"] = None
    sample.energy += 1.
    with pytest.raises(ValueError, match="sampled endpoint energy"):
        hma.analyze(sample, model)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_stand_in_parameters_on_restart(tmp_path, version):
    from support.crystal_helpers import PairCrystal, crystal

    atoms = crystal().atoms.copy()
    atoms.positions[1, 0] += .15
    options = dict(beads=4, log_interval=1, seed=71, timestep=.25)
    pimd(atoms, PairCrystal(), steps=5, checkpoint_dir=tmp_path, **options)
    path = checkpoint.latest(tmp_path) / "meta.json"
    meta = json.loads(path.read_text())
    cfg = meta["config"]
    if version < 3:
        cfg["version"] = version
        del cfg["model"]["fingerprint_sha256"]
        if version == 1:
            del cfg["dispersion"], cfg["walker_inputs"]
        path.write_text(json.dumps(meta))
    log = tmp_path / "walker_0/log.csv"
    with log.open("a") as stream:
        stream.write("partial output\n")
    before = log.read_bytes()
    msg = "different model" if version == 3 else "legacy checkpoint"
    with pytest.raises(ValueError, match=msg):
        pimd(atoms, PairCrystal(quartic=4.), steps=8, checkpoint_dir=tmp_path, **options)
    assert log.read_bytes() == before
    continued = pimd(atoms, PairCrystal(), steps=8, checkpoint_dir=tmp_path, **options)
    direct = pimd(atoms, PairCrystal(), steps=8, **options)
    np.testing.assert_array_equal(continued.beads, direct.beads)
    np.testing.assert_array_equal(continued.bead_momenta, direct.bead_momenta)


def test_split_checks_stand_in_fingerprints_before_using_devices():
    from support.crystal_helpers import PairCrystal

    from turbomace.multi_gpu import MultiGPU
    from turbomace.pimd.parallel import _bead_models

    a, b = PairCrystal(), PairCrystal()
    a.device, b.device = "cuda:0", "cuda:1"
    pool = MultiGPU([a, b])
    assert _bead_models(pool, 4) == (a, b)
    b.quartic = 4.
    with pytest.raises(ValueError, match="same potential"):
        _bead_models(pool, 4)
    b.checkpoint_fingerprint = lambda: None
    with pytest.raises(ValueError, match="stable model identity"):
        _bead_models(pool, 4)
