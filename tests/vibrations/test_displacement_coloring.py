"""Local finite differences, conservative coloring and independent force caches."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from support.vibration_helpers import BatchPotential, HarmonicModel
from turbomace import _displacement_coloring as coloring
from turbomace._displacement_store import ForceStore
from turbomace.phonons import Phonons
from turbomace.vibrations import Vibrations


def chain(n=66, periodic=True):
    return Atoms("C" * n, positions=np.column_stack((1.5 * np.arange(n), np.zeros((n, 2)))),
                 cell=[1.5 * n, 25., 25.], pbc=periodic)


class Local(HarmonicModel):
    """A nonlinear pair interaction with a cutoff crossed by displaced atoms."""

    r_max = 6.0

    def evaluate(self, atoms):
        from turbomace.neighbors import _single_nl

        i, j, image = _single_nl(atoms, self.r_max)
        vec = atoms.positions[j] - atoms.positions[i] + image @ atoms.cell
        r = np.linalg.norm(vec, axis=1)
        depth = self.r_max - r
        forces = np.zeros_like(atoms.positions)
        np.add.at(forces, i, -vec * (depth ** 2 / r)[:, None])
        return (depth ** 3).sum() / 6, forces


@pytest.fixture
def local(monkeypatch):
    # Explicitly certify the test oracle. Custom potentials have no such
    # contract in production and must take the ordinary path.
    monkeypatch.setattr(coloring, "_radius", lambda model: 4)
    return Local()


class Reach(BatchPotential):
    """Springs in the ring of :func:`chain` between atoms up to four hops (16 atoms) apart, weaker with each hop."""

    r_max = 6.0
    stiffness = (1., .1, .02, .004)  # eV/Angstrom^2, for one to four hops

    def __init__(self, atoms):
        super().__init__()
        self.start, self.length = atoms.positions.copy(), atoms.cell[0, 0]
        apart = np.abs(np.subtract.outer(np.arange(len(atoms)), np.arange(len(atoms))))
        shell = (np.minimum(apart, len(atoms) - apart) + 3) // 4
        self.springs = np.array([0., *self.stiffness, *[0.] * len(atoms)])[shell]

    def evaluate(self, atoms):
        u = atoms.positions - self.start
        u[:, 0] -= self.length * np.rint(u[:, 0] / self.length)
        forces = self.springs @ u - self.springs.sum(1)[:, None] * u
        return -.5 * float((u * forces).sum()), forces

    def checkpoint_fingerprint(self):
        return {"potential": "reach", "stiffness": list(self.stiffness)}


@pytest.fixture
def reach(monkeypatch):
    monkeypatch.setattr(coloring, "_radius", lambda model: 4)
    return Reach(chain())


RAW = dict(supercell=(1, 1, 1), method="standard", symmetrize=0, acoustic=False)


def test_truncated_supports_report_the_error_they_make(reach):
    full = Phonons(reach, **RAW).run(chain())
    ref = full.get_force_constants()
    exact = Phonons(reach, coloring=True, **RAW).run(chain())
    np.testing.assert_allclose(exact.get_force_constants(), ref, atol=1e-10, rtol=0)
    assert exact.coloring_error is None
    # a truncated support loses the couplings of the next hop, and lets those of the other sites in
    for hops, groups, error in ((3, 33, .004), (2, 22, .02)):
        out, stats = Phonons(reach, coloring=True, coloring_hops=hops, **RAW).run(chain(), return_stats=True)
        assert np.abs(out.get_force_constants() - ref).max() == pytest.approx(error, rel=1e-6)
        assert out.coloring_error == pytest.approx(error, rel=1e-6)
        limit = out.mode_error_bound(full)
        q = [[0., 0., 0.], [.2101, .309, .08]]
        x, y = out.band_structure(q), full.band_structure(q)
        error2 = np.max(np.abs(x * np.abs(x) - y * np.abs(y)))
        assert 0 < error2 <= limit.squared_energy + 1.e-16
        out.coloring_error = 0.  # a spot check cannot replace the complete comparison
        assert limit == out.mode_error_bound(full)
        assert stats.colored_columns == 198 and stats.color_groups == 3 * groups
        assert stats.evaluations == 1 + 2 * stats.color_groups + 6  # and one carbon alone along x, y and z


@pytest.mark.parametrize("periodic", [True, False])
def test_column_audit_distinguishes_omissions_from_interference(reach, periodic):
    from bench.phonon_displacements import _column_audit

    atoms = chain(periodic=periodic)
    if not periodic:
        # Remove the springs that wrap across the boundary of the open chain.
        reach.springs[np.abs(np.subtract.outer(np.arange(len(atoms)), np.arange(len(atoms)))) > 16] = 0.
    cell = 1 if periodic else None
    for hops in (None, 3, 2):
        report = _column_audit(reach, atoms, cell, .01, 7, hops)
        masks, groups = coloring.plan(reach, atoms, range(len(atoms)), .01, hops)
        joint = [g for g in groups if len(g) > 1]
        assert report["status"] == "checked" and report["columns"] == 3 * sum(map(len, joint))
        assert report["evaluations"] == 6 * len(joint) + 2 * report["columns"]
        assert report["batches"] == (report["evaluations"] + 6) // 7
        # On the retained rows, only the springs to the other displaced sites contribute error.
        retained = max(sum(reach.springs[j, k] for k in group if k != site)
                       for group in joint for site in group for j in range(len(atoms)) if masks[site] >> j & 1)
        omitted = {None: 0., 3: .004, 2: .02}[hops]
        assert report["retained_error"] == pytest.approx(retained, abs=1.e-10)
        assert report["omitted_error"] == pytest.approx(omitted, abs=1.e-10)
        assert report["maximum_error"] == pytest.approx(max(retained, omitted), abs=1.e-10)
        if hops is None:
            assert report["sampled_error"] is None
        else:
            assert report["sampled_error"] == pytest.approx(omitted)


def test_column_audit_finds_a_missed_site_and_reports_fallback(reach):
    from bench.phonon_displacements import _column_audit

    data = _column_audit(reach, chain(4), 1, .01, 4, 2)
    assert data == dict(status="ungrouped", columns=0, evaluations=0, batches=0)
    # The spot check only moves site zero alone. Increase a third-hop coupling elsewhere.
    reach.springs[5, 16] = reach.springs[16, 5] = .25
    data = _column_audit(reach, chain(), 1, .01, 5, 2)
    assert data["sampled_error"] == pytest.approx(.02)
    assert data["maximum_error"] == pytest.approx(.25)


def test_column_audit_matches_the_full_raw_reference_outside_timing(reach, tmp_path, monkeypatch, capsys):
    import json
    from ase.io import write
    from bench.phonon_displacements import main
    import turbomace

    reach.springs[5, 16] = reach.springs[16, 5] = .25
    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: reach)
    geometry, model, target = (tmp_path / f for f in ("chain.extxyz", "model.tmace", "audit.json"))
    write(geometry, chain())
    model.touch()
    main([str(model), "--structure", str(geometry), "--supercells", "1", "--raw", "--qpoints", "2",
          "--strategies", "all", "hops2", "--max-batch", "5", "--repeats", "1", "--audit-columns",
          "--json", str(target)])
    data = json.loads(target.read_text())
    full, grouped = data["rows"]
    assert data["audit_columns"] and "raw_columns" not in full
    assert "raw audit of 198 columns" in capsys.readouterr().out
    audit = grouped["raw_columns"]
    assert audit["maximum_error"] == pytest.approx(grouped["force_constant_error"])
    assert audit["sampled_error"] == pytest.approx(grouped["estimated_error"])
    assert grouped["force_constant_error"] == pytest.approx(.25)
    assert grouped["estimated_error"] == pytest.approx(.02)
    assert audit["evaluations"] == 2 * (198 + 66)
    assert len(grouped["submissions"]) == 1
    assert grouped["evaluations"] == sum(grouped["submissions"][0]["batch_sizes"]) == 1 + 2 * 66 + 6
    for spectrum in (grouped, grouped["gamma"]):
        assert spectrum["bound_excess_mev2"] < 1.e-9


def test_column_audit_reports_a_failed_evaluation(reach):
    from bench.phonon_displacements import _column_audit

    reach.springs[1, 2] = np.nan
    with pytest.raises(RuntimeError, match="failed force evaluation"):
        _column_audit(reach, chain(), 1, .01, 7, 2)


def test_column_audit_with_intercell_couplings(local, tmp_path, monkeypatch, capsys):
    import json
    from ase.io import write
    from bench.phonon_displacements import main
    import turbomace

    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: local)
    geometry, model, target = (tmp_path / f for f in ("chain.extxyz", "model.tmace", "audit.json"))
    write(geometry, chain(36))
    model.touch()
    main([str(model), "--structure", str(geometry), "--supercell-shape", "2", "1", "1", "--qpoints", "2",
          "--strategies", "all", "hops2", "--max-batch", "5", "--repeats", "1", "--audit-columns",
          "--json", str(target)])
    ref, grouped = json.loads(target.read_text())["rows"]
    assert "2x1x1" in capsys.readouterr().out
    assert not ref["single_cell"] and ref["supercell"] == [2, 1, 1]
    assert ref["scaled_qpoints"] == grouped["scaled_qpoints"]
    # The first call includes the input cell plus four repeated cells.
    assert ref["submissions"][0]["batch_atoms"][0] == 36 + 4 * 72
    assert ref["submissions"][0]["batch_atoms"][1] == 5 * 72
    assert not np.allclose(ref["energies_mev"], ref["gamma"]["energies_mev"])
    assert grouped["raw_columns"]["columns"] > 0
    assert grouped["raw_columns"]["maximum_error"] < 1.e-9
    assert grouped["force_constant_error"] < 1.e-9


def test_truncated_records_resume_exactly_and_never_reach_an_exact_run(reach, tmp_path):
    a = chain()
    first, second = tmp_path / "first", tmp_path / "second"
    calc = Phonons(reach, coloring=True, coloring_hops=2, **RAW)
    ref = calc.run(a, checkpoint_dir=first)
    exact = Phonons(reach, coloring=True, **RAW)
    with pytest.raises(ValueError, match="manifest"):
        exact.run(a, checkpoint_dir=first)
    # sites of one group are lost: the whole group moves again, or the others would be missing from their forces
    group = next(g for g in coloring.plan(reach, a, range(66), .01, hops=2)[1] if len(g) == 3)
    for lost in (1, 2):
        for site in group[:lost]:
            file, = (first / "forces").glob(f"force-2hops-*-{site}x-.npz")
            file.unlink()
        out, stats = calc.run(a, checkpoint_dir=first, return_stats=True)
        assert stats.evaluations == stats.color_groups == 1 and stats.colored_columns == lost
        np.testing.assert_array_equal(out.get_force_constants(), ref.get_force_constants())
        assert out.coloring_error == ref.coloring_error
    # even among the records of an exact run, a truncated one is not taken for its column
    exact.run(a, checkpoint_dir=second)
    wanted = {f.name for f in (second / "forces").iterdir()}
    for file in (second / "forces").iterdir():
        file.unlink()
    for file in (first / "forces").iterdir():
        assert not (file.name.startswith("force-") and file.name in wanted)
        file.rename(second / "forces" / file.name)
    out, stats = exact.run(a, checkpoint_dir=second, return_stats=True)
    assert stats.cached == 1 and stats.colored_columns == 198  # only the undisplaced structure
    np.testing.assert_array_equal(out.get_force_constants(),
                                  Phonons(reach, coloring=True, **RAW).run(a).get_force_constants())


def test_the_error_check_takes_one_grouped_atom_of_each_element(reach):
    a = chain()
    a.numbers[[9, 40]] = 8
    support = coloring.plan(reach, a, range(66), .01, hops=2)
    store = SimpleNamespace(get_by_key=lambda key, natoms: None)
    stats = SimpleNamespace(cached=0, colored_columns=0, color_groups=0)
    # along x atom 0 overlaps with both 9 and 57, which move together; along y each atom moves alone
    wanted = [(i, 0, sign) for i in (0, 9, 57) for sign in (-1, 1)] + [(0, 1, 1), (40, 1, -1)]
    jobs, checks = coloring.grouped_jobs(0, a, range(66), .01, support, {}, set(), store, stats, wanted, 2)
    assert sorted(sorted(job.sites) for job in jobs) == [[0], [0], [0], [9, 57], [9, 57], [40]]
    assert checks == [(9, 0), (57, 0)]


def test_truncated_supports_with_symmetry(reach, tmp_path):
    a = chain()
    shift = np.random.default_rng(2).uniform(-5e-4, 5e-4, (66, 3))
    a.positions += shift - shift[-np.arange(66)]  # only inversion through the first atom is left
    model = Reach(a)
    ref = Phonons(model, **RAW).run(a).get_force_constants()
    reduced, every = (Phonons(model, coloring=True, coloring_hops=2, symmetry=on, **RAW) for on in (True, False))
    out, stats = reduced.run(a, checkpoint_dir=tmp_path, return_stats=True)
    assert stats.rebuilt == 198 and 0 < stats.color_groups < 100
    assert np.abs(out.get_force_constants() - ref).max() == pytest.approx(.02, rel=1e-6)
    assert out.coloring_error == pytest.approx(.02, rel=1e-6)
    # the groups of all displacements differ, and so do their truncated columns: a resumed run takes none of the others
    resumed, stats = every.run(a, checkpoint_dir=tmp_path, return_stats=True)
    np.testing.assert_array_equal(resumed.get_force_constants(), every.run(a).get_force_constants())
    assert stats.color_groups == 3 * 22


def test_truncated_supports_of_a_molecule_and_an_ineligible_input(local):
    atoms = chain(100, periodic=False)
    ref = Vibrations(local, max_batch=1).run(atoms)
    out, stats = Vibrations(local, coloring=True, coloring_hops=2).run(atoms, return_stats=True)
    assert 0 < stats.color_groups < 300 / 3
    # a pair potential reaches one hop: nothing is lost
    np.testing.assert_allclose(out.to_ase().get_hessian_2d(), ref.to_ase().get_hessian_2d(), atol=1e-10)
    assert out.coloring_error < 1e-10
    short, stats = Vibrations(local, coloring=True, coloring_hops=2).run(chain(20), return_stats=True)
    assert stats.color_groups == 0 and short.coloring_error is None  # too small to group: exact


def test_periodic_union_and_disjoint_rows():
    atoms = chain()
    masks = coloring._supports(atoms, 6., 0.01, 4)
    assert masks[0].bit_count() == 33
    for site in (16, 66 - 16):  # four hops, each one at the nominal cutoff
        assert masks[0] & (1 << site)
    assert not masks[0] & masks[33]
    assert masks[0] & masks[32]  # eight hops apart, one shared row
    groups = coloring._colors(masks, range(len(atoms)))
    assert len(groups) == 33
    assert all(len(group) == 2 and not masks[group[0]] & masks[group[1]] for group in groups)


@pytest.mark.parametrize("delta", [0.001, 0.01, 0.03])
@pytest.mark.parametrize("repeats", [(1, 1, 1), (2, 1, 1)])
def test_periodic_force_constants_and_bands(local, delta, repeats):
    a = chain()
    opts = dict(supercell=repeats, delta=delta)
    ref = Phonons(local, max_batch=1, **opts).run(a)
    out, stats = Phonons(local, coloring=True, max_batch=5, **opts).run(a, return_stats=True)
    assert not out.failed and out.energy == ref.energy
    assert stats.colored_columns == 198 and stats.color_groups == 99
    assert stats.evaluations == 199 + int(repeats[0] > 1)
    assert max(stats.batch_sizes) <= 5
    np.testing.assert_allclose(out.get_force_constants(), ref.get_force_constants(), atol=1e-10)
    np.testing.assert_allclose(out.get_force_constants().sum(0).reshape(198, 66, 3).sum(1), 0., atol=1e-10)
    q = [[0., 0., 0.], [.17, .29, .08]]
    np.testing.assert_allclose(out.band_structure(q), ref.band_structure(q), atol=2e-8)


@pytest.mark.parametrize("delta", [0.001, 0.003, 0.005, 0.01, 0.02, 0.03])
def test_raw_columns_at_periodic_cutoff(local, delta):
    """Check the decoded columns before any sum-rule or symmetry correction."""
    a = chain()
    a.positions[0] -= a.cell[0]  # equivalent image outside the simulation cell
    opts = dict(supercell=(1, 1, 1), delta=delta, method="standard", symmetrize=0, acoustic=False)
    ref = Phonons(local, max_batch=1, **opts).run(a)
    out, stats = Phonons(local, coloring=True, **opts).run(a, return_stats=True)
    assert not out.failed and not ref.failed
    assert stats.colored_columns == 198 and stats.color_groups == 99 and stats.evaluations == 199
    raw = out.get_force_constants()
    np.testing.assert_allclose(raw, ref.get_force_constants(), atol=1e-10, rtol=0)
    # The fourth neighbours start exactly at the cutoff. Only one sign of
    # the displacement activates each pair, with force magnitude delta**2.
    for site in (4, len(a) - 4):
        assert raw[0, 0, 3 * site] == pytest.approx(-delta / 2, abs=1e-10)


def test_selected_molecular_columns_and_duplicate_inputs(local):
    atoms = chain(100, periodic=False)
    atoms.positions[1, 1] = 0.14
    selected = list(range(0, 100, 2))[::-1]
    ref = Vibrations(local, max_batch=1).run(atoms, indices=selected)
    out, stats = Vibrations(local, coloring=True).run([atoms, atoms], indices=selected, return_stats=True)
    assert stats.colored_columns == 3 * len(selected)
    assert stats.evaluations == 1 + 2 * stats.color_groups
    for result in out:
        np.testing.assert_allclose(result.to_ase().get_hessian_2d(), ref.to_ase().get_hessian_2d(), atol=1e-10)
        np.testing.assert_allclose(result.get_frequencies(), ref.get_frequencies(), atol=1e-4)


def test_force_only_spill_and_corruption(tmp_path):
    store = ForceStore(tmp_path, memory_budget=1)
    f = np.arange(9.).reshape(3, 3)
    store.put_by_key("force-a", 3, None, f)
    assert store.get_by_key("force-a", 3)[0] is None
    np.testing.assert_array_equal(store.get_by_key("force-a", 3)[1], f)
    with pytest.raises(ValueError, match="omit"):
        store.put_by_key("force-a", 3, 123., f)
    np.savez(store.directory / "force-a.npz", key="force-a", energy=0., forces=f)
    assert store.get_by_key("force-a", 3) is None


def test_resume_only_two_missing_signs(local, tmp_path):
    calc = Phonons(local, supercell=(1, 1, 1), coloring=True)
    a = chain()
    ref = calc.run(a, checkpoint_dir=tmp_path)
    _, stats = calc.run(a, checkpoint_dir=tmp_path, return_stats=True)
    assert stats.evaluations == stats.colored_columns == 0 and stats.cached == 397
    for name in ("0x-", "33x-"):
        file, = (tmp_path / "forces").glob(f"force-*-{name}.npz")
        with np.load(file) as record:
            assert "energy" not in record
        file.write_bytes(b"corrupt")
    out, stats = calc.run(a, checkpoint_dir=tmp_path, return_stats=True)
    assert stats.evaluations == stats.color_groups == 1
    assert stats.cached == 395 and stats.colored_columns == 2
    np.testing.assert_array_equal(out.get_force_constants(), ref.get_force_constants())


@pytest.mark.parametrize("real_failure, hops, evaluations", [
    (False, None, 1 + 6 * 33 + 2), (True, None, 0),
    (False, 2, 1 + 6 * 22 + 6 + 3),  # one check site plus a retry for each of the three sites
])
def test_group_failure_is_retried_per_displacement(local, real_failure, hops, evaluations):
    a = chain()
    evaluate = local.evaluate

    def fail_group_or_column(image):
        moved = np.flatnonzero(np.any(image.positions != a.positions, axis=1))
        energy, f = evaluate(image)
        if (len(moved) > 1 or real_failure) and image.positions[0, 0] < 0:
            f[0] = np.nan
        return energy, f

    local.evaluate = fail_group_or_column
    calc = Phonons(local, supercell=(1, 1, 1), coloring=True, coloring_hops=hops)
    out, stats = calc.run(a, return_stats=True)
    assert out.failed == real_failure
    assert stats.failed == int(real_failure)
    if real_failure:
        assert "0x-" in out.error
    else:
        assert stats.evaluations == evaluations


def test_first_disjoint_periodic_pair(local):
    # A periodic four-hop support contains 33 consecutive sites. A ring of
    # 65 has no disjoint pair. With 66 sites diametrically opposite sites fit.
    assert coloring.plan(local, chain(65), range(65), .01) is None
    _, groups = coloring.plan(local, chain(66), range(66), .01)
    assert sorted(map(sorted, groups)) == [[i, i + 33] for i in range(33)]


@pytest.mark.parametrize("n, hops, size", [(66, 2, 3), (66, 3, 2), (95, 4, 2), (109, 4, 3)])
def test_interleaving_avoids_unpaired_tails_on_periodic_chains(n, hops, size):
    masks = coloring._supports(chain(n), 6., 0.01, hops)
    groups = coloring._colors(masks, range(n))
    assert len(groups) == (n + size - 1) // size
    assert sorted(i for group in groups for i in group) == list(range(n))
    for group in groups:
        assert all(not masks[i] & masks[j] for i in group for j in group if i != j)


def test_interleaving_keeps_exact_force_constants(local):
    a = chain(95)
    ref = Phonons(local, **RAW).run(a)
    out, stats = Phonons(local, coloring=True, **RAW).run(a, return_stats=True)
    assert stats.color_groups == 3 * 48
    np.testing.assert_allclose(out.get_force_constants(), ref.get_force_constants(), rtol=0, atol=1e-10)


def test_refilling_the_groups_needs_no_more_of_them():
    rng = np.random.default_rng(5)
    masks = [sum(1 << int(j) for j in rng.choice(80, 7, replace=False)) | 1 << i for i in range(80)]
    first = coloring._first_fit(masks, sorted(range(80), key=lambda i: -masks[i].bit_count()))
    groups = coloring._colors(masks, range(80))
    assert len(groups) < len(first)
    assert sorted(site for group in groups for site in group) == list(range(80))
    assert all(not masks[a] & masks[b] for group in groups for a in group for b in group if a < b)


def test_dense_and_unsupported_fallbacks(local):
    assert coloring.plan(local, chain(32), range(32), .01) is None
    a = chain(periodic=False)
    a.set_constraint(FixAtoms(indices=[2]))
    _, stats = Vibrations(local, coloring=True).run(a, return_stats=True)
    assert stats.color_groups == 0 and stats.evaluations == 1 + 6 * 65
    _, stats = Vibrations(local, coloring=True, nfree=4).run(chain(), return_stats=True)
    assert stats.color_groups == 0 and stats.evaluations == 1 + 12 * 66


def test_unverified_model_and_flag_validation():
    result, stats = Vibrations(HarmonicModel(), coloring=True).run(chain(), return_stats=True)
    assert not result.failed and stats.color_groups == 0 and stats.evaluations == 397
    with pytest.raises(ValueError, match="coloring"):
        Phonons(HarmonicModel(), supercell=(1, 1, 1), coloring=1)
    for hops in (1, 4, True, 2.5):
        with pytest.raises(ValueError, match="coloring_hops must be 2 or 3"):
            Vibrations(HarmonicModel(), coloring=True, coloring_hops=hops)
    with pytest.raises(ValueError, match="coloring_hops needs coloring=True"):
        Phonons(HarmonicModel(), supercell=(1, 1, 1), coloring_hops=2)


def test_model_guard_is_closed_for_extra_dependencies():
    from types import SimpleNamespace
    from turbomace.model import TurboMACE
    from turbomace._repeated import _MP, _MPA

    model = object.__new__(TurboMACE)
    model.precision, model.dispersion, model.is_cuda, model.r_max = "fp64", None, False, 6.
    model._hx_id = model._head_id = None
    model.engine = SimpleNamespace(alchemical=False)
    for ops in (_MP, _MPA):
        model.program = SimpleNamespace(ops=[SimpleNamespace(op=op) for op in ops.split()])
        assert coloring._radius(model) == 4
        for key, value in (("precision", "fp32"), ("takes_system_inputs", True), ("dispersion", object()),
                           ("_head_id", 0), ("_hx_id", 1)):
            old = getattr(model, key)
            setattr(model, key, value)
            assert coloring._radius(model) is None
            setattr(model, key, old)
        model.program.ops.insert(-1, SimpleNamespace(op="lr_les"))
        assert coloring._radius(model) is None


@pytest.mark.parametrize("cutoff, options", [
    (4.5, dict(first_block="RealAgnosticInteractionBlock")),
    (5., dict(block="RealAgnosticDensityResidualInteractionBlock",
              first_block="RealAgnosticDensityInteractionBlock", pair_repulsion=True)),
])
def test_shorter_cpu_cutoffs_group_only_verified_programs(cutoff, options):
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    program = export_model(make_model(r_max=cutoff, **options))
    model = load(program, device="cpu", precision="fp64", radial="exact")
    assert coloring._radius(model) == 4
    # Every third neighbour lies on the cutoff in the unperturbed chain.
    a = chain(n=34, periodic=False)
    a.positions[:, 0] *= cutoff / 4.5
    a.positions[:, 2] += .005 * (-1.)**np.arange(len(a))
    full = Vibrations(model, max_batch=5).run(a)
    grouped, stats = Vibrations(model, coloring=True, max_batch=7).run(a, return_stats=True)
    assert 0 < stats.color_groups and stats.evaluations < 1 + 6 * len(a)
    np.testing.assert_allclose(grouped.to_ase().get_hessian_2d(), full.to_ase().get_hessian_2d(),
                               rtol=1.e-10, atol=1.e-10)
    model.r_max = 4.5 if cutoff == 5. else 5.
    assert coloring._radius(model) is None
    model.r_max = cutoff
    model.is_cuda = True
    model.engine = SimpleNamespace(_repeated_allowed=True)
    assert coloring._radius(model) is None


def test_plan_complete_before_unbatched_equilibrium(local, monkeypatch):
    completed = []
    original = coloring._colors

    def record(masks, sites):
        result = original(masks, sites)
        completed.append(len(result))
        return result

    monkeypatch.setattr(coloring, "_colors", record)
    evaluate = local.evaluate

    def verify(atoms):
        assert completed == [33]
        return evaluate(atoms)

    local.evaluate = verify
    calc = Phonons(local, supercell=(1, 1, 1), coloring=True, max_batch=1)
    assert not calc.run(chain()).failed
