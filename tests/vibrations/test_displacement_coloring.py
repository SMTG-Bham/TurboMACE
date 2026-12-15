"""Local finite differences, conservative coloring and independent force caches."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from support.vibration_helpers import HarmonicModel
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


@pytest.mark.parametrize("real_failure", [False, True])
def test_group_failure_is_retried_per_displacement(local, real_failure):
    a = chain()
    evaluate = local.evaluate

    def fail_group_or_column(image):
        moved = np.flatnonzero(np.any(image.positions != a.positions, axis=1))
        energy, f = evaluate(image)
        if (len(moved) > 1 or real_failure) and image.positions[0, 0] < 0:
            f[0] = np.nan
        return energy, f

    local.evaluate = fail_group_or_column
    out, stats = Phonons(local, supercell=(1, 1, 1), coloring=True).run(a, return_stats=True)
    assert out.failed == real_failure
    assert stats.failed == int(real_failure)
    if real_failure:
        assert "0x-" in out.error
    else:
        assert stats.evaluations == 201


def test_first_disjoint_periodic_pair(local):
    # A periodic four-hop support contains 33 consecutive sites. A ring of
    # 65 has no disjoint pair. With 66 sites diametrically opposite sites fit.
    assert coloring.plan(local, chain(65), range(65), .01) is None
    _, groups = coloring.plan(local, chain(66), range(66), .01)
    assert groups == [[i, i + 33] for i in range(33)]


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
