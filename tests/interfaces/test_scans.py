"""Public ASE comparisons and analytic static response laws."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, Hookean
from ase.eos import EquationOfState
from ase.stress import get_elasticity_tensor
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.scans import elastic_tensor, equation_of_state, evaluate_frames, fit_eos


@pytest.fixture(scope="module")
def model():
    return load(export_model(make_model()), radial="exact")


class Solid:
    """A quadratic in inverse length or its square, with a linear stress law."""

    def __init__(self, reference, exponent=1 / 3):
        self.cell = reference.cell.array
        self.x = reference.get_volume() ** -exponent
        self.exponent = exponent
        self.calls = []

    def compute(self, group, *, forces, stress):
        self.calls.append((len(group), forces, stress))
        x = np.array([a.get_volume() ** -self.exponent for a in group])
        result = {"energy": 20 * (x / self.x - 1) ** 2 - 4}
        if stress:
            f = np.linalg.solve(self.cell, np.array([a.cell.array for a in group]))
            result["stress"] = f + f.swapaxes(1, 2) - 2 * np.eye(3)
        return result


@pytest.mark.parametrize("eos, exponent", [("sj", 1 / 3), ("birchmurnaghan", 2 / 3)])
def test_minimum_and_derivatives(eos, exponent):
    a = sample_structures()[0]
    solid = Solid(a, exponent)
    v = a.get_volume()
    r = equation_of_state(solid, a, eos=eos, batch_size=4)
    assert solid.calls == [(4, False, False), (4, False, False), (3, False, False)]
    assert r.v0 == pytest.approx(v, abs=2.e-10)
    assert r.e0 == pytest.approx(-4)
    assert r.bulk_modulus == pytest.approx(40 * exponent ** 2 / v)
    assert r.bulk_derivative == pytest.approx(2 + 3 * exponent)
    np.testing.assert_allclose(r.energy(r.volumes), r.energies, atol=1.e-12, rtol=0)
    assert abs(r.pressure(v)) < 1.e-12
    h = v * 1.e-5
    assert (r.pressure(v - h) - r.pressure(v + h)) * v / (2 * h) == pytest.approx(r.bulk_modulus)
    for method in (r.pressure, r.energy):
        with pytest.raises(ValueError, match="volume"):
            method([v, 0])
    if eos == "sj":
        ref = EquationOfState(r.volumes, r.energies).fit()
        np.testing.assert_allclose([r.v0, r.e0, r.bulk_modulus], ref, atol=1.e-9, rtol=1.e-10)


def test_missing_minimum_and_inputs():
    a = sample_structures()[0]
    solid = Solid(a)
    for kwargs in ({"eps": 1}, {"eps": np.inf}, {"npoints": 3}, {"npoints": 5.5}, {"eos": "typo"}):
        with pytest.raises(ValueError):
            equation_of_state(solid, a, **kwargs)
    for v, e in [([1, 2, 3, 3], [0] * 4), ([0, 1, 2, 3], [0] * 4),
                 ([1, 2, 3, 4], [0] * 3), ([1, 2, 3, 4], [0, 1, 2, np.nan])]:
        with pytest.raises(ValueError):
            fit_eos(v, e)
    v = np.linspace(8, 11, 11)
    for y in [np.zeros_like(v), v ** (-1 / 3), -(v ** (-1 / 3) - 0.47) ** 2]:
        with pytest.raises(ValueError, match="minimum"):
            fit_eos(v, y)
    with pytest.raises(ValueError):
        elastic_tensor(solid, Atoms("H"))
    with pytest.raises(ValueError):
        elastic_tensor(solid, a, h=-0.001)
    assert not solid.calls


def test_elastic_off_diagonal_and_fractional_geometry(model):
    a = sample_structures()[0]
    orig = a.copy()
    a.calc = TurboMACECalculator(model)
    reference = get_elasticity_tensor(a, h=0.001)
    a = orig.copy()
    a.calc = calc = TurboMACECalculator(model)
    tensor = elastic_tensor(model, a, batch_size=4)
    np.testing.assert_allclose(tensor, reference, atol=2.e-10, rtol=1.e-10)
    reused = elastic_tensor(model, a, skin=0.25)
    np.testing.assert_allclose(reused, reference, atol=2.e-10, rtol=1.e-10)
    assert model._skin_nl.n_builds < 18
    assert a == orig and a.calc is calc
    solid = Solid(a)
    full = elastic_tensor(solid, a)
    shear = elastic_tensor(solid, a, symmetric=True, batch_size=5)
    np.testing.assert_allclose(full, shear, rtol=0, atol=1.e-11)
    assert shear[0, 1, 0, 1] == pytest.approx(1.)
    assert shear[0, 0, 0, 0] == pytest.approx(2.)
    assert solid.calls == [(18, False, True), (5, False, True), (5, False, True), (2, False, True)]


def test_ragged_frames_with_constraints_and_existing_calculators(model):
    frames = sample_structures()
    frames[0].set_constraint(FixAtoms([1, 2]))
    frames[2].set_constraint(Hookean(0, 1, k=0.5, rt=0.1))
    for a in frames:
        a.calc = TurboMACECalculator(model)
    sources = [a.calc for a in frames]
    out = evaluate_frames(model, frames, forces=True, stress=True, batch_size=4, max_atoms=6)
    assert out.calls == 2
    assert [a.calc for a in frames] == sources
    for i, a in enumerate(frames):
        assert not a.calc.results
        np.testing.assert_allclose(out.energies[i], a.get_potential_energy(), atol=1.e-11, rtol=0)
        np.testing.assert_allclose(out.forces[i], a.get_forces(), atol=1.e-10, rtol=0)
        np.testing.assert_allclose(out.stresses[i], a.get_stress(voigt=False), atol=1.e-11, rtol=0)
    raw = evaluate_frames(model, frames, apply_constraint=False)
    assert raw.forces is None and raw.stresses is None
    np.testing.assert_allclose(raw.energies, model.compute(frames)["energy"], atol=1.e-11, rtol=0)
    assert raw.energies[-1] < out.energies[-1]
    assert evaluate_frames(model, frames[0]).energies.shape == (1,)


def test_iterator_snapshots_and_limits(model):
    a = sample_structures()[1]

    def generator():
        for i in range(4):
            a.positions[0, 0] = 0.1 * i
            yield a

    ref = model.compute([p.copy() for p in generator()])["energy"]
    out = evaluate_frames(model, generator(), max_atoms=5)
    assert out.calls == 2
    np.testing.assert_allclose(out.energies, ref, rtol=0, atol=1.e-11)
    assert evaluate_frames(model, [], stress=True).stresses.shape == (0, 3, 3)
    for bad in (0, -1, True, 4.5):
        with pytest.raises(ValueError):
            evaluate_frames(model, [a], batch_size=bad)
    with pytest.raises(ValueError, match="frame"):
        evaluate_frames(model, [Atoms()])
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_frames(model, [a], skin=0.3, batch_size=2)
    with pytest.raises(ValueError, match="skin"):
        evaluate_frames(model, [a], skin=-0.1)
    with pytest.raises(ValueError, match="stress"):
        evaluate_frames(model, Atoms("H"), stress=True)


def test_surface_references_and_unequal_faces(model):
    from turbomace.scans import surface_energies

    a = sample_structures()[1]
    b = a.repeat((2, 1, 1))
    b.positions[-1] += .2
    bulk = a.copy()
    bulk.positions[1] -= .2
    res = surface_energies(model, [a, b], bulk=bulk, batch_size=2)
    e = model.compute([a, b, bulk])["energy"]
    area = np.linalg.norm(np.cross(a.cell[0], a.cell[1]))
    np.testing.assert_allclose(res.areas, [area, 2 * area])
    np.testing.assert_allclose(res.excess, (e[:2] - e[2] * np.array([1, 2])) / (2 * res.areas), atol=1.e-12)
    b.numbers[0] = 6
    with pytest.raises(ValueError, match="stoichiometry"):
        surface_energies(model, b, bulk=bulk)
    with pytest.raises(ValueError, match="chemical potential"):
        surface_energies(model, b, chemical_potentials={"H": 0., "O": 0.})
    mu = {"H": -1., "O": -2., "C": -3.}
    single = surface_energies(model, b, chemical_potentials=mu, faces=1)
    np.testing.assert_allclose(single.references, [sum(mu[z] for z in b.get_chemical_symbols())])
    np.testing.assert_allclose(single.excess, (single.energies - single.references) / (2 * area))


def test_rigid_adsorbate_and_fault(model):
    from turbomace.scans import adsorption_grid, stacking_fault_grid

    a = sample_structures()[0]
    orig = a.copy()
    a.set_constraint(FixAtoms([0]))
    ids = [-2, -1]
    v = a.cell.array[[1, 2]] / 3
    points = []
    for i, j in np.ndindex(3, 4):
        p = a.copy()
        p.positions[ids] += v[0] * i / 3 + v[1] * j / 4
        points.append(p)
    expected = model.compute(points)["energy"].reshape(3, 4)
    kwargs = {"shape": (3, 4), "vectors": v, "axes": (1, 2), "batch_size": 5}
    grid = adsorption_grid(model, a, ids, reference=-1., **kwargs)
    np.testing.assert_allclose(grid.energies, expected, rtol=0, atol=2.e-10)
    np.testing.assert_allclose(grid.values, expected + 1., rtol=0, atol=2.e-10)
    np.testing.assert_allclose(grid.shifts[2, 3], v[0] * 2 / 3 + v[1] * 3 / 4)
    assert expected[grid.minimum] == pytest.approx(expected.min())
    mask = np.arange(len(a)) >= len(a) - 2
    twin = stacking_fault_grid(model, a, mask, **kwargs)
    single = stacking_fault_grid(model, a, ids, faults=1, **kwargs)
    area = np.linalg.norm(np.cross(a.cell[1], a.cell[2]))
    np.testing.assert_allclose(single.values, (expected - expected[0, 0]) / area, atol=1.e-11)
    np.testing.assert_array_equal(single.values, 2 * twin.values)
    assert a == orig and a.calc is None
    a.pbc[0] = False
    slit = stacking_fault_grid(model, a, ids, shape=(3, 1), axes=(1, 2))
    np.testing.assert_allclose(slit.values * area, slit.energies - slit.energies[0, 0])


def test_invalid_shifts_and_planes(model):
    from turbomace.scans import adsorption_grid, stacking_fault_grid

    a = sample_structures()[0]
    for ids in ([], [3, 3], [0, -len(a)], [False], [1.5], [-30], np.arange(len(a))):
        with pytest.raises(ValueError, match="moving"):
            adsorption_grid(model, a, ids)
    for kwargs in ({"axes": (0, 0)}, {"shape": (0, 2)}, {"vectors": np.eye(3)},
                   {"vectors": [a.cell[0], a.cell[2]]}, {"faults": 0}, {"faults": None}):
        with pytest.raises(ValueError):
            stacking_fault_grid(model, a, [0], **kwargs)
    a.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="constraint"):
        adsorption_grid(model, a, 0, shape=(2, 1))


def test_exact_repeat_scan_preserves_full_cell_units(model, monkeypatch):
    from ase.build import bulk

    a = bulk("C", "diamond", a=4.57, cubic=True) * (2, 2, 2)
    original = a.copy()
    actual_compute = model.compute
    sizes = []

    def record(group, **kw):
        sizes.extend(map(len, group))
        return actual_compute(group, **kw)

    monkeypatch.setattr(model, "compute", record)
    full = equation_of_state(model, a, eps=.10, reduce_repeats=False)
    tensor = elastic_tensor(model, a, reduce_repeats=False)
    assert sizes == [64] * (11 + 18)
    sizes.clear()
    reduced = equation_of_state(model, a, eps=.10)
    stress = elastic_tensor(model, a)
    assert sizes == [8] * (11 + 18)
    np.testing.assert_allclose(reduced.volumes, full.volumes, rtol=2.e-15)
    np.testing.assert_allclose(reduced.energies, full.energies, rtol=1.e-12)
    np.testing.assert_allclose([reduced.v0, reduced.e0, reduced.bulk_modulus, reduced.bulk_derivative],
                               [full.v0, full.e0, full.bulk_modulus, full.bulk_derivative], rtol=2.e-10)
    np.testing.assert_allclose(stress, tensor, rtol=1.e-9, atol=1.e-10)
    assert a == original


def test_no_basis_for_altered_repeats_or_system_inputs(model, monkeypatch):
    from ase.build import bulk
    from turbomace.scans import _scan_basis

    a = bulk("C", "diamond", a=4.57, cubic=True) * (2, 2, 2)
    assert _scan_basis(model, a, True)[1] == 8
    assert _scan_basis(Solid(a), a, True)[0] is a
    bad = a.copy()
    bad.positions[-1, 0] = np.nextafter(bad.positions[-1, 0], np.inf)
    assert _scan_basis(model, bad, True)[0] is bad
    bad = a.copy()
    bad.numbers[-1] = 8
    assert _scan_basis(model, bad, True)[0] is bad
    bad = a.copy()
    bad.pbc[1] = False
    assert _scan_basis(model, bad, True)[0] is bad
    bad = a.copy()
    bad.set_constraint(FixAtoms([1]))
    assert _scan_basis(model, bad, True)[0] is bad
    for field, value in [("takes_system_inputs", True), ("dispersion", object()),
                         ("_hx_id", 0), ("_head_id", 0), ("precision", "fp32")]:
        with monkeypatch.context() as m:
            m.setattr(model, field, value)
            assert _scan_basis(model, a, True)[0] is a


def test_stream_is_lazy_and_yields_independent_checked_batches(model):
    from turbomace.scans import iter_frame_batches

    a = sample_structures()[0]
    a.set_constraint(FixAtoms([1]))
    reads = []

    def stream():
        for i in range(5):
            reads.append(i)
            a.positions[0, 0] = .05 * i
            yield a
        raise RuntimeError("end of data")

    gen = iter_frame_batches(model, stream(), batch_size=2, forces=True, stress=True)
    assert not reads
    first = next(gen)
    assert reads == [0, 1] and first.calls == 1
    snapshots = first.energies.copy(), first.forces[0].copy(), first.stresses.copy()
    second = next(gen)
    assert reads == [0, 1, 2, 3] and second.calls == 1
    with pytest.raises(RuntimeError, match="end of data"):
        next(gen)
    for stored, now in zip(snapshots, (first.energies, first.forces[0], first.stresses), strict=True):
        np.testing.assert_array_equal(stored, now)
    frames = []
    for i in range(4):
        a.positions[0, 0] = .05 * i
        frames.append(a.copy())
    reference = evaluate_frames(model, frames, forces=True, stress=True, batch_size=1)
    np.testing.assert_allclose(np.r_[first.energies, second.energies], reference.energies, atol=1.e-11)
    np.testing.assert_allclose(first.forces + second.forces, reference.forces, atol=1.e-10)
    np.testing.assert_allclose(np.r_[first.stresses, second.stresses], reference.stresses, atol=1.e-10)
    assert list(iter_frame_batches(model, [])) == []
    single, = iter_frame_batches(model, a)
    assert single.energies.shape == (1,) and single.forces is single.stresses is None


def test_stream_rejects_invalid_values_before_yielding():
    from turbomace.scans import iter_frame_batches

    class Broken:
        def compute(self, group, **options):
            return {"energy": np.full(len(group), np.nan)}

    with pytest.raises(ValueError, match="non-finite"):
        next(iter_frame_batches(Broken(), sample_structures(), batch_size=1))


@pytest.mark.parametrize("symmetric", [False, True])
def test_signed_strain_orbits_match_full_ordered_and_symmetric_probes(model, monkeypatch, symmetric):
    from ase.build import bulk

    actual_compute = model.compute
    sizes = []

    def record(group, **kw):
        sizes.extend(map(len, group))
        return actual_compute(group, **kw)

    monkeypatch.setattr(model, "compute", record)
    for a, expected in [(bulk("C", "diamond", cubic=True), 3),
                        (bulk("C", "fcc", a=4., cubic=True), 3),
                        (bulk("C", "hcp", a=2.8, c=4.1), None)]:
        full = elastic_tensor(model, a, symmetric=symmetric)
        sizes.clear()
        reduced = elastic_tensor(model, a, symmetric=symmetric, symmetry=True, batch_size=2)
        np.testing.assert_allclose(reduced, full, rtol=1.e-9, atol=1.e-10)
        assert len(sizes) < (12 if symmetric else 18)
        if expected is not None:
            assert len(sizes) == expected


def test_strain_symmetry_fallback():
    from ase.build import bulk

    ref = bulk("C", "diamond", cubic=True)
    for reason in ["field", "defect", "constraint", "partial"]:
        a = ref.copy()
        if reason == "field":
            a.info["external_field"] = [0., 0., .01]
        elif reason == "defect":
            a.rattle(.01, seed=45)
        elif reason == "constraint":
            a.set_constraint(FixAtoms([0]))
        else:
            a.pbc[0] = False
        model = Solid(a)
        elastic_tensor(model, a, symmetry=True)
        assert model.calls == [(18, False, True)]
    with pytest.raises(ValueError, match="symprec"):
        elastic_tensor(model, a, symmetry=True, symprec=0.)


def test_symmetry_tracks_site_labels_and_large_bases():
    from ase.build import bulk

    cell = bulk("C", "fcc", a=4., cubic=True)
    cell.set_array("site_label", np.arange(len(cell)))
    distinct = Solid(cell)
    elastic_tensor(distinct, cell, symmetry=True)
    # Reflections preserve each face centre. Axis exchanges swap labels.
    assert distinct.calls == [(12, False, True)]
    large = bulk("C", "fcc", a=4., cubic=True) * (2, 2, 2)
    model = Solid(large)
    tensor = elastic_tensor(model, large, symmetry=True)
    assert model.calls == [(3, False, True)]
    np.testing.assert_allclose(tensor, elastic_tensor(model, large), atol=1.e-11)


@pytest.mark.parametrize("axis", [0, 2])
def test_strain_symmetry_keeps_the_direction_of_atomic_moments(axis):
    """A crystal with equal moments along one axis is not cubic. Comparing only their components, the search took the
    modulus along the moments from a strain across them, or the reverse."""
    from ase.build import bulk

    class Magnet(Solid):
        """Magnetoelastic: a strain along the moments adds a stress along them."""

        def compute(self, group, **options):
            result = super().compute(group, **options)
            for a, stress in zip(group, result["stress"]):
                for m in a.arrays["moments"]:
                    stress += m @ stress @ m * np.outer(m, m)
            return result

    cell = bulk("Fe", cubic=True)
    cell.set_array("moments", np.tile(np.eye(3)[axis], (2, 1)))
    model = Magnet(cell)
    full = elastic_tensor(model, cell)
    model.calls.clear()
    np.testing.assert_allclose(elastic_tensor(model, cell, symmetry=True), full, atol=1.e-11)
    assert model.calls == [(18, False, True)]
    cell.arrays["moments"][:] = 0.  # no direction left
    model.calls.clear()
    elastic_tensor(model, cell, symmetry=True)
    assert model.calls == [(3, False, True)]


@pytest.mark.parametrize("surface", ["square", "triangular"])
def test_grid_equivalence_on_periodic_surfaces(model, surface):
    from ase.build import add_adsorbate, fcc100, fcc111
    from turbomace.scans import adsorption_grid, stacking_fault_grid

    build = fcc100 if surface == "square" else fcc111
    slab = build("C", size=(2, 2, 3), a=4.05, vacuum=6.)
    slab.set_constraint(FixAtoms(mask=slab.get_tags() == 3))
    original = slab.copy()
    guest = slab.copy()
    add_adsorbate(guest, "H", 2., "hollow" if surface == "square" else "ontop")
    for fn, a, moving in [(adsorption_grid, guest, -1), (stacking_fault_grid, slab, slab.get_tags() == 1)]:
        for shape, vectors in [((6, 6), None), ((5, 3), slab.cell.array[:2] / 2)]:
            options = {"shape": shape, "vectors": vectors, "batch_size": 7}
            full = fn(model, a, moving, **options)
            reduced = fn(model, a, moving, symmetry=True, **options)
            assert full.evaluations == np.prod(shape)
            assert 1 < reduced.evaluations < full.evaluations
            np.testing.assert_allclose(reduced.energies, full.energies, atol=3.e-10, rtol=1.e-11)
            np.testing.assert_allclose(reduced.values, full.values, atol=3.e-10, rtol=1.e-11)
            np.testing.assert_array_equal(reduced.shifts, full.shifts)
            if surface == "square" and shape == (6, 6):
                assert reduced.evaluations == 3
    assert slab == original


def test_rigid_symmetry_rejects_broken_periods_and_distinct_inputs(model):
    from ase.build import add_adsorbate, fcc100
    from turbomace.scans import adsorption_grid

    slab = fcc100("C", size=(2, 2, 2), a=4.05, vacuum=6.)
    add_adsorbate(slab, "H", 1.8, "hollow")
    base = {"moving": -1, "shape": (4, 4), "symmetry": True}
    assert adsorption_grid(model, slab, **base).evaluations == 3
    for reason in ("field", "partial", "rattle", "labels", "moments"):
        a = slab.copy()
        if reason == "field":
            a.info["external_field"] = [0., 0., 1.]
        elif reason == "partial":
            a.pbc[1] = False
        elif reason == "rattle":
            a.rattle(.0001, seed=61)
        elif reason == "labels":
            a.set_array("label", np.arange(len(a)))
        else:
            a.set_array("moments", np.tile([1., 0., 0.], (len(a), 1)))
        potential = Solid(a) if reason in ("labels", "moments") else model
        sampled = adsorption_grid(potential, a, **base)
        assert sampled.evaluations == 16
    slab.set_constraint(FixAtoms([len(slab) - 1]))
    with pytest.raises(ValueError, match="constraint"):
        adsorption_grid(model, slab, **base)
    with pytest.raises(ValueError, match="symprec"):
        adsorption_grid(model, slab, symprec=-1.e-6, **base)


@pytest.mark.parametrize("eos", ["sj", "birchmurnaghan"])
def test_pressure_is_exact_on_a_wide_scan(eos):
    from ase.units import GPa

    v = np.linspace(12., 18., 11)
    fit = fit_eos(v, .035 * (v - 15.)**2, eos=eos)
    p = np.array([[-1., 0., .5], [1.5, 2.5, 3.]])
    volumes = fit.volume_at_pressure(p)
    np.testing.assert_allclose(fit.pressure(volumes) / GPa, p, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(fit.volume_at_pressure(np.zeros_like(p)), np.full_like(p, fit.v0), atol=1.e-12)
    assert fit.volume_at_pressure(0.) == pytest.approx(fit.v0)
    assert fit.modulus(fit.v0) == pytest.approx(fit.bulk_modulus)
    dv = volumes * 1.e-5
    slope = (fit.pressure(volumes + dv) - fit.pressure(volumes - dv)) / (2 * dv)
    np.testing.assert_allclose(-volumes * slope, fit.modulus(volumes), rtol=1.e-8)
    with pytest.raises(ValueError, match="flat index 2"):
        fit.volume_at_pressure([0., 2., 300.])
    with pytest.raises(ValueError, match="finite"):
        fit.volume_at_pressure([np.nan])


def test_surface_scans_verify_the_moving_subset_before_reducing(model, monkeypatch):
    from ase.build import bulk, fcc100
    from turbomace.scans import adsorption_grid, stacking_fault_grid, surface_energies

    base = fcc100("C", size=(1, 1, 3), a=4.05, vacuum=7.)
    slab = base * (3, 2, 1)
    bulk_cell = bulk("C", "fcc", a=4.05, cubic=True) * (2, 2, 1)
    slab.set_constraint(FixAtoms(mask=slab.get_tags() == 3))
    calls = []
    compute = model.compute

    def record(group, **kw):
        calls.extend(map(len, group))
        return compute(group, **kw)

    monkeypatch.setattr(model, "compute", record)
    reduced = surface_energies(model, slab, bulk=bulk_cell)
    assert calls == [4, 3]
    full = surface_energies(model, slab, bulk=bulk_cell, reduce_repeats=False)
    assert calls[-2:] == [16, 18]
    for k in ("energies", "references", "areas", "excess"):
        np.testing.assert_allclose(getattr(reduced, k), getattr(full, k), atol=1.e-11, rtol=0)
    top = slab.get_tags() == 1
    for fn in (adsorption_grid, stacking_fault_grid):
        for symmetry in (False, True):
            calls.clear()
            grid = fn(model, slab, top, shape=(6, 4), symmetry=symmetry)
            assert calls == [3] * grid.evaluations
            assert grid.evaluations < 24 if symmetry else grid.evaluations == 24
            whole = fn(model, slab, top, shape=(6, 4), reduce_repeats=False)
            assert calls[-24:] == [18] * 24
            np.testing.assert_array_equal(grid.shifts, whole.shifts)
            np.testing.assert_allclose(grid.energies, whole.energies, atol=1.e-10, rtol=0)
            np.testing.assert_allclose(grid.values, whole.values, atol=1.e-10, rtol=0)
    calls.clear()
    adsorption_grid(model, slab, np.flatnonzero(top)[0], shape=(2, 2), vectors=base.cell.array[:2])
    assert calls == [18] * 4
    with pytest.raises(ValueError, match="constraint"):
        adsorption_grid(model, slab, ~top, shape=(2, 2))
    slab.positions[-1, 2] += 1.e-12
    calls.clear()
    stacking_fault_grid(model, slab, top, shape=(2, 2))
    assert calls == [18] * 4


@pytest.mark.parametrize("eos, power", [("sj", 1 / 3), ("birchmurnaghan", 2 / 3)])
def test_pressure_round_trip_at_both_stable_measured_boundaries(eos, power):
    from turbomace.units import GPa

    for v0, step in [(10., .2), (100., 1.), (12.5, .5), (20., 1.e-4)]:
        volumes = np.linspace(v0 - step, v0 + step, 11)
        x = volumes**-power
        fit = fit_eos(volumes, 1.e4 * (x - x[5])**2, eos=eos)
        assert np.all(fit.modulus(volumes) > 0)
        pressures = fit.pressure(volumes) / GPa
        np.testing.assert_allclose(fit.volume_at_pressure(pressures), volumes, rtol=3.e-15)
        for i in (0, -1):
            assert fit.volume_at_pressure(fit.pressure(volumes[i]) / GPa) == pytest.approx(volumes[i], rel=3.e-15)
            with pytest.raises(ValueError, match="no stable"):
                fit.volume_at_pressure(pressures[i] * 1.0001)


def _ionic_model():
    from support.stub_model import StubModel

    class SoftIon(StubModel):
        """One position sets the strain energy, another can fully relax."""

        r_max = .1

        def __init__(self):
            super().__init__()
            self.batches = []
            self.stress_frames = []

        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1, **kw):
            self.batches.append(n_systems)
            target = positions.new_tensor([[1., 0., 0.], [0., 2., 1.]])
            d = positions - target[(species == 1).long()]
            x = positions[:, 0]
            # A cubic-in-inverse-length volume law for the constrained atom.
            anchor = species == 6
            d[anchor, 0] = 1. - 1. / x[anchor]
            energies = .5 * (d**2).sum(1)
            d[anchor, 0] /= x[anchor]**2
            return {"energy": positions.new_zeros(n_systems).index_add_(0, system.long(), energies),
                    "forces": -d, "dE_dstrain": positions.new_zeros((n_systems, 3, 3))}

        def compute(self, group, **options):
            # Fixed-cell quenches have no stress. Only the elastic fit
            # should request a final stress pass.
            assert options["stress"]
            self.stress_frames.extend(group)
            stress = []
            for a in group:
                x = a.positions
                g = x - [[1., 0., 0.], [0., 2., 1.]]
                g[0, 0] = (1. - 1. / x[0, 0]) / x[0, 0]**2
                stress.append(x.T @ g / a.get_volume())
            return {"energy": np.zeros(len(group)), "stress": np.array(stress)}

    return SoftIon()


def test_relaxed_volume_scan_batches_all_probes_and_keeps_converged_energies():
    from turbomace.scans import IonicRelaxation

    model = _ionic_model()
    ref = Atoms("CH", positions=[[1., 0., 0.], [.5, 1., .5]], cell=[4.] * 3, pbc=True, constraint=FixAtoms([0]))
    target = IonicRelaxation(fmax=1.e-8, steps=80)
    fit = equation_of_state(model, ref, relax=target, batch_size=4)
    assert max(model.batches) == 4 and not model.stress_frames
    assert fit.v0 == pytest.approx(64., abs=1.e-9)
    assert fit.e0 == pytest.approx(0., abs=1.e-11)
    assert fit.bulk_modulus == pytest.approx(1. / 576, abs=1.e-11)
    assert not np.shares_memory(ref.positions, fit.relaxed[0].positions)
    for a, v, e in zip(fit.relaxed, fit.volumes, fit.energies, strict=True):
        assert a.get_volume() == pytest.approx(v)
        assert a.get_potential_energy() == e
        np.testing.assert_allclose(a.positions[1], [0., 2., 1.], atol=1.e-8, rtol=0)
        np.testing.assert_allclose(a.positions[0], [(v / 64)**(1/3), 0., 0.])
    assert ref.positions[1, 0] == .5
    with pytest.raises(RuntimeError, match="sample 0"):
        equation_of_state(model, ref, relax=IonicRelaxation(steps=1))
    with pytest.raises(TypeError, match="IonicRelaxation"):
        equation_of_state(model, ref, relax=True)
    with pytest.raises(ValueError, match="fmax"):
        IonicRelaxation(fmax=0.)


def test_relaxed_stress_uses_internal_stationarity_and_all_signed_probes():
    from turbomace.scans import IonicRelaxation

    model = _ionic_model()
    ref = Atoms("CH", positions=[[1., 0., 0.], [0., 2., 1.]], cell=[4.] * 3, pbc=True, constraint=FixAtoms([0]))
    clamped = elastic_tensor(model, ref)
    model.stress_frames.clear()
    relaxed = elastic_tensor(model, ref, relax=IonicRelaxation(fmax=1.e-10), symmetry=True, batch_size=6)
    assert len(model.stress_frames) == 18 and max(model.batches) == 6
    assert clamped[1, 1, 1, 1] == pytest.approx(4. / 64.)
    assert abs(relaxed[1, 1, 1, 1]) < 1.e-10
    assert relaxed[0, 0, 0, 0] == pytest.approx(1. / 64., rel=1.e-5)
    assert relaxed[0, 0, 0, 0] == clamped[0, 0, 0, 0]


def test_relax_surface_excess_and_save_only_final_slabs():
    from turbomace.scans import IonicRelaxation, surface_energies

    model = _ionic_model()
    base = Atoms("CH", positions=[[1., 0., 0.], [.4, 1., .6]], cell=[4.] * 3, pbc=True, constraint=FixAtoms([0]))
    slab = base.copy()
    slab.pbc[2] = False
    slab.cell[2, 2] = 16.
    result = surface_energies(model, [slab, slab], bulk=base, relax=IonicRelaxation(fmax=1.e-8))
    assert max(model.batches) == 3 and len(result.relaxed) == 2
    np.testing.assert_allclose(result.excess, 0., atol=1.e-12)
    np.testing.assert_allclose(result.relaxed[0].positions[1], [0., 2., 1.], atol=1.e-8, rtol=0)
    assert result.relaxed[0].cell[2, 2] == 16. and slab.positions[1, 0] == .4


@pytest.mark.parametrize("angle", [0., 31.])
def test_relax_normal_preserves_the_in_plane_grid_and_reference(angle):
    from turbomace.scans import IonicRelaxation, adsorption_grid, stacking_fault_grid

    a = Atoms("CH", positions=[[1., 0., 0.], [.1, 1.8, .25]], cell=[4., 4., 8.], pbc=[True, True, False],
              constraint=FixAtoms([0]))
    a.rotate(angle, "x", rotate_cell=True)
    orig = a.copy()
    normal = np.cross(*a.cell.array[:2]) / 16.
    options = {"shape": (3, 4), "vectors": a.cell.array[:2] / 4, "relax_normal": IonicRelaxation(fmax=1.e-8),
               "symmetry": True, "batch_size": 5}
    for fn in (adsorption_grid, stacking_fault_grid):
        model = _ionic_model()
        grid = fn(model, a, -1, **options)
        assert max(model.batches) == 5 and grid.evaluations == 12
        assert grid.relaxation_steps.shape == grid.energies.shape == (3, 4)
        x = a.positions[1] + grid.shifts
        d = x - [0., 2., 1.]
        dz = (d @ normal)[..., None] * normal
        expected = .5 * ((d - dz)**2).sum(axis=-1)
        np.testing.assert_allclose(grid.energies, expected, atol=1.e-11, rtol=0)
        divisor = 16. if fn is stacking_fault_grid else 1.
        np.testing.assert_allclose(grid.values, (expected - expected[0, 0]) / divisor, atol=1.e-11, rtol=0)
        best = grid.relaxed_minimum
        assert best.get_potential_energy() == grid.energies[grid.minimum]
        np.testing.assert_allclose(best.positions[1], (x - dz)[grid.minimum], rtol=0, atol=1.e-8)
        np.testing.assert_array_equal(best.positions[0], a.positions[0])
        assert a == orig and len(a.constraints) == 1
    with pytest.raises(ValueError, match="stationary"):
        adsorption_grid(model, a, 0, **options)
    a.set_constraint(Hookean(1, 0, 1., rt=1.))
    with pytest.raises(ValueError, match="FixAtoms"):
        stacking_fault_grid(model, a, 1, **options)
