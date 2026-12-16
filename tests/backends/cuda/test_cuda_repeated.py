"""CUDA repeated environments on periodic cells with binary and decimal lattice constants."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.devices import requires_cuda
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module", params=["synthetic", "TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def model(request):
    if request.param == "synthetic":
        from support.helpers import make_model
        from turbomace.export.mace_export import export_model

        source = export_model(make_model(seed=9, zs=(6, 8, 14, 22, 56), r_max=6.0,
                                         num_interactions=2, avg_num_neighbors=50.0))
    else:
        source = os.getenv(request.param)
        if not source:
            pytest.skip(f"set {request.param} to the exported .tmace model")
    return load(source, device="cuda", precision="fp64")


def _graph(model, crystal="Si", *, decimal=False, repeat=6, repeated=True):
    if crystal == "Si":
        unit = bulk("Si", "diamond", a=5.43 if decimal else 5.4375, cubic=True)
    else:
        unit = Atoms("BaTiO3", cell=[3.905 if decimal else 3.90625] * 3, pbc=True, scaled_positions=[
            (0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)])
    g, _, _ = build_graph([unit * repeat], model.r_max, model.species_of)
    if crystal == "BaTiO3":
        assert np.bincount(g.receiver).max() > 64
    if repeated is None:
        return _auto_graph(model, g)
    return model.device_graph(g, repeated=repeated)


def _auto_graph(model, g):
    # Exercise automatic admission, but restore the test environment before
    # any CUDA kernel caches its process-wide reduction mode.
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("TM_DETERMINISTIC", raising=False)
        return model.device_graph(g)


def _check(model, dg):
    got = model.compute_graph(dg, node_energy=True)
    full = model.device_graph(dg, repeated=False)
    full.version = -1  # rebuild independently, including after an in-place mutation
    want = model.compute_graph(full, node_energy=True)
    assert got.keys() == want.keys() == {"energy", "node_energy", "forces", "dE_dstrain"}
    for key, ref in want.items():
        assert np.isfinite(got[key]).all()
        scale = len(dg.positions) if key in ("energy", "dE_dstrain") else 1
        np.testing.assert_allclose(got[key], ref, rtol=1e-10, atol=2e-11 * scale, err_msg=key)
    return getattr(dg._repeated, "plan", None)


@pytest.mark.parametrize("crystal", ["Si", "BaTiO3"])
@pytest.mark.parametrize("decimal", [False, True])
def test_repeated_reuses_plan(model, crystal, decimal):
    dg = _graph(model, crystal, decimal=decimal, repeat=4 if decimal and crystal == "Si" else 6)
    plan = _check(model, dg)
    assert plan is not None
    assert len(plan.inputs[0]) == (2 if crystal == "Si" else 5)
    assert _check(model, dg) is plan


def test_repeated_positions_and_insufficient_repetition(model):
    dg = _graph(model)
    original = _check(model, dg)
    assert original is not None
    # Move the same basis site in every cell. This retains repetitions with nonzero forces.
    dg.positions[::8, 0] += 1 / 64
    moved = _check(model, dg)
    assert moved is not None and moved is not original
    # This tiny displacement splits too many rows in this small cell.
    dg.positions[0, 0] += 1e-6
    assert _check(model, dg) is None


@pytest.mark.parametrize("change", ["version", "species", "shifts"])
def test_repeated_invalidates_plan(model, change):
    dg = _graph(model)
    plan = _check(model, dg)
    assert plan is not None
    if change == "shifts":
        # Opposite periodic images remain opposite, with the same topology version.
        dg.shifts[:, 0] += dg.shifts[:, 0].sign() / 64
    else:
        if change == "species":
            dg.species[0] = int(model.species_of(6))
        dg.version = next_graph_version()
    assert _check(model, dg) is not plan


def test_repeated_asymmetric_fallback(model):
    dg = _graph(model)
    assert _check(model, dg) is not None
    # Removing one directed edge breaks the symmetry needed to expand forces.
    dg.sender, dg.receiver, dg.shifts = dg.sender[:-1], dg.receiver[:-1], dg.shifts[:-1]
    dg.version = next_graph_version()
    assert _check(model, dg) is None


def test_repeated_long_rows(model):
    # A non-power-of-two degree above the shared-memory sort threshold.
    atoms = Atoms("Si", positions=[[0, 0, 0]], cell=[1.875] * 3, pbc=True) * 11
    g, _, _ = build_graph([atoms], model.r_max, model.species_of)
    assert np.bincount(g.receiver).min() > 128
    perm = np.random.default_rng(7).permutation(len(g.sender))
    g.receiver, g.sender, g.shifts = g.receiver[perm], g.sender[perm], g.shifts[perm]
    dg = model.device_graph(g, repeated=True)
    assert _check(model, dg) is not None


def test_repeated_host_updates_and_output_selection(model):
    dg = _graph(model)
    dg.positions = dg.positions.cpu().numpy()
    # Perturb a basis atom periodically. The compressed call must supply every
    # requested output on the original rows, including when forces are omitted.
    dg.positions[::8, 1] += 2 / 64
    plan = _check(model, dg)
    assert plan is not None
    ref = model.compute_graph(model.device_graph(dg, repeated=False), node_energy=True)
    for forces, virial in ((True, False), (False, True), (False, False)):
        got = model.compute_graph(dg, forces=forces, virial=virial, node_energy=True)
        assert dg._repeated.plan is plan
        assert ("forces" in got) == forces and ("dE_dstrain" in got) == virial
        for k in got:
            np.testing.assert_allclose(got[k], ref[k], atol=1e-8, rtol=1e-10)
    dg.positions[-1, 0] += 1.e-6
    assert _check(model, dg) is None


def test_repeated_individual_force(model):
    dg = _graph(model)
    dg.positions[::8, 0] += 1 / 64
    force = model.compute_graph(dg)["forces"][0, 0]
    assert dg._repeated.plan is not None
    step = 1.e-4
    energies = []
    origin = dg.positions.clone()
    for sign in (-1, 1):
        dg.positions = origin.clone()
        dg.positions[0, 0] += sign * step
        energies.append(model.compute_graph(dg, forces=False, virial=False)["energy"][0])
        assert dg._repeated.plan is None
    assert force == pytest.approx((energies[0] - energies[1]) / (2 * step), abs=2.e-5)


@pytest.mark.parametrize("host", [False, True])
def test_auto_waits_then_invalidates(model, host, monkeypatch):
    # Exercise dispatch on non-SM100 CUDA test hardware as well.
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    a = bulk("Si", "diamond", cubic=True, a=5.4375) * 8
    # A repeated motif off the half/quarter lattice keeps delayed admission.
    a.positions[::8, 1] += 1 / 64
    g, *_ = build_graph([a], model.r_max, model.species_of)
    dg = _auto_graph(model, g)
    if host:
        dg.positions = a.positions
    assert getattr(model.device_graph(g, repeated=False), "_repeated", None) is None
    for _ in range(4):
        model.compute_graph(dg)
        assert dg._repeated.plan is None
    assert _check(model, dg) is not None
    assert _check(model, dg) is not None
    dg.positions[-1, 2] += 1 / 64
    out = model.compute_graph(dg)
    assert dg._repeated is None
    full = model.compute_graph(model.device_graph(dg, repeated=False))
    for key in out:
        np.testing.assert_allclose(out[key], full[key], atol=1e-9, rtol=1e-10)

    other = _auto_graph(model, g)
    model.compute_graph(other)
    other.positions[-2, 0] += .001
    model.compute_graph(other)
    assert other._repeated is None
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    assert getattr(model.device_graph(g), "_repeated", None) is None


@pytest.mark.parametrize("crystal,repeat,rows", [("Si", 8, 2), ("BaTiO3", 16, 5)])
def test_auto_decimal_first_call(model, monkeypatch, crystal, repeat, rows):
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    dg = _graph(model, crystal, decimal=True, repeat=repeat, repeated=None)
    if crystal == "Si":
        dg.positions = dg.positions.cpu().numpy()
    plan = _check(model, dg)
    assert plan is not None
    assert len(plan.inputs[0]) == rows
    assert _check(model, dg) is plan

    if crystal == "Si":
        # One ULP must invalidate the cached graph and reject a fresh lattice trial.
        dg.positions[1, 0] = np.nextafter(dg.positions[1, 0], np.inf)
    else:
        # Change image lengths without changing the version or breaking reverse pairs.
        dg.shifts[:, 0] += dg.shifts[:, 0].sign() / 1024
    assert _check(model, dg) is None
    assert dg._repeated is None
    fresh = _auto_graph(model, dg)
    assert _check(model, fresh) is None


def test_repeated_invalid_endpoint(model):
    dg = _graph(model)
    assert _check(model, dg) is not None
    # Editing the last endpoint must invalidate the cache even if the
    # graph version has not yet changed.
    old = dg._repeated.plan
    dg.sender = dg.sender.clone()
    dg.sender[-1] = -1
    with pytest.raises(ValueError, match="invalid atom"):
        model.compute_graph(dg)
    assert dg._repeated.plan is not old


def test_repeated_nonuniform_weighted_seed(model):
    # A vacancy splits the four-hop force groups into several six-hop rows.
    # This particular size also exposed a fixed-point overflow in the MP-0
    # virial. Checking the forces alone missed it by symmetry.
    a = bulk("Si", "diamond", cubic=True, a=5.4375) * 13
    del a[len(a) // 2]
    g, *_ = build_graph([a], model.r_max, model.species_of)
    full = model.device_graph(g, repeated=False)
    grouped = model.device_graph(g, repeated=True)
    for forces, virial in ((True, True), (False, True), (True, False), (False, False)):
        want = model.compute_graph(full, forces=forces, virial=virial, node_energy=True)
        got = model.compute_graph(grouped, forces=forces, virial=virial, node_energy=True)
        assert grouped._repeated.plan.weights is not None
        assert not model.engine.alchemical
        assert got.keys() == want.keys()
        for k, value in got.items():
            scale = len(a) if k in ("energy", "dE_dstrain") else 1
            np.testing.assert_allclose(value, want[k], rtol=1e-10, atol=2e-11 * scale)
        after = model.compute_graph(full, forces=forces, virial=virial, node_energy=True)
        for k, value in after.items():
            np.testing.assert_allclose(value, want[k], rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("case", ["low_symmetry", "multiple_images", "overflow"])
def test_dictionary_repeated(model, case):
    """No grid rounding, even for a skew periodic cell or repeated sender IDs."""
    if case == "multiple_images":
        # +x and -x both land on the same atom with distinct image shifts.
        a = Atoms("Si", cell=[3.498046875, 3.498046875, 4.125], pbc=True,
                  positions=[[0., 0., 0.]]) * (1, 32, 32)
    else:
        a = Atoms("SiCO", cell=[[4.5, .125, .0625], [.25, 4.75, .375], [.015625, .5, 4.25]],
                  pbc=True, positions=[[0, 0, 0], [2.12109375, .75, .875], [1, 2.55859375, 2.375]]) * 8
    if case == "overflow":
        a.rattle(.01, seed=41)
    g, *_ = build_graph([a], model.r_max, model.species_of)
    if case == "multiple_images":
        assert np.count_nonzero(g.sender == g.receiver) >= 2 * len(a)
    dg = model.device_graph(g, repeated=True)
    plan = _check(model, dg)
    if case == "overflow":
        assert plan is None
    else:
        assert len(plan.inputs[0]) == (1 if case == "multiple_images" else 3)
        assert _check(model, dg) is plan


@pytest.mark.parametrize("repeat", [(4, 4, 4), (16, 16, 32)])
def test_auto_extended_range(model, repeat, monkeypatch):
    # The compact 512-atom case and the first size beyond the previous cap.
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    a = bulk("Si", "diamond", cubic=True, a=5.4375) * repeat
    g, *_ = build_graph([a], model.r_max, model.species_of)
    dg = _auto_graph(model, g)
    dg.positions = a.positions
    full = model.device_graph(g, repeated=False)
    assert getattr(full, "_repeated", None) is None
    want = model.compute_graph(full)
    with monkeypatch.context() as patch:
        patch.setenv("TM_DETERMINISTIC", "1")
        assert getattr(model.device_graph(g), "_repeated", None) is None
    # Small cells still wait for reuse. The large regular cell groups immediately.
    if len(a) == 512:
        for _ in range(7):
            model.compute_graph(dg)
            assert dg._repeated.plan is None
    first = model.compute_graph(dg)
    assert len(dg._repeated.plan.inputs[0]) == 2
    for name in want:
        scale = len(a) if name != "forces" else 1
        np.testing.assert_allclose(first[name], want[name], atol=2e-11 * scale, rtol=1e-10)
    # Each call returns owned outputs, including across a packed buffer resize.
    saved = first["forces"].copy()
    for switch in ("TM_CG_LEAN", "TM_PACKED_IO"):
        with monkeypatch.context() as patch:
            patch.setenv(switch, "0")
            direct = model.compute_graph(dg)
        for key in want:
            np.testing.assert_allclose(first[key], direct[key], atol=1e-9, rtol=1e-10)
    if len(a) == 512:
        for forces, virial in ((False, True), (True, False), (False, False), (True, True)):
            out = model.compute_graph(dg, forces=forces, virial=virial)
            assert ("forces" in out) == forces and ("dE_dstrain" in out) == virial
            for key in out:
                np.testing.assert_allclose(out[key], first[key], atol=1e-9, rtol=1e-10)
    dg.positions[0, 0] += 1.e-8
    model.compute_graph(dg)
    assert dg._repeated is None
    np.testing.assert_array_equal(first["forces"], saved)


@pytest.mark.parametrize("cells", [(3, 1, 1), (2, 2, 1)])
def test_repeated_component_limits_per_axis(model, cells):
    # Distort the unit once, then tile its exact binary coordinates.
    a = bulk("Si", "diamond", cubic=True, a=5.4375) * cells
    a.positions += np.random.default_rng(36).integers(-200000, 200001, a.positions.shape) * 2.**-24
    rows = len(a)
    a *= 4
    g, *_ = build_graph([a], model.r_max + 0.012, model.species_of)
    v = np.abs(a.positions[g.receiver] - a.positions[g.sender] + g.shifts)
    assert np.unique(v[v != 0]).size > 511
    widths = [np.unique(x[x != 0]).size for x in v.T]
    dg = model.device_graph(g, repeated=True)
    plan = _check(model, dg)
    if cells == (3, 1, 1):
        assert max(widths) <= 511
        assert len(plan.inputs[0]) == rows
    else:
        assert widths[0] <= 511 and widths[1] <= 511 < widths[2]
        assert plan is None


def test_lattice_cutoff_guard():
    import torch
    from turbomace._repeated import _lattice

    # A tick-space distance of exactly 6 Å is just inside the cutoff
    # after subtracting the original translated positions in float64.
    xyz = torch.tensor([[1.2] * 3, [13 * 1.2, 0., 0.], [18 * 1.2, 0., 0.]],
                       dtype=torch.float64, device="cuda")
    src = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    dst = src.flip(0)
    shifts = xyz.new_zeros((2, 3))
    assert (xyz[2, 0] - xyz[1, 0]).item() < 6.
    assert _lattice(xyz, src, dst, shifts) is None
    xyz[2, 0] = 17 * 1.2
    assert _lattice(xyz, src, dst, shifts) is not None


def test_first_call_species_hint(model, monkeypatch):
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    atoms.numbers[::2] = 6
    np.random.default_rng(4).shuffle(atoms.numbers)
    g, *_ = build_graph([atoms], model.r_max, model.species_of)
    dg = _auto_graph(model, g)
    assert _check(model, dg) is None
    assert dg._repeated is not None and not dg._repeated.grid_tested


@pytest.mark.parametrize("repeat", [4, 8])
def test_crystal_strain_reference_and_cutoff(model, repeat, monkeypatch):
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    atoms = bulk("Si", "diamond", a=5.6, cubic=True) * repeat
    reference = atoms.copy()
    evaluate = model.prepare_crystal_strain(atoms, max_strain=.05)
    atoms.positions[0, 0] += .1
    # Use a fresh neighbour search for each deformation. Compression must
    # include the shell that was outside the unstrained cutoff.
    sizes = []
    for f in (np.eye(3), .95 * np.eye(3), np.array([[1., .02, 0], [0, .99, -.01], [0, 0, 1.02]]),
              np.eye(3)):
        current = reference.copy()
        current.positions[:] = reference.positions @ f
        current.set_cell(reference.cell.array @ f)
        graph, *_ = build_graph([current], model.r_max, model.species_of)
        sizes.append(len(graph.sender))
        want = model.compute_graph(model.device_graph(graph, repeated=False), node_energy=True)
        got = evaluate(f, node_energy=True)
        assert got.keys() == want.keys()
        for key, value in want.items():
            scale = len(current) if key in ("energy", "dE_dstrain") else 1
            np.testing.assert_allclose(got[key], value, atol=scale * 1.e-10, rtol=0)
    assert sizes[1] > sizes[0]
    assert set(evaluate(np.eye(3), forces=False, virial=False)) == {"energy"}


def test_crystal_strain_rejects_invalid_inputs(model):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    for limit in (-.1, np.nan, True, .11, 1j):
        with pytest.raises(ValueError, match="max_strain"):
            model.prepare_crystal_strain(atoms, max_strain=limit)
    evaluate = model.prepare_crystal_strain(atoms)
    for bad in (np.eye(2), np.eye(3) * .97, np.ones((3, 3)) * np.nan, np.eye(3) * 1j):
        with pytest.raises(ValueError):
            evaluate(bad)
    atoms.rattle(.01, seed=2)
    with pytest.raises(ValueError, match="groupable"):
        model.prepare_crystal_strain(atoms)
    atoms.pbc = False
    with pytest.raises(ValueError, match="periodic"):
        model.prepare_crystal_strain(atoms)


def test_auto_crystal_compute(model, monkeypatch):
    from turbomace import _crystal

    calls = []
    original = _crystal.try_crystal

    def counted(*args):
        result = original(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    monkeypatch.setattr(_crystal, "try_crystal", counted)
    ref = bulk("Si", "diamond", a=5.6, cubic=True) * 8
    model.compute(ref)  # establish any process-wide reduction settings first
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    f = np.array([[.95, .001, .002], [.002, .95, 0.], [.005, .004, .95]])
    strained = ref.copy()
    strained.set_cell(ref.cell.array @ f, scale_atoms=True)
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    unit.positions[1] += .025
    for frame in (ref, strained, unit * 8):
        for forces, stress in [(True, True), (False, True), (True, False), (False, False)]:
            monkeypatch.setenv("TM_CRYSTAL_AUTO", "0")
            calls.clear()
            want = model.compute(frame, forces=forces, stress=stress, node_energy=True)
            assert not calls
            monkeypatch.delenv("TM_CRYSTAL_AUTO")
            got = model.compute(frame, forces=forces, stress=stress, node_energy=True)
            assert calls == [True]
            assert got.keys() == want.keys()
            for k, v in want.items():
                np.testing.assert_allclose(got[k], v, atol=1.e-10 * (len(frame) if k == "energy" else 1), rtol=0)
    calls.clear()
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    model.compute(ref)
    monkeypatch.delenv("TM_DETERMINISTIC")
    model.compute([ref])
    model.compute(ref, max_atoms=len(ref))
    assert not calls
    ref.positions[-1, 0] += 1.e-5
    model.compute(ref)
    assert calls == [False]


def test_interleaved_crystal_paths(model, monkeypatch):
    """A cached tiny topology must never alias a different resident plan or local weights."""
    from turbomace import _crystal

    calls = []
    original = _crystal.try_crystal

    def counted(*args):
        output = original(*args)
        calls.append(output is not None)
        return output

    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    monkeypatch.setattr(_crystal, "try_crystal", counted)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    graph, *_ = build_graph([atoms], model.r_max, model.species_of)
    repeated = model.device_graph(graph, repeated=True)
    direct = model.compute_graph(model.device_graph(graph, repeated=False))
    strain = model.prepare_crystal_strain(atoms)
    mobile = np.array([len(atoms) - 1, 0])
    local = model.prepare_local_updates(atoms, mobile)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    monkeypatch.delenv("TM_CRYSTAL_AUTO", raising=False)
    initial = model.compute(atoms)
    basis = model._crystal_basis
    assert calls == [True]
    local(atoms.positions[mobile] + .02)
    moved = atoms.copy()
    f = np.array([[1., .003, -.002], [0., .99, 0.], [.001, 0., 1.]])
    moved.set_cell(moved.cell.array @ f, scale_atoms=True)
    predicted = strain(f)
    actual = model.compute(moved)
    assert calls[-1] and model._crystal_basis is basis
    np.testing.assert_allclose(actual["forces"], predicted["forces"], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(actual["stress"], predicted["dE_dstrain"][0] / moved.get_volume(),
                               rtol=0, atol=1.e-10)
    compact = model.compute_graph(repeated)
    assert repeated._repeated.plan is not None
    fresh = local(atoms.positions[mobile])
    for key in direct:
        for got in (compact, fresh):
            np.testing.assert_allclose(got[key], direct[key], rtol=0, atol=1.e-10 * (
                len(atoms) if key in ("energy", "dE_dstrain") else 1))
    assert abs(initial["energy"] - direct["energy"][0]) < 1.e-10 * len(atoms)
    # Contract far enough to invalidate the basis topology and admit new shells.
    compressed = atoms.copy()
    compressed.set_cell(.88 * atoms.cell.array, scale_atoms=True)
    out = model.compute(compressed)
    assert calls[-1] and model._crystal_basis is not basis
    monkeypatch.setenv("TM_CRYSTAL_AUTO", "0")
    ref = model.compute(compressed)
    np.testing.assert_allclose(out["forces"], ref["forces"], atol=1.e-10, rtol=0)
    np.testing.assert_allclose(out["stress"], ref["stress"], atol=1.e-10, rtol=0)


def test_local_update_boundaries(model):
    atoms = bulk("Si", "diamond", a=5.6, cubic=True) * 8
    atoms.rattle(.003, seed=23)
    active = np.array([len(atoms) - 1, 0])
    # A large enough excursion changes the neighbour list across an image.
    x = atoms.positions[active]
    fn = model.prepare_local_updates(atoms, active, max_displacement=.24)
    active[:] = 0
    ref = atoms.copy()
    atoms.positions[20] += .05
    counts = []
    for dx in (0., .22, -.22, 0.):
        y = x.copy()
        y[:, 0] += (dx, -dx)
        ref.positions[[-1, 0]] = y
        g, *_ = build_graph([ref], model.r_max, model.species_of)
        counts.append(len(g.sender))
        want = model.compute_graph(model.device_graph(g, repeated=False))
        got = fn(y)
        for key in want:
            scale = 1 if key == "forces" else len(atoms)
            np.testing.assert_allclose(got[key], want[key], atol=1.e-10 * scale, rtol=0)
        got["forces"].fill(np.nan)
    assert max(counts) > min(counts)
    for bad in (x + .25, np.full_like(x, np.nan), x[:, 0], x.astype(complex)):
        with pytest.raises(ValueError):
            fn(bad)


def test_local_update_validation_and_full_fallback(model):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    for indices in ([], [1, 1], [True], [-1], [2.5], [len(atoms)]):
        with pytest.raises(ValueError, match="mobile"):
            model.prepare_local_updates(atoms, indices)
    for limit in (True, -.1, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="max_displacement"):
            model.prepare_local_updates(atoms, [1], max_displacement=limit)
    fn = model.prepare_local_updates(atoms, [5, 1])
    atoms.positions[1, 0] += .03
    actual = fn(atoms.positions[[5, 1]])
    np.testing.assert_allclose(actual["forces"], model.compute(atoms)["forces"], atol=1.e-10, rtol=0)


def test_local_update_prunes_only_unreachable_edges():
    from types import SimpleNamespace

    from turbomace._local_updates import _region

    # 0 and 1 may move by 0.16 each. 1--2 has only one mobile end.
    # 2--3 crosses a periodic image with both endpoints frozen.
    x = np.zeros((32, 3))
    x[:5, 0] = [0., 6.31, 12.46, 38.51, 38.45]
    s = np.array([0, 1, 2, 2, 1])
    r = np.array([1, 2, 3, 4, 3])
    shift = np.zeros((len(r), 3))
    shift[:, 0] = [0, 0, -20, -20, -26]
    graph = SimpleNamespace(positions=x, sender=np.r_[s, r], receiver=np.r_[r, s],
                            shifts=np.vstack([shift, -shift]))
    sites, ix, rows = _region(graph, [0, 1], 6., .16)
    np.testing.assert_array_equal(ix, [0, 1, 2, 4])
    np.testing.assert_array_equal(np.flatnonzero(sites), ix)
    np.testing.assert_array_equal(rows, [True, True, False, True, False] * 2)


def test_auto_promotes_verified_basis_only(model, monkeypatch):
    from turbomace import _crystal

    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    monkeypatch.delenv("TM_CRYSTAL_AUTO", raising=False)
    unit = bulk("Si", "diamond", a=5.55, cubic=True)
    atoms = unit * 8
    first = model.compute(atoms, node_energy=True)
    plan = model._crystal_plan
    assert plan is not None
    saved = first["forces"].copy()
    frame = atoms.copy()
    frame.set_cell(.99 * atoms.cell.array, scale_atoms=True)
    # The (3,3,1)/4 shell enters the cutoff. Eligibility alone cannot
    # certify its distance, so this frame must run the exact edge guard.
    assert not plan.match(frame, model.r_max)[1]
    updates = unit.copy()
    updates.positions[3, 1] += .01

    def unexpected(*args):
        pytest.fail("promoted input repeated the full classification")

    with monkeypatch.context() as checked:
        checked.setattr(_crystal, "_motif", unexpected)
        for current in (atoms, frame, updates * 8, atoms):
            got = model.compute(current, node_energy=True)
            g, *_ = build_graph([current], model.r_max, model.species_of)
            full = model.compute_graph(model.device_graph(g, repeated=False), node_energy=True)
            assert abs(got["energy"] - full["energy"][0]) < len(current) * 1.e-10
            for key in ("forces", "node_energy"):
                np.testing.assert_allclose(got[key], full[key], atol=1.e-10, rtol=0)
            np.testing.assert_allclose(got["stress"], full["dE_dstrain"][0] / current.get_volume(),
                                       atol=1.e-10, rtol=0)
    np.testing.assert_array_equal(first["forces"], saved)

    for change in ("position", "species", "pbc", "cutoff"):
        changed = atoms.copy()
        if change == "position":
            changed.positions[-1, 2] = np.nextafter(changed.positions[-1, 2], np.inf)
        elif change == "species":
            changed.numbers[-1] = 6
        elif change == "pbc":
            changed.pbc[1] = False
        else:
            changed.set_cell(np.eye(3) * (8 * 24 / np.sqrt(19)), scale_atoms=True)
        assert _crystal.try_crystal(model, changed, True, True, False) is None

    # A periodic composition change is eligible again, but the old plan
    # and the graph carrying its species must not survive reclassification.
    other = atoms.copy()
    other.numbers[::8] = 6
    got = model.compute(other)
    assert model._crystal_plan is not plan
    monkeypatch.setenv("TM_CRYSTAL_AUTO", "0")
    full = model.compute(other)
    np.testing.assert_allclose(got["forces"], full["forces"], atol=1.e-10, rtol=0)


@pytest.mark.parametrize("kind", ["slab", "vacancy", "partial"])
def test_unequal_periods(model, monkeypatch, kind):
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    if kind == "slab":
        unit *= (1, 1, 3)
        unit.center(vacuum=1.2, axis=2)
        unit.pbc[2] = False
        repeats = (16, 16, 1)
    elif kind == "vacancy":
        unit *= (2, 2, 2)
        del unit[15]
        repeats = (5, 6, 7)
    else:
        unit *= (2, 2, 1)
        unit.numbers[[1, 4, 13, 21]] = 6
        unit.rattle(.01, seed=3)
        repeats = (8, 6, 6)
    a = unit * repeats
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    monkeypatch.delenv("TM_CRYSTAL_AUTO", raising=False)
    model.compute(a, skin=0.)  # initialise process-wide reduction settings
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    model.compute(a)
    plan = model._crystal_plan
    assert plan.reference[:2] == (repeats, len(unit))
    changed = a.copy()
    changed.set_cell(a.cell.array @ np.diag([.999, 1., 1.]), scale_atoms=True)
    moved = unit.copy()
    moved.positions[3] += .01
    frames = [a, changed, moved * repeats]
    if kind == "slab":
        # With this small gap, closing the slab adds neighbours across z.
        closed = a.copy()
        closed.pbc[2] = True
        frames.extend((closed, a))
    for frame in frames:
        out = model.compute(frame, node_energy=True)
        assert model._crystal_plan is not None
        with monkeypatch.context() as control:
            control.setenv("TM_CRYSTAL_AUTO", "0")
            full = model.compute(frame, node_energy=True, skin=0.)
        for key, value in full.items():
            np.testing.assert_allclose(out[key], value, atol=1.e-10 * (len(frame) if key == "energy" else 1), rtol=0)


def test_static_defect_promotion(model, monkeypatch):
    from turbomace import _crystal

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 16
    del a[len(a) // 2]
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    monkeypatch.setattr(model, "_auto_nl", None, raising=False)
    monkeypatch.setattr(model, "_auto_probe", None, raising=False)
    monkeypatch.delenv("TM_CRYSTAL_AUTO", raising=False)
    monkeypatch.delenv("TM_PACKED_IO", raising=False)
    monkeypatch.delenv("TM_ASE_DEVICE_LIST", raising=False)
    full = model.compute(a, skin=0., node_energy=True)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    for _ in range(4):
        model.compute(a)
    ref = model._auto_nl._ref
    assert "subset_plan" not in ref
    out = model.compute(a, node_energy=True)
    plan = ref["subset_plan"]
    assert len(plan.inputs[0]) < len(a) // 4
    for key, value in full.items():
        np.testing.assert_allclose(out[key], value, atol=1.e-10 * (len(a) if key == "energy" else 1), rtol=0)
    for edit in ["position", "species", "cell", "pbc"]:
        changed = a.copy()
        if edit == "position":
            changed.positions[-1, 0] += .0001
        elif edit == "species":
            changed.numbers[-1] = 6
        elif edit == "cell":
            changed.cell[2, 2] += .001
        else:
            changed.pbc[1] = False
        assert _crystal.try_subset(model, changed, True, True, False) is None
        assert "subset_plan" not in ref
        assert _crystal.try_subset(model, a, True, True, False) is None
        # Recreate the admitted state for the next independent guard test.
        ref.update(subset_seen=2, subset_plan=plan)

    # One small edit during admission blocks the first attempt, even if undone.
    model._auto_nl = model._auto_probe = None
    for _ in range(2):
        model.compute(a)
    frame = a.copy()
    frame.positions[-1, 0] += .001
    model.compute(frame)
    for _ in range(4):
        model.compute(a)
    assert "subset_plan" not in model._auto_nl._ref


@pytest.mark.parametrize("kind", ["large_slab", "large_vacancy", "large_partial"])
def test_large_periodic_basis(model, monkeypatch, kind):
    from turbomace import _crystal

    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    if kind == "large_slab":
        unit *= (3, 3, 4)
        unit.center(vacuum=4.5, axis=2)
        unit.pbc[2] = False
        repeats = (4, 4, 1)
    elif kind == "large_vacancy":
        unit *= (4, 3, 3)
        del unit[15]
        repeats = (4, 4, 4)
    else:
        unit *= (4, 4, 5)
        unit.numbers[[1, 4, 13, 21]] = 8
        unit.rattle(.01, seed=3)
        repeats = (3, 3, 3)
    a = unit * repeats
    monkeypatch.setattr(type(model), "_sm100_repeated", lambda self: True)
    monkeypatch.delenv("TM_CRYSTAL_AUTO", raising=False)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    strained = a.copy()
    strained.set_cell(a.cell.array * 1.002, scale_atoms=True)
    moved = unit.copy()
    moved.positions[-1, 1] += .01
    for frame in (a, strained, moved * repeats, a):
        out = model.compute(frame, node_energy=True)
        assert model._crystal_plan.reference[:2] == (repeats, len(unit))
        with monkeypatch.context() as control:
            control.setenv("TM_CRYSTAL_AUTO", "0")
            full = model.compute(frame, node_energy=True, skin=0.)
        for key, value in full.items():
            np.testing.assert_allclose(out[key], value, atol=1.e-10 * (len(a) if key == "energy" else 1), rtol=0)
    a.positions[len(a) // 2, 0] += 1.e-7
    assert _crystal.try_crystal(model, a, True, True, False) is None
