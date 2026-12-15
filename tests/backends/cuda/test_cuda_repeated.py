"""CUDA repeated environments on exactly representable periodic cells."""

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


def _graph(model, crystal="Si"):
    if crystal == "Si":
        unit = bulk("Si", "diamond", a=5.4375, cubic=True)
    else:
        unit = Atoms("BaTiO3", cell=[3.90625] * 3, pbc=True, scaled_positions=[
            (0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)])
    g, _, _ = build_graph([unit * 6], model.r_max, model.species_of)
    if crystal == "BaTiO3":
        assert np.bincount(g.receiver).max() > 64
    return model.device_graph(g, repeated=True)


def _check(model, dg):
    got = model.compute_graph(dg, node_energy=True)
    full = model.device_graph(dg)
    full.version = -1  # rebuild independently, including after an in-place mutation
    want = model.compute_graph(full, node_energy=True)
    assert got.keys() == want.keys() == {"energy", "node_energy", "forces", "dE_dstrain"}
    for key, ref in want.items():
        assert np.isfinite(got[key]).all()
        scale = len(dg.positions) if key in ("energy", "dE_dstrain") else 1
        np.testing.assert_allclose(got[key], ref, rtol=1e-10, atol=2e-11 * scale, err_msg=key)
    return dg._repeated.plan


@pytest.mark.parametrize("crystal", ["Si", "BaTiO3"])
def test_repeated_reuses_plan(model, crystal):
    dg = _graph(model, crystal)
    plan = _check(model, dg)
    assert plan is not None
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
    ref = model.compute_graph(model.device_graph(dg), node_energy=True)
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
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    a = bulk("Si", "diamond", cubic=True, a=5.4375) * 8
    g, *_ = build_graph([a], model.r_max, model.species_of)
    dg = model.device_graph(g)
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

    other = model.device_graph(g)
    model.compute_graph(other)
    other.positions[-2, 0] += .001
    model.compute_graph(other)
    assert other._repeated is None
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    assert getattr(model.device_graph(g), "_repeated", None) is None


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
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    a = bulk("Si", "diamond", cubic=True, a=5.4375) * repeat
    g, *_ = build_graph([a], model.r_max, model.species_of)
    dg = model.device_graph(g)
    dg.positions = a.positions
    want = model.compute_graph(model.device_graph(g, repeated=False))
    for _ in range(7 if len(a) == 512 else 2):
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
