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


def test_repeated_positions_and_off_grid_fallback(model):
    dg = _graph(model)
    original = _check(model, dg)
    assert original is not None
    # Move the same basis site in every cell. This retains repetitions with nonzero forces.
    dg.positions[::8, 0] += 1 / 64
    moved = _check(model, dg)
    assert moved is not None and moved is not original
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
