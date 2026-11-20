"""Path-integral runs with a Metal model (#391): the bead forces are evaluated in float32 on the Apple GPU, the
ring-polymer state stays in float64 on the CPU, and the run follows the CPU engine within fp32 error."""

import numpy as np
import pytest
import torch

from turbomace import _core
from turbomace.pimd import PILE, DistanceRestraint, pimd

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device")]
torch.set_default_dtype(torch.float64)

# Spline-mode targets (CONTRIBUTING.md section 3): 1e-6 eV/atom and 1e-5 eV/Angstrom; fp32 stays within them.
E_ATOM, F_TOL = 1e-6, 1e-5


@pytest.fixture(scope="module")
def synthetic():
    pytest.importorskip("mace")
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


@pytest.fixture(scope="module")
def models(synthetic):
    from turbomace import load

    return load(synthetic), load(synthetic, device="metal", precision="fp32")


def _walkers(lone=False):
    from ase import Atoms
    from ase.build import molecule

    from turbomace._testing import bulk_structures

    out = [bulk_structures(16, 1, (1, 6, 8), seed=2)[0], molecule("CH3OH")]
    return out + [Atoms("O", positions=[[0.0, 0.0, 0.0]])] if lone else out


def _state(items, P=4):
    from turbomace.pimd.isotopes import resolve_masses
    from turbomace.pimd.state import RingPolymerState

    W = len(items)
    st = RingPolymerState.build([a.positions for a in items], [a.numbers for a in items],
                                [resolve_masses(a, None) for a in items], np.array([a.cell.array for a in items]),
                                [bool(a.pbc.all()) for a in items], np.arange(W), np.full(W, 300.0), P,
                                torch.device("cpu"))
    st.q.add_(0.05 * torch.randn(st.q.shape, generator=torch.Generator().manual_seed(0)))
    return st


@pytest.mark.parametrize("max_atoms", [None, 1], ids=["one-call", "per-system"])
@pytest.mark.parametrize("centroid", [False, True], ids=["bead-lists", "centroid-lists"])
def test_metal_bead_forces_match_cpu(models, monkeypatch, max_atoms, centroid):
    """Energies, forces and strain derivatives of every bead (periodic crystal, molecule and a lone atom with no
    edges), in one call or one microbatch per system, with per-bead or shared centroid lists, before and after the
    beads move: float64 CPU tensors, within the fp32 spline targets of the CPU engine."""
    from turbomace.pimd.forces import BeadForces

    monkeypatch.setenv("TM_PIMD_CENTROID", "1" if centroid else "0")
    items = _walkers(lone=True)
    natoms = torch.tensor([len(a) for a in items], dtype=torch.float64)
    out = []
    for tm in models:
        st = _state(items)
        bf = BeadForces(tm, st, max_atoms=max_atoms)
        assert bf.device == torch.device("cpu")
        res = [t.clone() for t in bf(st, virial=True)]
        assert (bf._centroid is not None) == centroid
        assert bf.n_parts == (1 if max_atoms is None else bf.S)
        st.q.add_(0.02 * torch.randn(st.q.shape, generator=torch.Generator().manual_seed(1)))
        res += [t.clone() for t in bf(st, virial=True)]
        out.append(res)
    for a, b in zip(*out):
        assert b.dtype == torch.float64 and b.device.type == "cpu"
    for k in (0, 3):  # energy [P, W]
        torch.testing.assert_close(out[1][k], out[0][k], rtol=0, atol=float(E_ATOM * natoms.max()))
        assert ((out[1][k] - out[0][k]).abs() <= E_ATOM * natoms[None]).all()
    for k in (1, 2, 4, 5):  # forces [P, A, 3], dE_dstrain [P, W, 3, 3]
        torch.testing.assert_close(out[1][k], out[0][k], rtol=0, atol=F_TOL)


def test_metal_bead_energies_match_cpu(models):
    from turbomace.pimd.isotopes import bead_energies

    mol = _walkers()[1]
    rng = np.random.default_rng(0)
    beads = mol.positions[None, None] + 0.05 * rng.standard_normal((3, 4, len(mol), 3))
    cpu, met = (bead_energies(tm, mol, beads, chunk=2) for tm in models)
    np.testing.assert_allclose(met, cpu, rtol=0, atol=E_ATOM * len(mol))


def test_metal_follows_the_cpu_engine(models, tmp_path):
    """Metal and CPU runs (periodic crystal and molecule, P = 4, PILE, a centroid restraint, 20 steps) agree in
    beads, potential and the centroid-virial kinetic energy within fp32 error; Metal runs are deterministic, a Metal
    restart continues the Metal run exactly, and a CPU checkpoint is not continued with the Metal model."""
    cpu_model, metal_model = models

    def kw(**over):
        base = dict(beads=4, temperature=300.0, timestep=0.25, steps=20, seed=1, log_interval=5, init="free",
                    thermostat=PILE(tau=50.0), bias=DistanceRestraint(0, 1, 1.5, 2.0))
        return {**base, **over}

    cpu = pimd(_walkers(), cpu_model, **kw())
    met = pimd(_walkers(), metal_model, **kw())
    for a, b in zip(cpu, met):
        n = a.beads.shape[1]
        assert np.isfinite(b.beads).all()
        # F_TOL on a 1 amu atom moves it by about 1e-6 Angstrom over these 5 fs
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=10 * F_TOL)
        np.testing.assert_allclose(b.log["potential"], a.log["potential"], rtol=0, atol=E_ATOM * n)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-6)
    again = pimd(_walkers(), metal_model, **kw())
    for a, b in zip(met, again):
        np.testing.assert_array_equal(b.beads, a.beads)
    pimd(_walkers(), metal_model, checkpoint_dir=tmp_path / "metal", **kw(steps=10))
    resumed = pimd(_walkers(), metal_model, checkpoint_dir=tmp_path / "metal", **kw())
    for a, b in zip(met, resumed):
        np.testing.assert_array_equal(b.beads, a.beads)
    pimd(_walkers(), cpu_model, checkpoint_dir=tmp_path / "cpu", **kw(steps=10))
    with pytest.raises(ValueError, match="different model"):
        pimd(_walkers(), metal_model, checkpoint_dir=tmp_path / "cpu", **kw())
