"""Regression checks prompted by the fixes in Symmetrix-XL 0.2.0 (#557), on the CPU engine.

Each is a failure mode any MACE evaluator can hit: an export option whose effect would be silently lost, spline
tables that do not vanish at the cutoff, and a prepared calculator reused on a smaller structure.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.helpers import mace_oracle, make_model, sample_structures
from support.tolerances import BATCH_BITS, assert_batch_equal
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model


def _against_mace(model, program, head=None, precision="fp64", radial="exact"):
    """Energy per atom, forces and (fully periodic) stress of TurboMACE against mace-torch."""
    ats = sample_structures()
    ref = mace_oracle(model, ats, head=head)
    res = load(program, radial=radial, precision=precision).compute(ats)
    n = np.array([len(a) for a in ats])
    tol_e, tol_f = (1e-10, 1e-9) if precision == "fp64" else (2e-5, 2e-4)
    assert np.abs((res["energy"] - ref["energy"]) / n).max() < tol_e * max(1.0, np.abs(ref["energy"] / n).max())
    np.testing.assert_allclose(res["forces"], ref["forces"], rtol=0, atol=tol_f * max(1.0, np.abs(ref["forces"]).max()))
    for s, a in enumerate(ats):
        if a.pbc.all():
            np.testing.assert_allclose(res["stress"][s], ref["stress"][s], rtol=0, atol=tol_e * 10)


@pytest.mark.parametrize("gate", ["tanh", "sigmoid"])
def test_non_silu_readout_gate(gate):
    """The non-linear readout's activation is probed, not assumed to be SiLU."""
    model = make_model(gate=gate)
    _against_mace(model, export_model(model))
    silu = load(export_model(make_model())).compute(sample_structures()[0])["energy"]
    assert load(export_model(model)).compute(sample_structures()[0])["energy"] != silu


def test_use_last_readout_only():
    """``use_last_readout_only=True``: only the last layer's readout contributes; earlier readouts are dropped."""
    model = make_model(use_last_readout_only=True, num_interactions=3)
    _against_mace(model, export_model(model))
    full = export_model(make_model(num_interactions=3))
    assert len(export_model(model).ops) < len(full.ops)


def test_bias_readout_keeps_its_biases():
    """A non-polar model with ``NonLinearBiasReadoutBlock``: the readout biases are exported (zeroing them changes
    the energy, and the export matches mace-torch with them)."""
    import torch

    model = make_model(readout="NonLinearBiasReadoutBlock")
    _against_mace(model, export_model(model))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "readouts" in name and name.endswith("bias"):
                p.zero_()
    at = sample_structures()[0]
    assert load(export_model(model)).compute(at)["energy"] != load(
        export_model(make_model(readout="NonLinearBiasReadoutBlock"))).compute(at)["energy"]


def test_multihead_with_per_layer_correlation_and_a_head():
    """A multihead model with correlation ``[3, 2]`` per layer, one head selected at export and at load (#549)."""
    model = make_model(correlation=[3, 2], heads=["a", "b"])
    for h in ("a", "b"):
        _against_mace(model, export_model(model, head=h), head=h)
    multi = export_model(model)
    for h in ("a", "b"):
        single = load(export_model(model, head=h), radial="exact").compute(sample_structures())
        chosen = load(multi, radial="exact", head=h).compute(sample_structures())
        np.testing.assert_array_equal(chosen["energy"], single["energy"])


@pytest.mark.parametrize("kw", [dict(apply_cutoff=False),
                                dict(apply_cutoff=False, block="RealAgnosticDensityResidualInteractionBlock", first_block="RealAgnosticDensityInteractionBlock")],
                         ids=["plain", "density"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_spline_tables_vanish_at_the_cutoff_without_apply_cutoff(kw, precision):
    """``apply_cutoff=False``: the spline tables (density blocks too) still vanish at ``r_max``, so a dimer's energy
    and force are continuous as it crosses the cutoff, and agree with the exact radial functions just inside it."""
    model = make_model(**kw)
    prog = export_model(model)
    r_max = float(model.r_max)
    spline = load(prog, precision=precision)
    exact = load(prog, radial="exact", precision=precision)
    tol = 1e-6 if precision == "fp64" else 2e-4

    def dimer(r):
        return Atoms("CO", positions=[[0, 0, 0], [r, 0, 0]])

    out = spline.compute(dimer(r_max + 1e-6))
    for d in (1e-6, 1e-4):
        inside = spline.compute(dimer(r_max - d))
        assert abs(inside["energy"] - out["energy"]) < tol, d
        assert np.abs(inside["forces"]).max() < tol + 1e3 * d, d
        ref = exact.compute(dimer(r_max - d))
        assert abs(inside["energy"] - ref["energy"]) < tol
        np.testing.assert_allclose(inside["forces"], ref["forces"], rtol=0, atol=tol)


def test_ase_calculator_reused_on_fewer_atoms():
    """A calculator (and its prepared graph) reused on a smaller structure: per-atom energies have the new length,
    the energy excludes the old rows, and everything equals a fresh calculator's result."""
    tm = load(export_model(make_model()))
    big = bulk("C", "diamond", a=3.6) * (2, 2, 2)
    big.rattle(0.05, seed=1)
    small = bulk("C", "diamond", a=3.6)
    small.rattle(0.05, seed=2)
    calc = TurboMACECalculator(tm)
    for at in (big, small, big[:5], small):
        at = at.copy()
        at.calc = calc
        e = at.get_potential_energy()
        energies = at.get_potential_energies()
        fresh = at.copy()
        fresh.calc = TurboMACECalculator(tm)
        assert energies.shape == (len(at),)
        assert abs(energies.sum() - e) < 1e-10
        assert e == fresh.get_potential_energy()
        np.testing.assert_array_equal(at.get_forces(), fresh.get_forces())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["spline", "exact"])
def test_frames_without_edges(precision, radial):
    """An all-isolated frame (every atom beyond the cutoff of every other), alone and in a batch, gives the sum of
    the isolated atoms' E0 and zero forces and stress (CPU). On macOS the energies are equal to rounding (#480)."""
    model = make_model()
    tm = load(export_model(model), radial=radial, precision=precision)
    far = Atoms("HCO", positions=[[0, 0, 0], [10, 0, 0], [0, 10, 0]], cell=np.eye(3) * 40, pbc=True)
    single = Atoms("C", positions=[[1, 2, 3]])
    res = tm.compute([far, sample_structures()[0], single])
    e0 = {z: tm.compute(Atoms(numbers=[z]))["energy"] for z in (1, 6, 8)}
    tol = 1e-12 if BATCH_BITS or precision == "fp64" else 1e-6  # fp32 on macOS: the sum of three rounded energies
    assert res["energy"][0] == pytest.approx(e0[1] + e0[6] + e0[8], abs=tol)
    assert_batch_equal(res["energy"][2], e0[6], precision)
    assert not res["forces"][:3].any() and not res["forces"][-1:].any()
    assert not res["stress"][0].any()
