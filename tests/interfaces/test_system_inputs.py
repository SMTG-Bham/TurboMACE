"""Per-system charge, spin and field read from ``atoms.info`` (polar inputs, D4 charges, the joint embedding,
torch-sim state attributes) and the D4-vs-polar charge reconciliation of ``compute()`` and the batched drivers.

Stand-in models only: the polar exporter needs graph_longrange, which these checks do not."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from turbomace import Dispersion
from turbomace._batching import _dispersion_inputs
from turbomace.embedding import _atoms_value, features_from_atoms
from turbomace.model import TurboMACE
from turbomace.polar import inputs_from_atoms

MISMATCH = "the D4 total charge and the polar model's total charge differ"


def _h2(**info):
    at = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    at.info.update(info)
    return at


# ---------------------------------------------------------------- "present but None", per reader
def test_polar_skips_a_present_none_and_takes_the_alias():
    x = inputs_from_atoms([_h2(total_charge=None, charge=2.0, total_spin=None, external_field=None)])
    assert x["total_charge"].tolist() == [2.0] and x["total_spin"].tolist() == [1.0]
    assert x["external_field"].tolist() == [[0.0, 0.0, 0.0]]
    x = inputs_from_atoms([_h2(total_charge=1.0, charge=2.0, spin=3.0)])
    assert x["total_charge"].tolist() == [1.0] and x["total_spin"].tolist() == [3.0]


def test_embedding_skips_a_present_none_and_takes_the_alias():
    assert _atoms_value({"total_charge": None, "charge": 2.0}, "total_charge") == 2.0
    assert _atoms_value({"total_charge": 0.0, "charge": 2.0}, "total_charge") == 0.0
    assert _atoms_value({"total_charge": None}, "total_charge") is None
    assert _atoms_value({"spin": 3.0}, "total_spin") == 3.0
    assert _atoms_value({"other": None}, "other") is None
    prog = SimpleNamespace(meta={"embedding": {"features": [
        {"name": "total_charge", "per": "graph"}, {"name": "total_spin", "per": "graph"}]}})
    f = features_from_atoms(prog, [_h2(total_charge=None, charge=-1.0), _h2()])
    assert f["total_charge"].tolist() == [-1.0, 0.0] and f["total_spin"].tolist() == [1.0, 1.0]


def test_dispersion_keeps_a_present_none():
    d4 = Dispersion(model="d4", method="pbe")
    for info in ({"total_charge": None, "charge": 1.0}, {"charge": None}):
        with pytest.raises(ValueError, match="finite real numbers"):
            d4.charges_from_atoms([_h2(**info)])
    assert d4.charges_from_atoms([_h2(charge=1.0)]).tolist() == [1.0]
    assert Dispersion(model="d4", method="pbe", charge=2).charges_from_atoms([_h2()]).tolist() == [2.0]
    assert Dispersion(model="d3", method="pbe").charges_from_atoms([_h2(charge=None)]) is None


# ---------------------------------------------------------------- D4 + polar reconciliation
def _stub(disp):
    seen = {}
    stub = SimpleNamespace(dispersion=disp, is_polar=True, takes_system_inputs=True, program=SimpleNamespace(meta={}),
                           compute_graph=lambda g, **kw: seen.update(kw) or {}, _finish=lambda res, *a: res)
    return stub, seen


def _compute_built(disp, atoms):
    stub, seen = _stub(disp)
    TurboMACE._compute_built(stub, atoms, None, [np.eye(3)] * len(atoms), [np.zeros(3, bool)] * len(atoms),
                             True, False, False, False)
    return seen


def _batched(disp, atoms):
    tm = SimpleNamespace(dispersion=disp, is_polar=True, takes_system_inputs=True)
    items = [SimpleNamespace(index=i) for i in range(len(atoms))]
    charges = disp.charges_from_atoms(atoms)
    return _dispersion_inputs(tm, charges, "cell", "pbc", items, inputs_from_atoms(atoms))


@pytest.mark.parametrize("path", [_compute_built, _batched])
def test_d4_and_polar_charges_must_agree(path):
    atoms = [_h2(charge=1.0), _h2(total_charge=-1.0, total_spin=2.0)]
    kw = path(Dispersion(model="d4", method="pbe"), atoms)
    assert kw["total_charges"].tolist() == [1.0, -1.0] and kw["total_spins"].tolist() == [1.0, 2.0]
    assert kw["external_fields"].shape == (2, 3)
    # a fixed D4 charge with no charge in atoms.info: D4 takes 1, the polar model its default 0
    with pytest.raises(ValueError, match=MISMATCH):
        path(Dispersion(model="d4", method="pbe", charge=1), [_h2()])


@pytest.mark.parametrize("path", [_compute_built, _batched])
def test_d3_and_polar_take_the_polar_charges(path):
    """D3 has no charge (``charges_from_atoms`` is None): nothing to reconcile, the polar charges are used."""
    kw = path(Dispersion(model="d3", method="pbe"), [_h2(charge=1.0)])
    assert kw["total_charges"].tolist() == [1.0]


def test_system_value_reads_attributes_of_a_state():
    """torch-sim states are read by attribute; an attribute that is None counts as absent."""
    from turbomace.embedding import system_value

    state = SimpleNamespace(total_charge=None, charge=3.0, spin=None)
    assert system_value(state, ("total_charge", "charge")) == 3.0
    assert system_value(state, ("total_spin", "spin")) is None
    assert system_value(state, ("total_spin", "spin"), keep_none=True) is None
    assert system_value(state, ("total_charge",), keep_none=True, default=0) is None
    assert system_value(state, ("external_field",), default=7) == 7
