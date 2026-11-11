import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace import load


def test_ase_calculator_matches_mace():
    from mace.calculators import MACECalculator
    import torch

    model = make_model(block="RealAgnosticDensityResidualInteractionBlock",
                       first_block="RealAgnosticDensityInteractionBlock")
    calc = TurboMACECalculator(load(export_model(model), radial="exact"))
    ref = MACECalculator(models=[model], device="cpu", default_dtype="float64")
    for at in sample_structures()[:2]:
        a, b = at.copy(), at.copy()
        a.calc, b.calc = calc, ref
        assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-9
        assert np.abs(a.get_forces() - b.get_forces()).max() < 1e-9
        assert np.abs(a.get_stress() - b.get_stress()).max() < 1e-10
        np.testing.assert_allclose(a.get_potential_energies(), b.get_potential_energies(),
                                   rtol=0, atol=1e-10)


def test_ase_embedding_from_info():
    from support.helpers import FEATURES, mace_oracle

    model = make_model(embedding=True)
    calc = TurboMACECalculator(load(export_model(model), radial="exact"))
    structs = sample_structures()[:2]
    o = mace_oracle(model, structs, features=FEATURES)
    for k, at in enumerate(structs):
        at = at.copy()
        at.info["charge"] = FEATURES["total_charge"][k]
        at.info["spin"] = FEATURES["total_spin"][k]
        at.calc = calc
        assert abs(at.get_potential_energy() - o["energy"][k]) < 1e-9


@pytest.fixture(scope="module")
def embedded_tm():
    return load(export_model(make_model(embedding=True)), radial="exact")


@pytest.mark.parametrize("feature,initial,updated", [
    ("total_charge", 1.0, 2.0), ("charge", 1.0, -2.0),
    ("total_spin", 1.0, 3.0), ("spin", 1.0, 2.0),
])
def test_ase_recalculates_changed_features(embedded_tm, feature, initial, updated):
    atoms = sample_structures()[2]
    atoms.info[feature] = initial
    atoms.calc = TurboMACECalculator(embedded_tm)
    before = atoms.get_potential_energy()
    atoms.info[feature] = updated
    fresh = embedded_tm.compute(atoms)
    assert abs(fresh["energy"] - before) > 1e-8
    assert atoms.get_potential_energy() == pytest.approx(fresh["energy"], abs=1e-12)
    np.testing.assert_allclose(atoms.get_forces(), fresh["forces"], rtol=0, atol=1e-12)


def test_ase_feature_snapshot_survives_inplace_mutation(embedded_tm):
    atoms = sample_structures()[2]
    atoms.info["total_spin"] = np.array([1.0])
    atoms.calc = TurboMACECalculator(embedded_tm)
    before = atoms.get_potential_energy()
    atoms.info["total_spin"][0] = 3.0
    expected = embedded_tm.compute(atoms)["energy"]
    assert abs(expected - before) > 1e-8
    assert atoms.get_potential_energy() == pytest.approx(expected, abs=1e-12)


def test_ase_reuses_cache_for_unchanged_effective_features(embedded_tm, monkeypatch):
    atoms = sample_structures()[2]
    atoms.info["total_charge"] = 1.0
    atoms.calc = TurboMACECalculator(embedded_tm)
    expected = atoms.get_potential_energy()

    def unexpected_compute(*args, **kwargs):
        raise AssertionError("unchanged model inputs should reuse the ASE result")

    monkeypatch.setattr(embedded_tm, "compute", unexpected_compute)
    atoms.info["label"] = "unrelated metadata"
    atoms.info["charge"] = 4.0  # canonical total_charge takes precedence
    assert atoms.get_potential_energy() == expected


def test_ase_removed_feature_reverts_to_default(embedded_tm):
    atoms = sample_structures()[2]
    atoms.info["total_charge"] = 2.0
    atoms.calc = TurboMACECalculator(embedded_tm)
    before = atoms.get_potential_energy()
    del atoms.info["total_charge"]
    expected = embedded_tm.compute(atoms)["energy"]
    assert abs(expected - before) > 1e-8
    assert atoms.get_potential_energy() == pytest.approx(expected, abs=1e-12)
