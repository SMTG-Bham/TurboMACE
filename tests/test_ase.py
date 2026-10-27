import numpy as np

from helpers import make_model, sample_structures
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


def test_ase_embedding_from_info():
    from helpers import FEATURES, mace_oracle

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
