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
