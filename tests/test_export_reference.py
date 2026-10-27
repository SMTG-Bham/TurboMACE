"""Exporter + torch reference executor vs mace-torch, across architecture variants."""

import numpy as np
import pytest

from helpers import make_model, mace_oracle, sample_structures
from turbomace.export.mace_export import export_model
from turbomace.program import Program
from turbomace.reference.executor import compute

VARIANTS = {
    "residual": {},
    "plain_first": dict(first_block="RealAgnosticInteractionBlock"),
    "density": dict(block="RealAgnosticDensityResidualInteractionBlock",
                    first_block="RealAgnosticDensityInteractionBlock"),
    "agnesi_zbl": dict(distance_transform="Agnesi", pair_repulsion=True),
    "no_apply_cutoff": dict(apply_cutoff=False,
                            block="RealAgnosticDensityResidualInteractionBlock"),
    "corr2_lmax2": dict(correlation=2, max_ell=2),
    "corr4": dict(correlation=4, hidden="8x0e+8x1o", max_ell=2),
    "three_layers": dict(num_interactions=3),
    "one_layer": dict(num_interactions=1, hidden="16x0e"),
    "hidden_l2": dict(hidden="8x0e+8x1o+8x2e", max_ell=2),
    "scalar_only": dict(hidden="16x0e"),
    "bias_readout_multihead": dict(readout="NonLinearBiasReadoutBlock",
                                   heads=["a", "b", "c"]),
    "agnostic": dict(agnostic=True),
    "plain_mace": dict(scale_shift=False, pair_repulsion=True),
    "per_layer_corr": dict(correlation=[3, 2]),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_reference_matches_mace(name, tmp_path):
    kw = VARIANTS[name]
    model = make_model(**kw)
    heads = kw.get("heads")
    for head in (heads or [None]):
        prog = export_model(model, head=head)
        path = tmp_path / f"{name}.tmace"
        prog.save(str(path))
        prog = Program.load(str(path))
        o = mace_oracle(model, sample_structures(), head=head)
        r = compute(prog, o["positions"], o["species"], o["edge_index"], o["unit_shifts"],
                    o["cell"], o["batch"], o["n_systems"])
        n_atoms = np.bincount(o["batch"])
        assert np.abs((o["energy"] - r["energy"]) / n_atoms).max() < 1e-10
        assert np.abs(o["forces"] - r["forces"]).max() < 1e-9
        assert np.abs(o["stress"][:2] - r["stress"][:2]).max() < 1e-10  # periodic ones
