"""Exporter + torch reference executor vs mace-torch, across architecture variants."""

import numpy as np
import pytest

from helpers import FEATURES, make_model, mace_oracle, sample_structures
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
    "nonlinear": dict(block="RealAgnosticResidualNonLinearInteractionBlock",
                      first_block="RealAgnosticResidualNonLinearInteractionBlock"),
    "nonlinear_mixed": dict(block="RealAgnosticResidualNonLinearInteractionBlock",
                            readout="NonLinearBiasReadoutBlock", distance_transform="Soft"),
    "gaussian_basis": dict(radial_type="gaussian"),
    # mace-torch's Chebyshev basis has no autograd (torch.special.chebyshev_polynomial_t),
    # so its forces miss the radial term: compare energies only, forces by finite differences
    "chebyshev_basis": dict(radial_type="chebyshev", r_max=3.0),
    "soft_transform": dict(distance_transform="Soft"),
    "att": dict(block="RealAgnosticAttResidualInteractionBlock",
                first_block="RealAgnosticAttResidualInteractionBlock"),
    "att_mixed": dict(block="RealAgnosticAttResidualInteractionBlock", apply_cutoff=False),
    "embedding": dict(embedding=True),
    "embedding_density": dict(embedding=True, block="RealAgnosticDensityResidualInteractionBlock",
                              heads=["a", "b"]),
}


ENERGY_ONLY = {"chebyshev_basis"}


def check_fd_forces(prog, o, r, h=1e-5, n_check=4):
    """Forces = -dE/dx by central finite differences (reference executor)."""
    for a in range(n_check):
        for k in range(3):
            pos = o["positions"].copy()
            e = []
            for sgn in (1, -1):
                p = pos.copy()
                p[a, k] += sgn * h
                e.append(compute(prog, p, o["species"], o["edge_index"], o["unit_shifts"],
                                 o["cell"], o["batch"], o["n_systems"])["energy"].sum())
            fd = -(e[0] - e[1]) / (2 * h)
            assert abs(fd - r["forces"][a, k]) < 1e-6 * max(1.0, abs(fd)), (a, k, fd)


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
        feats = FEATURES if kw.get("embedding") else None
        o = mace_oracle(model, sample_structures(), head=head, features=feats)
        r = compute(prog, o["positions"], o["species"], o["edge_index"], o["unit_shifts"],
                    o["cell"], o["batch"], o["n_systems"], features=o["features"])
        n_atoms = np.bincount(o["batch"])
        # absolute tolerances, scaled up only for models with huge outputs
        se = max(1.0, np.abs(o["energy"] / n_atoms).max())
        sf = max(1.0, np.abs(o["forces"]).max())
        ss = max(1.0, np.abs(o["stress"][:2]).max())
        assert np.abs((o["energy"] - r["energy"]) / n_atoms).max() < 1e-10 * se
        if name in ENERGY_ONLY:
            check_fd_forces(prog, o, r)
            continue
        assert np.abs(o["forces"] - r["forces"]).max() < 1e-9 * sf
        assert np.abs(o["stress"][:2] - r["stress"][:2]).max() < 1e-10 * ss  # periodic
