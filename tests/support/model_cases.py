"""Architecture cases and assertions shared by backend and qualification tests."""

import numpy as np
import torch

from support.helpers import FEATURES, make_model, mace_oracle, sample_structures
from turbomace import Graph
from turbomace.export.mace_export import export_model
from turbomace.reference.executor import compute as ref_compute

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

FP32_VARIANTS = ["residual", "density", "agnesi_zbl", "corr4", "three_layers", "nonlinear", "att",
                 "per_layer_corr", "embedding"]


def make_variant_cases(name):
    """Export every head and evaluate its MACE oracle once for this architecture."""
    kw = VARIANTS[name]
    # The cases are built once per session, by whichever test asks first, and the model and oracle take torch's
    # global default dtype: pin float64 so an earlier test cannot change them (#518).
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = make_model(**kw)
        cases = []
        for head in kw.get("heads") or [None]:
            program = export_model(model, head=head)
            oracle = mace_oracle(model, sample_structures(), head=head,
                                 features=FEATURES if kw.get("embedding") else None)
            cases.append((program, oracle))
    finally:
        torch.set_default_dtype(old)
    return cases


def reference_force_cases(cases):
    """Use FD-checked reference derivatives where MACE lacks radial autograd."""
    corrected = []
    for program, oracle in cases:
        ref = ref_compute(program, oracle["positions"], oracle["species"], oracle["edge_index"],
                          oracle["unit_shifts"], oracle["cell"], oracle["batch"], oracle["n_systems"])
        corrected.append((program, dict(oracle, forces=ref["forces"], stress=ref["stress"])))
    return corrected


def engine_on_oracle_graph(tm, o, version=-1):
    snd, rcv = o["edge_index"]
    cell = o["cell"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], cell[o["batch"][snd]])
    g = Graph(positions=o["positions"], species=o["species"].astype(np.int32),
              system=o["batch"].astype(np.int32), sender=snd.astype(np.int32),
              receiver=rcv.astype(np.int32), shifts=shifts, n_systems=o["n_systems"],
              version=version)
    res = tm.compute_graph(g, features=o.get("features"))
    vol = np.abs(np.linalg.det(cell))
    res["stress"] = res["dE_dstrain"] / vol[:, None, None]
    return res


def check(o, r, tol_e, tol_f, tol_s):
    n_atoms = np.bincount(o["batch"])
    # absolute tolerances, scaled up only for models with huge outputs
    tol_e *= max(1.0, np.abs(o["energy"] / n_atoms).max())
    tol_f *= max(1.0, np.abs(o["forces"]).max())
    tol_s *= max(1.0, np.abs(o["stress"][:2]).max())
    de = np.abs((o["energy"] - r["energy"]) / n_atoms).max()
    df = np.abs(o["forces"] - r["forces"]).max()
    ds = np.abs(o["stress"][:2] - r["stress"][:2]).max()
    assert de < tol_e and df < tol_f and ds < tol_s, (de, df, ds)
    return de, df, ds
