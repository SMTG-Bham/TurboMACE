"""Architecture cases and assertions shared by backend and qualification tests."""

import copy
import functools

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


@functools.cache
def _variant_model(name):
    old = torch.get_default_dtype()
    # built once per process, by whichever test asks first: pin float64 so an earlier test cannot change the model
    torch.set_default_dtype(torch.float64)
    try:
        return make_model(**VARIANTS[name])
    finally:
        torch.set_default_dtype(old)


def variant_model(name):
    """A copy of the seeded model of ``VARIANTS[name]``. Building a mace-torch model costs about 0.7 s, a copy about
    0.06 s, so the model is built once per process; the copy may be changed freely."""
    return copy.deepcopy(_variant_model(name))


@functools.cache
def _variant_export(name, export_kw):
    # from a copy: export_model moves the model it is given to float64 eval mode and freezes its parameters
    return export_model(variant_model(name), **dict(export_kw))


def variant_export(name, **export_kw):
    """``export_model(<the model of VARIANTS[name]>, **export_kw)``, exported once per process; every call gets its
    own copy. ``None`` keywords are the exporter's defaults."""
    key = tuple(sorted((k, v) for k, v in export_kw.items() if v is not None))
    return copy.deepcopy(_variant_export(name, key))


def make_variant_cases(name):
    """Export every head and evaluate its MACE oracle once for this architecture."""
    kw = VARIANTS[name]
    # The cases are built once per session, by whichever test asks first, and the oracle takes torch's global
    # default dtype: pin float64 so an earlier test cannot change it. The model is a copy from the per-process cache
    # that the training tests share; exporting it leaves it in the state the oracle has always seen (float64, eval,
    # frozen).
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = variant_model(name)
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
