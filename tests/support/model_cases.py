"""Architecture cases and assertions shared by backend and qualification tests."""

import copy
import functools

import numpy as np
import torch

from support.helpers import FEATURES, make_model, mace_oracle, sample_structures
from support.parity import graph_stress, parity_errors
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


def rescaled_radial_export(split):
    """Keep the same fp64 function by undoing a large radial scale after the convolution."""
    p = variant_export("residual")
    acts = next(op for op in p.ops if op.op == "radial").attrs["groups"][1]["acts"]
    acts[-2]["cst"] *= 2.0**(82 if split else 163)
    if split:
        assert acts[-1] is None
        acts[-1] = {"fn": "identity", "cst": 2.0**81}
    msg = next(op for op in p.ops if op.output == "msg1")
    for name in msg.params.values():
        p.tensors[name] = np.ldexp(p.tensors[name].astype(np.float64), -163)
    return p


def rescaled_contraction_export(name, power):
    """Multiply the first messages by 2**power and undo it separately at each polynomial degree."""
    p = variant_export(name)
    up = next(op for op in p.ops if op.output == "up0")
    assert set(up.params) == {"w0"}
    key = up.params["w0"]
    p.tensors[key] = np.ldexp(p.tensors[key].astype(np.float64), power)
    for key, w, degree in _contraction_paths(p, "pc0"):
        p.tensors[key] = np.ldexp(w, -power * degree[None, :, None])
    return p


def _contraction_paths(p, output):
    op = next(op for op in p.ops if op.output == output)
    for j in range(len(op.attrs["blocks"])):
        key = op.params[f"w{j}"]
        w = p.tensors[key].astype(np.float64)
        _, mono, path = p.tensors[op.params[f"uidx{j}"]].T
        degrees = (p.tensors[op.params[f"mono{j}"]] >= 0).sum(axis=1)[mono]
        degree = np.zeros(w.shape[1], dtype=int)
        degree[path] = degrees
        np.testing.assert_array_equal(degree[path], degrees)
        yield key, w, degree


def _cubic_edge_pair():
    p = variant_export("att")
    # Leave only the radial input of the second, feature-dependent edge MLP.
    for op in p.ops:
        if op.output in ("att_src1", "att_tgt1"):
            for key in op.params.values():
                p.tensors[key].fill(0)
    edge = next(op for op in p.ops if op.op == "edge_mlp")
    assert len(edge.params) == 4
    edge.attrs["acts"] = [None] * 4
    scaled = copy.deepcopy(p)
    for key in edge.params.values():
        scaled.tensors[key] = np.ldexp(p.tensors[key].astype(np.float64), 12)
    edge = next(op for op in scaled.ops if op.op == "edge_mlp")
    edge.attrs["acts"][-1] = {"fn": "identity", "cst": 2.0**6}
    return p, scaled


def _radial_input(p, radial, case):
    """Isolate one input or affine coefficient on the way to the last matrix."""
    group = radial.attrs["groups"][0]
    group["acts"][:] = [None] * len(group["acts"])
    w0 = radial.params["g0_w0"]
    w = p.tensors[w0]
    if case in ("src", "tgt"):
        group["pair_inputs"] = True
        p.tensors[w0] = np.vstack([np.zeros_like(w), w[0], w[0]])
        for side in ("src", "tgt"):
            radial.params[f"g0_{side}"] = side
            p.tensors[side] = np.full((len(p.meta["atomic_numbers"]), 1), .125 if case == side else 0.)
    elif case == "b0":
        group["bias"][0] = True
        w.fill(0)
        radial.params["g0_b0"] = case
        p.tensors[case] = np.full(w.shape[1], .125)
    else:
        assert case in ("lng0", "lnb0")
        group["ln_eps"][0] = 1.e-5
        for key in ("lng0", "lnb0"):
            radial.params[f"g0_{key}"] = key
            p.tensors[key] = np.full(w.shape[1], .125 if case == key else 0.)


def _cubic_group_pair(case):
    p = variant_export("residual")
    for key in next(op for op in p.ops if op.output == "sc0").params.values():
        p.tensors[key].fill(0)
    for key, w, degree in _contraction_paths(p, "pc0"):
        w[:, degree != 3] = 0
        p.tensors[key] = w
    radial = next(op for op in p.ops if op.op == "radial")
    if case != "group":
        _radial_input(p, radial, case)
    scaled = copy.deepcopy(p)
    radial = next(op for op in scaled.ops if op.op == "radial")
    acts = radial.attrs["groups"][0]["acts"]
    key = radial.params[f"g0_w{len(acts) - 1}"]
    if case == "group":
        assert acts[-1] is None
        acts[-2]["cst"] *= 2.0**6
        acts[-1] = {"fn": "identity", "cst": 2.0**6}
        scaled.tensors[key] = np.ldexp(p.tensors[key].astype(np.float64), 6)
    else:
        scaled.tensors[case] = np.ldexp(p.tensors[case], 11)
        scaled.tensors[key] = np.ldexp(p.tensors[key].astype(np.float64), 7)
    # The first contraction is homogeneous of degree three. Its output
    # now carries 54 extra bits to the readout, skip and next interaction.
    for op in p.ops:
        if op.output in ("e0", "sc1"):
            for key in op.params.values():
                scaled.tensors[key] = np.ldexp(p.tensors[key].astype(np.float64), -54)
    return p, scaled


def cubic_radial_pair(case):
    """Make a 2**54 scale in either interaction, then undo it at each degree."""
    p, scaled = _cubic_edge_pair() if case == "edge" else _cubic_group_pair(case)
    for key, w, degree in _contraction_paths(p, "pc1"):
        scaled.tensors[key] = np.ldexp(w, -54 * degree[None, :, None])
    return p, scaled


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
    res["stress"] = graph_stress(res, o)
    return res


def check(o, r, tol_e, tol_f, tol_s):
    errors, scales = parity_errors(o, r)
    assert all(err < tol * scale for err, tol, scale in zip(errors, (tol_e, tol_f, tol_s), scales, strict=True)), errors
    return errors
