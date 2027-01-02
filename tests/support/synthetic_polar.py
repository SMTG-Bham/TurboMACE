"""A synthetic polar program without the PolarMACE oracle.

The backbone of :func:`turbomace._testing.make_model` (mace-torch's ScaleShiftMACE, no graph_longrange) and an
electrostatic stage with the op graph :meth:`turbomace.export.polar.PolarExporter.emit` writes for a two-step model
with the local electron energy: ``fukui``, then per step ``lr_feat``, the potential / feature / charge linears,
``dot_uvu``, an element table, ``node_mlp``, ``scale_uvu``, a gated readout and ``fukui`` again; the local electron energy
(two ``dot_uvu`` and a ``node_mlp``) and ``lr_energy`` of the total multipoles. Parameters are seeded random numbers
(Fukui weights kept positive), not a trained or mace-equivalent model: it pins the engines against each other (the
float64 CPU engine's forces match finite differences), not against mace-torch.
"""

from __future__ import annotations

import numpy as np

CHARGES = [[1, 0, 1], [1, 1, -1], [1, 0, 1], [1, 1, -1]]  # [q, p] per spin channel
POTENTIAL = [[2, 0, 1], [2, 1, -1], [2, 0, 1], [2, 1, -1]]  # 2 widths, l <= 1, per spin channel


def make_synthetic_polar_program(seed=0, steps=2, local_energy=True, kspace_cutoff=3.0):
    """The program (``turbomace.program.Program``) of the synthetic polar model."""
    import torch

    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        P = export_model(make_model(max_ell=2, correlation=2, seed=seed))
    finally:
        torch.set_default_dtype(previous)
    rng = np.random.default_rng(seed + 7)
    e_op = P.ops.pop()  # the energy op, added again with the long-range terms
    assert e_op.op == "energy"
    C = 16
    hidden = [[C, 0, 1], [C, 1, -1]]
    h = "h1"  # the backbone's last layer is scalar only; its first has the hidden irreps
    act = {"fn": "silu", "cst": 1.0}
    gate_in, gate_out = [[16, 0, 1], [8, 1, -1]], [[8, 0, 1], [8, 1, -1]]  # 8 scalars, 8 gates of 8x1o
    gate = {"irreps_in": gate_in, "irreps_out": gate_out, "n_scalars": 8, "act_scalars": act,
            "act_gates": {"fn": "sigmoid", "cst": 1.0}, "gated": [[1, 1, 0]]}

    def lin(x, out, ir_in, ir_out, bias=False, s=0.3, b0=0.0):
        attrs = {"irreps_in": ir_in, "irreps_out": ir_out, "paths": []}
        params = {}
        for bi, (mi, li, pi) in enumerate(ir_in):
            for bo, (mo, lo, po) in enumerate(ir_out):
                if li == lo and pi == po:
                    params[f"w{len(attrs['paths'])}"] = P.add_tensor("linear_w",
                                                                      rng.normal(size=(mi, mo)) * s / np.sqrt(mi))
                    attrs["paths"].append([bi, bo])
        if bias:
            attrs["bias_blocks"] = [bo for bo, (_, lo, _) in enumerate(ir_out) if lo == 0]
            for bo in attrs["bias_blocks"]:
                params[f"b{bo}"] = P.add_tensor("linear_b", b0 + 0.1 * rng.normal(size=ir_out[bo][0]))
        return P.add_op("linear", [x], out, attrs, params)

    def uvu(kind, x1, x2, out, ir1, ir2, iro, paths):
        params = {f"w{k}": P.add_tensor("uvu_w", rng.normal(size=(ir2[j][0], ir1[i][0])) * 0.3 / np.sqrt(ir1[i][0]))
                  for k, (i, j, _) in enumerate(paths)}
        return P.add_op(f"{kind}_uvu", [x1, x2], out,
                        {"irreps_in1": ir1, "irreps_in2": ir2, "irreps_out": iro, "paths": paths}, params)

    def dot(x1, x2, out):
        return uvu("dot", x1, x2, out, hidden, hidden, [[C, 0, 1]], [[0, 0, 0], [1, 1, 0]])

    def node_mlp(inputs, out, n_out):
        dims = [2 * C, 16, n_out]
        params = {f"w{j}": P.add_tensor("mlp_w", rng.normal(size=(dims[j], dims[j + 1])) / np.sqrt(dims[j]))
                  for j in range(2)}
        params["b0"] = P.add_tensor("mlp_b", 0.1 * rng.normal(size=16))
        params["lng0"] = P.add_tensor("mlp_lng", 1 + 0.1 * rng.normal(size=16))
        params["lnb0"] = P.add_tensor("mlp_lnb", 0.1 * rng.normal(size=16))
        return P.add_op("node_mlp", inputs, out, {"widths": [C, C], "acts": [act, None], "bias": [True, False],
                                                  "ln_eps": [1e-5, None], "n_out": n_out}, params)

    n_el = len(P.meta["atomic_numbers"])
    consts = {
        "multipoles_l": 1, "field_l": 1, "widths": [1.2, 2.5], "density_width": 1.4, "kspace_cutoff": kspace_cutoff,
        "mode": "auto", "field_constant": 14.399645,
        "density_basis": {"sigma2": [1.96], "pref": [[0.3, 0.2]]},
        "feature_basis": {"sigma2": [1.44, 6.25], "pref": [[0.2, 0.1], [0.1, 0.05]]},
        "field_si": False, "si_feat": [[0.05, 0.02], [0.01, 0.005]], "energy_si": True, "si_energy": [0.1, 0.02],
        "rs_feat_offset": 0.1, "rs_energy_offset": 0.02, "rs_l0": [1.0, 0.8], "rs_l1": [0.5, 0.4],
        "rs_tau": [1.5, 2.6], "ext_matrix": (0.1 * rng.normal(size=(8, 4))).tolist(),
        "norms": (1 + 0.1 * rng.random(8)).tolist(),
    }
    s = lin(h, "lrsrc0", hidden, CHARGES, bias=True)
    fm = lin(h, "mix0", hidden, hidden)
    a = P.add_op("act", [lin(h, "fukui_src_l1", hidden, [[8, 0, 1]], bias=True)], "fukui_src_a1", act)
    f = lin(a, "fukui_src", [[8, 0, 1]], [[2, 0, 1]], bias=True, s=0.1, b0=2.0)
    s0 = s = P.add_op("fukui", [s, f], "lrq0", {"irreps": CHARGES})
    pf = None
    for t in range(steps):
        pf = P.add_op("lr_feat", [s], f"lrpot{t}", dict(consts, irreps_in=CHARGES, irreps_out=POTENTIAL))
        ab = P.add_op("add", [lin(pf, f"fu{t}_pot", POTENTIAL, hidden), lin(fm, f"fu{t}_nf", hidden, hidden)],
                      f"fu{t}_ab", {})
        mixed = P.add_op("add", [ab, lin(s, f"fu{t}_q", CHARGES, hidden)], f"fu{t}_mixed", {})
        inv = dot(fm, mixed, f"fu{t}_inv")
        emb = P.add_op("embed", [], f"fu{t}_emb", {"irreps_out": [[C, 0, 1]]},
                       {"table": P.add_tensor("embed", 0.3 * rng.normal(size=(n_el, C)))})
        nl = node_mlp([inv, emb], f"fu{t}_mlp", C)
        nf = uvu("scale", fm, nl, f"fu{t}_tp", hidden, [[C, 0, 1]], hidden, [[0, 0, 0], [1, 0, 1]])
        g = P.add_op("gate", [lin(nf, f"fu{t}_dq_l1", hidden, gate_in, bias=True)], f"fu{t}_dq_g1", gate)
        dq = P.add_op("add", [lin(g, f"fu{t}_dq_s", gate_out, CHARGES, s=0.05),
                              lin(nf, f"fu{t}_dq_v", hidden, CHARGES, s=0.05)], f"fu{t}_dq", {})
        df = lin(g, f"fu{t}_df", gate_out, [[2, 0, 1]], bias=True, s=0.1, b0=2.0)
        s = P.add_op("fukui", [P.add_op("add", [s, dq], f"fu{t}_s", {}), df], f"lrq{t + 1}", {"irreps": CHARGES})
    terms = []
    if local_energy:
        qu = lin(P.add_op("add", [s, s0], "le_q", {}), "le_qup", CHARGES, hidden)
        vu = lin(pf, "le_vup", POTENTIAL, hidden)
        terms.append(node_mlp([dot(fm, qu, "le_dq"), dot(fm, vu, "le_dv")], "e_le", 1))
    params = {f"w{k}": P.add_tensor("linear_w", np.ones((1, 1))) for k in range(4)}
    rho = P.add_op("linear", [s], "lr_rho", {"irreps_in": CHARGES, "irreps_out": CHARGES[:2],
                                             "paths": [[b, b % 2] for b in range(4)]}, params)
    terms.append(P.add_op("lr_energy", [rho], "e_lr", dict(consts, irreps_in=CHARGES[:2])))
    P.add_op("energy", list(e_op.inputs) + terms, "E", dict(e_op.attrs), dict(e_op.params))
    P.meta["polar"] = {"mode": "auto", "multipoles_l": 1, "rho": "lr_rho", "charges": f"lrq{steps}"}
    return P


def synthetic_polar_structures():
    """An open molecule, a slab and a 64-atom crystal (k-space), each with a total charge, spin and field."""
    from ase.build import bulk

    rng = np.random.default_rng(1)

    def crystal(rep, seed):
        at = bulk("C", "diamond", a=3.57, cubic=True) * (rep, rep, rep)
        at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
        at.rattle(0.1, seed=seed)
        return at

    mol = crystal(1, 3)
    mol.pbc = False
    mol.cell = np.zeros((3, 3))
    slab = crystal(1, 4)
    slab.set_cell(np.diag([3.57, 3.57, 14.0]), scale_atoms=False)
    slab.pbc = (True, True, False)
    out = [mol, slab, crystal(2, 5)]
    for i, at in enumerate(out):
        at.info.update(total_charge=float(i % 2), total_spin=1.0 + i, external_field=[0.01, -0.02 * i, 0.03])
    return out
