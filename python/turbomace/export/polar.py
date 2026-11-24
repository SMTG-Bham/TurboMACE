"""Export of the electrostatic stage of mace-torch's ``PolarMACE`` (MACE-POLAR).

The local MACE backbone is exported by :class:`~turbomace.export.mace_export.Exporter`; this module appends the
long-range part as engine ops:

* ``fukui``: Fukui-weighted charge equilibration of the spin-resolved multipoles to the total charge and spin of
  each system;
* ``lr_feat``: Gaussian-type-orbital (GTO) potential features at the atoms from the multipoles of both spin
  channels (k-space for systems with a periodic direction, displaced point charges for open systems), with the
  slab dipole correction, the molecule-in-box corrections (``mixed_periodic``, ``molecule_in_box``: an open system
  in k-space, CPU engine), the external field and the feature normalisation;
* ``lr_energy``: per-atom Coulomb energy of the total multipoles plus the external field times the dipole;
* ``dot_uvu`` / ``scale_uvu``: the two sparse ``uvu`` tensor products of the field blocks;
* ``node_mlp``: the per-atom MLPs (mace's ``RadialMLP``: Linear + LayerNorm + SiLU stacks).

Linear maps are probed as in the rest of the exporter; GTO normalisation constants, self-interaction integrals and
the external-field matrix are read from graph_longrange's buffers, not re-derived.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from ..program import block_offsets, irreps_dim
from .mace_export import _irreps, _np

MODES = ("auto", "realspace", "pbc", "slab", "mixed_periodic", "molecule_in_box")
CUBIC_MADELUNG = 2.837297  # the engines' constant of the molecule-in-box charge correction (graph_longrange's)


class PolarExporter:
    """Emit the electrostatic ops of a PolarMACE model into ``exp.prog``.

    Parameters
    ----------
    exp : Exporter
        The exporter of the backbone; its program receives the ops.
    """

    def __init__(self, exp):
        from .mace_export import UnsupportedModelError

        self.exp = exp
        self.m = exp.model
        self.P = exp.prog
        self.Error = UnsupportedModelError
        m = self.m
        self.ld = int(m.atomic_multipoles_max_l)
        self.lf = int(m.field_feature_max_l)
        self.widths = [float(w) for w in m.field_feature_widths]
        if self.ld > 1 or self.lf > 1:
            raise self.Error("PolarMACE: multipoles and field features above l = 1 are not supported "
                             "(graph_longrange's real-space evaluator stops at l = 1 too)")
        mode = str(getattr(m, "pbc_handling", "auto"))
        if mode not in MODES:
            raise self.Error(f"PolarMACE: pbc_handling {mode!r} is not supported (supported: {MODES})")
        self.mode = mode
        if int(m.num_recursion_steps) < 1:
            raise self.Error("PolarMACE: num_recursion_steps must be at least 1")
        for blk in m.field_dependent_charges_maps:
            if type(blk).__name__ != "AgnosticEmbeddedOneBodyVariableUpdate":
                raise self.Error(f"PolarMACE: field update block {type(blk).__name__} is not supported")
            if type(blk.potential_embedding).__name__ != "AgnosticChargeBiasedLinearPotentialEmbedding":
                raise self.Error("PolarMACE: potential embedding "
                                 f"{type(blk.potential_embedding).__name__} is not supported")
        if type(m.local_electron_energy).__name__ != "OneBodyMLPFieldReadout":
            raise self.Error(f"PolarMACE: field readout {type(m.local_electron_energy).__name__} is not supported")
        self.hidden = _irreps(m.products[0].linear.irreps_out)
        self.charges = _irreps(m.charges_irreps)
        self.potential = _irreps(m.potential_irreps)

    # ------------------------------------------------------------------ helpers
    def readout_mlp(self, ro, x: str, irreps_in, out: str) -> str:
        """NonLinearBiasReadoutBlock with every output column (the Fukui source map)."""
        e, P = self.exp, self.P
        if type(ro).__name__ != "NonLinearBiasReadoutBlock":
            raise self.Error(f"PolarMACE: Fukui readout {type(ro).__name__} is not supported")
        hidden = _irreps(ro.linear_1.irreps_out)
        from .mace_export import _activation_spec

        act = _activation_spec(ro.non_linearity.acts[0])
        a = e.emit_linear(x, out + "_l1", ro.linear_1, irreps_in, hidden)
        a = P.add_op("act", [a], out + "_a1", act)
        a = e.emit_linear(a, out + "_lm", ro.linear_mid, hidden, hidden)
        a = P.add_op("act", [a], out + "_a2", act)
        return e.emit_linear(a, out, ro.linear_2, hidden, _irreps(ro.linear_2.irreps_out))

    def general_readout(self, ro, x: str, irreps_in, out_q: str, out_f: str, n_q: int):
        """GeneralNonLinearBiasReadoutBlock; its output split into the charge blocks and the Fukui scalars."""
        e = self.exp
        nonlin = _irreps(ro.irreps_nonlin)
        hid = _irreps(ro.hidden_irreps)
        a = e.emit_linear(x, out_q + "_l1", ro.linear_1, irreps_in, nonlin)
        a = e.emit_gate(ro.equivariant_nonlin, a, out_q + "_g1", nonlin)
        a = e.emit_linear(a, out_q + "_lm", ro.linear_mid, hid, nonlin)
        a = e.emit_gate(ro.equivariant_nonlin, a, out_q + "_g2", nonlin)
        full = _irreps(ro.linear_2.irreps_out)
        q_irreps, f_irreps = full[:n_q], full[n_q:]
        if f_irreps != [[2, 0, 1]]:
            raise self.Error(f"PolarMACE: unexpected field readout output irreps {full}")
        oo = block_offsets(full)
        f0 = oo[n_q]

        def first(paths, bias, irreps_out):
            return [(bi, bo, W) for bi, bo, W in paths if bo < n_q], bias[:f0], q_irreps

        def last(paths, bias, irreps_out):
            return [(bi, bo - n_q, W) for bi, bo, W in paths if bo >= n_q], bias[f0:], f_irreps

        q = e.emit_linear(a, out_q, ro.linear_2, hid, full, col_select=first)
        f = e.emit_linear(a, out_f, ro.linear_2, hid, full, col_select=last)
        return q, f

    def uvu(self, tp, kind: str, x1: str, x2: str, out: str) -> str:
        """SparseUvuTensorProduct (``l x l -> 0`` dot products or ``l x 0 -> l`` scaling) as an engine op."""
        if type(tp).__name__ != "SparseUvuTensorProduct" or getattr(tp, "layout", "mul_ir") != "mul_ir":
            raise self.Error(f"PolarMACE: tensor product {type(tp).__name__} is not supported")
        ir1, ir2, iro = _irreps(tp.irreps_in1), _irreps(tp.irreps_in2), _irreps(tp.irreps_out)
        w = _np(tp.weight)
        paths, params, off = [], {}, 0
        for k, ins in enumerate(tp.instructions):
            mul1, l1, _ = ir1[ins.i_in1]
            mul2, l2, _ = ir2[ins.i_in2]
            n = int(ins.path_shape[0] * ins.path_shape[1])
            W = w[off: off + n].reshape(mul1, mul2)
            off += n
            c = float(ins.path_weight) / np.sqrt(2 * l1 + 1)
            paths.append([int(ins.i_in1), int(ins.i_in2), int(ins.i_out)])
            # stored [mul2, mul1]: the engine forms x2 @ W^T (dot) or s @ W^T (scale) with one GEMM
            params[f"w{k}"] = self.P.add_tensor("uvu_w", c * W.T)
        mask = _np(tp.output_mask)
        if kind == "dot" and not np.all(mask == 1.0):
            raise self.Error("PolarMACE: partially masked dot-product outputs are not supported")
        attrs = {"irreps_in1": ir1, "irreps_in2": ir2, "irreps_out": iro, "paths": paths}
        name = self.P.add_op(f"{kind}_uvu", [x1, x2], out, attrs, params)
        self._check_uvu(tp, kind, attrs, params)
        return name

    def _check_uvu(self, tp, kind, attrs, params):
        rng = np.random.default_rng(3)
        ir1, ir2, iro = attrs["irreps_in1"], attrs["irreps_in2"], attrs["irreps_out"]
        x1 = rng.normal(size=(5, irreps_dim(ir1)))
        x2 = rng.normal(size=(5, irreps_dim(ir2)))
        with torch.no_grad():
            ref = _np(tp(torch.as_tensor(x1), torch.as_tensor(x2)))
        o1, o2, oo = block_offsets(ir1), block_offsets(ir2), block_offsets(iro)
        y = np.zeros_like(ref)
        for k, (i, j, o) in enumerate(attrs["paths"]):
            M = self.P.tensors[params[f"w{k}"]]
            m1, l1, _ = ir1[i]
            m2, l2, _ = ir2[j]
            d = 2 * l1 + 1
            a = x1[:, o1[i]: o1[i] + m1 * d].reshape(5, m1, d)
            if kind == "dot":
                b = x2[:, o2[j]: o2[j] + m2 * d].reshape(5, m2, d)
                z = np.einsum("nvd,vu->nud", b, M)
                y[:, oo[o]: oo[o] + m1] += np.einsum("nud,nud->nu", a, z)
            else:
                t = x2[:, o2[j]: o2[j] + m2] @ M
                y[:, oo[o]: oo[o] + m1 * d] += (a * t[:, :, None]).reshape(5, -1)
        if not np.allclose(y, ref, rtol=1e-11, atol=1e-11):
            raise RuntimeError(f"PolarMACE: {kind} tensor product layout not understood")

    def node_mlp(self, mlp, inputs: List[str], widths: List[int], out: str) -> str:
        """mace RadialMLP on per-atom inputs (concatenated in order) as a ``node_mlp`` op."""
        layers = self.exp.fcn_spec(mlp)
        if layers[0]["w"].shape[0] != sum(widths):
            raise RuntimeError("PolarMACE: MLP input width mismatch")
        attrs = {"widths": widths, "acts": [L["act"] for L in layers],
                 "bias": [("b" in L) for L in layers],
                 "ln_eps": [(L["ln"]["eps"] if "ln" in L else None) for L in layers],
                 "n_out": int(layers[-1]["w"].shape[1])}
        params = {}
        for j, L in enumerate(layers):
            params[f"w{j}"] = self.P.add_tensor("mlp_w", L["w"])
            if "b" in L:
                params[f"b{j}"] = self.P.add_tensor("mlp_b", L["b"])
            if "ln" in L:
                params[f"lng{j}"] = self.P.add_tensor("mlp_lng", L["ln"]["g"])
                params[f"lnb{j}"] = self.P.add_tensor("mlp_lnb", L["ln"]["b"])
        return self.P.add_op("node_mlp", inputs, out, attrs, params)

    def element_table(self, lin, out: str, n_out: int) -> str:
        """A linear map of the one-hot node attributes as an element table (``embed``)."""
        eye = torch.eye(self.exp.n_el, dtype=torch.float64)
        with torch.no_grad():
            table = _np(lin(eye))
        return self.P.add_op("embed", [], out, {"irreps_out": [[n_out, 0, 1]]},
                             {"table": self.P.add_tensor("embed", table)})

    # ------------------------------------------------------------------ constants
    def lr_constants(self) -> Dict:
        from graph_longrange import utils as gl_utils

        m = self.m
        d = m.electric_potential_descriptor
        c = m.coulomb_energy
        db, fb = d.density_basis, d.feature_basis
        exp_re = [1.0] + [0.0] * 3
        exp_im = [0.0] + [-1.0] * 3
        nd = (self.ld + 1) ** 2
        for basis, n in ((db, nd), (fb, (self.lf + 1) ** 2)):
            if not (np.allclose(_np(basis.real_phase_factors), exp_re[:n])
                    and np.allclose(_np(basis.imag_phase_factors), exp_im[:n])):
                raise self.Error("PolarMACE: unexpected GTO phase convention")
            if basis.use_spline:
                raise self.Error("PolarMACE: splined GTO radial integrals are not supported")

        def radial(basis):  # f_l(k) = pref_l k^l exp(-sigma^2 k^2 / 2) x cl_scale[sigma, l]
            rs = basis.radial_spline
            pref = [_np(rs.pref0)]
            if basis.max_l >= 1:
                pref.append(_np(rs.pref1))
            cl = _np(basis.cl_scale)  # [n_sigma, l+1]
            return {"sigma2": _np(rs.sigma2).tolist(),
                    "pref": [[float(pref[l][s] * cl[s, l]) for l in range(basis.max_l + 1)]
                             for s in range(len(basis.sigmas))]}

        K = len(self.widths)
        si_f = _np(d.self_interaction_terms.overlap_constants)
        si_rs = _np(d.realspace_features.self_interaction.overlap_constants)
        si_e = _np(c.self_interaction_terms.overlap_constants)
        si_e_rs = _np(c.realspace_energy.self_interaction.overlap_constants)
        if not (np.allclose(si_f, si_rs, rtol=1e-14) and np.allclose(si_e, si_e_rs, rtol=1e-14)):
            raise self.Error("PolarMACE: k-space and real-space self-interaction constants differ")
        # feature self-interaction per (l, width): constants laid out as (l, width, m)
        si_feat = [[float(si_f[K * l * l + w * (2 * l + 1)]) for w in range(K)]
                   for l in range(min(self.ld, self.lf) + 1)]
        si_energy = [float(si_e[l * l]) for l in range(self.ld + 1)]
        rf = d.realspace_features
        re_ = c.realspace_energy
        if abs(float(rf.density_smearing_width) - float(m.atomic_multipoles_smearing_width)) > 0:
            raise self.Error("PolarMACE: inconsistent smearing widths")
        ext = _np(m.external_field_contribution.matrix)
        norms = _np(m.field_feature_norms)
        if self.mode in ("mixed_periodic", "molecule_in_box"):
            # the molecule-in-box (and slab) feature corrections map their potential and field through the same matrix
            corr = getattr(getattr(d, "non_periodic_correction_terms", None), "displaced_interactions", None)
            if corr is not None and not np.allclose(_np(corr.matrix), ext, rtol=1e-14, atol=0):
                raise self.Error("PolarMACE: the correction and external-field feature matrices differ")
            if float(getattr(gl_utils, "CUBIC_MADELUNG", CUBIC_MADELUNG)) != CUBIC_MADELUNG:
                raise self.Error("PolarMACE: graph_longrange's Madelung constant differs from the engines'")
        return {
            "multipoles_l": self.ld, "field_l": self.lf, "widths": self.widths,
            "density_width": float(m.atomic_multipoles_smearing_width),
            "kspace_cutoff": float(m.kspace_cutoff), "mode": self.mode,
            "field_constant": float(gl_utils.FIELD_CONSTANT),
            "density_basis": radial(db), "feature_basis": radial(fb),
            "field_si": bool(d.include_self_interaction), "si_feat": si_feat,
            "energy_si": bool(c.include_self_interaction), "si_energy": si_energy,
            "rs_feat_offset": float(rf.offset), "rs_energy_offset": float(re_.offset),
            "rs_l0": _np(rf.l0_factors).tolist(), "rs_l1": _np(rf.l1_factors).tolist(),
            "rs_tau": _np(rf.total_width_factors).tolist(),
            "ext_matrix": ext.tolist(), "norms": norms.tolist(),
        }

    # ------------------------------------------------------------------ main
    def emit(self, feats) -> List[str]:
        """Append the electrostatic stage; return the names of its (unscaled) per-atom energy terms."""
        e, P, m = self.exp, self.P, self.m
        hidden = self.hidden
        for fh, fi in feats:
            if fi != hidden:
                raise self.Error(f"PolarMACE: layer irreps {fi} differ from the hidden irreps {hidden}")
        n_q = len(self.charges)
        # per-layer multipole sources, summed
        s = None
        for i, ((fh, fi), src) in enumerate(zip(feats, m.lr_source_maps)):
            zero = bool(getattr(src, "zero_charges", False))

            def drop_charge(paths, bias, irreps_out):  # zero_charges: column 0 (first channel's charge) is 0
                return [(bi, bo, W) for bi, bo, W in paths if bo != 0], bias * (np.arange(len(bias)) != 0), \
                    irreps_out

            t = e.emit_linear(fh, f"lrsrc{i}", src.linear, fi, self.charges,
                              col_select=drop_charge if zero else None)
            s = t if s is None else P.add_op("add", [s, t], f"lrsum{i}", {})
        # features mixed over the layers
        fm = None
        for i, ((fh, fi), lin) in enumerate(zip(feats, m.layer_feature_mixer.linears)):
            t = e.emit_linear(fh, f"mix{i}", lin, fi, hidden)
            fm = t if fm is None else P.add_op("add", [fm, t], f"mixsum{i}", {})
        h_last = feats[-1][0]
        f = self.readout_mlp(m.fukui_source_map, h_last, hidden, "fukui_src")
        s = P.add_op("fukui", [s, f], "lrq0", {"irreps": self.charges})
        s0 = s
        consts = self.lr_constants()
        lr_attrs = dict(consts, irreps_in=self.charges, irreps_out=self.potential)
        C = sum(mu for mu, l, _ in hidden if l == 0)
        pf = None
        for t, blk in enumerate(m.field_dependent_charges_maps):
            pf = P.add_op("lr_feat", [s], f"lrpot{t}", lr_attrs)
            pe = blk.potential_embedding
            a = e.emit_linear(pf, f"fu{t}_pot", pe.potential_linear, self.potential, hidden)
            b = e.emit_linear(fm, f"fu{t}_nf", pe.node_feats_linear, hidden, hidden)
            c = e.emit_linear(s, f"fu{t}_q", pe.charge_embedding, self.charges, hidden)
            mixed = P.add_op("add", [P.add_op("add", [a, b], f"fu{t}_ab", {}), c], f"fu{t}_mixed", {})
            inv = self.uvu(blk.dot_products, "dot", fm, mixed, f"fu{t}_inv")
            emb = self.element_table(blk.source_embedding, f"fu{t}_emb", C)
            nl = self.node_mlp(blk.nonlinearity, [inv, emb], [C, C], f"fu{t}_mlp")
            nf = self.uvu(blk.tp_out, "scale", fm, nl, f"fu{t}_tp")
            dq, df = self.general_readout(blk.readout, nf, hidden, f"fu{t}_dq", f"fu{t}_df", n_q)
            s = P.add_op("add", [s, dq], f"fu{t}_s", {})
            s = P.add_op("fukui", [s, df], f"lrq{t + 1}", {"irreps": self.charges})
        terms = []
        if bool(getattr(m, "add_local_electron_energy", False)):
            ro = m.local_electron_energy
            qin = P.add_op("add", [s, s0], "le_q", {})
            qu = e.emit_linear(qin, "le_qup", ro.linear_up_q, self.charges, hidden)
            vu = e.emit_linear(pf, "le_vup", ro.linear_up_v, self.potential, hidden)
            dq = self.uvu(ro.dot_products_q, "dot", h_last, qu, "le_dq")
            dv = self.uvu(ro.dot_products_v, "dot", h_last, vu, "le_dv")
            terms.append(self.node_mlp(ro.mlp, [dq, dv], [C, C], "e_le"))
        # total multipoles (sum of the spin channels) -> Coulomb + external-field energy per atom
        rho_irreps = self.charges[: n_q // 2]
        paths = [[b, b % (n_q // 2)] for b in range(n_q)]
        params = {f"w{k}": P.add_tensor("linear_w", np.ones((1, 1))) for k in range(n_q)}
        rho = P.add_op("linear", [s], "lr_rho",
                       {"irreps_in": self.charges, "irreps_out": rho_irreps, "paths": paths}, params)
        terms.append(P.add_op("lr_energy", [rho], "e_lr", dict(consts, irreps_in=rho_irreps)))
        P.meta["polar"] = {"mode": self.mode, "multipoles_l": self.ld, "rho": "lr_rho", "charges": "lrq"
                           + str(len(m.field_dependent_charges_maps))}
        return terms
