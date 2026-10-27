"""Pure-torch executor of a TurboMACE op program (validation only).

It mirrors the engine's layouts (block-major features, per-op semantics) and
uses autograd for forces/stress. It is the golden reference for the C++
backends and must never be on a fast path.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from ..program import Program


def _act(x: torch.Tensor, spec: Dict) -> torch.Tensor:
    f = spec["fn"]
    if f == "silu":
        y = torch.nn.functional.silu(x)
    elif f == "tanh":
        y = torch.tanh(x)
    elif f == "abs":
        y = torch.abs(x)
    elif f == "sigmoid":
        y = torch.sigmoid(x)
    else:
        y = x
    return spec["cst"] * y


def poly_cutoff(r: torch.Tensor, r_max, p: int) -> torch.Tensor:
    u = r / r_max
    env = (1.0 - (p + 1.0) * (p + 2.0) / 2.0 * u**p + p * (p + 2.0) * u ** (p + 1)
           - p * (p + 1.0) / 2.0 * u ** (p + 2))
    return env * (r < r_max)


class ReferenceExecutor:
    def __init__(self, program: Program, dtype=torch.float64, inputs=None):
        self.p = program
        self.inputs = inputs or {}
        self.dtype = dtype
        self.T = {k: torch.as_tensor(v) for k, v in program.tensors.items()}
        self.Tf = {k: (v.to(dtype) if v.is_floating_point() else v.long())
                   for k, v in self.T.items()}

    def t(self, name):
        return self.Tf[name]

    # ------------------------------------------------------------------
    def energy(self, positions, species, edge_index, shifts, batch, n_systems):
        """Per-system energies. ``edge_index[0]`` = sender, ``[1]`` = receiver."""
        snd, rcv = edge_index[0], edge_index[1]
        vec = positions[rcv] - positions[snd] + shifts
        r = torch.linalg.norm(vec, dim=-1)
        N = positions.shape[0]
        V: Dict[str, object] = {"vec": vec, "r": r}
        meta = self.p.meta
        import e3nn.o3 as o3

        V["Y"] = o3.spherical_harmonics(
            list(range(meta["sh_lmax"] + 1)), vec, normalize=True, normalization="component")
        for op in self.p.ops:
            fn = getattr(self, "op_" + op.op)
            V[op.output] = fn(op, V, species=species, snd=snd, rcv=rcv, N=N,
                              batch=batch, n_systems=n_systems)
        return V["E"]

    # ------------------------------------------------------------------ ops
    def op_embed(self, op, V, species, **kw):
        table = self.t(op.params["table"])
        x = table[species]  # [N, D] scalars
        (mul, l, _), = op.attrs["irreps_out"]
        return [x.reshape(-1, 1, mul)]

    def _radial_feats(self, a, r, species, snd, rcv):
        """Radial basis (x cutoff if apply_cutoff) and the cutoff, per edge."""
        rr = r.unsqueeze(-1)
        cut = poly_cutoff(rr, a["cutoff"]["r_max"], a["cutoff"]["p"])
        x = rr
        tr = a["transform"]
        if tr["type"] != "none":
            radii = torch.tensor(tr["radii"], dtype=r.dtype)
        if tr["type"] == "agnesi":
            r0 = 0.5 * (radii[species[snd]] + radii[species[rcv]]).unsqueeze(-1)
            u = rr / r0
            x = 1.0 / (1.0 + tr["a"] * u ** tr["q"] / (1.0 + u ** (tr["q"] - tr["p"])))
        elif tr["type"] == "soft":
            r0 = (radii[species[snd]] + radii[species[rcv]]).unsqueeze(-1)
            p0, p1 = 0.75 * r0, (4.0 / 3.0) * r0
            m = 0.5 * (p0 + p1)
            al = tr["alpha"] / (p1 - p0)
            x = p0 + (rr - p0) * 0.5 * (1.0 + torch.tanh(al * (rr - m)))
        b = a["basis"]
        if b["type"] == "bessel":
            w = torch.tensor(b["w"], dtype=r.dtype)
            basis = b["prefactor"] * torch.sin(w * x) / x
        elif b["type"] == "gaussian":
            mu = torch.tensor(b["w"], dtype=r.dtype)
            basis = torch.exp(b["coeff"] * (x - mu) ** 2)
        else:  # chebyshev T_n(x), n = 1..N
            Ts = [torch.ones_like(x), x]
            for _ in range(b["n"] - 1):
                Ts.append(2 * x * Ts[-1] - Ts[-2])
            basis = torch.cat(Ts[1: b["n"] + 1], dim=-1)
        feats = basis * cut if a["apply_cutoff"] else basis
        return feats, cut

    def op_radial(self, op, V, species, snd, rcv, **kw):
        a = op.attrs
        r = V["r"]
        feats, cut = self._radial_feats(a, r, species, snd, rcv)
        cols = []
        for g, grp in enumerate(a["groups"]):
            h = feats
            if grp.get("pair_inputs"):
                h = torch.cat([h, self.t(op.params[f"g{g}_src"])[species[snd]],
                               self.t(op.params[f"g{g}_tgt"])[species[rcv]]], dim=-1)
            for j, act in enumerate(grp["acts"]):
                h = h @ self.t(op.params[f"g{g}_w{j}"])
                if grp.get("bias", [False] * 99)[j]:
                    h = h + self.t(op.params[f"g{g}_b{j}"])
                eps = grp.get("ln_eps", [None] * 99)[j]
                if eps is not None:
                    h = torch.nn.functional.layer_norm(
                        h, (h.shape[-1],), self.t(op.params[f"g{g}_lng{j}"]),
                        self.t(op.params[f"g{g}_lnb{j}"]), eps)
                if act is not None:
                    h = _act(h, act)
            if grp["post"] == "tanh_sq":
                h = torch.tanh(h**2)
            if not a["apply_cutoff"]:
                h = h * cut
            cols.append(h)
        return torch.cat(cols, dim=-1)

    def op_zbl(self, op, V, species, snd, rcv, N, **kw):
        a = op.attrs
        r = V["r"]
        Zt = torch.tensor(a["Z"], dtype=r.dtype)
        radii = torch.tensor(a["radii"], dtype=r.dtype)
        Zu, Zv = Zt[species[snd]], Zt[species[rcv]]
        aa = a["a_prefactor"] * 0.529 / (Zu ** a["a_exp"] + Zv ** a["a_exp"])
        ra = r / aa
        c = a["c"]
        phi = (c[0] * torch.exp(-3.2 * ra) + c[1] * torch.exp(-0.9423 * ra)
               + c[2] * torch.exp(-0.4028 * ra) + c[3] * torch.exp(-0.2016 * ra))
        v = 14.3996 * Zu * Zv / r * phi
        rm = radii[species[snd]] + radii[species[rcv]]
        v = 0.5 * v * poly_cutoff(r, rm, a["p"])
        return torch.zeros(N, dtype=r.dtype).index_add(0, rcv, v)

    def _linear(self, op, xs: List[torch.Tensor], per_elem=None):
        irreps_out = op.attrs["irreps_out"]
        N = xs[0].shape[0]
        outs = [torch.zeros(N, 2 * l + 1, mul, dtype=xs[0].dtype) for mul, l, _ in irreps_out]
        for k, (bi, bo) in enumerate(op.attrs["paths"]):
            W = self.t(op.params[f"w{k}"])
            if per_elem is None:
                outs[bo] = outs[bo] + xs[bi] @ W
            else:
                outs[bo] = outs[bo] + torch.einsum("nmu,nuv->nmv", xs[bi], W[per_elem])
        for bo in op.attrs.get("bias_blocks", []):
            outs[bo] = outs[bo] + self.t(op.params[f"b{bo}"]).reshape(1, 1, -1)
        return outs

    def op_linear(self, op, V, **kw):
        return self._linear(op, V[op.inputs[0]])

    def op_elem_linear(self, op, V, species, **kw):
        return self._linear(op, V[op.inputs[0]], per_elem=species)

    def op_conv(self, op, V, snd, rcv, N, **kw):
        H = V[op.inputs[0]]
        Y = V[op.inputs[1]]
        R = V[op.inputs[2]]
        irreps_out = op.attrs["irreps_out"]
        outs = [torch.zeros(N, 2 * l + 1, mul, dtype=Y.dtype) for mul, l, _ in irreps_out]
        for k, ins in enumerate(op.attrs["instructions"]):
            idx = self.T[op.params[f"cg_idx{k}"]].long()
            val = self.t(op.params[f"cg_val{k}"])
            hb = H[ins["in_block"]][snd]  # [E, d1, C]
            C = hb.shape[-1]
            w = R[:, ins["w_off"]: ins["w_off"] + C]  # [E, C]
            y = Y[:, ins["sh_off"]: ins["sh_off"] + 2 * ins["sh_l"] + 1]
            Mo, m1, m2 = idx[:, 0], idx[:, 1], idx[:, 2]
            terms = val[None, :, None] * hb[:, m1, :] * y[:, m2, None] * w[:, None, :]
            msg = torch.zeros(hb.shape[0], 2 * irreps_out[ins["out_block"]][1] + 1, C,
                              dtype=Y.dtype).index_add(1, Mo, terms)
            outs[ins["out_block"]] = outs[ins["out_block"]].index_add(0, rcv, msg)
        return outs

    def op_edge_sum(self, op, V, rcv, N, **kw):
        R = V[op.inputs[0]]
        return torch.zeros(N, dtype=R.dtype).index_add(0, rcv, R[:, op.attrs["col"]])

    def op_node_div(self, op, V, **kw):
        xs, rho = V[op.inputs[0]], V[op.inputs[1]]
        d = (op.attrs["a"] * rho + op.attrs["b"]).reshape(-1, 1, 1)
        return [x / d for x in xs]

    def op_add(self, op, V, **kw):
        return [a + b for a, b in zip(V[op.inputs[0]], V[op.inputs[1]])]

    def op_act(self, op, V, **kw):
        return [_act(x, op.attrs) for x in V[op.inputs[0]]]

    def op_edge_mlp(self, op, V, species, snd, rcv, **kw):
        a = op.attrs
        r = V["r"]
        feats, cut = self._radial_feats(a, r, species, snd, rcv)
        A = V[op.inputs[1]][0][:, 0, :]
        B = V[op.inputs[2]][0][:, 0, :]
        h = feats @ self.t(op.params["w_r"]) + A[snd] + B[rcv]
        for j, act in enumerate(a["acts"]):
            if j > 0:
                h = h @ self.t(op.params[f"w{j}"])
            if act is not None:
                h = _act(h, act)
        if not a["apply_cutoff"]:
            h = h * cut
        return h * (r < a["r_max"]).unsqueeze(-1)

    def op_node_input(self, op, V, **kw):
        x = torch.as_tensor(self.inputs[op.attrs["slot"]], dtype=self.dtype)
        (mul, l, _), = op.attrs["irreps_out"]
        return [x.reshape(-1, 1, mul)]

    def op_gate(self, op, V, **kw):
        a = op.attrs
        xs = V[op.inputs[0]]
        ns = a["n_scalars"]
        s0 = xs[0]  # [N, 1, ns + ng]
        outs = []
        if ns:
            outs.append(_act(s0[:, :, :ns], a["act_scalars"]))
        gates = _act(s0[:, 0, ns:], a["act_gates"])  # [N, ng]
        for bi, bo, goff in a["gated"]:
            blk = xs[bi]  # [N, 2l+1, mul]
            outs.append(blk * gates[:, None, goff: goff + blk.shape[2]])
        return outs

    def op_symcon(self, op, V, species, **kw):
        xs = V[op.inputs[0]]
        x = torch.cat(xs, dim=1)  # [N, n_comp, C]
        sp = torch.zeros_like(species) if op.attrs["agnostic"] else species
        outs = []
        for b, blk in enumerate(op.attrs["blocks"]):
            mono = self.T[op.params[f"mono{b}"]].long()
            uidx = self.T[op.params[f"uidx{b}"]].long()
            uval = self.t(op.params[f"uval{b}"])
            W = self.t(op.params[f"w{b}"])  # [n_el, K, C]
            # monomial values [N, n_mono, C]
            mv = torch.ones(x.shape[0], mono.shape[0], x.shape[2], dtype=x.dtype)
            for d in range(mono.shape[1]):
                comp = mono[:, d]
                valid = comp >= 0
                f = torch.where(valid[None, :, None], x[:, comp.clamp(min=0), :],
                                torch.ones((), dtype=x.dtype))
                mv = mv * f
            coef = uval[None, :, None] * W[sp][:, uidx[:, 2], :]  # [N, nnz, C]
            terms = coef * mv[:, uidx[:, 1], :]
            out = torch.zeros(x.shape[0], 2 * blk["L"] + 1, x.shape[2],
                              dtype=x.dtype).index_add(1, uidx[:, 0], terms)
            outs.append(out)
        return outs

    def op_energy(self, op, V, species, batch, n_systems, N, **kw):
        tot = torch.zeros(N, dtype=V["r"].dtype)
        uns = torch.zeros(N, dtype=V["r"].dtype)
        n_scaled = op.attrs.get("n_scaled", len(op.inputs))
        for k, name in enumerate(op.inputs):
            v = V[name]
            if isinstance(v, list):
                v = v[0].reshape(N)
            if k < n_scaled:
                tot = tot + v
            else:
                uns = uns + v
        node_e = (self.t(op.params["e0"])[species] + op.attrs["scale"] * tot + op.attrs["shift"]
                  + uns)
        return torch.zeros(n_systems, dtype=tot.dtype).index_add(0, batch, node_e)


def compute(program: Program, positions, species, edge_index, shifts_unit, cell, batch,
            n_systems, compute_stress=True, features=None):
    """Energy, forces and stress with autograd (reference)."""
    from ..embedding import joint_embedding

    hx = joint_embedding(program, np.asarray(batch), n_systems, features)
    ex = ReferenceExecutor(program, inputs={"joint_embedding": hx})
    pos = torch.as_tensor(positions, dtype=torch.float64).clone().requires_grad_(True)
    cell = torch.as_tensor(cell, dtype=torch.float64).reshape(n_systems, 3, 3)
    batch = torch.as_tensor(batch, dtype=torch.long)
    ei = torch.as_tensor(edge_index, dtype=torch.long)
    us = torch.as_tensor(shifts_unit, dtype=torch.float64)
    eps = torch.zeros(n_systems, 3, 3, dtype=torch.float64, requires_grad=True)
    sym = 0.5 * (eps + eps.transpose(1, 2))
    p = pos + torch.einsum("ni,nij->nj", pos, sym[batch])
    c = cell + torch.einsum("sij,sjk->sik", cell, sym)
    shifts = torch.einsum("ei,eij->ej", us, c[batch[ei[0]]])
    E = ex.energy(p, torch.as_tensor(species, dtype=torch.long), ei, shifts, batch, n_systems)
    gpos, geps = torch.autograd.grad(E.sum(), [pos, eps])
    vol = torch.abs(torch.linalg.det(cell))
    stress = geps / vol.reshape(-1, 1, 1)
    return {"energy": E.detach().numpy(), "forces": (-gpos).numpy(),
            "stress": stress.detach().numpy()}
