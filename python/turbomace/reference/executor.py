"""Pure-torch executor of a TurboMACE op program (validation and the training path).

It mirrors the engine's layouts (block-major features, per-op semantics) and
uses autograd for forces/stress. It is the golden reference for the C++
backends and must never be on a fast path. :mod:`turbomace.training` runs it
with the weights as torch parameters, for derivatives of any order.
"""

from __future__ import annotations

import functools
import math
import sys
from contextlib import nullcontext
from typing import Dict, List

import numpy as np
import torch

from ..program import Program


_LES_PHASE_ELEMENTS = 262144  # 4 MiB of complex128 phases, with at least one wavevector per block


@functools.lru_cache(maxsize=None)
def _e3nn_o3():
    """``e3nn.o3``. e3nn 0.4 unpickles its packaged constants on import, and they hold a ``slice``, which PyTorch 2.6
    and later refuse unless it is allowed: allow it for this import alone."""
    allow = getattr(torch.serialization, "safe_globals", None)
    if allow is None or slice in torch.serialization.get_safe_globals():  # leaving would drop the caller's own entry
        allow = nullcontext
    with allow([slice]):
        import e3nn.o3 as o3
    return o3


def _harmonics(vec, lmax, scripted):
    """Component-normalised real harmonics of the directions of ``vec``, up to ``lmax``.

    TorchScript replaces the backward of e3nn's scripted polynomials with a fused kernel after a few calls, and keeps
    that kernel for the process. On a GPU it cannot take batched seeds (``is_grads_batched``). ``scripted=False``
    runs the Python function that e3nn compiled, so autograd records plain operators."""
    o3 = _e3nn_o3()
    if scripted:
        return o3.spherical_harmonics(list(range(lmax + 1)), vec, normalize=True, normalization="component")
    polynomials = sys.modules["e3nn.o3._spherical_harmonics"]._spherical_harmonics
    polynomials = getattr(polynomials, "_torchdynamo_inline", polynomials)
    x, y, z = torch.nn.functional.normalize(vec, dim=-1).unbind(-1)
    norms = [math.sqrt(2 * l + 1) for l in range(lmax + 1) for _ in range(2 * l + 1)]
    return polynomials(lmax, x, y, z) * vec.new_tensor(norms)


def _les_potential_block(positions, charges, vectors, weights):
    phases = torch.exp(1j * (positions @ vectors.T))
    structure_factor = (charges[:, None] * phases).sum(0)
    return (phases.conj() * (weights * structure_factor)[None, :]).real.sum(1)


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
    def __init__(self, program: Program, dtype=torch.float64, inputs=None, systems=None, tensors=None, device=None,
                 consts=None, node_energy=False):
        """``device`` (default CPU) is where the program's constants live and the computation runs: the positions
        given to :meth:`energy` and every weight in ``tensors`` must be there, with ``dtype``.
        ``consts`` is the ``(T, Tf)`` pair of an earlier executor of the same program, device and dtype (the
        constants are then not converted and copied again)."""
        self.p = program
        self.inputs = inputs or {}
        # per-system data of the long-range ops: cell [S,3,3] (strained), pbc [S,3], total_charge, total_spin,
        # external_field [S,3]
        self.systems = systems or {}
        self.return_node_energy = node_energy
        self.scripted_harmonics = True  # see _harmonics
        #: Outputs of ops besides the energy (``latent_charges``, ``les_energy`` of a MACELES program)
        self.aux: Dict[str, torch.Tensor] = {}
        self.dtype = dtype
        self.dev = torch.device(device) if device is not None else torch.device("cpu")
        if consts is None:
            # A validation pass can populate this cache under inference_mode. Backward on a later
            # training pass needs to save ordinary tensors, including these fixed coupling coefficients.
            with torch.inference_mode(False):
                T = {k: torch.as_tensor(v).to(self.dev) for k, v in program.tensors.items()}
                consts = (T, {k: (v.to(dtype) if v.is_floating_point() else v.long()) for k, v in T.items()})
        self.consts = consts
        self.T, self.Tf = consts[0], dict(consts[1])
        # weights given as torch tensors (for example the parameters of turbomace.training) replace the
        # program's own: the energy is then differentiable with respect to them
        self.Tf.update(tensors or {})

    def t(self, name):
        return self.Tf[name]

    def _attr(self, values, dtype):
        """An op attribute (a list of numbers) as a device tensor, made once and kept with the executor's constants:
        no host-to-device copy per call (CUDA graph capture of a training step allows none, #802)."""
        key = f"__attr/{np.asarray(values).tolist()!r}/{dtype}"  # exact: Python floats repr round-trip
        t = self.T.get(key)
        if t is None:
            with torch.inference_mode(False):
                t = torch.tensor(values, dtype=dtype, device=self.dev)
            self.T[key] = t
        return t

    def _sender(self, x, snd):
        """Each edge's sender row of the node quantity ``x``: every gather from senders goes through here (the
        Bloch-phase executor of :mod:`turbomace.bloch` mixes copies at these points)."""
        return x[snd]

    # ------------------------------------------------------------------
    def energy(self, positions, species, edge_index, shifts, batch, n_systems):
        """Per-system energies. ``edge_index[0]`` = sender, ``[1]`` = receiver."""
        snd, rcv = edge_index[0], edge_index[1]
        vec = positions[rcv] - self._sender(positions, snd) + shifts
        r = torch.linalg.norm(vec, dim=-1)
        N = positions.shape[0]
        V: Dict[str, object] = {"vec": vec, "r": r, "pos": positions}
        meta = self.p.meta
        sh_vec = vec[:, [1, 2, 0]] if meta.get("sh_frame") == "yzx" else vec
        V["Y"] = _harmonics(sh_vec, meta["sh_lmax"], self.scripted_harmonics)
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
            radii = self._attr(tr["radii"], r.dtype)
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
            w = self._attr(b["w"], r.dtype)
            basis = b["prefactor"] * torch.sin(w * x) / x
        elif b["type"] == "gaussian":
            mu = self._attr(b["w"], r.dtype)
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

    def op_zbl(self, op, V, species, snd, rcv, N, edge_weights=None, **kw):
        a = op.attrs
        r = V["r"]
        Zt = self._attr(a["Z"], r.dtype)
        radii = self._attr(a["radii"], r.dtype)
        Zu, Zv = Zt[species[snd]], Zt[species[rcv]]
        aa = a["a_prefactor"] * 0.529 / (Zu ** a["a_exp"] + Zv ** a["a_exp"])
        ra = r / aa
        c = a["c"]
        phi = (c[0] * torch.exp(-3.2 * ra) + c[1] * torch.exp(-0.9423 * ra)
               + c[2] * torch.exp(-0.4028 * ra) + c[3] * torch.exp(-0.2016 * ra))
        v = 14.3996 * Zu * Zv / r * phi
        rm = radii[species[snd]] + radii[species[rcv]]
        v = 0.5 * v * poly_cutoff(r, rm, a["p"])
        if edge_weights is not None:
            v = v * edge_weights
        return torch.zeros(N, dtype=r.dtype, device=self.dev).index_add(0, rcv, v)

    def _linear(self, op, xs: List[torch.Tensor], per_elem=None):
        irreps_out = op.attrs["irreps_out"]
        N = xs[0].shape[0]
        outs = [torch.zeros(N, 2 * l + 1, mul, dtype=xs[0].dtype, device=self.dev) for mul, l, _ in irreps_out]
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
        outs = [torch.zeros(N, 2 * l + 1, mul, dtype=Y.dtype, device=self.dev) for mul, l, _ in irreps_out]
        for k, ins in enumerate(op.attrs["instructions"]):
            idx = self.T[op.params[f"cg_idx{k}"]].long()
            val = self.t(op.params[f"cg_val{k}"])
            hb = self._sender(H[ins["in_block"]], snd)  # [E, d1, C]
            C = hb.shape[-1]
            w = R[:, ins["w_off"]: ins["w_off"] + C]  # [E, C]
            y = Y[:, ins["sh_off"]: ins["sh_off"] + 2 * ins["sh_l"] + 1]
            Mo, m1, m2 = idx[:, 0], idx[:, 1], idx[:, 2]
            terms = val[None, :, None] * hb[:, m1, :] * y[:, m2, None] * w[:, None, :]
            msg = torch.zeros(hb.shape[0], 2 * irreps_out[ins["out_block"]][1] + 1, C,
                              dtype=Y.dtype, device=self.dev).index_add(1, Mo, terms)
            outs[ins["out_block"]] = outs[ins["out_block"]].index_add(0, rcv, msg)
        return outs

    def op_edge_sum(self, op, V, rcv, N, **kw):
        R = V[op.inputs[0]]
        return torch.zeros(N, dtype=R.dtype, device=self.dev).index_add(0, rcv, R[:, op.attrs["col"]])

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
        h = feats @ self.t(op.params["w_r"]) + self._sender(A, snd) + B[rcv]
        for j, act in enumerate(a["acts"]):
            if j > 0:
                h = h @ self.t(op.params[f"w{j}"])
            if act is not None:
                h = _act(h, act)
        if not a["apply_cutoff"]:
            h = h * cut
        return h * (r < a["r_max"]).unsqueeze(-1)

    def op_node_input(self, op, V, **kw):
        x = torch.as_tensor(self.inputs[op.attrs["slot"]], dtype=self.dtype, device=self.dev)
        (mul, l, _), = op.attrs["irreps_out"]
        return [x.reshape(-1, 1, mul)]

    def op_field_input(self, op, V, batch, **kw):
        """The system's external field at each atom, 1x1o (a MACEField's input)."""
        f = torch.as_tensor(self.systems["field"], dtype=self.dtype, device=self.dev).reshape(-1, 3)
        return [f[batch].reshape(-1, 3, 1)]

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
            mv = torch.ones(x.shape[0], mono.shape[0], x.shape[2], dtype=x.dtype, device=self.dev)
            for d in range(mono.shape[1]):
                comp = mono[:, d]
                valid = comp >= 0
                f = torch.where(valid[None, :, None], x[:, comp.clamp(min=0), :],
                                torch.ones((), dtype=x.dtype, device=self.dev))
                mv = mv * f
            coef = uval[None, :, None] * W[sp][:, uidx[:, 2], :]  # [N, nnz, C]
            terms = coef * mv[:, uidx[:, 1], :]
            out = torch.zeros(x.shape[0], 2 * blk["L"] + 1, x.shape[2],
                              dtype=x.dtype, device=self.dev).index_add(1, uidx[:, 0], terms)
            outs.append(out)
        return outs

    def op_energy(self, op, V, species, batch, n_systems, N, **kw):
        if "n_heads" in op.attrs:  # several heads: each atom takes its head's terms and offsets
            H, ns = op.attrs["n_heads"], op.attrs["n_scaled"]
            nt = (len(op.inputs) - 1) // H
            hidx = V[op.inputs[-1]][0].reshape(N).long()
            e0 = self.t(op.params["e0"]).reshape(H, -1)
            node_e = torch.zeros(N, dtype=V["r"].dtype, device=self.dev)
            for h in range(H):
                vals = [V[name] for name in op.inputs[h * nt: (h + 1) * nt]]
                vals = [v[0].reshape(N) if isinstance(v, list) else v for v in vals]
                tot = sum(vals[:ns], torch.zeros(N, dtype=node_e.dtype, device=self.dev))
                uns = sum(vals[ns:], torch.zeros(N, dtype=node_e.dtype, device=self.dev))
                e_h = e0[h][species] + op.attrs["scales"][h] * tot + op.attrs["shifts"][h] + uns
                node_e = torch.where(hidx == h, e_h, node_e)
        else:
            tot = torch.zeros(N, dtype=V["r"].dtype, device=self.dev)
            uns = torch.zeros(N, dtype=V["r"].dtype, device=self.dev)
            n_scaled = op.attrs.get("n_scaled", len(op.inputs))
            for k, name in enumerate(op.inputs):
                v = V[name]
                if isinstance(v, list):
                    v = v[0].reshape(N)
                if k < n_scaled:
                    tot = tot + v
                else:
                    uns = uns + v
            node_e = self.t(op.params["e0"])[species] + op.attrs["scale"] * tot + op.attrs["shift"] + uns
        if self.return_node_energy:
            self.aux["node_energy"] = node_e
        return torch.zeros(n_systems, dtype=node_e.dtype, device=self.dev).index_add(0, batch, node_e)

    # ------------------------------------------------------------------ latent Ewald summation (MACELES)
    def op_lr_les(self, op, V, batch, n_systems, **kw):
        """Latent Ewald summation of the per-atom charges ``q`` (Cheng, npj Comput. Mater. 11, 80 (2025)).

        Each charge is a Gaussian of width ``sigma`` (a point charge smoothed by ``exp(-sigma^2 k^2 / 2)``)::

            periodic: E = (1 / 2V) sum_{0 < |k| <= 2 pi / dl} (4 pi C / k^2) exp(-sigma^2 k^2 / 2) |S(k)|^2
                          - C sum_i q_i^2 / (sqrt(2 pi) sigma),         S(k) = sum_i q_i exp(i k . r_i)
            open:     E = C sum_{i < j} q_i q_j erf(r_ij / (sqrt(2) sigma)) / r_ij

        ``C`` is the Coulomb constant (eV Angstrom). The charges are not shifted to a zero mean; the ``k = 0``
        term is dropped. The energy is split over the atoms as ``q_i phi_i / 2`` of the smooth potential ``phi``
        (minus the self term), which adds up to ``E`` in every system. Fully periodic and fully open systems
        only: mace-torch treats a partially periodic structure as periodic in all three directions.

        Returns the per-atom energies ``[N]``; the charges and the per-system energies are kept in ``self.aux``.
        """
        a = op.attrs
        q_all = V[op.inputs[0]][0].reshape(-1)
        pos = V["pos"]
        N = pos.shape[0]
        C, sigma, dl = float(a["coulomb"]), float(a["sigma"]), float(a["dl"])
        out = torch.zeros(N, dtype=pos.dtype, device=pos.device)
        b_np = np.asarray(batch.cpu() if hasattr(batch, "cpu") else batch)
        pbc = np.asarray(self.systems["pbc"], dtype=bool).reshape(n_systems, 3)
        for s in range(n_systems):
            idx = torch.as_tensor(np.nonzero(b_np == s)[0], device=pos.device)
            if len(idx) == 0:
                continue
            ps, q = pos[idx], q_all[idx]
            if pbc[s].all():
                cell = self.systems["cell"][s].to(pos.dtype)
                vol = torch.abs(torch.linalg.det(cell))
                recip = 2.0 * np.pi * torch.linalg.inv(cell).T  # rows b_i, a_i . b_j = 2 pi delta_ij
                kmax = 2.0 * np.pi / dl
                length = torch.linalg.norm(cell.detach(), dim=1).cpu().numpy()
                m = np.floor(kmax * length / (2.0 * np.pi)).astype(int) + 1  # |n_i| <= kmax |a_i| / 2 pi
                n = torch.as_tensor(np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in m], indexing="ij"),
                                             -1).reshape(-1, 3), dtype=pos.dtype, device=pos.device)
                n = n[(n != 0).any(1)]
                k = n @ recip
                k2 = (k * k).sum(1)
                keep = k2 <= kmax * kmax * (1.0 + 1e-12)
                k, k2 = k[keep], k2[keep]
                w = 4.0 * np.pi * C / k2 * torch.exp(-0.5 * sigma * sigma * k2)
                block = max(1, _LES_PHASE_ELEMENTS // len(q))
                if len(k) <= block:
                    potential = _les_potential_block(ps, q, k, w)
                else:
                    from torch.utils.checkpoint import checkpoint

                    # Backpropagate through one phase table at a time, including gradients
                    # of the readout charges and the strain-dependent k vectors and weights.
                    potential = torch.zeros_like(q)
                    for start in range(0, len(k), block):
                        args = ps, q, k[start:start + block], w[start:start + block]
                        if torch.is_grad_enabled():
                            potential = potential + checkpoint(_les_potential_block, *args, use_reentrant=False,
                                                               preserve_rng_state=False)
                        else:
                            potential = potential + _les_potential_block(*args)
                e = 0.5 * q * potential / vol - C * q * q / (np.sqrt(2.0 * np.pi) * sigma)
            elif not pbc[s].any():
                d = ps[:, None, :] - ps[None, :, :]
                eye = torch.eye(len(idx), dtype=torch.bool, device=pos.device)
                r = torch.linalg.norm(torch.where(eye[..., None], torch.ones_like(d), d), dim=-1)
                pair = C * torch.erf(r / (np.sqrt(2.0) * sigma)) / r
                pair = torch.where(eye, torch.zeros_like(pair), pair)
                e = 0.5 * q * (pair @ q)
            else:
                raise ValueError("MACELES: slabs and other partially periodic systems are not supported (fully "
                                 "periodic or fully open structures only)")
            out = out.index_put((idx,), e)
        self.aux["latent_charges"] = q_all
        self.aux["les_energy"] = torch.zeros(n_systems, dtype=pos.dtype, device=pos.device).index_add(0, batch, out)
        if self.return_node_energy:
            self.aux["les_node_energy"] = out
        return out

    # ------------------------------------------------------------------ polar (long-range) ops
    def op_fukui(self, op, V, batch, n_systems, **kw):
        xs = [x.clone() for x in V[op.inputs[0]]]
        f = V[op.inputs[1]][0][:, 0, :]  # [N, 2]
        nb = len(xs) // 2
        Q = torch.as_tensor(self.systems["charge"], dtype=f.dtype)
        Sp = torch.as_tensor(self.systems["spin"], dtype=f.dtype)
        target = torch.stack([(Q + Sp - 1) / 2, (Q - Sp + 1) / 2], 1)  # [S, 2]
        norm = torch.zeros(n_systems, 2, dtype=f.dtype).index_add(0, batch, f)
        norm = torch.where(norm == 0, torch.ones_like(norm), norm)
        fh = f / norm[batch]
        for c in range(2):
            q = xs[c * nb][:, 0, 0]
            tot = torch.zeros(n_systems, dtype=f.dtype).index_add(0, batch, q)
            xs[c * nb] = (q + fh[:, c] * (target[:, c] - tot)[batch]).reshape(-1, 1, 1)
        return xs

    def op_dot_uvu(self, op, V, **kw):
        x1, x2 = V[op.inputs[0]], V[op.inputs[1]]
        (mo, _, _), = op.attrs["irreps_out"]
        out = torch.zeros(x1[0].shape[0], 1, mo, dtype=x1[0].dtype)
        for k, (i, j, o) in enumerate(op.attrs["paths"]):
            z = x2[j] @ self.t(op.params[f"w{k}"])  # [N, d, mul1]
            out = out + (x1[i] * z).sum(1, keepdim=True)
        return [out]

    def op_scale_uvu(self, op, V, **kw):
        x1, x2 = V[op.inputs[0]], V[op.inputs[1]]
        outs = [torch.zeros(x1[0].shape[0], 2 * l + 1, mul, dtype=x1[0].dtype)
                for mul, l, _ in op.attrs["irreps_out"]]
        for k, (i, j, o) in enumerate(op.attrs["paths"]):
            t = x2[j][:, 0, :] @ self.t(op.params[f"w{k}"])  # [N, mul1]
            outs[o] = outs[o] + x1[i] * t[:, None, :]
        return outs

    def op_field_tp(self, op, V, **kw):
        """A MACEField field block's coupling of the features to the field, any l: per path (i, o),
        ``y_o[n, b, w] += sum K[u, w] C[a, mu, b] h_i[n, a, u] E[n, mu]``."""
        h, e = V[op.inputs[0]], V[op.inputs[1]][0][:, :, 0]  # blocks [N, d, mul]; the field [N, 3]
        outs = [torch.zeros(h[0].shape[0], 2 * l + 1, mul, dtype=h[0].dtype) for mul, l, _ in op.attrs["irreps_out"]]
        for k, (i, o) in enumerate(op.attrs["paths"]):
            K = self.t(op.params[f"w{k}"])
            di, do = h[i].shape[1], outs[o].shape[1]
            C = self.t(op.params[f"c{k}"]).reshape(di, 3, do)
            M = torch.einsum("amb,nm->nab", C, e)
            outs[o] = outs[o] + torch.einsum("nau,nab,uw->nbw", h[i], M, K)
        return outs

    def op_node_mlp(self, op, V, **kw):
        a = op.attrs
        h = torch.cat([V[n][0][:, 0, :] if isinstance(V[n], list) else V[n].reshape(V[n].shape[0], -1)
                       for n in op.inputs], dim=1)
        for j, act in enumerate(a["acts"]):
            h = h @ self.t(op.params[f"w{j}"])
            if a["bias"][j]:
                h = h + self.t(op.params[f"b{j}"])
            if a["ln_eps"][j] is not None:
                h = torch.nn.functional.layer_norm(h, (h.shape[1],), self.t(op.params[f"lng{j}"]),
                                                   self.t(op.params[f"lnb{j}"]), a["ln_eps"][j])
            if act is not None:
                h = _act(h, act)
        return [h.reshape(h.shape[0], 1, -1)]

    def _lr_modes(self, a, S):
        """Per system: "rs" (real space), "k" (k-space) or "kslab" (k-space + slab dipole correction)."""
        pbc = self.systems["pbc"]
        out = []
        for s in range(S):
            p = pbc[s]
            if a["mode"] == "realspace" or (a["mode"] == "auto" and not p.any()):
                out.append("rs")
            elif a["mode"] == "slab" or (a["mode"] in ("auto", "mixed_periodic") and list(p) == [True, True, False]):
                out.append("kslab")
            elif a["mode"] in ("auto", "mixed_periodic", "pbc") and (p.any() or a["mode"] == "pbc"):
                out.append("k")
            else:
                raise ValueError("molecule-in-box electrostatics are not in the reference executor (the CPU engine "
                                 "computes them)")
        return out

    @staticmethod
    def _basis(spec, l_max, k, k2):
        """GTO Fourier basis [K, n_sigma, (l_max+1)^2] (complex) for k-vectors k [K, 3]."""
        cols = []
        for w, s2 in enumerate(spec["sigma2"]):
            g = torch.exp(-0.5 * s2 * k2)
            row = [spec["pref"][w][0] * g * (4 * np.pi) ** -0.5 + 0j]
            if l_max >= 1:
                for c in (1, 2, 0):  # e3nn order (y, z, x); phase -i
                    row.append(-1j * spec["pref"][w][1] * g * (3 / (4 * np.pi)) ** 0.5 * k[:, c])
            cols.append(torch.stack(row, -1))
        return torch.stack(cols, 1)

    def _kvectors(self, s, kc, a):
        c = self.systems["cell"][s]
        box = self.systems.get("box", [None] * (s + 1))[s]
        if box is not None and a["mode"] in ("pbc", "slab") and a.get("open_cell", "box") == "box":
            c = box  # an open system: mace-torch's box around its atoms
        cell0 = c.detach().numpy()
        rcell0 = 2 * np.pi * np.linalg.inv(cell0.T)
        nmax = np.ceil(kc / np.einsum("ij,ij->i", rcell0, cell0 / np.linalg.norm(cell0, axis=1, keepdims=True)))
        n1, n2, n3 = (int(x) for x in nmax)
        grid = [(a, b, d) for a in range(0, n1) for b in range(-n2, n2) for d in range(-n3, n3)
                if a > 0 or (a == 0 and b > 0) or (a == 0 and b == 0 and d > 0)]
        n = np.array(grid, dtype=np.float64).reshape(-1, 3)
        n = n[np.einsum("ni,ni->n", n @ rcell0, n @ rcell0) <= kc * kc]
        rcell = 2 * np.pi * torch.linalg.inv(c.transpose(0, 1))
        k = torch.as_tensor(n) @ rcell
        return k, (k * k).sum(1), torch.abs(torch.linalg.det(c))

    def _rs_charges(self, q, pos, ld, delta):
        """Displaced point charges [4n] and positions [4n, 3] of multipoles q [n, (ld+1)^2]."""
        if ld == 0:
            return q[:, 0], pos, torch.arange(pos.shape[0])
        e = torch.eye(3, dtype=pos.dtype) * delta
        P = torch.stack([pos, pos + e[0], pos + e[1], pos + e[2]], 1).reshape(-1, 3)
        Qd = torch.stack([q[:, 3], q[:, 1], q[:, 2]], 1) / delta  # x, y, z displaced
        Q = torch.cat([(q[:, 0] - Qd.sum(1))[:, None], Qd], 1).reshape(-1)
        return Q, P, torch.arange(pos.shape[0]).repeat_interleave(4)

    def _rs_kernel(self, Pa, Pb, owner_a, owner_b, tau, C):
        d = torch.linalg.norm(Pa[:, None, :] - Pb[None, :, :], dim=-1)
        K = torch.erf(0.5 * d / tau) / (d + 1e-6) * C / (4 * np.pi)
        return K * (owner_a[:, None] != owner_b[None, :])

    def _rs_features(self, a, ps, q):
        """Open-system field features for one spin channel, excluding self and applied fields."""
        ld, lf, K = a["multipoles_l"], a["field_l"], len(a["widths"])
        nf, C = (lf + 1) ** 2, a["field_constant"]
        Q, P, own = self._rs_charges(q, ps, ld, a["rs_feat_offset"])
        # receivers: the atoms, displaced too for l = 1 features
        _, PR, ownR = self._rs_charges(torch.zeros(len(ps), 4, dtype=ps.dtype), ps, 1 if lf else 0,
                                       a["rs_feat_offset"])
        sc = []
        for w in range(K):
            Kmat = self._rs_kernel(PR, P, ownR, own, a["rs_tau"][w], C)
            sc.append(Kmat @ Q)  # [n * (4 or 1)]
        sc = torch.stack(sc, 1).reshape(len(ps), nf, K)
        f = torch.zeros(len(ps), K * nf, dtype=ps.dtype)
        l0 = torch.as_tensor(a["rs_l0"], dtype=ps.dtype, device=ps.device)
        f[:, :K] = l0 * sc[:, 0]
        if lf:
            l1 = torch.as_tensor(a["rs_l1"], dtype=ps.dtype, device=ps.device)
            for m, sub in enumerate((2, 3, 1)):  # y, z, x displaced receivers
                f[:, K + m::3] = l1 * (sc[:, sub] - sc[:, 0])
        return f

    def op_lr_feat(self, op, V, batch, n_systems, **kw):
        a = op.attrs
        ld, lf, K = a["multipoles_l"], a["field_l"], len(a["widths"])
        nf = (lf + 1) ** 2
        xs = V[op.inputs[0]]
        nb = len(xs) // 2
        pos = V["pos"]
        N = pos.shape[0]
        C = a["field_constant"]
        ext = torch.as_tensor(a["ext_matrix"], dtype=pos.dtype, device=pos.device)
        chans = [torch.cat([x.reshape(N, -1) for x in xs[c * nb:(c + 1) * nb]], 1) for c in range(2)]
        feats = [torch.zeros(N, K * nf, dtype=pos.dtype) for _ in range(2)]  # layout (l, width, m)
        modes = self._lr_modes(a, n_systems)
        b_np = np.asarray(batch)
        for s in range(n_systems):
            idx = torch.as_tensor(np.nonzero(b_np == s)[0])
            if len(idx) == 0:
                continue
            ps = pos[idx]
            for c in range(2):
                q = chans[c][idx]
                if modes[s] == "rs":
                    f = self._rs_features(a, ps, q)
                    if a["field_si"]:
                        f = f + self._si_feat(a, q, K, lf, ld)
                else:
                    k, k2, vol = self._kvectors(s, a["kspace_cutoff"], a)
                    Bd = self._basis(a["density_basis"], ld, k, k2)[:, 0, :]  # [K, nd]
                    Bf = self._basis(a["feature_basis"], lf, k, k2)  # [K, K_w, nf]
                    ph = torch.exp(-1j * (ps @ k.T))  # [n, K]
                    rho = ((q + 0j).T @ ph).T  # [K, nd]: sum_j q_jd e^{-ik r_j}
                    rho = (rho * Bd).sum(1)  # [K]
                    w = rho / k2  # [K]
                    proj = (2 * C / vol) * ((torch.conj(Bf) * w[:, None, None]).reshape(len(k), K * nf).T
                                            @ torch.conj(ph).T).real.T  # [n, K_w * nf] (width, lm)
                    proj = proj.reshape(len(idx), K, nf)
                    f = torch.cat([proj[:, :, l * l:(l + 1) ** 2].reshape(len(idx), -1) for l in range(lf + 1)], 1)
                    if not a["field_si"]:
                        f = f - self._si_feat(a, q, K, lf, ld)
                    if modes[s] == "kslab":
                        mz = (ps[:, 2] * q[:, 0]).sum() + (q[:, 2].sum() if ld else 0.0)
                        Ez = C * mz / vol
                        nfld = torch.stack([Ez * ps[:, 2], Ez.expand(len(idx)), torch.zeros_like(ps[:, 0]),
                                            torch.zeros_like(ps[:, 0])], 1)  # [V, Ez, Ex, Ey]
                        f = f + nfld @ ext.T
                feats[c] = feats[c].index_put((idx,), f)
            # external field, about the barycentre of each system
            E = torch.as_tensor(self.systems["field"][s], dtype=pos.dtype)
            rel = ps - ps.mean(0)
            nfld = torch.cat([(rel @ E)[:, None], E[[2, 0, 1]].expand(len(idx), 3)], 1)
            half = 0.5 * nfld @ ext.T
            for c in range(2):
                feats[c] = feats[c].index_put((idx,), feats[c][idx] + half)
        norms = torch.as_tensor(a["norms"], dtype=pos.dtype)
        outs = []
        for c in range(2):
            f = feats[c] / norms
            outs.append(f[:, :K].reshape(N, 1, K))
            if lf:
                outs.append(f[:, K:].reshape(N, K, 3).transpose(1, 2))
        return outs

    @staticmethod
    def _si_feat(a, q, K, lf, ld):
        n = q.shape[0]
        f = torch.zeros(n, K * (lf + 1) ** 2, dtype=q.dtype)
        for l in range(min(lf, ld) + 1):
            for w in range(K):
                o = K * l * l + w * (2 * l + 1)
                f[:, o: o + 2 * l + 1] = a["si_feat"][l][w] * q[:, l * l:(l + 1) ** 2]
        return f

    def _rs_energy(self, a, ps, q):
        """Open-system pair contribution per site, excluding self and applied fields."""
        ld, C = a["multipoles_l"], a["field_constant"]
        Q, P, own = self._rs_charges(q, ps, ld, a["rs_energy_offset"])
        Kmat = self._rs_kernel(P, P, own, own, a["density_width"], C)
        phi = Kmat @ Q
        e = 0.5 * Q * phi
        e = torch.zeros(len(ps), dtype=ps.dtype).index_add(0, own, e)
        return e

    def op_lr_energy(self, op, V, batch, n_systems, **kw):
        a = op.attrs
        ld = a["multipoles_l"]
        xs = V[op.inputs[0]]
        pos = V["pos"]
        N = pos.shape[0]
        C = a["field_constant"]
        q_all = torch.cat([x.reshape(N, -1) for x in xs], 1)  # [N, nd]
        out = torch.zeros(N, dtype=pos.dtype)
        modes = self._lr_modes(a, n_systems)
        b_np = np.asarray(batch)
        si = torch.as_tensor([a["si_energy"][l] for l in range(ld + 1) for _ in range(2 * l + 1)], dtype=pos.dtype)
        for s in range(n_systems):
            idx = torch.as_tensor(np.nonzero(b_np == s)[0])
            if len(idx) == 0:
                continue
            ps, q = pos[idx], q_all[idx]
            if modes[s] == "rs":
                e = self._rs_energy(a, ps, q)
                if a["energy_si"]:
                    e = e + 0.5 * (si * q * q).sum(1)
            else:
                k, k2, vol = self._kvectors(s, a["kspace_cutoff"], a)
                Bd = self._basis(a["density_basis"], ld, k, k2)[:, 0, :]  # [K, nd]
                ph = torch.exp(-1j * (ps @ k.T))  # [n, K]
                rho = (((q + 0j).T @ ph).T * Bd).sum(1)  # [K]
                # P_nd = (2C/V) sum_k Re[conj(rho_k) B_d(k) e^{-ik r_n}] / k^2
                Pn = (2 * C / vol) * (ph @ (torch.conj(rho)[:, None] * Bd / k2[:, None])).real  # [n, nd]
                e = 0.5 * (q * Pn).sum(1)
                if not a["energy_si"]:
                    e = e - 0.5 * (si * q * q).sum(1)
                if modes[s] == "kslab":
                    mz = (ps[:, 2] * q[:, 0]).sum() + (q[:, 2].sum() if ld else 0.0)
                    e = e + 0.5 * (q[:, 0] * ps[:, 2] + (q[:, 2] if ld else 0.0)) * C * mz / vol
            E = torch.as_tensor(self.systems["field"][s], dtype=pos.dtype)
            dip = q[:, :1] * ps
            if ld:
                dip = dip + q[:, [3, 1, 2]]
            e = e + dip @ E
            out = out.index_put((idx,), e)
        return out


def _long_range_systems(program, positions, cell, c, batch, sym, S, pbc, total_charge, total_spin, external_field):
    """Per-system data shared by the reference executor and the Gaudi host stage.

    ``cell`` is unstrained and ``c`` includes the symmetric strain ``sym``. The open box is fixed for positional
    derivatives and strained with the atoms for cell derivatives.
    """
    systems = {
        "cell": c,
        "pbc": (np.asarray(pbc, dtype=bool).reshape(S, 3) if pbc is not None
                else np.abs(np.asarray(cell).reshape(S, 9)).sum(1, keepdims=True).repeat(3, 1) > 0),
        "charge": np.zeros(S) if total_charge is None else np.asarray(total_charge, dtype=np.float64).reshape(S),
        "spin": np.ones(S) if total_spin is None else np.asarray(total_spin, dtype=np.float64).reshape(S),
        "field": (np.zeros((S, 3)) if external_field is None
                  else np.asarray(external_field, dtype=np.float64).reshape(S, 3)),
    }
    # mace-torch's box around an open system (extent + 2 r_max + 1 along x, y, z), which its k-space sum takes
    # under pbc_handling "pbc" / "slab" by default: fixed for the forces, strained with the atoms
    b_np, pos_np, r_max = batch.numpy(), np.asarray(positions, dtype=np.float64).reshape(-1, 3), program.meta["r_max"]
    systems["box"] = [None] * S
    for s in range(S):
        if not systems["pbc"][s].any() and (b_np == s).any():
            ps = pos_np[b_np == s]
            b0 = torch.diag(torch.as_tensor(ps.max(0) - ps.min(0) + 2 * float(r_max) + 1, dtype=torch.float64))
            systems["box"][s] = b0 + b0 @ sym[s]
    return systems


def compute(program: Program, positions, species, edge_index, shifts_unit, cell, batch,
            n_systems, compute_stress=True, features=None, pbc=None, total_charge=None, total_spin=None,
            external_field=None, node_energy=False):
    """Energy, forces and stress with autograd (reference).

    ``pbc``, ``total_charge``, ``total_spin`` (multiplicity) and ``external_field`` are per system and used by
    the long-range ops of polar models (defaults: ``pbc`` from a non-zero cell, charge 0, multiplicity 1, no
    field). Set ``node_energy=True`` to include the energy per atom and, for MACELES, its long-range contribution.

    The joint embedding (``hx``) comes from the production :func:`turbomace.embedding.joint_embedding`, so this
    oracle does not check the embedding algebra. That is covered independently by
    ``tests/backends/hip/test_hip_resident_contracts.py::test_torch_embedding_matches_canonical_rows``, which compares
    the separate torch implementation of ``turbomace._hip_torch`` with it (it runs on the CPU, without a GPU).
    """
    from ..embedding import head_rows, joint_embedding, program_heads

    hx = joint_embedding(program, np.asarray(batch), n_systems, features)
    inputs = {"joint_embedding": hx}
    if program_heads(program):  # several heads: features["head"] per system, else the default head
        inputs["head"] = head_rows(program, n_systems, (features or {}).get("head"))[np.asarray(batch)]
    ex = ReferenceExecutor(program, inputs=inputs, node_energy=node_energy)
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
    ex.systems = _long_range_systems(program, positions, cell, c, batch, sym, n_systems, pbc,
                                     total_charge, total_spin, external_field)
    E = ex.energy(p, torch.as_tensor(species, dtype=torch.long), ei, shifts, batch, n_systems)
    gpos, geps = torch.autograd.grad(E.sum(), [pos, eps])
    vol = torch.abs(torch.linalg.det(cell))
    stress = geps / vol.reshape(-1, 1, 1)
    out = {"energy": E.detach().numpy(), "forces": (-gpos).numpy(), "stress": stress.detach().numpy()}
    out.update({name: value.detach().numpy() for name, value in ex.aux.items()})
    return out


def compute_atoms(program: Program, atoms_list, compute_stress=True, **kwargs):
    """:func:`compute` for ASE structures: neighbour lists within the program's ``r_max`` (ASE's), species from the
    program's element table, cells and periodic flags from the structures. Slow; for checks and for models the
    engines do not run yet (MACELES). Extra keyword arguments (``features``, ``total_charge``...) go to
    :func:`compute`.

    Returns
    -------
    dict
        ``energy`` ``(S,)``, ``forces`` ``(N, 3)``, ``stress`` ``(S, 3, 3)``, and for a MACELES program
        ``latent_charges`` ``(N,)`` and ``les_energy`` ``(S,)``. With ``node_energy=True``, also ``node_energy`` ``(N,)``
        and, for MACELES, ``les_node_energy`` ``(N,)``.
    """
    from ase.neighborlist import neighbor_list

    atoms_list = list(atoms_list)
    z2idx = {int(z): i for i, z in enumerate(program.meta["atomic_numbers"])}
    positions, species, batch, cells, pbc = [], [], [], [], []
    snd, rcv, unit = [], [], []
    offset = 0
    for s, atoms in enumerate(atoms_list):
        try:
            species.extend(z2idx[int(z)] for z in atoms.numbers)
        except KeyError as exc:
            raise ValueError(f"element {exc.args[0]} is not in the model's element table") from None
        i, j, S = neighbor_list("ijS", atoms, float(program.meta["r_max"]))
        snd.append(i + offset)
        rcv.append(j + offset)
        unit.append(S)
        positions.append(atoms.positions)
        batch.extend([s] * len(atoms))
        cells.append(np.asarray(atoms.cell.array, dtype=np.float64))
        pbc.append(np.asarray(atoms.pbc, dtype=bool))
        offset += len(atoms)
    return compute(program, np.concatenate(positions), np.asarray(species), np.stack([np.concatenate(snd),
                   np.concatenate(rcv)]), np.concatenate(unit).astype(np.float64), np.stack(cells),
                   np.asarray(batch), len(atoms_list), compute_stress=compute_stress, pbc=np.stack(pbc), **kwargs)
