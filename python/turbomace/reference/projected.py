"""The reference executor with the symmetric contraction evaluated in a training-friendly order (#799).

The reference ``op_symcon`` forms, per block, ``out[n, o, c] = sum_t u_t W[s_n, k_t, c] mv[n, m_t, c]`` over the
sparse couplings ``t = (o_t, m_t, k_t)``, expanding ``[atoms, couplings, channels]`` tensors that the force graph
keeps alive. Grouping the couplings into a dense constant ``U[m, o, k] = sum_t u_t`` (repeated triples summed) gives
the same sum as ``out = sum_k W[s_n, k, c] (mv^T U)[n, c, o, k]``: one product of the monomials with ``U`` and a
contraction with the atom's own weights, with ``[atoms, channels, O K]`` intermediates instead. Gradients flow to
the weights, the monomials and through them to the positions as before.

The convolution (#798) likewise packs each instruction's Clebsch-Gordan entries into a dense ``B[m2, m_out, m1]``
(duplicates summed), forms ``A = Y @ B`` per edge and multiplies it with the sender's features in one batched product
before the radial weights and the sum over receivers; the reference forms ``[edges, couplings, channels]`` terms.
:class:`~turbomace.training.TrainableProgram` uses both by default (``contraction="projected"``);
:class:`ReferenceExecutor` itself is unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from .executor import ReferenceExecutor

__all__ = ["ProjectedExecutor", "symcon_plan_bytes", "conv_plan_bytes"]


def _plan(program, op, b):
    """``U`` of block ``b`` as a float64 array ``(n_mono, O K)``."""
    mono = np.asarray(program.tensors[op.params[f"mono{b}"]])
    uidx = np.asarray(program.tensors[op.params[f"uidx{b}"]]).astype(np.int64)
    uval = np.asarray(program.tensors[op.params[f"uval{b}"]], dtype=np.float64)
    K = np.asarray(program.tensors[op.params[f"w{b}"]]).shape[1]
    O = 2 * op.attrs["blocks"][b]["L"] + 1
    U = np.zeros((mono.shape[0], O, K))
    np.add.at(U, (uidx[:, 1], uidx[:, 0], uidx[:, 2]), uval)  # repeated triples accumulate
    return U.reshape(mono.shape[0], O * K)


def _conv_plan(program, op, k):
    """``B[m2, m_out, m1]`` of convolution instruction ``k`` (float64, duplicate couplings summed)."""
    ins = op.attrs["instructions"][k]
    idx = np.asarray(program.tensors[op.params[f"cg_idx{k}"]]).astype(np.int64)
    val = np.asarray(program.tensors[op.params[f"cg_val{k}"]], dtype=np.float64)
    d1 = 2 * op.attrs["irreps_in"][ins["in_block"]][1] + 1
    mo = 2 * op.attrs["irreps_out"][ins["out_block"]][1] + 1
    B = np.zeros((2 * ins["sh_l"] + 1, mo, d1))
    np.add.at(B, (idx[:, 2], idx[:, 0], idx[:, 1]), val)
    return B


def _symcon_key(op, b, K, dtype):
    """Cache key of block ``b``'s plan: every tensor and size :func:`_plan` reads, so blocks that share some of their
    tensors (one coupling index table with other values, say) never share a plan unless they share all of them."""
    pr = op.params
    return (f"__projected_symcon/{pr[f'mono{b}']}/{pr[f'uidx{b}']}/{pr[f'uval{b}']}/"
            f"{K}/{op.attrs['blocks'][b]['L']}/{dtype}")


def _conv_key(op, k, dtype):
    """Cache key of instruction ``k``'s packed table: every tensor and size :func:`_conv_plan` reads."""
    ins = op.attrs["instructions"][k]
    return (f"__projected_conv/{op.params[f'cg_idx{k}']}/{op.params[f'cg_val{k}']}/{ins['sh_l']}/"
            f"{op.attrs['irreps_in'][ins['in_block']][1]}/{op.attrs['irreps_out'][ins['out_block']][1]}/{dtype}")


def conv_plan_bytes(program, dtype=torch.float32) -> int:
    """Bytes of the packed coupling tables of every convolution instruction."""
    size = torch.tensor([], dtype=dtype).element_size()
    return sum(_conv_plan(program, op, k).size * size for op in program.ops if op.op == "conv"
               for k in range(len(op.attrs["instructions"])))


def symcon_plan_bytes(program, dtype=torch.float32) -> int:
    """Bytes of the projected plans of every symmetric-contraction block (their cost in device memory)."""
    size = torch.tensor([], dtype=dtype).element_size()
    return sum(_plan(program, op, b).size * size for op in program.ops if op.op == "symcon"
               for b in range(len(op.attrs["blocks"])))


class ProjectedExecutor(ReferenceExecutor):
    """:class:`ReferenceExecutor` with ``op_symcon`` as ``(monomials @ U)`` contracted with each atom's weights, and
    ``op_conv`` as ``A = Y @ B`` per edge, one batched product with the sender's features and the radial weights
    (#798): no ``[edges, couplings, channels]`` tensor is formed."""

    def _cached(self, key, build):
        value = self.T.get(key)
        if value is None:  # built once per program, device and dtype, kept with the executor's constants
            with torch.inference_mode(False):
                value = torch.as_tensor(build(), dtype=self.dtype, device=self.dev)
            self.T[key] = value
        return value

    def op_conv(self, op, V, snd, rcv, N, **kw):
        H = V[op.inputs[0]]
        Y = V[op.inputs[1]]
        R = V[op.inputs[2]]
        irreps_out = op.attrs["irreps_out"]
        outs = [torch.zeros(N, 2 * l + 1, mul, dtype=Y.dtype, device=self.dev) for mul, l, _ in irreps_out]
        gathered = {}
        E = Y.shape[0]
        for k, ins in enumerate(op.attrs["instructions"]):
            B = self._cached(_conv_key(op, k, self.dtype), lambda k=k: _conv_plan(self.p, op, k))  # [m2, mo, m1]
            if ins["in_block"] not in gathered:  # each input block gathered once per convolution
                gathered[ins["in_block"]] = self._sender(H[ins["in_block"]], snd)  # [E, d1, C]
            hb = gathered[ins["in_block"]]
            C = hb.shape[-1]
            w = R[:, ins["w_off"]: ins["w_off"] + C]  # [E, C]
            y = Y[:, ins["sh_off"]: ins["sh_off"] + 2 * ins["sh_l"] + 1]  # [E, m2]
            A = (y @ B.reshape(B.shape[0], -1)).reshape(E, B.shape[1], B.shape[2])  # [E, mo, m1]
            msg = torch.bmm(A, hb) * w[:, None, :]  # [E, mo, C]
            outs[ins["out_block"]] = outs[ins["out_block"]].index_add(0, rcv, msg)
        return outs

    def op_symcon(self, op, V, species, **kw):
        xs = V[op.inputs[0]]
        x = torch.cat(xs, dim=1)  # [N, n_comp, C]
        sp = torch.zeros_like(species) if op.attrs["agnostic"] else species
        N, C = x.shape[0], x.shape[2]
        outs = []
        for b, blk in enumerate(op.attrs["blocks"]):
            mono = self.T[op.params[f"mono{b}"]].long()
            W = self.t(op.params[f"w{b}"])  # [n_el, K, C]
            K, O = W.shape[1], 2 * blk["L"] + 1
            U = self._cached(_symcon_key(op, b, K, self.dtype), lambda b=b: _plan(self.p, op, b))
            mv = torch.ones(N, mono.shape[0], C, dtype=x.dtype, device=self.dev)
            for d in range(mono.shape[1]):
                comp = mono[:, d]
                valid = comp >= 0
                f = torch.where(valid[None, :, None], x[:, comp.clamp(min=0), :],
                                torch.ones((), dtype=x.dtype, device=self.dev))
                mv = mv * f
            P = torch.matmul(mv.transpose(1, 2), U).reshape(N, C, O, K)  # [N, C, O, K]
            outs.append(torch.einsum("ncok,nkc->noc", P, W[sp]))
        return outs
