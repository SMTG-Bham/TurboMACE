"""The reference executor with the symmetric contraction evaluated in a training-friendly order (#799).

The reference ``op_symcon`` forms, per block, ``out[n, o, c] = sum_t u_t W[s_n, k_t, c] mv[n, m_t, c]`` over the
sparse couplings ``t = (o_t, m_t, k_t)``, expanding ``[atoms, couplings, channels]`` tensors that the force graph
keeps alive. Grouping the couplings into a dense constant ``U[m, o, k] = sum_t u_t`` (repeated triples summed) gives
the same sum as ``out = sum_k W[s_n, k, c] (mv^T U)[n, c, o, k]``: one product of the monomials with ``U`` and a
contraction with the atom's own weights, with ``[atoms, channels, O K]`` intermediates instead. Gradients flow to
the weights, the monomials and through them to the positions as before. :class:`~turbomace.training.TrainableProgram`
uses it by default (``contraction="projected"``); :class:`ReferenceExecutor` itself is unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from .executor import ReferenceExecutor

__all__ = ["ProjectedExecutor", "symcon_plan_bytes"]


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


def symcon_plan_bytes(program, dtype=torch.float32) -> int:
    """Bytes of the projected plans of every symmetric-contraction block (their cost in device memory)."""
    size = torch.tensor([], dtype=dtype).element_size()
    return sum(_plan(program, op, b).size * size for op in program.ops if op.op == "symcon"
               for b in range(len(op.attrs["blocks"])))


class ProjectedExecutor(ReferenceExecutor):
    """:class:`ReferenceExecutor` with ``op_symcon`` as ``(monomials @ U)`` contracted with each atom's weights."""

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
            key = f"__projected_symcon/{op.params[f'uidx{b}']}/{self.dtype}"
            U = self.T.get(key)
            if U is None:  # built once per program, device and dtype, kept with the executor's constants
                with torch.inference_mode(False):
                    U = torch.as_tensor(_plan(self.p, op, b), dtype=self.dtype, device=self.dev)
                self.T[key] = U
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
