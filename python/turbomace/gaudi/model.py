"""First Gaudi2 backend: energy and forces with the conv layers on the card (G2, first stage).

``GaudiModel(program).compute(atoms)`` returns the energy (eV) and forces (eV/Angstrom). The conv ops,
the bulk of the work, run as model-specialised TPC kernels on Gaudi2 (gen_conv: forward, receiver pass
and sender segment sum, radial functions from spline tables in the kernels). Every other op runs in the
float64 torch reference executor on the host, and autograd carries dE/dY, dE/dr and dE/dH from the
device kernels into the forces. Later stages move the remaining ops onto the card.

Spline tables are cubic Hermite fits of the program's exact radial MLP on a uniform grid of
``n_int`` intervals over [0, r_max] (values and finite-difference slopes in float64, stored as float32).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from ..program import Program
from ..reference.executor import ReferenceExecutor
from . import gen_conv
from .runtime import Buffers, runtime
from .tune import best_backward_recv


def balanced_chunks(ptr: np.ndarray, n_chunks: int) -> np.ndarray:
    """Row boundaries so that each chunk holds about the same number of edges (+1 per row)."""
    n = len(ptr) - 1
    work = ptr + np.arange(n + 1)
    b = np.searchsorted(work, np.linspace(0, work[-1], n_chunks + 1), side="left")
    b[0], b[-1] = 0, n
    return np.unique(b).astype(np.int32)


def spline_table(program: Program, n_int: int):
    """(table [n_int, 4, n_out] float64, h): cubic Hermite coefficients (A, B, C, D in t) of the radial op."""
    ops = [op for op in program.ops if op.op == "radial"]
    if len(ops) != 1:
        raise NotImplementedError("exactly one radial op is supported")
    op = ops[0]
    a = op.attrs
    if a["transform"]["type"] != "none" or any(g.get("pair_inputs") for g in a["groups"]):
        raise NotImplementedError("element-dependent radial functions are not supported yet")
    r_max = float(a["cutoff"]["r_max"])
    h = r_max / n_int
    ex = ReferenceExecutor(program)
    knots = np.arange(n_int + 1) * h
    knots[0] = 1e-4  # the Bessel basis is 0/0 at r = 0

    def f(r):
        rt = torch.as_tensor(r, dtype=torch.float64)
        z = torch.zeros(len(r), dtype=torch.long)
        with torch.no_grad():
            return ex.op_radial(op, {"r": rt}, species=z, snd=z, rcv=z).numpy()

    d = 1e-6
    val = f(knots)
    slope = (f(knots + d) - f(knots - d)) / (2 * d) * h
    f0, f1, d0, d1 = val[:-1], val[1:], slope[:-1], slope[1:]
    table = np.stack([f0, d0, 3 * (f1 - f0) - 2 * d0 - d1, 2 * (f0 - f1) + d0 + d1], axis=1)
    return table, h


class GaudiConv:
    """One conv op on Gaudi2: forward, receiver pass and sender segment sum, sharing edge buffers."""

    def __init__(self, model: "GaudiModel", op_index: int, table_cols: np.ndarray, sender_grad: bool):
        self.m = model
        rt = model.rt
        self.spec = spec = gen_conv.spec_from_program(model.program, op_index)
        self.sender_grad = sender_grad
        self.C, self.nb = spec.C, spec.n_cols // 64
        src, self.fwd_meta = gen_conv.generate_forward(spec, "spline", 0, True)
        self.k_fwd = rt.kernel(src)
        src, self.bwd_meta = best_backward_recv(spec, "spline", sender_grad)
        self.k_recv = rt.kernel(src)
        self.ys = self.bwd_meta["ys"]
        self.lanes = gen_conv.reduce_lanes(len(self.ys), True)
        if sender_grad:
            src, _ = gen_conv.generate_segment_sum(spec)
            self.k_seg = rt.kernel(src)
        n_int = table_cols.shape[0]
        dev_table = table_cols.astype(np.float32).reshape(n_int, 4, self.nb, 64).transpose(0, 2, 1, 3)
        self.buf = Buffers(rt)
        self.table = self.buf.put("table", np.ascontiguousarray(dev_table))
        self.table_dims = [64, n_int * self.nb * 4]
        self.masks = self.buf.put("masks", gen_conv.reduce_masks())
        self.pats = self.buf.put("pats", gen_conv.shuffle_patterns())

    # node feature layout: device [C, N*rows] == host [N*rows, C] with blocks stacked
    def forward(self, H: np.ndarray) -> np.ndarray:
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        Ha = self.buf.put("H", H.astype(np.float32))
        out = self.buf.get("out", N * s.rows_out * C * 4)
        node = rt.node(self.k_fwd, [g["nch"]], [N], [
            ([C, N * s.rows_in], "f32"), ([16, E], "f32"), (self.table_dims, "f32"), ([E], "i32"), ([E], "f32"),
            ([E], "i32"), ([N + 1], "i32"), ([g["nch"] + 1], "i32"), ([C, N * s.rows_out], "f32")], 8)
        rt.launch(node, [Ha, m.dY, self.table, m.dErow, m.dEt, m.dSnd, m.dRptr, m.dChunks, out])
        return rt.d2h(out, np.empty((N * s.rows_out, C), np.float32))

    def backward(self, G: np.ndarray, need_dH: bool):
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        Ga = self.buf.put("G", G.astype(np.float32))
        gyr = self.buf.get("gyr", E * 64 * 4)
        tensors = [([C, N * s.rows_in], "f32"), ([16, E], "f32"), (self.table_dims, "f32"), ([E], "i32"),
                   ([E], "f32"), ([E], "i32"), ([N + 1], "i32"), ([g["nch"] + 1], "i32"),
                   ([C, N * s.rows_out], "f32"), ([64, 5], "f32"), ([64, 3], "f32"), ([64, E], "f32")]
        addrs = [self.buf.bufs["H"][0], m.dY, self.table, m.dErow, m.dEt, m.dSnd, m.dRptr, m.dChunks, Ga,
                 self.masks, self.pats, gyr]
        n_p = self.bwd_meta["n_p"]
        if self.sender_grad:
            P = self.buf.get("P", E * n_p * 64 * 4)
            tensors.append(([64, E * n_p], "f32"))
            addrs.append(P)
        rt.launch(rt.node(self.k_recv, [g["nch"]], [N], tensors, 11), addrs)
        dH = None
        if self.sender_grad and need_dH:
            gH = self.buf.get("gH", N * s.rows_in * C * 4)
            node = rt.node(self.k_seg, [g["snch"]], [N], [
                ([64, E * n_p], "f32"), ([N + 1], "i32"), ([E], "i32"), ([g["snch"] + 1], "i32"),
                ([C, N * s.rows_in], "f32")], 4)
            rt.launch(node, [P, m.dSptr, m.dSedge, m.dSchunks, gH])
            dH = rt.d2h(gH, np.empty((N * s.rows_in, C), np.float32))
        v = rt.d2h(gyr, np.empty((E, 64), np.float32))
        dY = np.zeros((E, 16), np.float32)
        dY[:, self.ys] = v[:, self.lanes[:len(self.ys)]]
        dt = v[:, self.lanes[-1]]
        return dH, dY, dt


class _ConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, conv: GaudiConv, H: torch.Tensor, Y: torch.Tensor, r: torch.Tensor):
        ctx.conv = conv
        out = conv.forward(H.detach().numpy())
        return torch.from_numpy(out).to(H.dtype)

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        conv = ctx.conv
        dH, dY, dt = conv.backward(gout.detach().contiguous().numpy(), ctx.needs_input_grad[1])
        dr = torch.from_numpy(dt).to(torch.float64) / conv.m.h
        return (None, None if dH is None else torch.from_numpy(dH).to(gout.dtype),
                torch.from_numpy(dY).to(torch.float64), dr)


class _Executor(ReferenceExecutor):
    def __init__(self, model: "GaudiModel", inputs=None):
        super().__init__(model.program, torch.float64, inputs)
        self.m = model

    def op_radial(self, op, V, **kw):  # the conv kernels evaluate the radial functions from splines
        return None

    def op_conv(self, op, V, N, **kw):
        conv = self.m.convs[op.output]
        H = V[op.inputs[0]]
        C = H[0].shape[-1]
        out = _ConvFn.apply(conv, torch.cat([b.reshape(-1, C) for b in H], 0), V["Y"], V["r"])
        blocks, row = [], 0
        for l in conv.spec.out_l:
            d = 2 * l + 1
            blocks.append(out[row: row + N * d].reshape(N, d, C))
            row += N * d
        return blocks


class GaudiModel:
    """Energy and forces of a TurboMACE program with the conv layers on Gaudi2 (first stage of G2).

    Parameters
    ----------
    program : Program or str
        Exported program or ``.tmace`` path (MACE-MP-0 medium class: one radial op without
        element-dependent transforms, conv channel counts a multiple of 64, harmonics up to l=3).
    n_int : int
        Spline intervals over [0, r_max] (default 4096).
    """

    def __init__(self, program, n_int: int = 4096, chunks: int = 24 * 16):
        import turbomace

        self.program = program if isinstance(program, Program) else Program.load(program)
        self.rt = runtime()
        self.cpu = turbomace.load(self.program)  # species mapping and the native neighbour list
        self.r_max = float(self.program.meta["r_max"])
        self.n_chunks = chunks
        self.n_int = n_int
        table, self.h = spline_table(self.program, n_int)
        geo = self._geometry_dependent()
        self.convs: Dict[str, GaudiConv] = {}
        for i, op in enumerate(self.program.ops):
            if op.op != "conv":
                continue
            spec = gen_conv.spec_from_program(self.program, i)
            cols = table[:, :, spec.col0: spec.col0 + spec.n_cols]
            self.convs[op.output] = GaudiConv(self, i, cols, sender_grad=op.inputs[0] in geo)
        self.buf = Buffers(self.rt)
        self.g: Optional[dict] = None

    def _geometry_dependent(self) -> set:
        """Values that depend on the positions (through vec, r, Y)."""
        dep = {"vec", "r", "Y"}
        for op in self.program.ops:
            if any(x in dep for x in op.inputs) or op.op in ("radial", "conv", "zbl"):
                dep.add(op.output)
        return dep

    def _graph(self, atoms):
        from ..neighbors import build_graph

        g, cells, _ = build_graph([atoms], self.r_max, self.cpu.species_of)
        order = np.argsort(np.asarray(g.receiver), kind="stable")
        snd = np.asarray(g.sender, np.int64)[order]
        rcv = np.asarray(g.receiver, np.int64)[order]
        shifts = np.asarray(g.shifts)[order]
        N, E = len(g.positions), len(snd)
        rptr = np.concatenate([[0], np.cumsum(np.bincount(rcv, minlength=N))]).astype(np.int32)
        sedge = np.argsort(snd, kind="stable").astype(np.int32)
        sptr = np.concatenate([[0], np.cumsum(np.bincount(snd, minlength=N))]).astype(np.int32)
        chunks, schunks = balanced_chunks(rptr, self.n_chunks), balanced_chunks(sptr, self.n_chunks)
        b = self.buf
        self.dSnd = b.put("snd", snd.astype(np.int32))
        self.dRptr = b.put("rptr", rptr)
        self.dChunks = b.put("chunks", chunks)
        self.dSedge = b.put("sedge", sedge)
        self.dSptr = b.put("sptr", sptr)
        self.dSchunks = b.put("schunks", schunks)
        self.g = {"N": N, "E": E, "nch": len(chunks) - 1, "snch": len(schunks) - 1}
        return g, snd, rcv, shifts

    def compute(self, atoms, forces: bool = True) -> dict:
        """Energy (eV) and, by default, forces (eV/Angstrom, shape (N, 3)) of one ``ase.Atoms``."""
        g, snd, rcv, shifts = self._graph(atoms)
        species = torch.as_tensor(np.asarray(g.species), dtype=torch.long)
        pos = torch.as_tensor(np.asarray(g.positions), dtype=torch.float64).requires_grad_(forces)
        s_t, r_t = torch.as_tensor(snd), torch.as_tensor(rcv)
        vec = pos[r_t] - pos[s_t] + torch.as_tensor(shifts, dtype=torch.float64)
        r = torch.linalg.norm(vec, dim=-1)
        import e3nn.o3 as o3

        Y = o3.spherical_harmonics(list(range(self.program.meta["sh_lmax"] + 1)), vec, normalize=True,
                                   normalization="component")
        x = r.detach().numpy() / self.h
        erow = np.clip(np.floor(x).astype(np.int64), 0, self.n_int - 1)
        self.dY = self.buf.put("Y", Y.detach().numpy().astype(np.float32))
        self.dErow = self.buf.put("erow", erow.astype(np.int32))
        self.dEt = self.buf.put("et", (x - erow).astype(np.float32))
        from ..embedding import joint_embedding

        N = len(g.positions)
        batch = torch.zeros(N, dtype=torch.long)
        ex = _Executor(self, {"joint_embedding": joint_embedding(self.program, np.zeros(N, np.int64), 1, None)})
        V = {"vec": vec, "r": r, "Y": Y}
        for op in self.program.ops:
            V[op.output] = getattr(ex, "op_" + op.op)(op, V, species=species, snd=s_t, rcv=r_t, N=N, batch=batch,
                                                      n_systems=1)
        E = V["E"].sum()
        out = {"energy": float(E.detach())}
        if forces:
            (gpos,) = torch.autograd.grad(E, [pos])
            out["forces"] = (-gpos).numpy()
        return out
