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
from . import gen_conv, gen_symcon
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


class GaudiSymcon:
    """One symmetric contraction on Gaudi2: forward kernel and the backward parts (gen_symcon)."""

    def __init__(self, model: "GaudiModel", op_index: int):
        self.m = model
        rt = model.rt
        op = model.program.ops[op_index]
        self.spec = spec = gen_symcon.symcon_spec(model.program, op_index)
        self.k_fwd = rt.kernel(gen_symcon.generate_symcon_forward(spec)[0])
        self.parts = [(b, rt.kernel(gen_symcon.generate_symcon_backward(spec, b, ms, j == 0)[0]))
                      for j, (b, ms) in enumerate(gen_symcon.backward_parts(spec))]
        self.buf = Buffers(rt)
        self.W = []
        for b in range(len(spec.blocks)):
            w = np.asarray(model.program.tensors[op.params[f"w{b}"]], dtype=np.float32).reshape(-1, spec.C)
            self.W.append((self.buf.put(f"W{b}", np.ascontiguousarray(w)), w.shape[0]))

    def _common(self):
        g, s = self.m.g, self.spec
        return g["N"], s.C, g["nnch"]

    def forward(self, X: np.ndarray) -> np.ndarray:
        rt, s, m = self.m.rt, self.spec, self.m
        N, C, nn = self._common()
        Xa = self.buf.put("X", X.astype(np.float32))
        out = self.buf.get("out", N * s.rows_out * C * 4)
        tens = [([C, N * s.rows_in], "f32"), ([N], "i32")] + [([C, rows], "f32") for _, rows in self.W] + \
            [([nn + 1], "i32"), ([C, N * s.rows_out], "f32")]
        rt.launch(rt.node(self.k_fwd, [nn], [N], tens, len(tens) - 1),
                  [Xa, m.dSpc, *[a for a, _ in self.W], m.dNchunks, out])
        return rt.d2h(out, np.empty((N * s.rows_out, C), np.float32))

    def backward(self, G: np.ndarray) -> np.ndarray:
        rt, s, m = self.m.rt, self.spec, self.m
        N, C, nn = self._common()
        Ga = self.buf.put("G", G.astype(np.float32))
        dX = self.buf.get("dX", N * s.rows_in * C * 4)
        for b, key in self.parts:
            tens = [([C, N * s.rows_in], "f32"), ([N], "i32"), ([C, self.W[b][1]], "f32"),
                    ([C, N * s.rows_out], "f32"), ([nn + 1], "i32"), ([C, N * s.rows_in], "f32")]
            rt.launch(rt.node(key, [nn], [N], tens, 5),
                      [self.buf.bufs["X"][0], m.dSpc, self.W[b][0], Ga, m.dNchunks, dX])
        return rt.d2h(dX, np.empty((N * s.rows_in, C), np.float32))


class _SymconFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sym: GaudiSymcon, X: torch.Tensor):
        ctx.sym = sym
        return torch.from_numpy(sym.forward(X.detach().numpy())).to(X.dtype)

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        return None, torch.from_numpy(ctx.sym.backward(gout.detach().contiguous().numpy())).to(gout.dtype)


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


def _blocks(out: torch.Tensor, ls, N: int, C: int):
    blocks, row = [], 0
    for l in ls:
        d = 2 * l + 1
        blocks.append(out[row: row + N * d].reshape(N, d, C))
        row += N * d
    return blocks


class _Executor(ReferenceExecutor):
    def __init__(self, model: "GaudiModel", inputs=None):
        super().__init__(model.program, torch.float64, inputs)
        self.m = model

    def op_radial(self, op, V, **kw):  # the conv kernels evaluate the radial functions from splines
        return None

    def op_symcon_device(self, op, V, N):
        sym = self.m.symcons[op.output]
        X = V[op.inputs[0]]
        C = X[0].shape[-1]
        out = _SymconFn.apply(sym, torch.cat([b.reshape(-1, C) for b in X], 0))
        return _blocks(out, [b.L for b in sym.spec.blocks], N, C)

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


_EDGE_OPS = {"radial", "conv", "zbl", "edge_sum", "edge_mlp"}


def _flatten(vals: dict, names):
    flat, spec = [], []
    for n in names:
        v = vals[n]
        if isinstance(v, (list, tuple)):
            spec.append((n, len(v)))
            flat += list(v)
        else:
            spec.append((n, None))
            flat.append(v)
    return flat, spec


def _unflatten(flat, spec) -> dict:
    out, i = {}, 0
    for n, k in spec:
        if k is None:
            out[n] = flat[i]
            i += 1
        else:
            out[n] = list(flat[i: i + k])
            i += k
    return out


class _Segment:
    """Consecutive node-local host ops between convs, evaluated over chunks of nodes."""

    def __init__(self, model: "GaudiModel", ops, inputs, outputs):
        self.m, self.ops, self.inputs, self.outputs = model, ops, inputs, outputs
        self.out_spec = None

    def run_chunk(self, ex, vals: dict, species, s: int, e: int) -> dict:
        V = dict(vals)
        V.setdefault("r", torch.zeros(0, dtype=torch.float64))  # op_energy takes its dtype from r
        n = e - s
        batch = torch.zeros(n, dtype=torch.long)
        for op in self.ops:
            V[op.output] = getattr(ex, "op_" + op.op)(op, V, species=species[s:e], snd=None, rcv=None, N=n,
                                                      batch=batch, n_systems=1)
        return {k: V[k] for k in self.outputs}


def _node_slice(x: torch.Tensor, N: int, s: int, e: int):
    return x[s:e] if x.dim() and x.shape[0] == N else x


class _SegmentFn(torch.autograd.Function):
    """Forward over node chunks without a graph; backward recomputes each chunk with autograd."""

    @staticmethod
    def forward(ctx, seg: _Segment, ex, species, N: int, in_spec, *flat):
        ctx.seg, ctx.ex, ctx.species, ctx.N, ctx.in_spec = seg, ex, species, N, in_spec
        ctx.save_for_backward(*flat)
        step = seg.m.chunk_nodes
        parts = []
        with torch.no_grad():
            for s in range(0, N, step):
                e = min(N, s + step)
                xs = [_node_slice(x, N, s, e) for x in flat]
                fo, seg.out_spec = _flatten(seg.run_chunk(ex, _unflatten(xs, in_spec), species, s, e), seg.outputs)
                parts.append(fo)
        outs = []
        for j in range(len(parts[0])):
            p0 = parts[0][j]
            node_sized = p0.dim() and p0.shape[0] == min(N, step)
            outs.append(torch.cat([p[j] for p in parts], 0) if node_sized and len(parts) > 1 else
                        p0 if node_sized else sum(p[j] for p in parts))
        ctx.node_sized = [o.dim() > 0 and o.shape[0] == N for o in outs]
        return tuple(outs)

    @staticmethod
    def backward(ctx, *gouts):
        seg, ex, species, N = ctx.seg, ctx.ex, ctx.species, ctx.N
        flat = ctx.saved_tensors
        grads = [torch.zeros_like(x) if ctx.needs_input_grad[5 + i] else None for i, x in enumerate(flat)]
        step = seg.m.chunk_nodes
        for s in range(0, N, step):
            e = min(N, s + step)
            xs = [_node_slice(x, N, s, e).detach().requires_grad_(grads[i] is not None) for i, x in enumerate(flat)]
            with torch.enable_grad():
                fo, _ = _flatten(seg.run_chunk(ex, _unflatten(xs, ctx.in_spec), species, s, e), seg.outputs)
            pairs = [(o, g[s:e] if ns else g) for o, g, ns in zip(fo, gouts, ctx.node_sized)
                     if g is not None and o.requires_grad]
            req = [(i, x) for i, x in enumerate(xs) if x.requires_grad]
            if not pairs or not req:
                continue
            gs = torch.autograd.grad([o for o, _ in pairs], [x for _, x in req], [g for _, g in pairs],
                                     allow_unused=True)
            for (i, x), g in zip(req, gs):
                if g is not None:
                    if grads[i].dim() and grads[i].shape[0] == N:
                        grads[i][s:e] += g
                    else:
                        grads[i] += g
        return (None, None, None, None, None, *grads)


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

    def __init__(self, program, n_int: int = 4096, chunks: int = 24 * 16, chunk_nodes: int = 2048,
                 device_symcon: bool = True):
        self.program = program if isinstance(program, Program) else Program.load(program)
        self.rt = runtime()
        self._z2idx = np.full(119, -1, dtype=np.int32)
        for i, z in enumerate(self.program.meta["atomic_numbers"]):
            self._z2idx[int(z)] = i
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
        self.symcons: Dict[str, GaudiSymcon] = {}
        if device_symcon:
            for i, op in enumerate(self.program.ops):
                if op.op == "symcon":
                    self.symcons[op.output] = GaudiSymcon(self, i)
        self.buf = Buffers(self.rt)
        self.g: Optional[dict] = None
        self.chunk_nodes = chunk_nodes
        self.plan = self._plan()

    def _plan(self):
        """[("conv", op) | ("host", _Segment)]: node-local host ops grouped between the convs."""
        ops = self.program.ops
        plan, cur = [], []

        def close():
            if not cur:
                return
            idx = {id(o) for o in cur}
            made = {o.output for o in cur}
            later = set()
            for o in ops:
                if id(o) not in idx:
                    later.update(o.inputs)
            ins = sorted({x for o in cur for x in o.inputs if x not in made})
            outs = [o.output for o in cur if o.output in later or o.op == "energy"]
            plan.append(("host", _Segment(self, list(cur), ins, outs)))
            cur.clear()

        for op in ops:
            if op.op == "radial":
                continue
            if op.op == "conv":
                close()
                plan.append(("conv", op))
            elif op.op == "symcon" and op.output in self.symcons:
                close()
                plan.append(("symcon", op))
            elif op.op in _EDGE_OPS:
                raise NotImplementedError(f"op {op.op} is not supported by the Gaudi backend yet")
            else:
                cur.append(op)
        close()
        return plan

    def species_of(self, numbers) -> np.ndarray:
        """Model element index of each atomic number."""
        sp = self._z2idx[np.asarray(numbers)]
        if (sp < 0).any():
            raise ValueError(f"elements {sorted(set(np.asarray(numbers)[sp < 0].tolist()))} are not in this model")
        return sp.astype(np.int32)

    def _geometry_dependent(self) -> set:
        """Values that depend on the positions (through vec, r, Y)."""
        dep = {"vec", "r", "Y"}
        for op in self.program.ops:
            if any(x in dep for x in op.inputs) or op.op in ("radial", "conv", "zbl"):
                dep.add(op.output)
        return dep

    def _graph(self, atoms):
        from ..neighbors import build_graph

        g, cells, _ = build_graph([atoms], self.r_max, self.species_of)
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
        nchunks = balanced_chunks(np.arange(N + 1, dtype=np.int32), self.n_chunks)
        self.dNchunks = b.put("nchunks", nchunks)
        self.dSpc = b.put("spc", np.asarray(g.species, np.int32))
        self.g = {"N": N, "E": E, "nch": len(chunks) - 1, "snch": len(schunks) - 1, "nnch": len(nchunks) - 1}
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
        ex = _Executor(self, {"joint_embedding": joint_embedding(self.program, np.zeros(N, np.int64), 1, None)})
        V = {"vec": vec, "r": r, "Y": Y}
        for kind, item in self.plan:
            if kind == "conv":
                V[item.output] = ex.op_conv(item, V, N=N)
            elif kind == "symcon":
                V[item.output] = ex.op_symcon_device(item, V, N)
            else:
                flat, spec = _flatten(V, item.inputs)
                outs = _SegmentFn.apply(item, ex, species, N, spec, *flat)
                V.update(_unflatten(list(outs), item.out_spec))
        E = V["E"].sum()
        out = {"energy": float(E.detach())}
        if forces:
            (gpos,) = torch.autograd.grad(E, [pos])
            out["forces"] = (-gpos).numpy()
        return out
