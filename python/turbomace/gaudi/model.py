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
from . import gen_conv, gen_geom, gen_symcon
from .runtime import Buffers, runtime
from .tune import best_backward_recv


def balanced_chunks(ptr: np.ndarray, n_chunks: int) -> np.ndarray:
    """Row boundaries so that each chunk holds about the same number of edges (+1 per row)."""
    n = len(ptr) - 1
    work = ptr + np.arange(n + 1)
    b = np.searchsorted(work, np.linspace(0, work[-1], n_chunks + 1), side="left")
    b[0], b[-1] = 0, n
    return np.unique(b).astype(np.int32)


def stable_argsort(keys: np.ndarray) -> np.ndarray:
    """np.argsort(keys, kind="stable") for non-negative integer keys below 2^32, as two 16-bit radix
    passes (numpy sorts 16-bit keys with a radix sort): about 5x faster on millions of edges."""
    k = np.asarray(keys).astype(np.int64)
    o = np.argsort((k & 0xFFFF).astype(np.uint16), kind="stable")
    if k.size and k.max() >= 1 << 16:
        o = o[np.argsort((k[o] >> 16).astype(np.uint16), kind="stable")]
    return o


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
        s, g = self.spec, self.m.g
        out = self.forward_dev(self.buf.put("H", H.astype(np.float32)))
        return self.m.rt.d2h(out, np.empty((g["N"] * s.rows_out, self.C), np.float32))

    def forward_dev(self, Ha: int) -> int:
        """Conv forward from node features at device address Ha; returns the output's address."""
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        self.ha = Ha
        out = self.buf.get("out", N * s.rows_out * C * 4)
        node = rt.node(self.k_fwd, [g["nch"]], [N], [
            ([C, N * s.rows_in], "f32"), ([16, E], "f32"), (self.table_dims, "f32"), ([E], "i32"), ([E], "f32"),
            ([E], "i32"), ([N + 1], "i32"), ([g["nch"] + 1], "i32"), ([C, N * s.rows_out], "f32")], 8)
        rt.launch(node, [Ha, m.dY, self.table, m.dErow, m.dEt, m.dSnd, m.dRptr, m.dChunks, out])
        return out

    def backward(self, G: np.ndarray, need_dH: bool):
        return self.backward_dev(self.buf.put("G", G.astype(np.float32)), need_dH)

    def backward_dev(self, Ga: int, need_dH: bool):
        """Receiver pass (and segment sum) from dE/dout at device address Ga. The per-edge dE/dY and
        dE/dt stay on the card in ``self.gyr`` ([64, E], lanes ``self.lanes``) for the dE/dvec kernel;
        returns host dE/dH (or None)."""
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        self.gyr = gyr = self.buf.get("gyr", E * 64 * 4)
        tensors = [([C, N * s.rows_in], "f32"), ([16, E], "f32"), (self.table_dims, "f32"), ([E], "i32"),
                   ([E], "f32"), ([E], "i32"), ([N + 1], "i32"), ([g["nch"] + 1], "i32"),
                   ([C, N * s.rows_out], "f32"), ([64, 5], "f32"), ([64, 3], "f32"), ([64, E], "f32")]
        addrs = [self.ha, m.dY, self.table, m.dErow, m.dEt, m.dSnd, m.dRptr, m.dChunks, Ga,
                 self.masks, self.pats, gyr]
        n_p = self.bwd_meta["n_p"]
        if self.sender_grad:
            P = self.buf.get("P", E * n_p * 64 * 4)
            tensors.append(([64, E * n_p], "f32"))
            addrs.append(P)
        rt.launch(rt.node(self.k_recv, [g["nch"]], [N], tensors, 11), addrs)
        if self.sender_grad and need_dH:
            gH = self.buf.get("gH", N * s.rows_in * C * 4)
            node = rt.node(self.k_seg, [g["snch"]], [N], [
                ([64, E * n_p], "f32"), ([N + 1], "i32"), ([E], "i32"), ([g["snch"] + 1], "i32"),
                ([C, N * s.rows_in], "f32")], 4)
            rt.launch(node, [P, m.dSptr, m.dSedge, m.dSchunks, gH])
            return rt.d2h(gH, np.empty((N * s.rows_in, C), np.float32))
        return None

    def harmonic_lanes(self):
        """(lane of harmonic m for m = 0..15, or -1 where unread; lane of dE/dt) in ``gyr``."""
        lane = [-1] * 16
        for i, mm in enumerate(self.ys):
            lane[mm] = self.lanes[i]
        return lane, self.lanes[-1]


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
        N, C, _ = self._common()
        out = self.forward_dev(self.buf.put("X", X.astype(np.float32)))
        return self.m.rt.d2h(out, np.empty((N * self.spec.rows_out, C), np.float32))

    def forward_dev(self, Xa: int) -> int:
        rt, s, m = self.m.rt, self.spec, self.m
        N, C, nn = self._common()
        self.xa = Xa
        out = self.buf.get("out", N * s.rows_out * C * 4)
        tens = [([C, N * s.rows_in], "f32"), ([N], "i32")] + [([C, rows], "f32") for _, rows in self.W] + \
            [([nn + 1], "i32"), ([C, N * s.rows_out], "f32")]
        rt.launch(rt.node(self.k_fwd, [nn], [N], tens, len(tens) - 1),
                  [Xa, m.dSpc, *[a for a, _ in self.W], m.dNchunks, out])
        return out

    def backward(self, G: np.ndarray) -> np.ndarray:
        N, C, _ = self._common()
        dX = self.backward_dev(self.buf.put("G", G.astype(np.float32)))
        return self.m.rt.d2h(dX, np.empty((N * self.spec.rows_in, C), np.float32))

    def backward_dev(self, Ga: int) -> int:
        rt, s, m = self.m.rt, self.spec, self.m
        N, C, nn = self._common()
        dX = self.buf.get("dX", N * s.rows_in * C * 4)
        for b, key in self.parts:
            tens = [([C, N * s.rows_in], "f32"), ([N], "i32"), ([C, self.W[b][1]], "f32"),
                    ([C, N * s.rows_out], "f32"), ([nn + 1], "i32"), ([C, N * s.rows_in], "f32")]
            rt.launch(rt.node(key, [nn], [N], tens, 5),
                      [self.xa, m.dSpc, self.W[b][0], Ga, m.dNchunks, dX])
        return dX


class _SymconFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sym: GaudiSymcon, X: torch.Tensor):
        ctx.sym = sym
        return torch.from_numpy(sym.forward(X.detach().numpy())).to(X.dtype)

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        return None, torch.from_numpy(ctx.sym.backward(gout.detach().contiguous().numpy())).to(gout.dtype)


def _add_kernel(n_in: int, C: int) -> str:
    """out = sum of n_in tensors [C, R]; one member per range of ``per`` rows (scalars R, per)."""
    args = ", ".join(f"tensor a{i}" for i in range(n_in))
    L = [f"void main({args}, tensor out, int R, int per)", "{",
         "const int5 s = get_index_space_offset();", "const int5 e = get_index_space_size() + s;",
         "int5 x = {0, 0, 0, 0, 0};", "for (int m = s[0]; m < e[0]; m++) {",
         "    const int r0 = m * per; const int r1 = r0 + per < R ? r0 + per : R;",
         "    for (int r = r0; r < r1; r++) {", "        x[1] = r;"]
    for cb in range(C // 64):
        L.append(f"        x[0] = {cb * 64}; v_f32_st_tnsr(x, out, "
                 + " + ".join(f"v_f32_ld_tnsr_b(x, a{i})" for i in range(n_in)) + ");")
    L += ["    }", "}", "}"]
    return "\n".join(L) + "\n"


class GaudiLinear:
    """An equivariant linear map on the matrix engine: one GEMM per path, summed by a TPC add where
    several input blocks feed one output block; the backward is one transposed GEMM per path."""

    def __init__(self, model: "GaudiModel", op, in_l):
        self.m = model
        rt = model.rt
        a = op.attrs
        if a.get("bias_blocks"):
            raise NotImplementedError("linear with bias on the card")
        self.in_l = list(in_l)
        self.out_l = [l for _, l, _ in a["irreps_out"]]
        self.C_out = {mul for mul, _, _ in a["irreps_out"]}.pop()
        self.buf = Buffers(rt)
        self.paths = []
        for k, (bi, bo) in enumerate(a["paths"]):
            W = np.ascontiguousarray(np.asarray(model.program.tensors[op.params[f"w{k}"]], np.float32))
            self.C_in = W.shape[0]
            self.paths.append((bi, bo, self.buf.put(f"W{k}", W)))
        covered = sorted(bi for bi, _, _ in self.paths)
        if covered != list(range(len(self.in_l))):
            raise NotImplementedError("every input block must feed exactly one path")
        self.by_out = {}
        for j, (bi, bo, _) in enumerate(self.paths):
            self.by_out.setdefault(bo, []).append(j)
        self.k_add = {n: rt.kernel(_add_kernel(n, self.C_out)) for n in {len(v) for v in self.by_out.values()} if n > 1}
        self.roff_in = np.concatenate([[0], np.cumsum([2 * l + 1 for l in self.in_l])]).astype(int)
        self.roff_out = np.concatenate([[0], np.cumsum([2 * l + 1 for l in self.out_l])]).astype(int)

    def forward_dev(self, xa: int) -> int:
        rt, N = self.m.rt, self.m.g["N"]
        Ci, Co = self.C_in, self.C_out
        out = self.buf.get("out", N * self.roff_out[-1] * Co * 4)
        for bo, js in self.by_out.items():
            M = N * (2 * self.out_l[bo] + 1)
            dst = out + N * int(self.roff_out[bo]) * Co * 4
            g = rt.gemm(M, Ci, Co)
            if len(js) == 1:
                bi, _, W = self.paths[js[0]]
                rt.launch(g, [xa + N * int(self.roff_in[bi]) * Ci * 4, W, dst])
                continue
            tmp = []
            for t, j in enumerate(js):
                bi, _, W = self.paths[j]
                ta = self.buf.get(f"t{t}", M * Co * 4)
                rt.launch(g, [xa + N * int(self.roff_in[bi]) * Ci * 4, W, ta])
                tmp.append(ta)
            per = max(1, -(-M // 384))
            node = rt.node(self.k_add[len(js)], [-(-M // per)], [M, per], [([Co, M], "f32")] * (len(js) + 1), len(js))
            rt.launch(node, tmp + [dst])
        return out

    def backward_dev(self, ga: int) -> int:
        rt, N = self.m.rt, self.m.g["N"]
        Ci, Co = self.C_in, self.C_out
        dx = self.buf.get("dx", N * self.roff_in[-1] * Ci * 4)
        for bi, bo, W in self.paths:
            M = N * (2 * self.in_l[bi] + 1)
            rt.launch(rt.gemm(M, Co, Ci, False, True),
                      [ga + N * int(self.roff_out[bo]) * Co * 4, W, dx + N * int(self.roff_in[bi]) * Ci * 4])
        return dx


class GaudiFused:
    """conv -> linear -> symmetric contraction kept on the card: only the conv input, the contraction
    output and their gradients (plus the per-edge dE/dY, dE/dt) cross the bus."""

    def __init__(self, conv: "GaudiConv", lin: GaudiLinear, sym: "GaudiSymcon"):
        self.conv, self.lin, self.sym = conv, lin, sym
        self.m = conv.m

    def forward(self, H: np.ndarray) -> np.ndarray:
        c, rt, N = self.conv, self.m.rt, self.m.g["N"]
        out = self.sym.forward_dev(self.lin.forward_dev(c.forward_dev(c.buf.put("H", H.astype(np.float32)))))
        return rt.d2h(out, np.empty((N * self.sym.spec.rows_out, self.sym.spec.C), np.float32))

    def backward(self, G: np.ndarray, need_dH: bool):
        dmsg = self.sym.backward_dev(self.sym.buf.put("G", G.astype(np.float32)))
        return self.conv.backward_dev(self.lin.backward_dev(dmsg), need_dH)


class _FusedFn(torch.autograd.Function):
    """Fused conv chain; ``geo`` is a leaf that requires grad, so autograd runs the backward (and the
    receiver pass leaves the per-edge gradients on the card) even when H itself needs none."""

    @staticmethod
    def forward(ctx, f: GaudiFused, H: torch.Tensor, geo: torch.Tensor):
        ctx.f = f
        return torch.from_numpy(f.forward(H.detach().numpy())).to(H.dtype)

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        dH = ctx.f.backward(gout.detach().contiguous().numpy(), ctx.needs_input_grad[1])
        return None, None if dH is None else torch.from_numpy(dH).to(gout.dtype), None


class _ConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, conv: GaudiConv, H: torch.Tensor, geo: torch.Tensor):
        ctx.conv = conv
        return torch.from_numpy(conv.forward(H.detach().numpy())).to(H.dtype)

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        dH = ctx.conv.backward(gout.detach().contiguous().numpy(), ctx.needs_input_grad[1])
        return None, None if dH is None else torch.from_numpy(dH).to(gout.dtype), None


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

    def op_elem_linear(self, op, V, species, **kw):
        """Element-dependent linear map, one matmul per element present (the reference forms an
        [N, C, C'] weight tensor per node)."""
        xs = V[op.inputs[0]]
        N = xs[0].shape[0]
        outs = [torch.zeros(N, 2 * l + 1, mul, dtype=xs[0].dtype) for mul, l, _ in op.attrs["irreps_out"]]
        groups = [(el, (species == el).nonzero().squeeze(1)) for el in torch.unique(species).tolist()]
        for k, (bi, bo) in enumerate(op.attrs["paths"]):
            W = self.t(op.params[f"w{k}"])
            for el, idx in groups:
                outs[bo] = outs[bo].index_add(0, idx, xs[bi][idx] @ W[el])
        for bo in op.attrs.get("bias_blocks", []):
            outs[bo] = outs[bo] + self.t(op.params[f"b{bo}"]).reshape(1, 1, -1)
        return outs

    def op_fused(self, item, V, N):
        f = self.m.fused[item[0].output]
        H = V[item[0].inputs[0]]
        C = H[0].shape[-1]
        out = _FusedFn.apply(f, torch.cat([b.reshape(-1, C) for b in H], 0), V["geo"])
        return _blocks(out, [b.L for b in f.sym.spec.blocks], N, C)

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
        out = _ConvFn.apply(conv, torch.cat([b.reshape(-1, C) for b in H], 0), V["geo"])
        blocks, row = [], 0
        for l in conv.spec.out_l:
            d = 2 * l + 1
            blocks.append(out[row: row + N * d].reshape(N, d, C))
            row += N * d
        return blocks


_EDGE_OPS = {"radial", "conv", "zbl", "edge_sum", "edge_mlp"}
_SPECIES_OPS = {"embed", "linear", "elem_linear", "add", "act"}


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
        # no inputs and only per-node maps: the outputs depend on the element alone
        self.species_only = not inputs and all(o.op in _SPECIES_OPS for o in ops)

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
                 device_symcon: bool = True, fuse: bool = True, direct_nodes: int = 131072):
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
        self.fused: Dict[str, GaudiFused] = {}
        if fuse and device_symcon:
            ops = self.program.ops
            used = {}
            for o in ops:
                for x in o.inputs:
                    used[x] = used.get(x, 0) + 1
            for i in range(len(ops) - 2):
                c, l_, y = ops[i], ops[i + 1], ops[i + 2]
                if (c.op == "conv" and l_.op == "linear" and y.op == "symcon" and l_.inputs == [c.output]
                        and y.inputs == [l_.output] and used.get(c.output) == 1 and used.get(l_.output) == 1
                        and not l_.attrs.get("bias_blocks")):
                    lin = GaudiLinear(self, l_, self.convs[c.output].spec.out_l)
                    self.fused[c.output] = GaudiFused(self.convs[c.output], lin, self.symcons[y.output])
        self.buf = Buffers(self.rt)
        self._pin: Dict[str, np.ndarray] = {}
        self.conv_list = list(self.convs.values())
        lmax = int(self.program.meta["sh_lmax"])
        if lmax > 3:
            raise NotImplementedError("harmonics above l = 3 are not supported by the Gaudi backend")
        self.k_geo = self.rt.kernel(gen_geom.generate_geometry(lmax)[0])
        self.k_dvec = self.rt.kernel(gen_geom.generate_dvec([c.harmonic_lanes() for c in self.conv_list],
                                                            1.0 / self.h, lmax)[0])
        self.k_force = self.rt.kernel(gen_geom.generate_forces()[0])
        self.g: Optional[dict] = None
        self.chunk_nodes = chunk_nodes
        self.direct_nodes = direct_nodes  # host segments up to this many nodes keep their autograd graph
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

        skip = set()
        for i, op in enumerate(ops):
            if op.op == "radial" or i in skip:
                continue
            if op.op == "conv" and op.output in self.fused:
                close()
                plan.append(("fused", (op, ops[i + 1], ops[i + 2])))
                skip.update({i + 1, i + 2})
            elif op.op == "conv":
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

    def _pinned(self, name: str, n: int, dtype) -> np.ndarray:
        """A reusable pinned host array of at least n elements (grown by 25% steps)."""
        arr = self._pin.get(name)
        if arr is None or arr.size < n:
            arr = self.rt.pinned((max(int(n * 1.25), 1024),), dtype)
            self._pin[name] = arr
        return arr[:n]

    def _graph(self, atoms):
        """Neighbour list and device graph of one structure, with the atoms sorted by element.

        Returns (perm, species): the sorted order of the input atoms and their model elements. Device
        state set: CSR graph, edge vectors, spline intervals, harmonics (``dY``), duplicated edge
        vectors for the virial (``dV6``)."""
        from .. import _core

        sp_in = self.species_of(atoms.numbers)
        perm = np.argsort(sp_in, kind="stable")
        species = sp_in[perm]
        pos = np.ascontiguousarray(np.asarray(atoms.positions, np.float64)[perm])
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        pbc = [bool(b) for b in atoms.pbc]
        # native full list grouped by i: read as receiver = i, sender = j (see tmg_graph_prep)
        i, j, S = _core.neighbor_list(pos, cell, pbc, float(self.r_max))
        N, E = len(pos), len(i)
        if E == 0:
            raise NotImplementedError("structures without edges are not supported by the Gaudi backend yet")
        out = {"vec": self._pinned("vec", 3 * E, np.float32).reshape(3, E),
               "erow": self._pinned("erow", E, np.int32), "et": self._pinned("et", E, np.float32),
               "snd": self._pinned("snd", E, np.int32), "sedge": self._pinned("sedge", E, np.int32),
               "rptr": np.empty(N + 1, np.int32), "sptr": np.empty(N + 1, np.int32)}
        self.rt.graph_prep(pos, cell, np.asarray(i), np.asarray(j), np.asarray(S).reshape(-1, 3),
                           self.h, self.n_int, out)
        rptr, sptr = out["rptr"], out["sptr"]
        chunks, schunks = balanced_chunks(rptr, self.n_chunks), balanced_chunks(sptr, self.n_chunks)
        nchunks = balanced_chunks(np.arange(N + 1, dtype=np.int32), self.n_chunks)
        b, rt = self.buf, self.rt

        def up(name, arr):
            a = b.get(name, arr.nbytes)
            rt.h2d_pinned(arr, a)
            return a

        self.dVec = up("vec", out["vec"])
        self.dErow = up("erow", out["erow"])
        self.dEt = up("et", out["et"])
        self.dSnd = up("snd", out["snd"])
        self.dSedge = up("sedge", out["sedge"])
        self.dRptr = b.put("rptr", rptr)
        self.dSptr = b.put("sptr", sptr)
        self.dChunks = b.put("chunks", chunks)
        self.dSchunks = b.put("schunks", schunks)
        self.dNchunks = b.put("nchunks", nchunks)
        self.dSpc = b.put("spc", species.astype(np.int32))
        self.g = {"N": N, "E": E, "nch": len(chunks) - 1, "snch": len(schunks) - 1, "nnch": len(nchunks) - 1}
        # harmonics and the duplicated vectors on the card
        G = -(-E // 64)
        per = max(1, -(-G // (24 * 16)))
        self._eg = ([-(-G // per)], [G, per])
        Ys, v6s = b.get("Ys", 16 * E * 4), b.get("v6s", 6 * E * 4)
        self.dY, self.dV6 = b.get("Y", 16 * E * 4), b.get("v6", 6 * E * 4)
        rt.launch(rt.node(self.k_geo, *self._eg, [([E, 3], "f32"), ([E, 16], "f32"), ([E, 6], "f32")], 1),
                  [self.dVec, Ys, v6s])
        rt.launch(rt.transpose(E, 16), [Ys, self.dY])
        rt.launch(rt.transpose(E, 6), [v6s, self.dV6])
        return perm, species

    def _forces(self):
        """Forces [N, 3] and the per-node virial [N, 6] (float32, sorted order) from the convs'
        per-edge gradients left on the card by the backward pass."""
        rt, b, g = self.rt, self.buf, self.g
        N, E = g["N"], g["E"]
        gts = []
        for k, conv in enumerate(self.conv_list):
            gt = b.get(f"gT{k}", 64 * E * 4)
            rt.launch(rt.transpose(64, E), [conv.gyr, gt])
            gts.append(gt)
        gs, g6 = b.get("gs", 6 * E * 4), b.get("g6", 6 * E * 4)
        tens = [([E, 3], "f32")] + [([E, 64], "f32")] * len(gts) + [([E, 6], "f32")]
        rt.launch(rt.node(self.k_dvec, *self._eg, tens, len(tens) - 1), [self.dVec, *gts, gs])
        rt.launch(rt.transpose(E, 6), [gs, g6])
        F, V = b.get("F", 3 * N * 4), b.get("Vir", 6 * N * 4)
        node = rt.node(self.k_force, [g["nnch"]], [], [
            ([6, E], "f32"), ([6, E], "f32"), ([N + 1], "i32"), ([E], "i32"), ([N + 1], "i32"),
            ([g["nnch"] + 1], "i32"), ([3, N], "f32"), ([6, N], "f32")], 6)
        rt.launch(node, [g6, self.dV6, self.dRptr, self.dSedge, self.dSptr, self.dNchunks, F, V])
        return rt.d2h(F, np.empty((N, 3), np.float32)), rt.d2h(V, np.empty((N, 6), np.float32))

    def compute(self, atoms, forces: bool = True, stress: bool = False) -> dict:
        """Energy (eV) and, by default, forces (eV/Angstrom, shape (N, 3)) of one ``ase.Atoms``;
        ``stress=True`` adds the stress (eV/Angstrom^3, 3x3, ASE sign convention)."""
        perm, sp = self._graph(atoms)
        species = torch.as_tensor(sp, dtype=torch.long)
        from ..embedding import joint_embedding

        N = len(perm)
        ex = _Executor(self, {"joint_embedding": joint_embedding(self.program, np.zeros(N, np.int64), 1, None)})
        need_grad = forces or stress
        V = {"geo": torch.zeros((), dtype=torch.float64, requires_grad=need_grad),
             "r": torch.zeros(0, dtype=torch.float64)}
        for kind, item in self.plan:
            if kind == "conv":
                V[item.output] = ex.op_conv(item, V, N=N)
            elif kind == "symcon":
                V[item.output] = ex.op_symcon_device(item, V, N)
            elif kind == "fused":
                V[item[2].output] = ex.op_fused(item, V, N)
            elif item.species_only:  # once per element present, then gathered
                els, inv = torch.unique(species, return_inverse=True)
                with torch.no_grad():
                    vals = item.run_chunk(ex, {}, els, 0, len(els))
                V.update({k: [b[inv] for b in v] if isinstance(v, list) else v[inv] for k, v in vals.items()})
            elif N <= self.direct_nodes:  # small enough: plain autograd, no recomputation
                V.update(item.run_chunk(ex, {k: V[k] for k in item.inputs}, species, 0, N))
            else:
                flat, spec = _flatten(V, item.inputs)
                outs = _SegmentFn.apply(item, ex, species, N, spec, *flat)
                V.update(_unflatten(list(outs), item.out_spec))
        E = V["E"].sum()
        out = {"energy": float(E.detach())}
        if need_grad:
            E.backward()
            F, W = self._forces()
            if forces:
                f = np.empty((N, 3))
                f[perm] = F
                out["forces"] = f
            if stress:
                w = W.astype(np.float64).sum(0)
                vir = np.array([[w[0], w[5], w[4]], [w[5], w[1], w[3]], [w[4], w[3], w[2]]])
                out["stress"] = vir / abs(np.linalg.det(atoms.cell.array))
        return out
