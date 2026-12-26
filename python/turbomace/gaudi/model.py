"""Gaudi2 backend: energy, forces and stress of a TurboMACE program with the network on the card.

``GaudiModel(program).compute(atoms)`` returns the energy (eV), forces (eV/Angstrom) and optionally the
stress. On the card, as model-specialised TPC kernels and MME GEMMs: the edge geometry (gen_geom), the
conv ops (gen_conv: forward, receiver pass and sender segment sum, radial functions from spline tables
in the kernels), the symmetric contractions (gen_symcon), the linears and element-dependent linears
(GEMMs over element-sorted node rows), adds, activations and the readout (gen_node), dE/dvec, forces
and virial. The forward and the backward run as one sequence of device launches; only the per-node
energies (and forces, virial) come back. Values that depend only on the element (embedding and what
follows from it alone) are evaluated once per element present on the host in float64 and gathered on
the card.

Spline tables are cubic Hermite fits of the program's exact radial MLP on a uniform grid of
``n_int`` intervals over [0, r_max] (values and finite-difference slopes in float64, stored as float32).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import contextlib
import os
import threading

import numpy as np
import torch

from .._stress import stress_volume
from ..program import Op, Program
from ..reference.executor import ReferenceExecutor
from . import d3 as gaudi_d3
from . import gen_conv, gen_geom, gen_node, gen_symcon
from .runtime import Buffers, GaudiOutOfMemory, runtime, tune_host_malloc
from .tune import best_backward_recv, best_backward_recv_r1


# atom-count bucket granularity (GaudiModel.node_bucket): multiples of 2^(floor(log2 n) - this)
NODE_BUCKET_SHIFT = 2


def balanced_chunks(ptr: np.ndarray, n_chunks: int) -> np.ndarray:
    """Row boundaries so that each chunk holds about the same number of edges (+1 per row)."""
    n = len(ptr) - 1
    work = ptr + np.arange(n + 1)
    # the targets as np.linspace(0, work[-1], n_chunks + 1) computes them, without its overhead (about 15 us a
    # call); the boundaries are sorted, so dropping repeats needs no np.unique sort
    t = np.arange(n_chunks + 1) * (work[-1] / n_chunks)
    t[-1] = work[-1]
    b = np.searchsorted(work, t, side="left")
    b[0], b[-1] = 0, n
    return b[np.concatenate(([True], b[1:] != b[:-1]))].astype(np.int32)


GATHER_MIN_ROWS = 1 << 20  # take_rows splits gathers of at least this many rows over threads
_gather_pool = None
_gather_lock = threading.Lock()


def take_rows(src, idx) -> np.ndarray:
    """``src[idx]`` along axis 0, bitwise equal, for the host graph arrays of large skin lists (#168).

    Rows move as opaque items (a void view), which is 5-10x faster than numpy's fancy indexing of (E, 3)
    float64 rows, and from ``GATHER_MIN_ROWS`` rows the gather is split over up to 8 threads (``np.take``
    releases the GIL). Below that, on one CPU, or when an index lies outside ``[0, len(src))`` it is plain
    ``src[idx]`` (faster for small gathers; raises ``IndexError`` as before for out-of-range edges)."""
    global _gather_pool
    src = np.ascontiguousarray(src)
    idx = np.asarray(idx)
    n = len(idx)
    k = min(8, len(os.sched_getaffinity(0))) if n >= GATHER_MIN_ROWS else 1
    if k <= 1 or src.size == 0 or idx.min() < 0 or idx.max() >= len(src):
        return np.ascontiguousarray(src[idx])
    out = np.empty((n,) + src.shape[1:], src.dtype)
    v = np.dtype((np.void, src.dtype.itemsize * (src.size // len(src))))
    s, d = src.reshape(len(src), -1).view(v).ravel(), out.reshape(n, -1).view(v).ravel()
    with _gather_lock:
        if _gather_pool is None:
            from concurrent.futures import ThreadPoolExecutor

            _gather_pool = ThreadPoolExecutor(8, thread_name_prefix="tm-gaudi-gather")
    b = np.linspace(0, n, k + 1).astype(np.int64)
    list(_gather_pool.map(lambda i: np.take(s, idx[b[i]:b[i + 1]], out=d[b[i]:b[i + 1]], mode="clip"), range(k)))
    return out


def _sorted_unique(a: np.ndarray, return_index: bool = False):
    """np.unique of an already sorted array (the element-sorted species of a graph), several times cheaper for
    small arrays; any other array goes to np.unique."""
    if len(a) and not (a[1:] >= a[:-1]).all():
        return np.unique(a, return_index=return_index)
    starts = np.flatnonzero(np.concatenate(([True], a[1:] != a[:-1]))) if len(a) else np.zeros(0, np.int64)
    return (a[starts], starts) if return_index else a[starts]


def is_pair_radial(program: Program) -> bool:
    """Whether the radial functions depend on the element pair (a distance transform such as Agnesi, or
    element-pair inputs to the radial MLP): then each ordered pair of elements gets its own table."""
    op = [o for o in program.ops if o.op == "radial"][0]
    a = op.attrs
    return a["transform"]["type"] != "none" or any(g.get("pair_inputs") for g in a["groups"])


@contextlib.contextmanager
def _one_torch_thread():
    """Run the host's float64 table evaluations (reference executor) on one torch thread. With several threads,
    the first float64 torch.sin of a process sometimes returns values up to 7e-9 off (about 3e7 ulps) in one
    worker thread's rows; later calls are exact (a torch 2.8 CPU bug: cos, exp and sqrt too, more often once
    other OpenMP/BLAS libraries are loaded). Spline tables built in that call made about one model in four
    give results that differ at float32 rounding level (#164)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def spline_table(program: Program, n_int: int, pair=None):
    """:func:`_spline_table`, evaluated on one torch thread (deterministic, #164)."""
    with _one_torch_thread():
        return _spline_table(program, n_int, pair)


def _spline_table(program: Program, n_int: int, pair=None):
    """(table [n_int, 4, n_out] float64, h): cubic Hermite coefficients (A, B, C, D in t) of the radial op,
    for the (sender, receiver) model elements ``pair`` when the radial functions depend on the pair."""
    ops = [op for op in program.ops if op.op == "radial"]
    if len(ops) != 1:
        raise NotImplementedError("exactly one radial op is supported")
    op = ops[0]
    a = op.attrs
    if pair is None and is_pair_radial(program):
        pair = (0, 0)
    r_max = float(a["cutoff"]["r_max"])
    h = r_max / n_int
    ex = ReferenceExecutor(program)
    knots = np.arange(n_int + 1) * h
    knots[0] = 1e-4  # the Bessel basis is 0/0 at r = 0

    def f(r):
        rt = torch.as_tensor(r, dtype=torch.float64)
        z = torch.zeros(len(r), dtype=torch.long)
        sp = z if pair is None else torch.tensor([int(pair[0]), int(pair[1])])
        with torch.no_grad():
            return ex.op_radial(op, {"r": rt}, species=sp, snd=z, rcv=z if pair is None else z + 1).numpy()

    d = 1e-6
    val = f(knots)
    slope = (f(knots + d) - f(knots - d)) / (2 * d) * h
    f0, f1, d0, d1 = val[:-1], val[1:], slope[:-1], slope[1:]
    table = np.stack([f0, d0, 3 * (f1 - f0) - 2 * d0 - d1, 2 * (f0 - f1) + d0 + d1], axis=1)
    return table, h


def hidden_table(program: Program, group: int, n_int: int):
    """:func:`_hidden_table`, evaluated on one torch thread (deterministic, #164)."""
    with _one_torch_thread():
        return _hidden_table(program, group, n_int)


def _hidden_table(program: Program, group: int, n_int: int):
    """R1: (table [n_int, 4, 64] float64 of the last hidden layer h3(r) as cubic Hermite coefficients,
    W_last [64, ncol] float32, first column of the group) for radial group ``group``; R = h3 W_last.
    Raises NotImplementedError when the group's last layer is not a plain matrix (bias, layer norm,
    activation or a post-transform)."""
    op = [o for o in program.ops if o.op == "radial"][0]
    a = op.attrs
    grp = a["groups"][group]
    last = len(grp["acts"]) - 1
    if (grp["acts"][last] is not None or grp.get("bias", [False] * 99)[last]
            or grp.get("ln_eps", [None] * 99)[last] is not None or grp.get("post", "none") != "none"
            or grp.get("pair_inputs")):
        raise NotImplementedError("R1 needs a radial group whose last layer is a plain matrix")
    r_max = float(a["cutoff"]["r_max"])
    h = r_max / n_int
    ex = ReferenceExecutor(program)
    z = torch.zeros(1, dtype=torch.long)

    def f(r):
        rt = torch.as_tensor(r, dtype=torch.float64)
        with torch.no_grad():
            x, cut = ex._radial_feats(a, rt, z.expand(len(r)), z.expand(len(r)), z.expand(len(r)))
            for j, act in enumerate(grp["acts"][:last]):
                x = x @ ex.t(op.params[f"g{group}_w{j}"])
                if grp.get("bias", [False] * 99)[j]:
                    x = x + ex.t(op.params[f"g{group}_b{j}"])
                if act is not None:
                    from ..reference.executor import _act

                    x = _act(x, act)
            if not a["apply_cutoff"]:
                x = x * cut
        return x.numpy()

    knots = np.arange(n_int + 1) * h
    knots[0] = 1e-4
    d = 1e-6
    val = f(knots)
    slope = (f(knots + d) - f(knots - d)) / (2 * d) * h
    f0, f1, d0, d1 = val[:-1], val[1:], slope[:-1], slope[1:]
    table = np.stack([f0, d0, 3 * (f1 - f0) - 2 * d0 - d1, 2 * (f0 - f1) + d0 + d1], axis=1)
    W = np.asarray(program.tensors[op.params[f"g{group}_w{last}"]], np.float32)
    # the kernels read the last hidden layer as one 64-lane vector: a narrower layer is padded with zero columns
    # (and W with zero rows), which adds exact zeros; a wider one is not supported (R0 then serves the conv)
    w = table.shape[2]
    if w > 64:
        raise NotImplementedError(f"radial hidden layer of width {w} (the Z and R1 paths take at most 64)")
    if w < 64:
        table = np.concatenate([table, np.zeros(table.shape[:2] + (64 - w,))], axis=2)
        W = np.concatenate([W, np.zeros((64 - w, W.shape[1]), np.float32)], axis=0)
    return table, W, int(grp["col"])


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
        self.buf = Buffers(rt)
        self.set_table(table_cols)
        self.masks = self.buf.put("masks", gen_conv.reduce_masks())
        self.pats = self.buf.put("pats", gen_conv.shuffle_patterns())
        self.r1, self.has_r1, self.r_queued = False, False, False
        self.z, self.has_z = False, False

    def set_table(self, table_cols: np.ndarray) -> None:
        """Spline rows [rows, 4, n_cols] (rows = n_int, or n_pairs * n_int stacked by element pair) on the card."""
        rows = table_cols.shape[0]
        dev_table = table_cols.astype(np.float32).reshape(rows, 4, self.nb, 64).transpose(0, 2, 1, 3)
        self.table = self.buf.put("table", np.ascontiguousarray(dev_table))
        self.table_dims = [64, rows * self.nb * 4]

    def _hidden(self, program: Program):
        """(h3 spline table, W_last columns of this conv [64, n_cols] float32) of the conv's radial group;
        raises NotImplementedError when the group's last layer is not a plain matrix. The table goes to
        the card once (``self.hid``)."""
        op = [o for o in program.ops if o.op == "radial"][0]
        groups = op.attrs["groups"]
        g = [k for k, grp in enumerate(groups)
             if grp["col"] <= self.spec.col0 and self.spec.col0 + self.spec.n_cols <= grp["col"] + grp["ncol"]]
        if not g:
            raise NotImplementedError("conv columns span several radial groups")
        table, W, col = hidden_table(program, g[0], self.m.n_int)
        c0 = self.spec.col0 - col
        if not hasattr(self, "hid"):
            self.hid = self.buf.put("hid", np.ascontiguousarray(table.astype(np.float32).reshape(-1, 64)))
        return table, np.ascontiguousarray(W[:, c0: c0 + self.spec.n_cols])

    def enable_z(self, program: Program, in_name: str) -> bool:
        """Element-factorised path (gen_conv's Z path) when the conv input ``in_name`` depends only on the
        element and the radial group's last layer is a plain matrix; returns whether it is available.
        ``self.z`` selects it per call (it needs at most gen_conv.Z_MAX_ELEMENTS elements present)."""
        if self.sender_grad:
            return False
        try:
            self.z_rows = gen_conv.species_z_rows(self.spec)
            _, W = self._hidden(program)
        except NotImplementedError:
            return False
        s = self.spec
        # per out block: cg_k W[:, block k columns] (float64), applied to the element rows per element set
        self.z_W = {ins.out_block: ins.triples[0][3] * W[:, ins.w_off - s.col0: ins.w_off - s.col0 + s.C].astype(np.float64)
                    for ins in s.instrs}
        self.z_in, self.z_kernels, self.z_key = in_name, {}, None
        self.bpat = self.buf.put("bpat", gen_conv.broadcast_patterns())
        self.z_lanes = gen_conv.reduce_lanes(len(self.z_rows), True)
        return True

    def _z_kernels(self, P: int):
        k = self.z_kernels.get(P)
        if k is None:
            rt = self.m.rt
            k = self.z_kernels[P] = (rt.kernel(gen_conv.generate_species_z(self.z_rows, P)[0]),
                                     rt.kernel(gen_conv.generate_species_z_recv(self.z_rows, P)[0]))
        return k

    def _z_weights(self) -> None:
        """W'_{s,k} = cg_k W_k * h_s for the current element set, [P*64, C] per out block (float64 on the
        host, uploaded once per element set)."""
        m = self.m
        if self.z_key == m._sv_dev_key:
            return
        hS = m._sv_tables[self.z_in].astype(np.float64)  # [P, C]: one 0e row per element
        self.z_Wp = {}
        for ob, Wk in self.z_W.items():
            Wp = (hS[:, None, :] * Wk[None, :, :]).reshape(-1, self.C)
            self.z_Wp[ob] = self.buf.put(f"zW{ob}", np.ascontiguousarray(Wp, np.float32))
        self.z_key = m._sv_dev_key

    def _forward_z(self, out: int) -> int:
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C, P = g["N"], g["E"], self.C, m._sv_P
        self._z_weights()
        kf, _ = self._z_kernels(P)
        Z = self.buf.get("Z", P * 64 * N * s.rows_out * 4)
        m.launch_tpc(kf, [g["nch"]], [N], [
            ([64, m.n_int * 4], "f32"), ([E], "i32"), ([E], "f32"), ([16, E], "f32"), ([E], "i32"),
            ([N + 1], "i32"), ([g["nch"] + 1], "i32"), ([64, 8], "f32"), ([P * 64, N * s.rows_out], "f32")], 8,
            [self.hid, m.dErow, m.dEt, m.dY, m.dEsp, m.dRptr, m.dChunks, self.bpat, Z])
        for ob, l in enumerate(s.out_l):
            r0 = N * s.roff_out[ob]
            rt.launch(rt.gemm(N * (2 * l + 1), P * 64, C, False, False),
                      [Z + r0 * P * 64 * 4, self.z_Wp[ob], out + r0 * C * 4])
        return out

    def _backward_z(self, Ga: int) -> None:
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C, P = g["N"], g["E"], self.C, m._sv_P
        _, kr = self._z_kernels(P)
        dZ = self.buf.get("dZ", P * 64 * N * s.rows_out * 4)
        for ob, l in enumerate(s.out_l):
            r0 = N * s.roff_out[ob]
            rt.launch(rt.gemm(N * (2 * l + 1), C, P * 64, False, True),
                      [Ga + r0 * C * 4, self.z_Wp[ob], dZ + r0 * P * 64 * 4])
        m.launch_tpc(kr, [g["nch"]], [N], [
            ([64, m.n_int * 4], "f32"), ([E], "i32"), ([E], "f32"), ([16, E], "f32"), ([E], "i32"),
            ([N + 1], "i32"), ([g["nch"] + 1], "i32"), ([P * 64, N * s.rows_out], "f32"), ([64, 5], "f32"),
            ([64, 3], "f32"), ([64, 8], "f32"), ([64, E], "f32")], 11,
            [self.hid, m.dErow, m.dEt, m.dY, m.dEsp, m.dRptr, m.dChunks, dZ, self.masks, self.pats, self.bpat,
             self.gyr])

    def enable_r1(self, program: Program) -> bool:
        """Compile the R1 path (radial weights R = h3 W on the matrix engine) if the radial group
        allows it; returns whether it is available. ``self.r1`` selects it per call."""
        try:
            table, Wl = self._hidden(program)
        except (NotImplementedError, IndexError):
            return False
        rt = self.m.rt
        self.Wl = self.buf.put("Wl", Wl)
        self.Wl_parts = [self.buf.put(f"Wl{j}", Wl) for j in range(4)]
        self.k_fwd_r1 = rt.kernel(gen_conv.generate_forward(self.spec, "input", 4, True)[0])
        srcs, self.bwd_meta_r1 = best_backward_recv_r1(self.spec, self.sender_grad, gr_offset=True)
        self.k_recv_r1_parts = [(part, rt.kernel(src), yv) for part, src, yv in srcs]
        self.k_recv_r1 = self.k_recv_r1_parts[0][1]
        self.ys_r1 = self.bwd_meta_r1["ys"]
        self.lanes_r1 = gen_conv.reduce_lanes(len(self.ys_r1), False)
        self.k_hid_f = rt.kernel(gen_conv.generate_radial_hidden(False)[0])
        self.k_hid_b = rt.kernel(gen_conv.generate_radial_hidden(True, strided=True)[0])
        return True

    def r1_bytes(self, E16: int, Mt: int = None) -> int:
        """Device bytes of the R1 buffers: R for E16 edges and dE/dR, whole (Mt None) or as two tiles of
        Mt edges."""
        return (E16 + (E16 if Mt is None else 2 * Mt)) * self.spec.n_cols * 4

    # node feature layout: device [C, N*rows] == host [N*rows, C] with blocks stacked
    def forward_dev(self, Ha: int) -> int:
        """Conv forward from node features at device address Ha; returns the output's address."""
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        self.ha = Ha
        out = self.buf.get("out", N * s.rows_out * C * 4)
        if self.z:
            return self._forward_z(out)
        m.wait_snd()
        if self.r1:
            if not self.r_queued:
                self.queue_radial()
            m.flush_mme()  # R must be complete before this kernel reads it
            node = rt.node(self.k_fwd_r1, [g["nch"]], [N], [
                ([C, N * s.rows_in], "f32"), ([16, E], "f32"), ([64, E * self.nb], "f32"), ([E], "i32"),
                ([N + 1], "i32"), ([g["nch"] + 1], "i32"), ([C, N * s.rows_out], "f32")], 6)
            rt.launch(node, [Ha, m.dY, self.R, m.dSnd, m.dRptr, m.dChunks, out])
            return out
        m.launch_tpc(self.k_fwd, [g["nch"]], [N], [
            ([C, N * s.rows_in], "f32"), ([16, E], "f32"), (self.table_dims, "f32"), ([E], "i32"), ([E], "f32"),
            ([E], "i32"), ([N + 1], "i32"), ([g["nch"] + 1], "i32"), ([C, N * s.rows_out], "f32")], 8,
            [Ha, m.dY, self.table, m.dErow, m.dEt, m.dSnd, m.dRptr, m.dChunks, out])
        return out

    def queue_radial(self) -> None:
        """R1: the hidden layer now and R = h3 W queued on the model's matrix-engine queue, so the GEMM
        can run inside an earlier conv kernel's recipe (it depends on the geometry only)."""
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        E16, nbk = g["E16"], g["nblk"]
        h3 = self.buf.get("h3", E16 * 64 * 4)
        rt.launch(rt.node(self.k_hid_f, [nbk], [], [([64, self.m.n_int * 4], "f32"), ([E16], "i32"), ([E16], "f32"),
                                                   ([nbk + 1], "i32"), ([64, E16], "f32")], 4),
                  [self.hid, m.dErow, m.dEt, m.dBlocks, h3])
        self.R = self.buf.get("R", E16 * s.n_cols * 4)
        self.r_queued = True
        # in row parts, so several independent kernels can each carry one (the GEMM is bound by writing
        # R, 5 KB per edge, and outlasts any single kernel before the conv that reads it)
        parts = 4 if E16 % 4096 == 0 else 1
        Mp = E16 // parts
        for j in range(parts):  # each part its own copy of W: tensors of one recipe must not share memory
            m.queue_gemm((Mp, 64, s.n_cols, False, False),
                         (h3 + j * Mp * 64 * 4, self.Wl_parts[j], self.R + j * Mp * s.n_cols * 4))

    def backward_dev(self, Ga: int, need_dH: bool):
        """Receiver pass (and segment sum) from dE/dout at device address Ga. The per-edge dE/dY and
        dE/dt stay on the card in ``self.gyr`` ([64, E], lanes ``self.lanes``) for the dE/dvec kernel;
        returns the device address of dE/dH (or None)."""
        m, s, g = self.m, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        self.gyr = gyr = self.buf.get("gyr", E * 64 * 4)
        if self.z:
            self._backward_z(Ga)
            return None
        m.wait_snd()
        if self.r1:
            return self._backward_r1(Ga, need_dH)
        else:
            tensors = [([C, N * s.rows_in], "f32"), ([16, E], "f32"), (self.table_dims, "f32"), ([E], "i32"),
                       ([E], "f32"), ([E], "i32"), ([N + 1], "i32"), ([g["nch"] + 1], "i32"),
                       ([C, N * s.rows_out], "f32"), ([64, 5], "f32"), ([64, 3], "f32"), ([64, E], "f32")]
            addrs = [self.ha, m.dY, self.table, m.dErow, m.dEt, m.dSnd, m.dRptr, m.dChunks, Ga,
                     self.masks, self.pats, gyr]
            n_p, k_recv, n_in = self.bwd_meta["n_p"], self.k_recv, 11
        if self.sender_grad:
            P = self.buf.get("P", E * n_p * 64 * 4)
            tensors.append(([64, E * n_p], "f32"))
            addrs.append(P)
        m.launch_tpc(k_recv, [g["nch"]], [N], tensors, n_in, addrs)
        return self._segment_sum(n_p, need_dH)

    def _segment_sum(self, n_p: int, need_dH: bool):
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        P = self.buf.get("P", E * n_p * 64 * 4) if self.sender_grad else None
        if self.sender_grad and need_dH:
            gH = self.buf.get("gH", N * s.rows_in * C * 4)
            node = rt.node(self.k_seg, [g["snch"]], [N], [
                ([64, E * n_p], "f32"), ([N + 1], "i32"), ([E], "i32"), ([g["snch"] + 1], "i32"),
                ([C, N * s.rows_in], "f32")], 4)
            rt.launch(node, [P, m.dSptr, m.dSedge, m.dSchunks, gH])
            return gH
        return None

    def _backward_r1(self, Ga: int, need_dH: bool):
        """R1 receiver pass over tiles of receivers (``m.g["r1_tiles"]``): R is kept for every edge,
        dE/dR only for one tile at a time (two buffers of Mt edges). Each tile's dE/dh3 GEMM is queued
        and runs inside the next tile's receiver-pass recipe (the last one inside the next conv's);
        the hidden backward follows the last GEMM."""
        m, rt, s, g = self.m, self.m.rt, self.spec, self.m.g
        N, E, C = g["N"], g["E"], self.C
        E16, nbk, Mt = g["E16"], g["nblk"], g["r1_Mt"]
        n_p = self.bwd_meta_r1["n_p"]
        gyr = self.gyr
        gRb = [self.buf.get(f"gR{i}", Mt * s.n_cols * 4) for i in range(2)]
        P = self.buf.get("P", E * n_p * 64 * 4) if self.sender_grad else None
        dh3 = self.buf.get("dh3", (E16 + Mt) * 64 * 4)  # slack: a tile's GEMM writes Mt rows
        nb = E16 // 16
        gt = self.buf.get("gt", nb * 64 * 4)
        self.dt = self.buf.get("dt", nb * 64 * 4)  # [nb, 64]: edges k nb .. (k + 1) nb - 1 in one row
        tiles = g["r1_tiles"]
        for t, (c0, c1, e0) in enumerate(tiles):
            arg = {"H": (([C, N * s.rows_in], "f32"), self.ha), "Y": (([16, E], "f32"), m.dY),
                   "R": (([64, E * self.nb], "f32"), self.R), "snd": (([E], "i32"), m.dSnd),
                   "rptr": (([N + 1], "i32"), m.dRptr),
                   "chunks": (([c1 - c0 + 1], "i32"), m.dTiles + 4 * t * g["r1_slot"]),
                   "G": (([C, N * s.rows_out], "f32"), Ga), "masks": (([64, 5], "f32"), self.masks),
                   "pats": (([64, 3], "f32"), self.pats), "eo": (([1], "i32"), m.dEo + 128 * t),
                   "gyr": (([64, E], "f32"), gyr), "gR": (([64, Mt * self.nb], "f32"), gRb[t % 2]),
                   "P": (([64, E * n_p], "f32"), P), "bpat": (([64, 8], "f32"), m.bpat)}

            def after():
                rt.launch(rt.node(self.k_hid_b, [nbk], [nb], [
                    ([64, self.m.n_int * 4], "f32"), ([E16], "i32"), ([E16], "f32"), ([64, E16], "f32"),
                    ([nbk + 1], "i32"), ([64, 5], "f32"), ([64, 3], "f32"), ([64, nb], "f32")], 7),
                    [self.hid, m.dErowS, m.dEtS, dh3, m.dBlocks, self.masks, self.pats, gt])
                rt.launch(rt.transpose(64, nb), [gt, self.dt])

            # this tile's dE/dh3 GEMM rides in the next kernel's recipe: the split pass's "G" part (which
            # does not touch gR), else the next tile's or the next conv's kernel
            gemm = ((Mt, s.n_cols, 64, False, True), (gRb[t % 2], self.Wl, dh3 + e0 * 64 * 4),
                    after if t == len(tiles) - 1 else None)
            for part, key, y_vec in self.k_recv_r1_parts:
                names = gen_conv.recv_args("input", self.sender_grad, True, part, y_vec)
                m.launch_tpc(key, [c1 - c0], [N], [arg[a][0] for a in names],
                             sum(a not in ("gyr", "gR", "P") for a in names), [arg[a][1] for a in names])
                if part in ("A", "all"):
                    m.queue_gemm(*gemm)
        return self._segment_sum(n_p, need_dH)

    def harmonic_lanes(self):
        """(lane of harmonic m for m = 0..15, or -1 where unread; lane of dE/dt, or -1 on the R1 path,
        where dE/dt comes in edge order in ``self.dt``) in ``gyr``."""
        if self.z:
            ys, lanes = [r[0] for r in self.z_rows], self.z_lanes
        else:
            ys, lanes = (self.ys_r1, self.lanes_r1) if self.r1 else (self.ys, self.lanes)
        lane = [-1] * 16
        for i, mm in enumerate(ys):
            lane[mm] = lanes[i]
        return lane, -1 if self.r1 else lanes[-1]


class GaudiSymcon:
    """One symmetric contraction on Gaudi2: forward kernel and the backward parts (gen_symcon)."""

    def __init__(self, model: "GaudiModel", op_index: int):
        self.m = model
        rt = model.rt
        op = model.program.ops[op_index]
        self.spec = spec = gen_symcon.symcon_spec(model.program, op_index)
        self.wf = wf = getattr(model, "symcon_wf", False)
        if wf:  # weights folded into the U coefficients per element (gen_symcon, weights-first)
            fp = gen_symcon.wf_parts(spec)
            self.fwd_parts = [(b, rt.kernel(gen_symcon.generate_symcon_forward_wf(spec, b, ms, j == 0 or fp[j - 1][0] != b)[0]))
                              for j, (b, ms) in enumerate(fp)]
            self.parts = [(b, rt.kernel(gen_symcon.generate_symcon_backward_wf(spec, b, ms, j == 0)[0]))
                          for j, (b, ms) in enumerate(gen_symcon.wf_bwd_parts(spec))]
        else:
            fp = gen_symcon.forward_parts(spec)
            self.fwd_parts = [(b, rt.kernel(gen_symcon.generate_symcon_forward_part(spec, b, ks, j == 0 or fp[j - 1][0] != b)[0]))
                              for j, (b, ks) in enumerate(fp)]
            self.parts = [(b, rt.kernel(gen_symcon.generate_symcon_backward(spec, b, ms, j == 0)[0]))
                          for j, (b, ms) in enumerate(gen_symcon.backward_parts(spec))]
        self.buf = Buffers(rt)
        self.W = []
        for b in range(len(spec.blocks)):
            wb = gen_symcon.block_weights(model.program, op, b)  # [n_el, K, C], shared weights repeated
            w = wb.astype(np.float32).reshape(-1, spec.C)
            if wf:
                w = gen_symcon.wf_table(spec, b, wb)
            self.W.append((self.buf.put(f"W{b}", np.ascontiguousarray(w)), w.shape[0]))

    def _common(self):
        g, s = self.m.g, self.spec
        return g["N"], s.C, g["nnch"]

    def forward_dev(self, Xa: int) -> int:
        s, m = self.spec, self.m
        N, C, nn = self._common()
        self.xa = Xa
        out = self.buf.get("out", N * s.rows_out * C * 4)
        for b, key in self.fwd_parts:
            tens = [([C, N * s.rows_in], "f32"), ([N], "i32"), ([C, self.W[b][1]], "f32"), ([nn + 1], "i32"),
                    ([C, N * s.rows_out], "f32")]
            m.launch_tpc(key, [nn], [N], tens, 4, [Xa, m.dSpc, self.W[b][0], m.dNchunks, out], max_gemms=1)
        return out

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


class GaudiLinear:
    """An equivariant linear map on the matrix engine: one GEMM per path (per element present for an
    element-dependent map, over its contiguous rows of the element-sorted nodes), summed by a flat TPC
    add where several input blocks feed one output block; the backward is one transposed GEMM per
    path. Input blocks that feed no path get zero gradients."""

    def __init__(self, model: "GaudiModel", op, in_l=None):
        self.m = model
        rt = model.rt
        a = op.attrs
        self.per_elem = op.op == "elem_linear"
        self.in_l = list(in_l) if in_l is not None else [l for _, l, _ in a["irreps_in"]]
        self.out_l = [l for _, l, _ in a["irreps_out"]]
        # per-block multiplicities (they differ in gate inputs, e.g. 2048x0e+512x1o+512x2e+512x3o)
        self.Ci = [mul for mul, _, _ in a["irreps_in"]]
        self.Co = [mul for mul, _, _ in a["irreps_out"]]
        self.C_out, self.C_in = self.Co[0], self.Ci[0]
        self.buf = Buffers(rt)
        self.paths = []
        for k, (bi, bo) in enumerate(a["paths"]):
            W = np.ascontiguousarray(np.asarray(model.program.tensors[op.params[f"w{k}"]], np.float32))
            self.paths.append((bi, bo, self.buf.put(f"W{k}", W)))
        self.by_out, self.by_in = {}, {}
        for j, (bi, bo, _) in enumerate(self.paths):
            self.by_out.setdefault(bo, []).append(j)
            self.by_in.setdefault(bi, []).append(j)
        self.unfed = len(self.by_in) < len(self.in_l)
        self.roff_in = np.concatenate([[0], np.cumsum([2 * l + 1 for l in self.in_l])]).astype(int)
        self.roff_out = np.concatenate([[0], np.cumsum([2 * l + 1 for l in self.out_l])]).astype(int)
        # element offsets per node row count: block b starts at N * eoff[b] (back to back, [C_b, N * d_b] each)
        self.eoff_in = np.concatenate([[0], np.cumsum([(2 * l + 1) * c for l, c in zip(self.in_l, self.Ci)])]).astype(int)
        self.eoff_out = np.concatenate([[0], np.cumsum([(2 * l + 1) * c for l, c in zip(self.out_l, self.Co)])]).astype(int)
        self.k_add = rt.kernel(gen_node.generate_add(2))
        self.k_zero = rt.kernel(gen_node.generate_fill(0.0))
        # bias of output blocks (forward only: a bias does not change the input gradient)
        self.bias = [(bo, self.buf.put(f"bias{bo}", np.asarray(model.program.tensors[op.params[f"b{bo}"]], np.float32)
                                       .reshape(-1)), rt.kernel(gen_node.generate_bias_add(self.Co[bo])))
                     for bo in a.get("bias_blocks", [])]

    def _gemm(self, x: int, W: int, dst: int, l: int, K: int, Nc: int, tb: bool) -> None:
        """dst rows = x rows @ op(W) over the rows of one irreps block (per element if needed)."""
        rt, N, d = self.m.rt, self.m.g["N"], 2 * l + 1
        if not self.per_elem:
            rt.launch(rt.gemm(N * d, K, Nc, False, tb), [x, W, dst])
            return
        for el, n0, n1 in self.m.elem_ranges:
            rt.launch(rt.gemm((n1 - n0) * d, K, Nc, False, tb),
                      [x + n0 * d * K * 4, W + el * K * Nc * 4, dst + n0 * d * Nc * 4])

    def _sum(self, parts: List[int], dst: int, L: int) -> None:
        rt = self.m.rt
        acc = parts[0]
        for k, p in enumerate(parts[1:]):
            out = dst if k == len(parts) - 2 else self.buf.get(f"s{k}", L * 4)
            rt.launch(rt.node(self.k_add, *gen_node.flat_space(L), [([L], "f32")] * 3, 2), [acc, p, out])
            acc = out

    def forward_dev(self, xa: int) -> int:
        N = self.m.g["N"]
        out = self.buf.get("out", N * int(self.eoff_out[-1]) * 4)
        biased = {bo for bo, _, _ in self.bias}
        tgt = {}  # where the GEMMs of output block bo write: a temporary when a bias add follows (out of place)
        for bo in range(len(self.out_l)):
            dst = out + N * int(self.eoff_out[bo]) * 4
            tgt[bo] = self.buf.get(f"pb{bo}", N * (2 * self.out_l[bo] + 1) * self.Co[bo] * 4) if bo in biased else dst
        for bo in range(len(self.out_l)):  # output blocks no path feeds are zero (e.g. 2e, 3o from 0e+1o inputs)
            if bo not in self.by_out:
                Lz = N * (2 * self.out_l[bo] + 1) * self.Co[bo]
                self.m.rt.launch(self.m.rt.node(self.k_zero, *gen_node.flat_space(Lz), [([Lz], "f32")], 0), [tgt[bo]])
        for bo, js in self.by_out.items():
            l, Co = self.out_l[bo], self.Co[bo]
            M = N * (2 * l + 1)
            dst = tgt[bo]
            parts = []
            for t, j in enumerate(js):
                bi, _, W = self.paths[j]
                ta = dst if len(js) == 1 else self.buf.get(f"t{t}", M * Co * 4)
                self._gemm(xa + N * int(self.eoff_in[bi]) * 4, W, ta, l, self.Ci[bi], Co, False)
                parts.append(ta)
            if len(js) > 1:
                self._sum(parts, dst, M * Co)
        for bo, ba, kb in self.bias:
            R, Co = N * (2 * self.out_l[bo] + 1), self.Co[bo]
            sp, sc = gen_node.row_space(R)
            self.m.rt.launch(self.m.rt.node(kb, sp, sc, [([Co, R], "f32"), ([Co], "f32"), ([Co, R], "f32")], 2),
                             [tgt[bo], ba, out + N * int(self.eoff_out[bo]) * 4])
        return out

    def backward_dev(self, ga: int) -> int:
        rt, N = self.m.rt, self.m.g["N"]
        L = N * int(self.eoff_in[-1])
        dx = self.buf.get("dx", L * 4)
        if self.unfed:
            rt.launch(rt.node(self.k_zero, *gen_node.flat_space(L), [([L], "f32")], 0), [dx])
        for bi, js in self.by_in.items():
            l, Ci = self.in_l[bi], self.Ci[bi]
            M = N * (2 * l + 1)
            dst = dx + N * int(self.eoff_in[bi]) * 4
            parts = []
            for t, j in enumerate(js):
                _, bo, W = self.paths[j]
                ta = dst if len(js) == 1 else self.buf.get(f"b{t}", M * Ci * 4)
                self._gemm(ga + N * int(self.eoff_out[bo]) * 4, W, ta, l, self.Co[bo], Ci, True)
                parts.append(ta)
            if len(js) > 1:
                self._sum(parts, dst, M * Ci)
        return dx


class GaudiFused:
    """conv -> linear -> symmetric contraction, launched back to back."""

    def __init__(self, conv: "GaudiConv", lin: GaudiLinear, sym: "GaudiSymcon"):
        self.conv, self.lin, self.sym = conv, lin, sym
        self.m = conv.m

    def forward_dev(self, Ha: int) -> int:
        return self.sym.forward_dev(self.lin.forward_dev(self.conv.forward_dev(Ha)))

    def backward_dev(self, Ga: int, need_dH: bool):
        return self.conv.backward_dev(self.lin.backward_dev(self.sym.backward_dev(Ga)), need_dH)


_SPECIES_OPS = {"embed", "linear", "elem_linear", "add", "act"}
# events on stream 1: edge vectors, the forward's graph arrays, late uploads, senders
_EV_VEC, _EV_FWD, _EV_LATE, _EV_SND = 0, 1, 2, 3


def _irreps(op):
    a = op.attrs
    return [(mul, l) for mul, l, _ in a["irreps_out"]]


def zbl_edges(a: dict, r: np.ndarray, el_s: np.ndarray, el_r: np.ndarray):
    """ZBL pair repulsion per directed edge (half the pair energy, as the program's zbl op) and its derivative
    dv/dr, float64; ``el_s``/``el_r`` are the model elements of sender and receiver."""
    Z, radii, c = np.asarray(a["Z"], np.float64), np.asarray(a["radii"], np.float64), a["c"]
    Zu, Zv = Z[el_s], Z[el_r]
    aa = a["a_prefactor"] * 0.529 / (Zu ** a["a_exp"] + Zv ** a["a_exp"])
    phi, dphi = np.zeros_like(r), np.zeros_like(r)
    for ci, k in zip(c, (3.2, 0.9423, 0.4028, 0.2016)):
        t = ci * np.exp(-k * r / aa)
        phi += t
        dphi -= k / aa * t
    v0 = 14.3996 * Zu * Zv / r
    rm = radii[el_s] + radii[el_r]
    p = a["p"]
    u = r / rm
    inside = r < rm
    env = (1.0 - (p + 1.0) * (p + 2.0) / 2.0 * u**p + p * (p + 2.0) * u ** (p + 1) - p * (p + 1.0) / 2.0 * u ** (p + 2))
    denv = (-(p + 1.0) * (p + 2.0) / 2.0 * p * u ** (p - 1) + p * (p + 2.0) * (p + 1) * u**p
            - p * (p + 1.0) / 2.0 * (p + 2) * u ** (p + 1)) / rm
    env, denv = np.where(inside, env, 0.0), np.where(inside, denv, 0.0)
    v = 0.5 * v0 * phi * env
    dv = 0.5 * (-v0 / r * phi * env + v0 * dphi * env + v0 * phi * denv)
    return v, dv


# op kinds GaudiModel runs (on the card, or on the host once per element set for element-only values)
SUPPORTED_OPS = {"embed", "linear", "elem_linear", "add", "act", "radial", "conv", "symcon", "energy", "zbl",
                 "edge_sum", "node_div", "gate", "node_input"}
SUPPORTED_ACTS = {"silu", "sigmoid", "tanh", "identity", "none", None}


def _up64(c: int) -> int:
    return -(-c // 64) * 64


def pad_channels(program: Program) -> Program:
    """``program`` with the channel blocks of every conv and symmetric contraction zero-padded to a multiple of 64
    (the kernels work on 64-lane blocks; #158), or ``program`` itself when nothing needs padding or a padded value
    reaches an op this does not know how to pad (check_program then reports the channel count).

    Exact: padded channels are zero wherever they are read. The padded values are the inputs and outputs of convs,
    symcons, element-dependent linears and multi-block linears (GEMMs at row offsets need 128-byte aligned bases),
    closed over the ops that pass channels through (add, act, node_div). Every op that writes a padded value
    gets zero weights for the new channels (embed table columns, linear output columns and bias, symcon weights, the
    radial MLP's last-layer columns for the conv's weights) and every op that reads one gets zero rows (linear and
    elem_linear inputs), so nothing reaches the real channels. Activations of the padded zeros (act(0) may be
    nonzero) only meet zero weights. The radial columns move: conv ``w_off``, edge_sum ``col``, the groups' ``col``
    and ``ncol`` and ``n_out`` are remapped. The input program is not modified."""
    import copy

    ops = program.ops
    irreps = {}  # node value -> its irreps, from the ops that write or read it
    for op in ops:
        if "irreps_out" in op.attrs:
            irreps[op.output] = op.attrs["irreps_out"]
        if "irreps_in" in op.attrs and op.inputs:
            irreps.setdefault(op.inputs[0], op.attrs["irreps_in"])
    P = set()
    for op in ops:
        # the kernels need 64-lane channel blocks; GEMMs that start at an offset into a value (per element rows,
        # blocks after the first) need 128-byte aligned bases, which any width but a multiple of 32 breaks
        if op.op in ("conv", "symcon", "elem_linear", "linear"):
            for v in (op.inputs[0], op.output):
                irr = irreps.get(v, [])
                if any(m % 64 for m, _, _ in irr) and (op.op != "linear" or len(irr) > 1):
                    P.add(v)
    if not P:
        return program
    passthrough = {"add", "act", "node_div"}
    changed = True
    while changed:  # values that must share a layout with a padded one
        changed = False
        for op in ops:
            if op.op in passthrough:
                vals = [op.inputs[0]] + (list(op.inputs) if op.op == "add" else []) + [op.output]
                if any(v in P for v in vals) and not all(v in P for v in vals):
                    P.update(vals)
                    changed = True
            elif op.op in ("conv", "symcon") and (op.inputs[0] in P) != (op.output in P):
                P.update((op.inputs[0], op.output))
                changed = True
    ok_read = {"linear", "elem_linear", "conv", "symcon", "add", "act", "node_div"}
    ok_write = {"embed", "linear", "elem_linear", "conv", "symcon", "add", "act", "node_div", "node_input"}
    for op in ops:
        if (op.output in P and op.op not in ok_write) or (op.op not in ok_read and any(x in P for x in op.inputs)):
            return program
    radial = [op for op in ops if op.op == "radial"]
    if len(radial) != 1 or any(op.op not in ("conv", "edge_sum") for op in ops if radial[0].output in op.inputs):
        return program

    out = Program(meta=copy.deepcopy(program.meta), ops=[], tensors=dict(program.tensors))
    out._counter = program._counter
    T = out.tensors

    def pad_irreps(irr):
        return [[_up64(m), l, p] for m, l, p in irr]

    def put(op2, role, arr):
        name = f"{op2.params[role]}~pad"
        T[name] = np.ascontiguousarray(arr)
        op2.params[role] = name

    def pad_axis(a, axis, widths_old, widths_new):
        """a with its ``axis`` split into blocks of widths_old, each zero-padded to widths_new."""
        a = np.asarray(a)
        parts, at = [], 0
        for wo, wn in zip(widths_old, widths_new):
            blk = np.take(a, range(at, at + wo), axis=axis)
            pw = [(0, 0)] * a.ndim
            pw[axis] = (0, wn - wo)
            parts.append(np.pad(blk, pw))
            at += wo
        return np.concatenate(parts, axis=axis)

    # radial columns: each conv instruction's segment [w_off, w_off + C_in) becomes C_in padded wide
    seg = {}  # old column offset -> (old width, new width)
    for op in ops:
        if op.op == "conv" and op.inputs[2] != radial[0].output:
            if op.inputs[0] in P:
                return program  # weights from another source (attention's edge_mlp)
        elif op.op == "conv":
            pad = op.inputs[0] in P
            for ins in op.attrs["instructions"]:
                c = op.attrs["irreps_in"][ins["in_block"]][0]
                seg[ins["w_off"]] = (c, _up64(c) if pad else c)
    rop = radial[0]
    remap, new_groups, at = {}, [], 0
    for grp in rop.attrs["groups"]:
        col, ncol = grp["col"], grp["ncol"]
        widths_old, widths_new, k = [], [], col
        while k < col + ncol:
            wo, wn = seg.get(k, (1, 1))
            if k + wo > col + ncol:
                return program
            remap[k] = at + sum(widths_new)
            widths_old.append(wo)
            widths_new.append(wn)
            k += wo
        new_groups.append((grp, widths_old, widths_new, at))
        at += sum(widths_new)
    for op in ops:
        op2 = copy.deepcopy(op)
        a = op2.attrs
        if op.op == "radial":
            for gi, ((_, wo, wn, col), g2) in enumerate(zip(new_groups, a["groups"])):
                if wo != wn:
                    last = len(g2["acts"]) - 1
                    ln_last = (g2.get("ln_eps") or [None] * (last + 1))[last]
                    if ln_last is not None or str(g2.get("post") or "none") != "none":
                        return program  # a layer norm or post-map over the columns would see the padding
                    put(op2, f"g{gi}_w{last}", pad_axis(T[op.params[f"g{gi}_w{last}"]], 1, wo, wn))
                    if f"g{gi}_b{last}" in op.params:
                        put(op2, f"g{gi}_b{last}", pad_axis(T[op.params[f"g{gi}_b{last}"]], 0, wo, wn))
                g2["col"], g2["ncol"] = col, sum(wn)
            a["n_out"] = at
        elif op.op == "conv":
            if op.inputs[2] == radial[0].output:
                for ins in a["instructions"]:
                    ins["w_off"] = remap[ins["w_off"]]
            if op.inputs[0] in P:
                a["irreps_in"], a["irreps_out"] = pad_irreps(a["irreps_in"]), pad_irreps(a["irreps_out"])
        elif op.op == "edge_sum":
            a["col"] = remap[a["col"]]
        elif op.op == "symcon" and op.inputs[0] in P:
            a["irreps_in"], a["irreps_out"] = pad_irreps(a["irreps_in"]), pad_irreps(a["irreps_out"])
            for b, _ in enumerate(a["blocks"]):
                if f"w{b}" in op.params:
                    w = np.asarray(T[op.params[f"w{b}"]])
                    put(op2, f"w{b}", np.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, _up64(w.shape[-1]) - w.shape[-1])]))
        elif op.op == "node_input" and op.output in P:  # the host writes the real columns (_node_input_host)
            a["irreps_out"] = pad_irreps(a["irreps_out"])
        elif op.op == "embed" and op.output in P:
            a["irreps_out"] = pad_irreps(a["irreps_out"])
            t = np.asarray(T[op.params["table"]])
            put(op2, "table", np.pad(t, [(0, 0), (0, _up64(t.shape[1]) - t.shape[1])]))
        elif op.op in ("linear", "elem_linear") and (op.inputs[0] in P or op.output in P):
            pin, pout = op.inputs[0] in P, op.output in P
            irr_in, irr_out = a["irreps_in"], a["irreps_out"]
            for k, (bi, bo) in enumerate(a["paths"]):
                w = np.asarray(T[op.params[f"w{k}"]])
                ci, co = irr_in[bi][0], irr_out[bo][0]
                pw = [(0, 0)] * (w.ndim - 2) + [(0, _up64(ci) - ci if pin else 0), (0, _up64(co) - co if pout else 0)]
                put(op2, f"w{k}", np.pad(w, pw))
            if pout:
                for bo in a.get("bias_blocks", []):
                    bvec, co = np.asarray(T[op.params[f"b{bo}"]]), irr_out[bo][0]
                    put(op2, f"b{bo}", np.pad(bvec, [(0, 0)] * (bvec.ndim - 1) + [(0, _up64(co) - co)]))
            if pin:
                a["irreps_in"] = pad_irreps(irr_in)
            if pout:
                a["irreps_out"] = pad_irreps(irr_out)
        out.ops.append(op2)
    return out


CONV_U_BUDGET = 192  # U vectors (256 B each) the conv receiver pass may keep in VLM; 256 (1024 channels x 16) spills


def conv_max_channels(program: Program, idx: int, max_c: int = 512) -> int:
    """Widest channel group conv op ``idx`` can run as on the card: the receiver pass keeps one U vector per term and
    64-channel block in the TPC's VLM (16 terms for l = 0 inputs, 187 for l <= 2 inputs up to lmax 3); 0 if not even
    one block fits."""
    _, u = gen_conv.backward_terms(gen_conv.spec_from_program(program, idx))
    return min(max_c, 64 * (CONV_U_BUDGET // len(u)))


def split_wide_convs(program: Program, max_c: int = 512) -> Program:
    """``program`` with every conv wider than it can run (conv_max_channels) split into channel groups (#189), or
    ``program`` itself when no conv is too wide or one cannot be split.

    A conv is channel-wise, so group g is the same conv on channels [g Cg, (g + 1) Cg): its input comes from a copy of
    the producing linear restricted to those output columns, its radial weights are the matching columns (the radial
    group's last layer is permuted so that each group's columns are contiguous), and each consuming linear becomes
    one linear per group on those input rows, summed by an add (bias in the first group only). Exact up to the
    order of the sums. The producer must be a linear and every consumer a linear or elem_linear; the radial group
    must hold exactly the conv's columns, with no layer norm or post-map on its last layer."""
    import copy

    ops = program.ops
    limit = {}
    for idx, op in enumerate(ops):
        if op.op == "conv" and not any(m % 64 for m, _, _ in op.attrs["irreps_in"]):
            cap = conv_max_channels(program, idx, max_c)
            if max(m for m, _, _ in op.attrs["irreps_in"]) > cap:
                limit[op.output] = cap
    wide = [op for op in ops if op.output in limit]
    if not wide or not all(limit.values()):
        return program
    prod = {op.output: op for op in ops}
    cons: Dict[str, list] = {}
    for op in ops:
        for x in op.inputs:
            cons.setdefault(x, []).append(op)
    radial = [op for op in ops if op.op == "radial"]
    if len(radial) != 1:
        return program
    out = Program(meta=copy.deepcopy(program.meta), ops=[], tensors=dict(program.tensors))
    out._counter = program._counter
    T = out.tensors
    rop = copy.deepcopy(radial[0])
    after, replace = {}, {}  # op output -> new ops placed after it, or replacing it
    for X in wide:
        a = X.attrs
        muls = {m for m, _, _ in a["irreps_in"]} | {m for m, _, _ in a["irreps_out"]}
        C = muls.pop()
        G = next((G for G in range(2, C // 64 + 1) if C % G == 0 and (C // G) % 64 == 0
                  and C // G <= limit[X.output]), None)
        if muls or G is None or X.inputs[2] != rop.output:
            return program
        Cg = C // G
        P = prod.get(X.inputs[0])
        Ls = cons.get(X.output, [])
        if P is None or P.op != "linear" or not Ls or any(L.op not in ("linear", "elem_linear") for L in Ls):
            return program
        ins = a["instructions"]
        cols = sorted(i["w_off"] for i in ins)
        gi = next((k for k, g in enumerate(rop.attrs["groups"]) if g["col"] == cols[0]), None)
        if gi is None:
            return program
        grp = rop.attrs["groups"][gi]
        last = len(grp["acts"]) - 1
        if (grp["ncol"] != len(ins) * C or cols != [cols[0] + k * C for k in range(len(ins))]
                or (grp.get("ln_eps") or [None] * (last + 1))[last] is not None or str(grp.get("post") or "none") != "none"):
            return program
        col0 = grp["col"]
        order = sorted(range(len(ins)), key=lambda k: ins[k]["w_off"])  # instruction slot in the group
        slot = {k: j for j, k in enumerate(order)}
        perm = np.concatenate([np.arange(Cg) + (ins[k]["w_off"] - col0) + g * Cg for g in range(G) for k in order])

        def permute(role):
            name = rop.params[role]
            arr = np.asarray(T[name])
            T[f"{name}~split"] = np.ascontiguousarray(arr[..., perm])
            rop.params[role] = f"{name}~split"

        permute(f"g{gi}_w{last}")
        if f"g{gi}_b{last}" in rop.params:
            permute(f"g{gi}_b{last}")
        new_p, new_x = [], []
        for g in range(G):
            Pg = copy.deepcopy(P)
            Pg.output = f"{P.output}~g{g}"
            Pg.attrs["irreps_out"] = [[Cg, l, par] for _, l, par in P.attrs["irreps_out"]]
            for k in range(len(P.attrs["paths"])):
                w = np.asarray(T[P.params[f"w{k}"]])
                T[f"{P.params[f'w{k}']}~g{g}"] = np.ascontiguousarray(w[..., g * Cg:(g + 1) * Cg])
                Pg.params[f"w{k}"] = f"{P.params[f'w{k}']}~g{g}"
            for bo in P.attrs.get("bias_blocks", []):
                bvec = np.asarray(T[P.params[f"b{bo}"]])
                T[f"{P.params[f'b{bo}']}~g{g}"] = np.ascontiguousarray(bvec[..., g * Cg:(g + 1) * Cg])
                Pg.params[f"b{bo}"] = f"{P.params[f'b{bo}']}~g{g}"
            new_p.append(Pg)
            Xg = copy.deepcopy(X)
            Xg.inputs = [Pg.output] + list(X.inputs[1:])
            Xg.output = f"{X.output}~g{g}"
            Xg.attrs["irreps_in"] = [[Cg, l, par] for _, l, par in a["irreps_in"]]
            Xg.attrs["irreps_out"] = [[Cg, l, par] for _, l, par in a["irreps_out"]]
            for k, i2 in enumerate(Xg.attrs["instructions"]):
                i2["w_off"] = col0 + (g * len(ins) + slot[k]) * Cg
            new_x.append(Xg)
        after.setdefault(P.output, []).extend(new_p)
        replace[X.output] = new_x
        for L in Ls:
            parts = []
            for g in range(G):
                Lg = copy.deepcopy(L)
                Lg.inputs = [f"{X.output}~g{g}"] + list(L.inputs[1:])
                Lg.output = f"{L.output}~g{g}"
                Lg.attrs["irreps_in"] = [[Cg, l, par] for _, l, par in L.attrs["irreps_in"]]
                for k in range(len(L.attrs["paths"])):
                    w = np.asarray(T[L.params[f"w{k}"]])
                    T[f"{L.params[f'w{k}']}~g{g}"] = np.ascontiguousarray(w[..., g * Cg:(g + 1) * Cg, :])
                    Lg.params[f"w{k}"] = f"{L.params[f'w{k}']}~g{g}"
                if g:
                    Lg.attrs.pop("bias_blocks", None)
                    for bo in L.attrs.get("bias_blocks", []):
                        Lg.params.pop(f"b{bo}", None)
                parts.append(Lg)
            replace[L.output] = parts + [Op("add", [q.output for q in parts], L.output)]
    for op in ops:
        if op is radial[0]:
            out.ops.append(rop)
            continue
        out.ops.extend(replace.get(op.output, [op]))
        out.ops.extend(after.get(op.output, []))
    return out


def check_program(program) -> List[str]:
    """Reasons why GaudiModel cannot run ``program`` (an empty list when it can). GaudiModel raises
    NotImplementedError with them before it touches the card; bench/op_inventory.py prints them."""
    if not isinstance(program, Program):
        program = Program.load(program)
    program = split_wide_convs(pad_channels(program))  # padded channels (#158), wide convs split (#189)
    why = []
    for op in program.ops:
        if op.op == "node_input" and op.attrs.get("slot") != "joint_embedding":
            why.append(f"{op.output}: node_input slot {op.attrs.get('slot')}")
    from ..embedding import per_atom_names

    if per_atom_names(program):  # rows come in input order, the card's nodes are sorted by element (#431)
        why.append("per-atom embedding features (" + ", ".join(sorted(per_atom_names(program))) + "); per-system "
                   "features only")
    if len(program.meta.get("program_heads") or ()) > 1:  # a head per structure (#516): CPU engine only
        why.append("several heads in one program (a head per structure); export one head per file")
    if int(program.meta.get("sh_lmax", 0)) > 3:
        why.append(f"harmonics above l = 3 (sh_lmax {program.meta['sh_lmax']})")
    kinds = sorted({op.op for op in program.ops} - SUPPORTED_OPS)
    if kinds:
        why.append("op kinds " + ", ".join(kinds))
    radial = [op for op in program.ops if op.op == "radial"]
    if len(radial) != 1:
        why.append(f"{len(radial)} radial ops (exactly one is supported)")
    for op in radial:
        a = op.attrs
        if a["transform"]["type"] not in ("none", "agnesi", "soft"):
            why.append(f"radial distance transform {a['transform']['type']}")
    species = set()
    for op in program.ops:
        if op.op in _SPECIES_OPS and all(x in species for x in op.inputs):
            species.add(op.output)
    for op in program.ops:
        if op.output in species:
            continue  # evaluated on the host once per element set
        if op.op == "act" and op.attrs.get("fn") not in SUPPORTED_ACTS:
            why.append(f"{op.output}: activation {op.attrs.get('fn')}")
        if op.op == "gate":
            ga = op.attrs
            if not ga["n_scalars"] or ga["n_scalars"] % 64 or any(goff % 64 for _, _, goff in ga["gated"]):
                why.append(f"{op.output}: gate with scalar or gate counts not a multiple of 64")
            for k in ("act_scalars", "act_gates"):
                if ga[k]["fn"] not in SUPPORTED_ACTS:
                    why.append(f"{op.output}: gate activation {ga[k]['fn']}")
        if op.op in ("conv", "symcon"):
            muls = {mul for mul, _, _ in op.attrs["irreps_in"]} | {mul for mul, _, _ in op.attrs["irreps_out"]}
            if len(muls) > 1 and op.op == "symcon":
                why.append(f"{op.output}: symmetric-contraction blocks of several multiplicities {sorted(muls)}")
            if any(m % 64 for m in muls):
                why.append(f"{op.output}: {op.op} channel count {sorted(muls)} is not a multiple of 64")
            if op.op == "conv" and not any(m % 64 for m in muls):
                cap = conv_max_channels(program, program.ops.index(op))
                if max(muls) > cap:  # the receiver pass's per-channel state exceeds the TPC's VLM
                    why.append(f"{op.output}: conv with {max(muls)} channels (at most {cap} for its terms, #189)")
    return list(dict.fromkeys(why))


class GaudiModel:
    """Energy, forces and stress of a TurboMACE program on one Gaudi2 card (see the module docstring).

    Parameters
    ----------
    program : Program or str
        Exported program or ``.tmace`` path, with one radial op and harmonics up to l = 3. Channel counts are
        padded to a multiple of 64. :func:`~turbomace.gaudi.model.check_program` lists what the card cannot run.
    n_int : int
        Spline intervals over [0, r_max] (default 4096).
    radial_path : str
        "R0": radial functions from spline tables inside the conv kernels. "R1": the last hidden
        layer from a spline and R = h3 W on the matrix engine, for every conv whose radial group
        allows it. "auto" (default): R1 for convs with at least 1024 radial columns from
        ``R1_MIN_EDGES`` (2^15) edges, while their R and dE/dR buffers stay within ``r1_budget``
        bytes; R0 otherwise (measured in the Gaudi report linked from docs/guide/gaudi.md, "R1 in the model": R1 pays on the
        wide layer from about 20k edges since its receiver pass is split).
    factorise : bool
        Run convs whose input depends only on the element (MACE's first conv) through the 64-wide
        hidden layer of their radial MLP (gen_conv's Z path) when at most gen_conv.Z_MAX_ELEMENTS
        elements are present and the conv is not on the R1 path (default True).
    plans : bool
        Launch plans for graphs of fewer than PLAN_MAX_EDGES edges (default True): each step's device
        commands are recorded once per graph shape and element set and replayed from C afterwards
        (bitwise the same results; see _step).
    symcon_wf : bool
        Symmetric contractions with the weights folded into the coupling coefficients per element
        (gen_symcon weights-first kernels: one vector MAC per (M, monomial) pair instead of one per
        (M, monomial, k) term; default True). False runs the per-term kernels.
    card : int, optional
        Index of the card among those assigned to the job (``HABANA_VISIBLE_MODULES``, else Slurm's
        ``SLURM_JOB_GPUS`` mapped to module ids; ``device="hpu:N"``). Default: the first. One card per
        process: a second model asking for another card raises.
    """

    # "auto" radial path: R1 on the wide conv from this many edges. With the split receiver pass R1 wins
    # from about 20k edges (MACE-MP-0 medium, 7 November: 256 atoms equal, 500 atoms -6%, 864 -10%).
    R1_MIN_EDGES = 1 << 15
    # launch plans (see _step) below this many edges. 7 November, A/B medians: 108 atoms 3.49 -> 2.60 ms,
    # 864 atoms 7.5 -> 6.5 ms; 2916 atoms (227k edges) +1.5%, 6912 +1%, 10976 +0.3% (bound by the card)
    PLAN_MAX_EDGES = 1 << 17
    # skin lists with fewer listed edges form their geometry on the card (#167): their steps replay launch plans,
    # so the host's per-step edge work was most of the step. Larger lists keep live compaction on the host: every
    # skin edge on the card costs more kernel time than the host work saves (10,976 atoms: 76.7 against 67.3 ms)
    DGEO_MAX_EDGES = 1 << 17
    # the host malloc setting (runtime.tune_host_malloc, #404) is applied at the first step with this many edges: it
    # took 64 x 864 atoms 536 -> 415 ms, but a process of 32-atom molecules ran 0.60 -> 1.26 ms per call under
    # bench.suite with it from the start (gaudi003, job 2085836)
    MALLOC_MIN_EDGES = 1 << 18
    PLAN_CACHE = 8
    FUSE_AFTER = 2  # replays of a plan key before its segments are fused into recipes (fuse_plans)
    FUSE_WAIT_MAX = 64  # replays to wait for the key's prefetched recipes before fusing anyway (#166)

    def __init__(self, program, n_int: int = 4096, chunks: int = 24 * 16, fuse: bool = True,
                 radial_path: str = "auto", r1_budget: int = 48 << 30, factorise: bool = True,
                 symcon_wf: bool = True, plans: bool = True, card: Optional[int] = None, dispersion=None,
                 dispersion_on_card: bool = True):
        self._init_kwargs = dict(n_int=n_int, chunks=chunks, fuse=fuse, radial_path=radial_path, r1_budget=r1_budget,
                                 factorise=factorise, symcon_wf=symcon_wf, plans=plans, card=card,
                                 dispersion=dispersion, dispersion_on_card=dispersion_on_card)
        self._twin = None
        self.symcon_wf = symcon_wf
        self.plans = plans
        self.fuse_plans = True  # plan segments fused into a few recipes once a key is reused (see _step)
        # atom-count buckets (_pad_nodes): "batch" pads batched graphs (compute with a list), True every
        # graph from given edges, False none; single structures and skin lists are never padded
        self.node_buckets = "batch"
        self._node_sel = None
        self._plans: Dict[tuple, tuple] = {}
        self._plan_kept: Dict[tuple, list] = {}  # per plan key: buffers kept alive for it (Runtime.defer_free)
        self._blocks16: Dict[int, np.ndarray] = {}  # R1 block ranges per padded edge count (_upload)
        self._nchunks: Dict[int, np.ndarray] = {}  # node chunks per node count (_upload)
        self._replay_last = None  # (upload tuple, plan key) of the last replayed device-resident step (#168)
        self.resident_md = False  # opt into the device loop for supported MD.run batches (#168)
        self.resident_fast_replay = True  # md_nve/md_nvt replay an unchanged key without the dry pass (A/B switch)
        self.resident_async_rebuild = True  # md_nve/md_nvt/relax_fire prepare the next skin list on a thread (#168)
        self.last_resident_stats: dict = {}  # rebuilds and asynchronous swaps of the last md_nve/md_nvt/relax_fire
        self._fusing: Dict[tuple, tuple] = {}  # per plan key: (thread, result) of a background fusion (_fuse)
        self.fuse_async = True  # fuse plan segments on a background thread (see _fuse)
        self._plan_pf: Dict[tuple, object] = {}  # keys not fused yet -> their recipe prefetch (Runtime.plan_prefetch)
        self._rec_split = None
        self._topo = None  # receiver/sender grouping of the last skin list (see _graph_edges_host)
        self._shift_cache = None  # (versions, input tensors, private Cartesian copy)
        # a call that runs out of device memory releases the workspace kept from earlier calls and is repeated once,
        # if the release freed memory held before the call (#403); not under a halo (the other ranks are mid-exchange)
        self.oom_retry = True
        self._oom_depth = 0
        self.notices: list[str] = []  # fallbacks taken, each emitted once as a TurboMACEWarning (_notice)
        self._halo = None  # domain decomposition (#178): set_halo's rows, buffers and exchange, for one call
        self._halo_rows = None  # (send rows, ghost rows, owned-node seed mask) in the device's node order
        self._n_owned = None  # set_owned_rows: atoms 0..n_owned-1 are owned, the rest ghosts (energy seed)
        self._halo_perm = None  # input order of the device's real nodes for the current domain-decomposed call
        self._prepared = None  # prepare_graph: (species, system, sender, receiver, image shifts, S, version)
        self._polar_call = None  # GaudiPolarModel: host readout and additional gradient seeds (#190)
        self.reuse_topology = True
        self._dgeo_step = False  # the last _upload took the device-geometry path (#167); part of the plan key
        self.live_edges = True  # skin lists: only edges inside r_max reach the card (_graph_edges_host)
        self.program = split_wide_convs(pad_channels(program if isinstance(program, Program) else Program.load(program)))
        why = check_program(self.program)
        if why:
            raise NotImplementedError("the Gaudi backend cannot run this program yet: " + "; ".join(why))
        # host temporaries stay in the heap between calls (#404), from the first step of MALLOC_MIN_EDGES edges
        self.host_malloc_tuned = False
        self.rt = rt = runtime(card)
        self.card = rt.card
        self._z2idx = np.full(119, -1, dtype=np.int32)
        for i, z in enumerate(self.program.meta["atomic_numbers"]):
            self._z2idx[int(z)] = i
        self.r_max = float(self.program.meta["r_max"])
        self.n_chunks = chunks
        self.n_int = n_int
        # element-pair radial functions (Agnesi or Soft transform, pair inputs): one table per ordered pair of the
        # elements present, stacked; each edge's spline row is offset by its pair (_pair_rows). R0 path only.
        self.pair_radial = is_pair_radial(self.program)
        self._pair_key, self._pair_host = None, {}
        if self.pair_radial:
            factorise, radial_path = False, "R0"
        table, self.h = spline_table(self.program, n_int)
        # whether the radial functions and their slope vanish at r_max (the cutoff envelope): edges beyond it then
        # contribute exactly nothing, which keeping every skin edge on the card relies on (#167)
        scale = max(float(np.abs(table[:, 0]).max()), 1e-300)
        self._radial_zero_at_cut = bool(np.abs(table[-1].sum(0)).max() <= 1e-7 * scale and np.abs(
            table[-1, 1] + 2 * table[-1, 2] + 3 * table[-1, 3]).max() <= 1e-7 * scale)
        self._dens_tab = {o.attrs["col"]: table[:, :, o.attrs["col"]].copy()
                          for o in self.program.ops if o.op == "edge_sum"}
        # sampled rows of the stored (float32) table, for spline_error
        self._spline_rows, self._spline_err = table[1::64].astype(np.float32), None
        ops = [op for op in self.program.ops if op.op != "radial"]
        # values that depend only on the element: evaluated per element on the host
        self.species_vals, self.species_ops = set(), []
        for op in ops:
            if op.op in _SPECIES_OPS and all(x in self.species_vals for x in op.inputs):
                self.species_vals.add(op.output)
                self.species_ops.append(op)
        meta = {}  # value -> (C of the first block, [l per block])
        bmeta = {}  # value -> [(C, l) per block]: blocks may differ in multiplicity (gate inputs: 2048x0e+512x1o...)
        for op in ops:
            if op.op in ("add", "act", "node_div"):
                bmeta[op.output] = bmeta[op.inputs[0]]
            elif op.op == "gate":
                a, src = op.attrs, bmeta[op.inputs[0]]
                bmeta[op.output] = ([(a["n_scalars"], 0)] if a["n_scalars"] else []) + [src[bi] for bi, _, _ in a["gated"]]
            elif op.op not in ("energy", "zbl", "edge_sum"):
                bmeta[op.output] = [(mul, l) for mul, l in _irreps(op)]
            if op.output in bmeta:
                meta[op.output] = (bmeta[op.output][0][0], [l for _, l in bmeta[op.output]])
        self.meta, self.bmeta = meta, bmeta
        used = {}
        for o in ops:
            for x in o.inputs:
                used[x] = used.get(x, 0) + 1
        self.steps = []
        self.host_ops: Dict[str, object] = {}  # outputs computed on the host (ZBL), see _host_terms
        self.edge_sums: Dict[str, object] = {}  # density sums (edge_sum) evaluated on the host for node_div
        self._nd: Dict[str, tuple] = {}  # per node_div of the current call: host data for its rho gradient
        self._plan_nd: Dict[tuple, dict] = {}  # per plan key: the recording call's _nd (restored on replay)
        self.node_inputs: Dict[str, object] = {}  # node_input ops (joint embedding), fed by set_features
        self._hx_cache = None  # (key, joint embedding rows) of the last call's features
        self._rc_cache: Dict[tuple, tuple] = {}
        self._pair_col_tab: Dict[tuple, np.ndarray] = {}  # stacked per-pair spline rows of one radial column
        self._feats, self._feat_sys = None, None  # this call's model features and system index per sorted node
        self.convs: Dict[str, GaudiConv] = {}
        dev = [op for op in ops if op.output not in self.species_vals]
        i = 0
        while i < len(dev):
            op = dev[i]
            idx = self.program.ops.index(op)
            if op.op == "conv":
                spec = gen_conv.spec_from_program(self.program, idx)
                conv = GaudiConv(self, idx, table[:, :, spec.col0: spec.col0 + spec.n_cols],
                                 sender_grad=op.inputs[0] not in self.species_vals)
                if factorise and not conv.sender_grad:
                    conv.has_z = conv.enable_z(self.program, op.inputs[0])
                self.convs[op.output] = conv
                nxt = dev[i + 1: i + 3]
                if (fuse and len(nxt) == 2 and nxt[0].op == "linear" and nxt[1].op == "symcon"
                        and nxt[0].inputs == [op.output] and nxt[1].inputs == [nxt[0].output]
                        and used.get(op.output) == 1 and used.get(nxt[0].output) == 1):
                    lin = GaudiLinear(self, nxt[0], conv.spec.out_l)
                    sym = GaudiSymcon(self, self.program.ops.index(nxt[1]))
                    self.steps.append(("fused", nxt[1], GaudiFused(conv, lin, sym), op.inputs[0]))
                    i += 3
                    continue
                self.steps.append(("conv", op, conv, op.inputs[0]))
            elif op.op == "symcon":
                self.steps.append(("symcon", op, GaudiSymcon(self, idx), op.inputs[0]))
            elif op.op in ("linear", "elem_linear"):
                self.steps.append(("linear", op, GaudiLinear(self, op, meta[op.inputs[0]][1]), op.inputs[0]))
            elif op.op == "add":
                self.steps.append(("add", op, rt.kernel(gen_node.generate_add(len(op.inputs))), None))
            elif op.op == "act":
                self.steps.append(("act", op, rt.kernel(gen_node.generate_act(op.attrs["fn"], op.attrs["cst"])), None))
            elif op.op == "energy":
                self.steps.append(("energy", op, None, None))
            elif op.op == "zbl":  # evaluated on the host in float64 (_host_terms), added after the device step
                self.host_ops[op.output] = op
            elif op.op == "edge_sum":  # density: per-node sums of a radial column, on the host (_density)
                self.edge_sums[op.output] = op
            elif op.op == "node_div":
                self.steps.append(("node_div", op, None, op.inputs[0]))
            elif op.op == "node_input":  # per-node features from the host (joint embedding, _node_input_host)
                self.node_inputs[op.output] = op
                self.steps.append(("node_input", op, None, None))
            elif op.op == "gate":
                a, src = op.attrs, bmeta[op.inputs[0]]
                gated = [(src[bi][0], 2 * src[bi][1] + 1, goff) for bi, _, goff in a["gated"]]
                kf = rt.kernel(gen_node.generate_gate(a["n_scalars"], gated, a["act_scalars"], a["act_gates"]))
                kb = rt.kernel(gen_node.generate_gate_backward(a["n_scalars"], gated))
                self.steps.append(("gate", op, (kf, kb, gated), op.inputs[0]))
            else:
                raise NotImplementedError(f"op {op.op} is not supported by the Gaudi backend yet")
            i += 1
        self.k_mul = rt.kernel(gen_node.generate_mul())
        self.k_add2 = rt.kernel(gen_node.generate_add(2))
        self.buf = Buffers(rt)
        self._pin: Dict[str, np.ndarray] = {}
        self._pin_gen = 0  # new pinned arrays (recorded copies hold their host addresses; see _alloc_gen)
        self._gen_bufs = None
        self.conv_list = list(self.convs.values())
        lmax = int(self.program.meta["sh_lmax"])
        if lmax > 3:
            raise NotImplementedError("harmonics above l = 3 are not supported by the Gaudi backend")
        self.k_geo = rt.kernel(gen_geom.generate_geometry(lmax)[0])
        # skin lists: edge geometry formed on the card from the atoms' displacements (#167, _upload_dgeo); not with
        # host terms that read this call's edge vectors (ZBL, density sums), element-pair radial rows, or radial
        # functions that do not vanish at r_max (every skin edge stays in the graph)
        self._dg_resident = False  # md_device.nve: the displacements are on the card, not uploaded (#168)
        self.device_geometry = (os.environ.get("TM_GAUDI_DGEO", "1") != "0" and not self.host_ops
                                and not self.edge_sums and not self.pair_radial and self._radial_zero_at_cut)
        self._k_dg = None
        if radial_path not in ("auto", "R0", "R1"):
            raise ValueError("radial_path must be 'auto', 'R0' or 'R1'")
        self.radial_path, self.r1_budget, self.lmax = radial_path, int(r1_budget), lmax
        if radial_path != "R0":
            for c in self.conv_list:
                if radial_path == "R1" or c.spec.n_cols >= 1024:
                    c.has_r1 = c.enable_r1(self.program)
        self.k_force = rt.kernel(gen_geom.generate_forces()[0])
        self.bpat = self.buf.put("bpat", gen_conv.broadcast_patterns())  # lane broadcasts (gen_conv.y_broadcast)
        self._z_any = any(c.has_z for c in self.conv_list)
        self.g: Optional[dict] = None
        self.device, self.radial, self.precision = "hpu", "spline", "fp32"
        # D3/D4 dispersion (turbomace.Dispersion): evaluated on the host in float64 by the native host contexts
        # and added to the card's results (#191)
        self.dispersion, self._dispersion_state, self._d3_card = dispersion, None, None
        if dispersion is not None:
            from .. import _core
            from ..dispersion import Dispersion, _DispersionState

            if not isinstance(dispersion, Dispersion):
                raise TypeError("dispersion must be a turbomace.Dispersion configuration or None")
            if not getattr(_core, "has_host_dispersion", False):
                raise RuntimeError("turbomace was built without dispersion support (TURBOMACE_DISPERSION=OFF)")
            self._dispersion_state = _DispersionState(dispersion, np.asarray(self.program.meta["atomic_numbers"]),
                                                      "cpu")
            # D3(BJ) without the three-body term runs on the card (gaudi/d3.py); D4 and ATM stay on the host.
            # TM_GAUDI_D3=host keeps the host path (A/B).
            if dispersion_on_card and gaudi_d3.supported(dispersion) is None \
                    and os.environ.get("TM_GAUDI_D3", "") != "host":
                self._d3_card = gaudi_d3.GaudiD3(self.rt, self.buf, dispersion,
                                                 np.asarray(self.program.meta["atomic_numbers"]))
        self._sv_cache: Dict[tuple, Dict[str, np.ndarray]] = {}
        self._eyes: Dict[int, int] = {}
        self._mme: List[tuple] = []
        self._kcache: Dict[tuple, int] = {}  # generated kernels by parameters (skips regeneration)
        self._sel: Dict[tuple, Tuple[int, tuple, int]] = {}
        self._sv_ex, self._sv_dev_key, self._sv_dev = None, None, {}
        self.spline_tol = None

    def species_of(self, numbers) -> np.ndarray:
        """Model element index of each atomic number."""
        sp = self._z2idx[np.asarray(numbers)]
        if (sp < 0).any():
            raise ValueError(f"elements {sorted(set(np.asarray(numbers)[sp < 0].tolist()))} are not in this model")
        return sp.astype(np.int32)

    def _pinned(self, name: str, n: int, dtype) -> np.ndarray:
        """A reusable pinned host array of at least n elements (grown by 25% steps)."""
        arr = self._pin.get(name)
        if arr is None or arr.size < n:
            arr = self.rt.pinned((max(int(n * 1.25), 1024),), dtype)
            self._pin[name] = arr
            self._pin_gen += 1
        return arr[:n]

    @staticmethod
    def edge_bucket(E: int) -> int:
        """Padded edge count: E rounded up to a multiple of max(1024, 2^(floor(log2 E) - 5)), at most
        about 3% more. Recipes are compiled per tensor shape, so an exact count would recompile about
        a dozen of them whenever the edge count changes (every MD step: +13 ms at 864 atoms)."""
        if E <= 0:  # a graph without edges (isolated atoms) still gets one bucket of pad edges, so it takes the
            return 1024  # normal path: no CSR range reaches the pads, so the convs see no messages
        q = max(1024, 1 << max(0, int(np.log2(E)) - 5))
        return -(-E // q) * q

    @staticmethod
    def node_bucket(n: int) -> int:
        """Padded atom count of one element: n rounded up to a multiple of max(4, 2^(floor(log2 n) -
        NODE_BUCKET_SHIFT)), at most 25% more with the default shift 2 (see :meth:`_pad_nodes`; 6 random
        mixed batches of 230-490 atoms compiled 54 recipes with shift 2, 181 with 3, 318-358 unpadded)."""
        if n <= 0:
            return 0
        q = max(4, 1 << max(0, int(np.log2(n)) - NODE_BUCKET_SHIFT))
        return -(-n // q) * q

    def _pad_nodes(self, out: dict, N: int, E: int, species: np.ndarray):
        """Pad every element's block of the (element-sorted) graph to :meth:`node_bucket` atoms with
        isolated nodes (no edges), so that recipes and launch plans are reused by graphs whose atom counts
        fall in the same buckets (each new size otherwise compiles about 60 recipes, 70-170 ms). Rewrites
        the receiver CSR, the senders and, if present, the sender CSR in ``out``; returns (padded
        species, N_b) and sets ``_node_sel`` (padded index of every real node) for :meth:`_finish`."""
        els, starts = _sorted_unique(species, return_index=True)
        counts = np.diff(np.append(starts, len(species)))
        padded = np.array([self.node_bucket(int(c)) for c in counts])
        Nb = int(padded.sum())
        if Nb == N:
            self._node_sel = None
            return species, N
        shift = np.concatenate([[0], np.cumsum(padded - counts)[:-1]])  # pads before each block
        sel = np.arange(N) + np.repeat(shift, counts)
        species_b = np.repeat(els, padded).astype(species.dtype)
        snd = out["snd"]
        if E:
            snd[:E] = sel[snd[:E]]
        for name in ("rptr", "sptr"):
            old = np.array(out[name][: N + 1])
            new = self._pinned(name, Nb + 1, np.int32)
            # real nodes keep their ranges; pads sit at the end of their element's block with empty ranges
            nxt = np.empty(Nb + 1, np.int32)
            nxt[sel] = old[:N]
            block_end = old[np.concatenate([starts[1:], [N]])]
            for b, (s0, n_real, n_pad) in enumerate(zip(np.cumsum(padded) - padded, counts, padded)):
                nxt[s0 + n_real: s0 + n_pad] = block_end[b]
            nxt[Nb] = old[N]
            new[:] = nxt
            out[name] = new
        self._node_sel = sel
        self._local_elements(species_b)
        return species_b, Nb

    def _out_arrays(self, N: int, E: int, order: bool = False) -> dict:
        """Pinned graph arrays for E edges padded to Eb = edge_bucket(E); pad edges are filled by
        :meth:`_pad_edges`."""
        Eb = self.edge_bucket(E)
        out = {"vec": self._pinned("vec", 3 * Eb, np.float32).reshape(3, Eb),
               "erow": self._pinned("erow", Eb, np.int32), "et": self._pinned("et", Eb, np.float32),
               "snd": self._pinned("snd", Eb, np.int32), "sedge": self._pinned("sedge", Eb, np.int32),
               "rptr": self._pinned("rptr", N + 1, np.int32), "sptr": self._pinned("sptr", N + 1, np.int32)}
        if self._z_any:
            out["esp"] = self._pinned("esp", Eb, np.int32)
        if order:
            out["order"] = np.empty(E, np.int32)
        return out

    def _pad_edges(self, out: dict, E: int) -> None:
        """Pad edges E..Eb-1: beyond r_max (vector (2 r_max, 0, 0), last spline knot, t = 1), sender 0.
        No CSR range reaches them, so they never enter a conv, segment sum or force sum; the
        elementwise geometry kernels process them harmlessly."""
        Eb = out["vec"].shape[1]
        if Eb > E:
            out["vec"][:, E:] = 0.0
            out["vec"][0, E:] = 2.0 * self.r_max
            out["erow"][E:] = self.n_int - 1
            out["et"][E:] = 1.0
            out["snd"][E:] = 0
            out["sedge"][E:] = 0
            if "esp" in out:
                out["esp"][E:] = 0

    def _graph(self, atoms):
        """Neighbour list and device graph of one structure, with the atoms sorted by element.
        Returns (perm, species): the sorted order of the input atoms and their model elements."""
        perm, species, up = self._graph_host(atoms)
        self._upload(*up)
        return perm, species

    def _graph_host(self, atoms):
        """Host part of :meth:`_graph`: (perm, species, arguments of :meth:`_upload`)."""
        self._node_sel = None
        sp_in = self.species_of(atoms.numbers)
        perm = np.argsort(sp_in, kind="stable")
        species = sp_in[perm]
        pos = np.ascontiguousarray(np.asarray(atoms.positions, np.float64)[perm])
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        # threaded cell list in the runtime (same edges as the native list), grouped by receiver
        E = self.rt.neighbors(pos, cell, atoms.pbc, self.r_max)
        N = len(pos)
        lsp = self._local_elements(species)
        out = self._out_arrays(N, E)
        if E:  # receiver arrays now; the sender grouping runs while the card does the forward pass
            self.rt.graph_prep_last(pos, cell, self.h, self.n_int, out, sender=False,
                                    elem=lsp if self._z_any else None)
        else:
            out["rptr"][:] = 0
            out["sptr"][:] = 0
        self._pad_edges(out, E)
        return perm, species, (out, N, E, species, E > 0)

    def _graph_edges(self, positions, species_in, sender, receiver, shifts):
        """Device graph from given edges (vector pos[receiver] - pos[sender] + shift, e.g. a skin
        list or a batch); the atoms are sorted by element. Returns (perm, species)."""
        perm, species, up = self._graph_edges_host(positions, species_in, sender, receiver, shifts)
        self._upload(*up)
        return perm, species

    def _graph_edges_host(self, positions, species_in, sender, receiver, shifts, version: int = -1,
                          pad_nodes: bool = False):
        """Host part of :meth:`_graph_edges`: (perm, species, arguments of :meth:`_upload`).

        A graph with a ``version`` >= 0 (a Verlet-skin list, which keeps its version between rebuilds)
        is grouped once per version and the grouping stored (``_topo``); later calls recompute only the
        geometry in the stored order. With ``live_edges`` each call keeps only the edges inside r_max
        (tmg_graph_live: the skin's outer edges contribute nothing but cost kernel time), with the
        receiver and sender groupings filtered from the stored ones; otherwise every listed edge is
        kept and only vectors and spline locations are recomputed (tmg_graph_vec)."""
        sp_in = np.asarray(species_in, np.int32)
        topo = self._topo
        self._node_sel = None
        N, E = len(sp_in), len(np.asarray(sender))
        if not self._topo_matches(topo, sp_in, E, version):
            topo = self._topo = None
            if E and version >= 0 and self.reuse_topology:
                topo = self._topo = self.group_skin_list(positions, sp_in, sender, receiver, shifts, version)
            else:
                perm = np.argsort(sp_in, kind="stable")
                inv = np.empty_like(perm)
                inv[perm] = np.arange(len(perm))
                species = sp_in[perm]
                pos = np.ascontiguousarray(np.asarray(positions, np.float64)[perm])
                lsp = self._local_elements(species)
        if topo is not None:
            perm, species = topo["perm"], topo["species"]
            pos = np.ascontiguousarray(np.asarray(positions, np.float64)[perm])
            self._local_elements(species)
            if topo.get("shift_src") is not shifts:  # shifts in stored order (sequential reads)
                topo["sh"] = take_rows(np.asarray(shifts, np.float64).reshape(-1, 3), topo["order"])
                topo["shift_src"] = shifts
                topo.pop("dg", None)  # new image shifts (a changed cell): the card's reference vectors too
            if self.device_geometry and E < self.DGEO_MAX_EDGES:
                return perm, species, (self._dgeo_host(topo, pos, N), N, E, species, False)
            if self.live_edges:
                rptr = self._pinned("rptr", N + 1, np.int32)
                E = self.rt.graph_live(1, topo, pos, topo["sh"], self.h, self.n_int, self.r_max, {"rptr": rptr})
                out = self._out_arrays(N, E)
                self.rt.graph_live(2, topo, pos, topo["sh"], self.h, self.n_int, self.r_max, out)
            else:
                out = self._out_arrays(N, E)
                out["rptr"][:] = topo["rptr_f"]
                out["snd"][:E] = topo["snd"][topo["order"]]
                out["sedge"][:E] = topo["sedge_f"]
                out["sptr"][:] = topo["sptr_f"]
                if "esp" in out:
                    out["esp"][:E] = topo["elem"][out["snd"][:E]]
                self.rt.graph_vec(pos, topo["rs"], topo["ss"], topo["sh"], None, self.h, self.n_int, out)
            self._pad_edges(out, E)
            return perm, species, (out, N, E, species, False)
        out = self._out_arrays(N, E, order=True)
        if E:
            self.rt.graph_prep_edges(pos, take_rows(inv, receiver), take_rows(inv, sender), shifts,
                                     self.h, self.n_int, out, elem=lsp if self._z_any else None)
        else:
            out["rptr"][:] = 0
            out["sptr"][:] = 0
        self._pad_edges(out, E)
        if pad_nodes and E:
            species, N = self._pad_nodes(out, N, E, species)
        return perm, species, (out, N, E, species, False)

    def _topo_matches(self, topo, sp_in: np.ndarray, E: int, version: int) -> bool:
        """Whether the stored grouping ``topo`` serves a skin list of ``version`` with E edges and atoms ``sp_in``."""
        return bool(self.reuse_topology and topo is not None and version >= 0 and topo["version"] == version
                    and topo["N"] == len(sp_in) and topo["E"] == E and np.array_equal(topo["species_in"], sp_in))

    def group_skin_list(self, positions, species_in, sender, receiver, shifts, version: int) -> dict:
        """The receiver/sender grouping of a skin list (``_topo``; see :meth:`_graph_edges_host`) and its image
        shifts in the stored order. Writes no model state, so the asynchronous rebuild of the device-resident loops
        (md_device, #168) runs it on a thread while steps on the current list go on; the caller installs the result
        as ``_topo``."""
        sp_in = np.asarray(species_in, np.int32)
        N, E = len(sp_in), len(np.asarray(sender))
        perm = np.argsort(sp_in, kind="stable")
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm))
        species = sp_in[perm]
        pos = np.ascontiguousarray(np.asarray(positions, np.float64)[perm])
        lsp = np.searchsorted(_sorted_unique(species), species).astype(np.int32)  # as _local_elements
        # grouped into private arrays (the pinned ones are filled per call from the stored grouping)
        full = {"vec": np.empty((3, E), np.float32), "erow": np.empty(E, np.int32), "et": np.empty(E, np.float32),
                "snd": np.empty(E, np.int32), "sedge": np.empty(E, np.int32), "rptr": np.empty(N + 1, np.int32),
                "sptr": np.empty(N + 1, np.int32), "order": np.empty(E, np.int32)}
        rcv, snd = take_rows(inv, receiver), take_rows(inv, sender)
        self.rt.graph_prep_edges(pos, rcv, snd, shifts, self.h, self.n_int, full)
        topo = {"version": version, "N": N, "E": E, "species_in": sp_in.copy(), "perm": perm, "species": species,
                "rcv": np.ascontiguousarray(rcv, np.int32), "snd": np.ascontiguousarray(snd, np.int32),
                "order": full["order"], "rptr_f": full["rptr"], "sedge_f": full["sedge"], "sptr_f": full["sptr"],
                "elem": lsp, "live": np.empty(E, np.int32)}
        topo["rs"] = take_rows(topo["rcv"], topo["order"])  # stored order
        topo["ss"] = take_rows(topo["snd"], topo["order"])
        topo["sh"] = take_rows(np.asarray(shifts, np.float64).reshape(-1, 3), topo["order"])
        topo["shift_src"] = shifts
        return topo

    def _upload(self, out: dict, N: int, E: int, species: np.ndarray, defer_sender: bool = False) -> None:
        """Upload the graph arrays and launch the geometry kernels (harmonics ``dY``, duplicated edge
        vectors for the virial ``dV6``). Large arrays go up asynchronously from pinned memory. With
        ``defer_sender`` the sender grouping is computed by :meth:`_sender_arrays`, called once the
        forward pass is queued."""
        # which geometry path this step takes is part of the plan key: the two paths can have the same sizes, and a
        # device-geometry step replaying a host-geometry plan re-uploaded that plan's stale edge vectors (#167)
        self._dgeo_step = bool(out.get("_dgeo"))
        if self._dgeo_step:
            return self._upload_dgeo(out, N, E, species)
        rptr = out["rptr"]
        self._hg = (out, N, E)  # host graph arrays of this call (density and host terms)
        self._rc_cache = {}  # radial columns of this call (_radial_col)
        if self.pair_radial:
            self._pair_rows(out, N, E)
        chunks = balanced_chunks(rptr, self.n_chunks)
        self._host_chunks, self._host_rptr = chunks, rptr
        nchunks = self._nchunks.get(N)
        if nchunks is None:  # depends on the node count only
            nchunks = self._nchunks[N] = balanced_chunks(np.arange(N + 1, dtype=np.int32), self.n_chunks)
        b, rt = self.buf, self.rt
        E_real, E = E, out["vec"].shape[1]  # tensors see the padded count (see edge_bucket)
        self.g = {"N": N, "E": E, "E_real": E_real, "nch": len(chunks) - 1, "nnch": len(nchunks) - 1}
        if self.edge_sums:
            self._node_div_host(out, N, E_real)  # needs self.g (row layout)
        if self.node_inputs:
            self._node_input_host(N)
        # small uploads from pinned copies (queued on stream 0, so a step can be recorded), then the large ones
        self.dNchunks = self._put_async("nchunks", nchunks)
        self.dSpc = self._put_async("spc", species.astype(np.int32))
        self._pending = None
        if E == 0:
            self.g["snch"] = 0
            return
        self.dChunks = self._put_async("chunks", chunks)

        s1 = E >= 1 << 20  # large graphs: uploads on stream 1, overlapping compute; small ones: stream 0
        self._s1 = s1

        def up(name, arr):
            a = b.get(name, arr.nbytes)
            rt.h2d_on(arr, a, 1 if s1 else 0)
            return a

        self._up = up
        self.dVec = up("vec", out["vec"])
        if s1:
            rt.record(_EV_VEC, 1)
        self.dRptr = up("rptr", rptr)
        self.dErow = up("erow", out["erow"])
        self.dEt = up("et", out["et"])
        if "esp" in out:
            self.dEsp = up("esp", out["esp"])
        if s1:
            rt.record(_EV_FWD, 1)
        # senders after the forward's first arrays: the first conv on the Z path and the R1 hidden layer do
        # not read them, so its first kernels need not wait for these 4 bytes per edge (see wait_snd)
        self.dSnd = up("snd", out["snd"])
        self._snd_event = s1
        if s1:
            rt.record(_EV_SND, 1)
        self._late = False  # whether stream 0 must still wait for the late uploads (_EV_LATE)
        self._pending = out
        self._strided_pending = 0
        if not defer_sender:
            self._sender_arrays(sorted_=True)
        # R1 path: edges padded to a multiple of 1024 (16-edge blocks, nb a multiple of 64) and the block
        # ranges per member
        E16 = -(-E // 1024) * 1024
        nblk16 = E16 // 16
        blocks = self._blocks16.get(nblk16)
        if blocks is None:  # depends on the padded edge count only
            blocks = self._blocks16[nblk16] = np.unique(np.linspace(0, nblk16, self.n_chunks + 1).astype(np.int32))
        self.g.update(E16=E16, nblk=len(blocks) - 1)
        self._choose_radial()
        if any(c.r1 for c in self.conv_list):
            if E16 > E:
                for name in ("erow", "et"):
                    self._pin[name][E:E16] = 0
                self.dErow = up("erow", self._pin["erow"][:E16])
                self.dEt = up("et", self._pin["et"][:E16])
            self._strided_pending = E16  # the strided backward's order: _late_arrays, during the forward
        bl = self._pinned("blocks16", len(blocks), np.int32)
        bl[:] = blocks
        self.dBlocks = up("blocks16", bl)
        G = -(-E // 64)
        per = max(1, -(-G // (24 * 16)))
        self._eg = ([-(-G // per)], [G, per])
        Ys, v6s = b.get("Ys", 16 * E * 4), b.get("v6s", 6 * E * 4)
        self.dY, self.dV6 = b.get("Y", 16 * E * 4), b.get("v6", 6 * E * 4)
        if self._s1:
            rt.wait(0, _EV_VEC)
        rt.launch(rt.node(self.k_geo, *self._eg, [([E, 3], "f32"), ([E, 16], "f32"), ([E, 6], "f32")], 1),
                  [self.dVec, Ys, v6s])
        self._to_rows(Ys, self.dY, E, 16)
        self._to_rows(v6s, self.dV6, E, 6)
        if self._s1:
            rt.wait(0, _EV_FWD)  # the forward needs the receiver arrays and spline intervals

    def _dgeo_host(self, topo: dict, pos: np.ndarray, N: int) -> dict:
        """Host part of the device geometry of a skin list (#167): every listed edge stays in the graph (edges
        beyond r_max meet zero radial values; no live compaction), and this call needs only the atoms'
        displacements since the reference positions, written to a pinned [N, 4] array. The reference (positions
        x0 and the float32 edge vectors at x0, stored order) is set when the topology or its shifts change."""
        dg = topo.get("dg")
        if dg is None:
            E = topo["E"]
            Eb = self.edge_bucket(E)
            # reference vectors in float64, stored as float32 (lanes 0..2) plus its rounding error (lanes 8..10)
            v0 = np.zeros((Eb, 16), np.float32)
            vec = pos[topo["rs"]] - pos[topo["ss"]] + topo["sh"]
            v0[:E, :3] = vec
            v0[:E, 8:11] = vec - v0[:E, :3]
            v0[E:, 0] = 2.0 * self.r_max  # pad edges: beyond r_max, sender and receiver 0
            rs, ss = np.zeros(Eb, np.int32), np.zeros(Eb, np.int32)
            rs[:E], ss[:E] = topo["rs"], topo["ss"]
            esp = np.zeros(Eb, np.int32)
            if self._z_any:
                esp[:E] = topo["elem"][topo["ss"]]
            sedge = np.zeros(Eb, np.int32)
            sedge[:E] = topo["sedge_f"]
            dg = topo["dg"] = {"_dgeo": True, "x0": pos.copy(), "E": E, "Eb": Eb, "v0": v0, "rs": rs, "ss": ss,
                               "esp": esp, "sedge": sedge, "rptr": topo["rptr_f"], "sptr": topo["sptr_f"],
                               "chunks": balanced_chunks(topo["rptr_f"], self.n_chunks),
                               "schunks": balanced_chunks(topo["sptr_f"], self.n_chunks), "on_card": None}
        u = self._pinned("dg_u", 4 * N, np.float32).reshape(N, 4)
        u[:, :3] = pos - dg["x0"]
        u[:, 3] = 0.0
        dg["u"] = u
        return dg

    def _upload_dgeo(self, dg: dict, N: int, E: int, species: np.ndarray) -> None:
        """:meth:`_upload` for a skin list with the geometry on the card (#167). The topology arrays go up once per
        topology (constant uploads, outside launch plans); each call uploads the displacements u and forms
        vec = vec0 + u[rcv] - u[snd] (generate_dvec_rows, rows of 4, then a transposing GEMM), the spline
        locations and, for the R1 path, their strided copy (a permutation GEMM), so a replayed MD step needs no
        host edge work."""
        b, rt = self.buf, self.rt
        Eb = dg["Eb"]
        self._hg = None
        self._rc_cache = {}
        nchunks = self._nchunks.get(N)
        if nchunks is None:
            nchunks = self._nchunks[N] = balanced_chunks(np.arange(N + 1, dtype=np.int32), self.n_chunks)
        chunks, schunks = dg["chunks"], dg["schunks"]
        self._host_chunks, self._host_rptr = chunks, dg["rptr"]
        self.g = {"N": N, "E": Eb, "E_real": E, "nch": len(chunks) - 1, "nnch": len(nchunks) - 1,
                  "snch": len(schunks) - 1}
        if self.node_inputs:
            self._node_input_host(N)
        self.dNchunks = self._put_async("nchunks", nchunks)
        self.dSpc = self._put_async("spc", species.astype(np.int32))
        self.dChunks = self._put_async("chunks", chunks)
        self._s1, self._snd_event, self._late, self._pending, self._strided_pending = False, False, False, None, 0
        self._up = None
        E16 = -(-Eb // 1024) * 1024
        nblk16 = E16 // 16
        blocks = self._blocks16.get(nblk16)
        if blocks is None:
            blocks = self._blocks16[nblk16] = np.unique(np.linspace(0, nblk16, self.n_chunks + 1).astype(np.int32))
        self.g.update(E16=E16, nblk=len(blocks) - 1)
        # topology arrays: once per topology, into buffers of their own (other calls do not overwrite them)
        static = {"v0": dg["v0"], "rs": dg["rs"], "snd": dg["ss"], "rptr": dg["rptr"], "sedge": dg["sedge"],
                  "sptr": dg["sptr"], "schunks": schunks, "blocks16": blocks}
        if self._z_any:
            static["esp"] = dg["esp"]
        addr = {k: b.get("dg_" + k, max(a.nbytes, 4)) for k, a in static.items()}
        if dg["on_card"] != addr:  # first call of this topology, or its buffers moved
            for k, a in static.items():
                rt.h2d_const(np.ascontiguousarray(a), addr[k])
            dg["on_card"] = addr
        self.dRptr, self.dSnd, self.dSedge, self.dSptr = addr["rptr"], addr["snd"], addr["sedge"], addr["sptr"]
        self.dSchunks, self.dBlocks = addr["schunks"], addr["blocks16"]
        if self._z_any:
            self.dEsp = addr["esp"]
        k1, k2, k3 = self._dgeo_kernels()
        if self._dg_resident:  # md_device: u already on the card (#168)
            dU = b.get("dg_ures", 16 * N)
        else:
            dU = self._put_async("dg_u", dg["u"])
        v4 = b.get("dg_v4", 16 * Eb)
        per = max(1, -(-Eb // (24 * 16)))
        rt.launch(rt.node(k1, [-(-Eb // per)], [Eb, per], [([16, Eb], "f32"), ([Eb], "i32"), ([Eb], "i32"),
                                                            ([4, N], "f32"), ([4, Eb], "f32")], 4),
                  [addr["v0"], addr["rs"], addr["snd"], dU, v4])
        self.dVec = b.get("vec", 16 * Eb)  # [4, Eb]: rows x, y, z (the [E, 3] layout) and a zero row
        rt.launch(rt.gemm(4, 4, Eb, False, True), [self._eye(4), v4, self.dVec])
        self.dErow, self.dEt = b.get("erow", 4 * E16), b.get("et", 4 * E16)
        erowf = b.get("dg_erowf", 4 * E16)
        G = E16 // 64
        per = max(1, -(-G // (24 * 16)))
        rt.launch(rt.node(k2, [-(-G // per)], [G, per], [([Eb, 3], "f32"), ([E16], "i32"), ([E16], "f32"),
                                                         ([E16], "f32")], 1),
                  [self.dVec, self.dErow, self.dEt, erowf])
        self._choose_radial()
        if any(c.r1 for c in self.conv_list):  # the R1 backward's strided order (tmg_strided_slots)
            P = self._perm16()
            fs = b.get("dg_erowf_s", 4 * E16)
            self.dErowS, self.dEtS = b.get("erow_s", 4 * E16), b.get("et_s", 4 * E16)
            rt.launch(rt.gemm(nblk16, 16, 16, True, False), [erowf, P, fs])
            rt.launch(rt.gemm(nblk16, 16, 16, True, False), [self.dEt, P, self.dEtS])
            rt.launch(rt.node(k3, [-(-G // per)], [G, per], [([E16], "f32"), ([E16], "i32")], 1), [fs, self.dErowS])
        Gv = -(-Eb // 64)
        per = max(1, -(-Gv // (24 * 16)))
        self._eg = ([-(-Gv // per)], [Gv, per])
        Ys, v6s = b.get("Ys", 16 * Eb * 4), b.get("v6s", 6 * Eb * 4)
        self.dY, self.dV6 = b.get("Y", 16 * Eb * 4), b.get("v6", 6 * Eb * 4)
        rt.launch(rt.node(self.k_geo, *self._eg, [([Eb, 3], "f32"), ([Eb, 16], "f32"), ([Eb, 6], "f32")], 1),
                  [self.dVec, Ys, v6s])
        self._to_rows(Ys, self.dY, Eb, 16)
        self._to_rows(v6s, self.dV6, Eb, 6)

    def _try_resident_md(self, run, batch) -> bool:
        if not self.resident_md:
            return False
        from .md_device import _run_md_batch

        return _run_md_batch(run, batch)

    def md_nve(self, atoms, steps: int, timestep: float = 1.0, skin: float = 0.5, log_interval: int = 0):
        """Velocity Verlet NVE with the displacements and velocities resident on the card (#168): see
        :func:`turbomace.gaudi.md_device.nve`. Updates ``atoms`` in place; returns (step, E_pot, E_kin) entries.
        ``atoms`` may be a list of structures, run as one batch; then one such list per structure is returned."""
        from .md_device import nve

        return nve(self, atoms, steps, timestep, skin, log_interval)

    def md_nvt(self, atoms, steps: int, thermostat, temperature_K: float, timestep: float = 1.0, skin: float = 0.5,
               log_interval: int = 0, seed: int = 0, fix_com: bool = True, step0: int = 0):
        """:meth:`md_nve` with ``turbomace.md.Langevin`` (BAOAB) or ``turbomace.md.Bussi`` at ``temperature_K``, the
        noise that of ``turbomace.md.MD(..., noise="hash")`` (#168): see :func:`turbomace.gaudi.md_device.nvt`.
        ``atoms`` may be a list of structures (one log per structure, as :meth:`md_nve`)."""
        from .md_device import nvt

        return nvt(self, atoms, steps, thermostat, temperature_K, timestep, skin, log_interval, seed, fix_com, step0)

    def relax_fire(self, atoms, fmax: float = 0.01, steps: int = 1500, optimizer=None, skin: float = 0.5) -> dict:
        """FIRE relaxation at fixed cell with the displacements resident on the card (#168): see
        :func:`turbomace.gaudi.md_device.fire`. Updates ``atoms`` in place; returns energy, forces, fmax, steps,
        converged, rebuilds. ``atoms`` may be a list of structures, relaxed as one batch with FIRE per structure (a
        live mask); then one such dict per structure is returned."""
        from .md_device import fire

        return fire(self, atoms, fmax, steps, optimizer, skin)

    def _dgeo_kernels(self):
        if self._k_dg is None:
            self._k_dg = (self.rt.kernel(gen_geom.generate_dvec_rows()[0]),
                          self.rt.kernel(gen_geom.generate_spline_loc(1.0 / self.h, self.n_int)[0]),
                          self.rt.kernel(gen_geom.generate_f32_to_i32()[0]))
        return self._k_dg

    def _perm16(self) -> int:
        """Device copy of gen_geom.strided_permutation (a constant)."""
        a = self._eyes.get("perm16")
        if a is None:
            a = self._eyes["perm16"] = self.buf.put("perm16", gen_geom.strided_permutation())
        return a

    def wait_snd(self) -> None:
        """Make stream 0 wait for the sender upload (once per graph); before any kernel that reads snd."""
        if getattr(self, "_snd_event", False):
            self.rt.wait(0, _EV_SND)
            self._snd_event = False

    # matrix-engine queue: GEMMs that run inside the next independent TPC kernel's recipe
    def queue_gemm(self, sig, addrs, after=None) -> None:
        """Queue GEMM ``sig`` = (M, K, Nc, ta, tb) on (A, B, C). It joins the recipe of the next conv
        kernel launched through :meth:`launch_tpc` (the graph compiler overlaps them; separate streams
        do not, the device runs one recipe at a time), or runs alone at :meth:`flush_mme`. The GEMM
        must not touch memory that kernel writes. ``after`` runs once the GEMM is queued."""
        self._mme.append((tuple(sig), tuple(addrs), after))

    def launch_tpc(self, key, space, scalars, tensors, n_in, addrs, max_gemms: int = 2) -> None:
        """Launch kernel ``key`` in one recipe with up to ``max_gemms`` queued GEMMs whose buffers are
        disjoint (a recipe's tensors must not share memory). Short kernels take one, so that the R1
        GEMM parts spread over several kernels instead of two of them outlasting one."""
        rt = self.rt
        if not self._mme:
            rt.launch(rt.node(key, space, scalars, tensors, n_in), addrs)
            return
        take, used = [], []
        for item in list(self._mme):
            if len(take) == max_gemms:
                break
            sg, ad, _ = item
            M, K, Nc, _, _ = sg
            rng = [(ad[0], ad[0] + 4 * M * K), (ad[1], ad[1] + 4 * K * Nc), (ad[2], ad[2] + 4 * M * Nc)]
            if any(a < d and c < b for a, b in rng for c, d in used):
                break  # keep the queue order
            take.append(item)
            used += rng
        self._mme = self._mme[len(take):]
        rt.launch(rt.group(key, space, scalars, tensors, n_in, [sg for sg, _, _ in take]),
                  list(addrs) + [a for _, ad, _ in take for a in ad])
        for _, _, after in take:
            if after:
                after()

    def flush_mme(self) -> None:
        """Run the queued GEMMs on their own (and their follow-ups)."""
        take, self._mme = self._mme, []
        for sg, ad, _ in take:
            self.rt.launch(self.rt.gemm(*sg), list(ad))
        for _, _, after in take:
            if after:
                after()

    def _late_arrays(self) -> None:
        """Host work the backward pass needs, done while the card runs the forward: the R1 hidden-layer
        backward's interval and t in strided slot order (4.5 ms at 7.7M edges), then the sender grouping."""
        E16 = getattr(self, "_strided_pending", 0)
        if E16:
            self._strided_pending = 0
            ei, ef = self._pinned("erow_s", E16, np.int32), self._pinned("et_s", E16, np.float32)
            self.rt.strided_slots(self._pin["erow"][:E16], self._pin["et"][:E16], ei, ef)
            self.dErowS, self.dEtS = self._up("erow_s", ei), self._up("et_s", ef)
            self._late = True
        self._sender_arrays()

    def _sender_arrays(self, sorted_: bool = False) -> None:
        """Sender grouping (sedge, sptr, chunks) of the current graph, uploaded asynchronously: needed by
        the backward pass only, so it is computed while the card runs the forward pass."""
        out = self._pending
        if out is None:
            return
        self._pending = None
        if not sorted_:  # real edges only: pad edges must not join any sender's list
            self.rt.sender_sort(out["snd"][: self.g["E_real"]], out["sedge"], out["sptr"])
        schunks = balanced_chunks(out["sptr"], self.n_chunks)
        self.g["snch"] = len(schunks) - 1
        self.dSedge = self._up("sedge", out["sedge"])
        self.dSptr = self._up("sptr", out["sptr"])
        sc = self._pinned("schunks", len(schunks), np.int32)
        sc[:] = schunks
        self.dSchunks = self._up("schunks", sc)
        self._late = True

    def _eye(self, n: int) -> int:
        a = self._eyes.get(n)
        if a is None:
            a = self._eyes[n] = self.buf.put(f"eye{n}", np.eye(n, dtype=np.float32))
        return a

    def _to_rows(self, src: int, dst: int, E: int, k: int) -> None:
        """[k rows of E] (column-major per edge) -> [E rows of k]: a transpose done as the GEMM
        src^T I on the matrix engine (exact: one nonzero term per output). The built-in transpose
        node is 3-10x slower for these shapes (Gaudi report linked from docs/guide/gaudi.md)."""
        self.rt.launch(self.rt.gemm(E, k, k, True, False), [src, self._eye(k), dst])

    def _choose_radial(self) -> None:
        """Per conv, R1 (radial weights on the matrix engine) or R0 (spline tables in the kernels):
        "auto" takes R1 for convs with at least 1024 columns from R1_MIN_EDGES edges, widest first, while their
        R and dE/dR buffers stay within ``r1_budget`` bytes."""
        E16, budget = self.g["E16"], self.r1_budget
        for c in self.conv_list:
            c.r1 = False
        self._r1_tiles(1)
        if self.radial_path == "R0":
            return
        forced = self.radial_path == "R1"
        for c in sorted(self.conv_list, key=lambda c: -c.spec.n_cols):
            if not c.has_r1:
                continue
            if not (forced or (c.spec.n_cols >= 1024 and self.g["E_real"] >= self.R1_MIN_EDGES)):
                continue
            if c.r1_bytes(E16) <= budget and len(self.g["r1_tiles"]) == 1:
                need = c.r1_bytes(E16)
            else:  # dE/dR by tiles of receivers (R stays whole); the tiles are shared by all R1 convs
                was = len(self.g["r1_tiles"])
                if was == 1:
                    self._r1_tiles(16)
                need = c.r1_bytes(E16, self.g["r1_Mt"])
                if need > budget and not forced:
                    if was == 1 and not any(o.r1 for o in self.conv_list):
                        self._r1_tiles(1)
                    continue
            c.r1 = True
            budget -= need

    def _r1_tiles(self, T: int) -> None:
        """R1 receiver-pass tiles: T equal ranges of the receiver chunks as (first chunk, end chunk, first
        edge), the tile buffer size Mt (edges, bucketed) and the first edges on the card (``dEo``)."""
        chunks, rptr = self._host_chunks, self._host_rptr
        nch = len(chunks) - 1
        T = max(1, min(T, nch))
        cb = np.linspace(0, nch, T + 1).astype(np.int64)
        tiles = [(int(cb[t]), int(cb[t + 1]), int(rptr[chunks[cb[t]]])) for t in range(T)]
        if T == 1:
            Mt = self.g["E16"]
        else:
            Mt = self.edge_bucket(max(int(rptr[chunks[cb[t + 1]]]) - e0 for t, (_, _, e0) in enumerate(tiles)))
        # per tile, its chunk boundaries and first edge in slots of ``st`` int32: tensor base addresses
        # must be aligned (a view at chunks + 4 c0 fails Synapse's section validation)
        st = -(-(max(c1 - c0 for c0, c1, _ in tiles) + 1) // 32) * 32
        tc = self._pinned("tilechunks", T * st, np.int32).reshape(T, st)
        eo = self._pinned("tileeo", T * 32, np.int32).reshape(T, 32)
        for t, (c0, c1, e0) in enumerate(tiles):
            tc[t, : c1 - c0 + 1] = chunks[c0: c1 + 1]
            eo[t, 0] = e0
        self.g.update(r1_tiles=tiles, r1_Mt=Mt, r1_slot=st)
        self.dTiles, self.dEo = self.buf.get("tilechunks", tc.nbytes), self.buf.get("tileeo", eo.nbytes)
        self.rt.h2d_async(tc, self.dTiles)
        self.rt.h2d_async(eo, self.dEo)

    def _forces(self):
        """Forces [N, 3] and the per-node virial [N, 6] (float32, sorted order) from the convs'
        per-edge gradients left on the card by the backward pass."""
        rt, b, g = self.rt, self.buf, self.g
        N, E = g["N"], g["E"]
        self.flush_mme()
        # per conv, the lanes dE/dvec reads (16 harmonics and dE/dt of 64), picked and transposed to rows
        # of edges in one GEMM, S^T gyr^T, with S a 0/1 selection matrix
        gts, rows = [], []
        for k, conv in enumerate(self.conv_list):
            lane, ldt = conv.harmonic_lanes()
            key = (k, tuple(lane), ldt)
            if key not in self._sel:
                sel = [ln for ln in lane if ln >= 0] + ([ldt] if ldt >= 0 else [])
                S = np.zeros((64, len(sel)), np.float32)
                S[sel, np.arange(len(sel))] = 1.0
                pos = {ln: r for r, ln in enumerate(sel)}
                self._sel[key] = (b.put(f"sel{k}_{int(conv.r1)}", S),
                                  ([pos[ln] if ln >= 0 else -1 for ln in lane], pos[ldt] if ldt >= 0 else -1), len(sel))
            S, rw, ns = self._sel[key]
            gt = b.get(f"gT{k}", ns * E * 4)
            rt.launch(rt.gemm(ns, 64, E, True, True), [S, conv.gyr, gt])
            gts.append((gt, ns))
            rows.append(rw)
        gs, g6 = b.get("gs", 6 * E * 4), b.get("g6", 6 * E * 4)
        dts = [c.dt for c in self.conv_list if c.r1]
        dkey = (tuple((tuple(r), d) for r, d in rows), len(dts))
        k_dvec = self._kcache.get(dkey)
        if k_dvec is None:
            k_dvec = self._kcache[dkey] = rt.kernel(gen_geom.generate_dvec(rows, 1.0 / self.h, self.lmax, len(dts))[0])
        nb = self.g["E16"] // 16
        tens = ([([E, 3], "f32")] + [([E, ns], "f32") for _, ns in gts] + [([nb, 64], "f32")] * len(dts)
                + [([E, 6], "f32")])
        space, sc = self._eg
        rt.launch(rt.node(k_dvec, space, sc + [nb], tens, len(tens) - 1), [self.dVec, *[a for a, _ in gts], *dts, gs])
        self._to_rows(gs, g6, E, 6)
        F, V = b.get("F", 3 * N * 4), b.get("Vir", 6 * N * 4)
        node = rt.node(self.k_force, [g["nnch"]], [], [
            ([6, E], "f32"), ([6, E], "f32"), ([N + 1], "i32"), ([E], "i32"), ([N + 1], "i32"),
            ([g["nnch"] + 1], "i32"), ([3, N], "f32"), ([6, N], "f32")], 6)
        rt.launch(node, [g6, self.dV6, self.dRptr, self.dSedge, self.dSptr, self.dNchunks, F, V])
        # queued downloads into pinned memory (a step with staged copies could not be recorded)
        Fp = rt.d2h_async(F, self._pinned("outF", 3 * N, np.float32).reshape(N, 3))
        Vp = rt.d2h_async(V, self._pinned("outV", 6 * N, np.float32).reshape(N, 6))
        self._fv_out = (Fp, Vp)
        rt.sync()
        return Fp, Vp

    # ------------------------------------------------------------------ device program
    def _species_tables(self, els: np.ndarray) -> Dict[str, np.ndarray]:
        """Element-only values for the elements ``els``: float32 tables [P*rows, C] (block b, element k,
        component m at row P*roff_b + k*d + m), evaluated once per element set (float64, host)."""
        key = tuple(int(e) for e in els)
        hit = self._sv_cache.get(key)
        if hit is not None:
            return hit
        P = len(els)
        if self._sv_ex is None:
            self._sv_ex = ReferenceExecutor(self.program, torch.float64)
        ex = self._sv_ex
        V = {"r": torch.zeros(0, dtype=torch.float64)}
        sp = torch.as_tensor(els, dtype=torch.long)
        with torch.no_grad(), _one_torch_thread():
            for op in self.species_ops:
                V[op.output] = getattr(ex, "op_" + op.op)(op, V, species=sp, snd=None, rcv=None, N=P,
                                                          batch=torch.zeros(P, dtype=torch.long), n_systems=1)
        need = {y for kind, op, _, x in self.steps for y in ([x] if x else op.inputs) if y in self.species_vals}
        out = {}
        for name in sorted(need):
            if self._mixed(name):  # one table per block (multiplicities differ)
                out[name] = [np.ascontiguousarray(blk.numpy().reshape(P * blk.shape[1], blk.shape[2]), np.float32)
                             for blk in V[name]]
                continue
            C, _ = self.meta[name]
            out[name] = np.ascontiguousarray(
                np.concatenate([blk.numpy().reshape(P * blk.shape[1], C) for blk in V[name]], 0), np.float32)
        if len(self._sv_cache) > 64:
            self._sv_cache.clear()
        self._sv_cache[key] = out
        return out

    def _species_values(self, species: np.ndarray) -> Dict[str, int]:
        """Element-only values gathered to node rows on the card for every one a device op reads (the
        per-element tables are cached per element set and uploaded only when the set changes)."""
        els, lsp = self._els, self._lsp  # from _local_elements(species)
        P = len(els)
        tables = self._species_tables(els)
        rt, b, N = self.rt, self.buf, self.g["N"]
        key = tuple(int(e) for e in els)
        if self._sv_dev_key != key:
            self._sv_dev = {name: ([b.put(f"tab:{name}:{j}", tj) for j, tj in enumerate(t)] if isinstance(t, list)
                                   else b.put(f"tab:{name}", t)) for name, t in tables.items()}
            self._sv_dev_key = key
        dl = b.get("lsp", lsp.nbytes)
        rt.h2d_async(lsp, dl)
        self._sv_tables, self._sv_P = tables, P
        out = {}
        for name in tables:
            if isinstance(tables[name], list):  # mixed multiplicities: one gather per block
                dst = b.get(f"sv:{name}", self._size(name) * 4)
                for j, (C, l) in enumerate(self.bmeta[name]):
                    k = self._kcache.get(("gather", (l,), C))
                    if k is None:
                        k = self._kcache[("gather", (l,), C)] = rt.kernel(gen_node.generate_gather([l], C))
                    d = 2 * l + 1
                    rt.launch(rt.node(k, [self.g["nnch"]], [N, P], [([C, P * d], "f32"), ([N], "i32"),
                                                                   ([self.g["nnch"] + 1], "i32"), ([C, N * d], "f32")], 3),
                              [self._sv_dev[name][j], dl, self.dNchunks, dst + self._boff(name, j) * 4])
                out[name] = dst
                continue
            C, ls = self.meta[name]
            rows = sum(2 * l + 1 for l in ls)
            dst = b.get(f"sv:{name}", N * rows * C * 4)
            k = self._kcache.get(("gather", tuple(ls), C))
            if k is None:
                k = self._kcache[("gather", tuple(ls), C)] = rt.kernel(gen_node.generate_gather(ls, C))
            rt.launch(rt.node(k, [self.g["nnch"]], [N, P], [([C, P * rows], "f32"), ([N], "i32"),
                                                           ([self.g["nnch"] + 1], "i32"), ([C, N * rows], "f32")], 3),
                      [self._sv_dev[name], dl, self.dNchunks, dst])
            out[name] = dst
        return out

    def _pair_tables(self) -> None:
        """Stacked spline tables of every ordered pair of the elements present (``self._els``) on each conv,
        rebuilt when the element set changes; pair (a, b) is block ia * P + ib (sender a, receiver b)."""
        key = tuple(int(e) for e in self._els)
        if key == self._pair_key:
            return
        blocks = []
        for a in key:
            for b in key:
                t = self._pair_host.get((a, b))
                if t is None:
                    t = self._pair_host[(a, b)] = spline_table(self.program, self.n_int, (a, b))[0].astype(np.float32)
                blocks.append(t)
        stack = np.concatenate(blocks, axis=0)
        for c in self.conv_list:
            c.set_table(stack[:, :, c.spec.col0: c.spec.col0 + c.spec.n_cols])
        self._pair_key = key

    def _pair_rows(self, out: dict, N: int, E: int) -> None:
        """Offset each real edge's spline row by its element pair's block of the stacked tables."""
        self._pair_tables()
        if not E:
            return
        P = len(self._els)
        rcv = np.repeat(np.arange(N, dtype=np.int64), np.diff(out["rptr"][: N + 1]))
        lsp = self._lsp
        # idempotent (base row = erow mod n_int): the host pass can run twice per call (launch plans' dry pass)
        er = out["erow"][:E]
        er[:] = er % self.n_int + ((lsp[out["snd"][:E]] * P + lsp[rcv]) * self.n_int).astype(np.int32)

    def _local_elements(self, species: np.ndarray) -> np.ndarray:
        """Local element index (0..P-1 over the elements present) of each (element-sorted) atom."""
        self._els = _sorted_unique(species)
        lsp = self._lsp = self._pinned("lsp", len(species), np.int32)
        lsp[:] = np.searchsorted(self._els, species)
        return lsp

    def _size(self, name: str) -> int:
        return self.g["N"] * sum((2 * l + 1) * C for C, l in self.bmeta[name])

    def _boff(self, name: str, b: int) -> int:
        """Element offset of block ``b`` of a node value (blocks back to back, block b as [C_b, N * (2 l_b + 1)])."""
        return self.g["N"] * sum((2 * l + 1) * C for C, l in self.bmeta[name][:b])

    def _mixed(self, name: str) -> bool:
        return len({C for C, _ in self.bmeta[name]}) > 1

    def _run(self, species: np.ndarray, need_grad: bool):
        """Forward (and backward) queued on the card. Returns the per-node energies (float64, sorted order)
        without ``need_grad``, else a function returning them once the stream is synchronised."""
        rt, b, N = self.rt, self.buf, self.g["N"]
        self._halo_rows = None if self._halo_perm is None else self._halo_device_rows(self._halo_perm)
        vals = self._species_values(species)
        for c in self.conv_list:
            c.z = c.has_z and not c.r1 and self._sv_P <= gen_conv.Z_MAX_ELEMENTS
        slopes, e_op, e_bufs = {}, None, []
        self._mme = []
        for c in self.conv_list:
            c.r_queued = False
            if c.r1:  # R depends on the geometry only: its GEMM rides inside an earlier conv kernel
                c.queue_radial()
        for kind, op, obj, x in self.steps:
            if self._halo is not None and kind in ("fused", "conv") and x not in self.species_vals:
                self._halo_forward(x, vals[x])  # ghost rows of the conv input from their owners (#178)
            if kind in ("fused", "conv", "symcon", "linear"):
                vals[op.output] = obj.forward_dev(vals[x])
            elif kind == "add":
                L = self._size(op.output)
                dst = b.get(f"v:{op.output}", L * 4)
                rt.launch(rt.node(obj, *gen_node.flat_space(L), [([L], "f32")] * (len(op.inputs) + 1), len(op.inputs)),
                          [*[vals[i] for i in op.inputs], dst])
                vals[op.output] = dst
            elif kind == "act":
                L = self._size(op.output)
                dst, sl = b.get(f"v:{op.output}", L * 4), b.get(f"slope:{op.output}", L * 4)
                rt.launch(rt.node(obj, *gen_node.flat_space(L), [([L], "f32")] * 3, 1), [vals[op.inputs[0]], dst, sl])
                vals[op.output], slopes[op.output] = dst, sl
            elif kind == "node_div":
                vals[op.output] = self._node_div_fwd(op, obj, vals[op.inputs[0]])
            elif kind == "node_input":
                vals[op.output] = self._put_async(f"nin:{op.output}", self._nin_host[op.output])
            elif kind == "gate":
                vals[op.output] = self._gate_fwd(op, obj, vals[op.inputs[0]])
            elif kind == "energy":  # queued download; the energy is assembled after the backward is queued
                e_op = op
                e_bufs = [np.zeros(N, np.float32) if name in self.host_ops
                          else rt.d2h_async(vals[name], self._pinned(f"e{k}", N, np.float32))
                          for k, name in enumerate(op.inputs)]
        if self._rec_split is not None:
            self._rec_split()  # launch plans: segment A ends here (see _step)
        self._late_arrays()  # host work overlapping the forward pass on the card
        if self._late and self._s1:  # sender arrays (and R1 intervals) uploaded during the forward
            rt.record(_EV_LATE, 1)
            rt.wait(0, _EV_LATE)

        self._e_out = (e_op, e_bufs)

        def energies():
            rt.sync()
            return self._energies(e_op, e_bufs, species)

        # The polar host calculation needs the forward values even in energy-only calls.
        # Its seeds share the existing accumulator with the local energy derivatives.
        grads: Dict[str, int] = self._polar_call(self, vals, need_grad) if self._polar_call is not None else {}
        if not need_grad:
            return energies()
        n_acc = [0]

        def acc(name, addr):
            if addr is None or name in self.species_vals or name in self.node_inputs:
                return
            if name not in grads:
                grads[name] = addr
                return
            L = self._size(name)
            dst = b.get(f"acc{n_acc[0]}", L * 4)
            n_acc[0] += 1
            rt.launch(rt.node(self.k_add2, *gen_node.flat_space(L), [([L], "f32")] * 3, 2), [grads[name], addr, dst])
            grads[name] = dst

        for kind, op, obj, x in reversed(self.steps):
            if kind == "energy":
                n_scaled = op.attrs.get("n_scaled", len(op.inputs))
                for k, name in enumerate(op.inputs):
                    if name in self.host_ops:
                        continue
                    value = float(op.attrs["scale"]) if k < n_scaled else 1.0
                    dst = b.get(f"seed{k}", N * 4)
                    if self._halo_rows is not None:  # domain decomposition: ghosts get no energy seed (#178)
                        rt.sync()
                        rt.h2d((self._halo_rows[2] * value).astype(np.float32), dst)
                        acc(name, dst)
                        continue
                    kf = self._kcache.get(("fill", value))
                    if kf is None:
                        kf = self._kcache[("fill", value)] = rt.kernel(gen_node.generate_fill(value))
                    rt.launch(rt.node(kf, *gen_node.flat_space(N), [([N], "f32")], 0), [dst])
                    acc(name, dst)
                continue
            g = grads.get(op.output)
            if g is None:
                if kind in ("fused", "conv"):
                    raise RuntimeError(f"no gradient reaches conv {op.output}")
                continue
            if kind in ("fused", "conv"):
                acc(x, obj.backward_dev(g, x not in self.species_vals))
                if self._halo is not None and x not in self.species_vals:
                    self._halo_backward(x, grads[x])  # ghost rows' gradients to their owners (#178)
            elif kind in ("symcon", "linear"):
                acc(x, obj.backward_dev(g))
            elif kind == "add":
                for name in op.inputs:
                    acc(name, g)
            elif kind == "node_div":
                acc(op.inputs[0], self._node_div_bwd(op, obj, g))
            elif kind == "gate":
                acc(op.inputs[0], self._gate_bwd(op, obj, g))
            elif kind == "act":
                L = self._size(op.output)
                dst = b.get(f"g:{op.output}", L * 4)
                rt.launch(rt.node(self.k_mul, *gen_node.flat_space(L), [([L], "f32")] * 3, 2), [g, slopes[op.output], dst])
                acc(op.inputs[0], dst)
        return energies

    def _energies(self, e_op, e_bufs, species: np.ndarray) -> np.ndarray:
        """Per-node energies (float64) from the downloaded readouts ``e_bufs`` (after a sync)."""
        a = e_op.attrs
        n_scaled = a.get("n_scaled", len(e_op.inputs))
        N = len(species)
        tot, uns = np.zeros(N), np.zeros(N)
        for k, v in enumerate(e_bufs):
            if k < n_scaled:
                tot += v
            else:
                uns += v
        e0 = np.asarray(self.program.tensors[e_op.params["e0"]], np.float64)[species]
        return e0 + a["scale"] * tot + a["shift"] + uns

    def _put_async(self, name: str, arr: np.ndarray) -> int:
        """Device buffer ``name`` filled from a pinned copy of the small array ``arr`` (queued on stream 0)."""
        arr = np.ascontiguousarray(arr).reshape(-1)
        p = self._pinned("put:" + name, arr.size, arr.dtype)
        p[:] = arr
        a = self.buf.get(name, arr.nbytes)
        self.rt.h2d_async(p, a)
        return a

    # ------------------------------------------------------------------ launch plans
    def _plan_key(self, species: np.ndarray, need_grad: bool) -> tuple:
        """Everything that decides a step's device commands, their shapes and addresses before the host's
        late work: graph sizes and chunk counts, element ranges, radial paths and R1 tiles, the element set
        whose tables are on the card, and this model's allocation generation (_alloc_gen: any allocation or
        free of its buffers or pinned arrays changes addresses). The sender chunk count, known only after the
        sender sort, is checked separately (see _step)."""
        g = self.g
        els, starts = _sorted_unique(species, return_index=True)
        ranges = tuple(zip(els.tolist(), starts.tolist()))
        convs = tuple((c.r1, c.has_z, getattr(c, "z_key", None)) for c in self.conv_list)
        tiles = (tuple((c0, c1) for c0, c1, _ in g.get("r1_tiles", ())), g.get("r1_Mt"), g.get("r1_slot"))
        return (self._alloc_gen(), need_grad, g["N"], g["E"], g.get("E16"), g["nch"], g["nnch"], ranges, convs, tiles,
                self._sv_dev_key, self._dg_resident, self._dgeo_step)

    def _step(self, up: tuple, species: np.ndarray, need_grad: bool):
        try:
            res = self._step_impl(up, species, need_grad)
            return self._host_terms(res, up, need_grad) if (self.host_ops or self.edge_sums) else res
        except GaudiOutOfMemory:
            # the buffers grown for the failed graph would crowd out the next one: free them (and everything
            # tied to that graph); the model stays usable
            self.release_workspace()
            raise

    def _radial_col(self, col: int, E: int):
        """(value, d/dr) of radial column ``col`` per real edge of the current graph, float64, from the stored spline
        (per element pair when the radials depend on it)."""
        hit = self._rc_cache.get((col, E))  # once per call: rho (_node_div_host) and dE/drho (_host_terms) share it
        if hit is not None:
            return hit
        out = self._hg[0]
        erow = out["erow"][:E].astype(np.int64)
        t = np.asarray(out["et"][:E], np.float64)
        base = erow % self.n_int
        if self.pair_radial:
            key = (tuple(int(e) for e in self._els), col)
            T = self._pair_col_tab.get(key)
            if T is None:
                if len(self._pair_col_tab) > 64:
                    self._pair_col_tab.clear()
                T = self._pair_col_tab[key] = np.stack([self._pair_host[(a, b)][:, :, col] for a in key[0]
                                                        for b in key[0]]).astype(np.float64)
            c = T[erow // self.n_int, base]
        else:
            c = self._dens_tab[col][base]
        v = c[:, 0] + t * (c[:, 1] + t * (c[:, 2] + t * c[:, 3]))
        dv = (c[:, 1] + t * (2 * c[:, 2] + 3 * t * c[:, 3])) / self.h
        self._rc_cache[(col, E)] = (v, dv)
        return v, dv

    def _rows_of(self, name: str, N: int):
        """(rows per node per block d, node index of every row) of a node value's device layout [C, N*rows]."""
        ls = self.meta[name][1]
        ds = [2 * l + 1 for l in ls]
        rownode = np.concatenate([np.repeat(np.arange(N), d) for d in ds])
        return ds, rownode

    def _row_scale_kernel(self, C: int):
        k = self._kcache.get(("row_scale", C))
        if k is None:
            k = self._kcache[("row_scale", C)] = self.rt.kernel(gen_node.generate_row_scale(C))
        return k

    def _row_blocks(self, name: str):
        """[(start, rows)] of a node value's per-row arrays (scales, row sums): one slice per block, each starting at
        a multiple of 64 elements (tensor bases must be aligned), and the padded total."""
        N, out, at = self.g["N"], [], 0
        for C, l in self.bmeta[name]:
            R = N * (2 * l + 1)
            out.append((at, R))
            at += -(-R // 64) * 64
        return out, at

    def _row_scale(self, name: str, x: int, sa: int, dst: int) -> None:
        """dst = x scaled per node row by s (device, laid out by _row_blocks), block by block."""
        blocks, _ = self._row_blocks(name)
        for b, ((C, l), (st, R)) in enumerate(zip(self.bmeta[name], blocks)):
            sp, sc = gen_node.row_space(R)
            off = self._boff(name, b) * 4
            self.rt.launch(self.rt.node(self._row_scale_kernel(C), sp, sc,
                                        [([C, R], "f32"), ([R], "f32"), ([C, R], "f32")], 2), [x + off, sa + st * 4, dst + off])

    def set_features(self, system: Optional[np.ndarray], n_systems: int, features=None) -> None:
        """Model features (charge, spin, ...; see turbomace.embedding.joint_embedding) of the next call, with
        ``system`` the system index of each node in the device graph's element-sorted order (real nodes)."""
        self._feats = ({k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
                        for k, v in (features or {}).items()}, int(n_systems))
        self._feat_sys = None if system is None else np.asarray(system, np.int64)

    def _node_input_host(self, N: int) -> None:
        """Per-node features of every node_input (the joint embedding) into the pinned buffer its device copy
        reads, in _upload (replayed plans rerun it): device order, padded nodes zero, padded channels zero."""
        from ..embedding import joint_embedding

        feats, S = self._feats if self._feats is not None else ({}, 1)
        sys_ = self._feat_sys
        sel = self._node_sel
        n_real = len(sel) if sel is not None else N
        if sys_ is None or len(sys_) != n_real:
            sys_ = np.zeros(n_real, np.int64)
        self._nin_host = {}
        for name, op in self.node_inputs.items():
            if op.attrs.get("slot") != "joint_embedding":
                raise NotImplementedError(f"node_input slot {op.attrs.get('slot')}")
            key = (S, hash(sys_.tobytes()), len(sys_),
                   tuple(sorted((k, v.dtype.str, v.shape, v.tobytes()) for k, v in feats.items())))
            if not all(v.dtype.kind in "biuf" for v in feats.values()):
                key = None  # object arrays' bytes are pointers, not values
            if key is not None and self._hx_cache is not None and self._hx_cache[0] == key:
                hx = self._hx_cache[1]
            else:
                hx = joint_embedding(self.program, sys_, S, feats)
                self._hx_cache = (key, hx)
            C = self.bmeta[name][0][0]
            buf = self._pinned(f"put:nin:{name}", N * C, np.float32).reshape(N, C)
            buf[:] = 0.0
            rows = sel if sel is not None else slice(None)
            buf[rows, : hx.shape[1]] = hx
            self._nin_host[name] = buf

    def _node_div_host(self, out: dict, N: int, E: int) -> None:
        """Host part of every node_div of this call: rho (sum over the node's edges of a radial column), den = a rho + b
        and the per-row scale 1/den, written to the pinned buffer the device copy reads. It runs in _upload, which
        replayed launch plans rerun (in dry mode) while _run does not, so a replayed copy sees this call's geometry."""
        rcv = np.repeat(np.arange(N), np.diff(out["rptr"][: N + 1]))
        self._nd_host = {}
        for kind, op, _, _ in self.steps:
            if kind != "node_div":
                continue
            name = op.inputs[0]
            es = self.edge_sums[op.inputs[1]]
            rv, _ = self._radial_col(es.attrs["col"], E) if E else (np.zeros(0), None)
            rho = np.bincount(rcv[:E], rv, minlength=N)
            den = op.attrs["a"] * rho + op.attrs["b"]
            blocks, tot = self._row_blocks(name)
            inv = (1.0 / den).astype(np.float32)
            srow = self._pinned(f"put:nds:{op.output}", tot, np.float32)
            srow[:] = 0.0
            for (C, l), (st, R) in zip(self.bmeta[name], blocks):
                srow[st: st + R] = np.repeat(inv, 2 * l + 1)
            self._nd_host[op.output] = (den, srow)

    def _node_div_fwd(self, op, k, x: int) -> int:
        """out = x / (a rho + b) per node, rho = sum over the node's edges of a radial column (edge_sum, host; the
        row scale comes from _node_div_host)."""
        N = self._hg[1]
        name = op.inputs[0]
        es = self.edge_sums[op.inputs[1]]
        _, rownode = self._rows_of(name, N)
        _, srow = self._nd_host[op.output]
        sa = self._put_async(f"nds:{op.output}", srow)  # the same pinned buffer: a recorded copy of it
        dst = self.buf.get(f"v:{op.output}", self._size(name) * 4)
        self._row_scale(name, x, sa, dst)
        self._nd[op.output] = [op, None, sa, x, len(srow), None, rownode, es.attrs["col"], None]
        return dst

    def _node_div_bwd(self, op, k, g: int) -> int:
        """dE/dx = g / den (row scale) and, for the host, per-row sums of g * x (dE/drho, see _host_terms)."""
        rt, b = self.rt, self.buf
        name = op.inputs[0]
        ctx = self._nd[op.output]
        _, den, sa, x, R, _, rownode, col, _ = ctx
        L = self._size(name)
        gx = b.get(f"g:{op.output}", L * 4)
        self._row_scale(name, g, sa, gx)
        prod = b.get(f"ndp:{op.output}", L * 4)
        rt.launch(rt.node(self.k_mul, *gen_node.flat_space(L), [([L], "f32")] * 3, 2), [g, x, prod])
        blocks, tot = self._row_blocks(name)
        rs = b.get(f"ndr:{op.output}", tot * 4)
        for j, ((C, l), (st, Rb)) in enumerate(zip(self.bmeta[name], blocks)):
            rt.launch(rt.gemm(Rb, C, 1, False, False), [prod + self._boff(name, j) * 4, self._ones(C), rs + st * 4])
        ctx[8] = (rt.d2h_async(rs, self._pinned(f"ndr:{op.output}", tot, np.float32)), blocks)
        return gx

    def _gate_fwd(self, op, obj, x: int) -> int:
        """Gated nonlinearity (MACE NonLinear block): see gen_node.generate_gate."""
        kf, _, gated = obj
        a, b, N, name = op.attrs, self.buf, self.g["N"], op.inputs[0]
        ns = a["n_scalars"]
        ng = self.bmeta[name][0][0] - ns
        out = b.get(f"v:{op.output}", self._size(op.output) * 4)
        ds, gv, dg = b.get(f"gds:{op.output}", N * ns * 4), b.get(f"ggv:{op.output}", N * ng * 4), b.get(f"gdg:{op.output}", N * ng * 4)
        xs = [x + self._boff(name, bi) * 4 for bi, _, _ in a["gated"]]
        os_ = [out + self._boff(op.output, bo) * 4 for _, bo, _ in a["gated"]]
        T = ([([self.g["nnch"] + 1], "i32"), ([ns + ng, N], "f32")] + [([C, N * d], "f32") for C, d, _ in gated]
             + [([ns, N], "f32")] + [([C, N * d], "f32") for C, d, _ in gated]
             + [([ns, N], "f32"), ([ng, N], "f32"), ([ng, N], "f32")])
        self.rt.launch(self.rt.node(kf, [self.g["nnch"]], [N], T, 2 + len(gated)),
                       [self.dNchunks, x + self._boff(name, 0) * 4, *xs, out + self._boff(op.output, 0) * 4, *os_, ds, gv, dg])
        self._gate_ctx = getattr(self, "_gate_ctx", {})
        self._gate_ctx[op.output] = (x, xs, ds, gv, dg, ns, ng)
        return out

    def _gate_bwd(self, op, obj, g: int) -> int:
        _, kb, gated = obj
        a, b, N, name = op.attrs, self.buf, self.g["N"], op.inputs[0]
        x, xs, ds, gv, dg, ns, ng = self._gate_ctx[op.output]
        gx = b.get(f"g:{op.output}", self._size(name) * 4)
        gos = g + self._boff(op.output, 0) * 4
        gos_k = [g + self._boff(op.output, bo) * 4 for _, bo, _ in a["gated"]]
        gxs = [gx + self._boff(name, bi) * 4 for bi, _, _ in a["gated"]]
        T = ([([self.g["nnch"] + 1], "i32"), ([ns, N], "f32")] + [([C, N * d], "f32") for C, d, _ in gated] * 2
             + [([ns, N], "f32"), ([ng, N], "f32"), ([ng, N], "f32"), ([ns + ng, N], "f32")]
             + [([C, N * d], "f32") for C, d, _ in gated])
        # inputs: nchunks, gos, go_k (K), x_k (K), ds, gv, dg; outputs: gs, gx_k (K). A wrong split matters once
        # launch plans fuse the step into one graph (an input marked as written loses its producer)
        self.rt.launch(self.rt.node(kb, [self.g["nnch"]], [N], T, 5 + 2 * len(gated)),
                       [self.dNchunks, gos, *gos_k, *xs, ds, gv, dg, gx + self._boff(name, 0) * 4, *gxs])
        return gx

    def _ones(self, C: int) -> int:
        key = ("ones", C)
        a = self._eyes.get(key)
        if a is None:
            a = self._eyes[key] = self.buf.put(f"ones{C}", np.ones((C, 1), np.float32))
        return a

    def _host_terms(self, res, up: tuple, need_grad: bool):
        """Add the host-evaluated terms (ZBL pair repulsion, float64) to a step's per-node energies, forces and
        per-node virials, all in the device graph's element-sorted order. A host term among the energy op's scaled
        inputs (ScaleShiftMACE scales the pair repulsion with the interaction energies) gets the op's scale."""
        node_e, F, W = res
        if callable(node_e):
            node_e = node_e()
        out, N, E, sp = up[0], up[1], up[2], np.asarray(up[3])
        node_e = np.array(node_e, np.float64)
        F = None if F is None else np.array(F, np.float64)
        W = None if W is None else np.array(W, np.float64)
        if E:
            rcv = np.repeat(np.arange(N), np.diff(out["rptr"][: N + 1]))
            snd = out["snd"][:E].astype(np.int64)
            vec = np.asarray(out["vec"][:, :E], np.float64).T
            r = np.sqrt((vec * vec).sum(1))
            dEdr = np.zeros(E)  # every host term's dE/dr per edge, accumulated into forces and virials once
            if self.host_ops:
                e_op = next(o for k, o, _, _ in self.steps if k == "energy")
                n_scaled = e_op.attrs.get("n_scaled", len(e_op.inputs))
                for name, op in self.host_ops.items():
                    k = e_op.inputs.index(name)
                    f = float(e_op.attrs["scale"]) if k < n_scaled else 1.0
                    v, dv = zbl_edges(op.attrs, r, sp[snd], sp[rcv])
                    node_e += np.bincount(rcv, f * v, minlength=N)
                    dEdr += f * dv
            if self.edge_sums and need_grad and (F is not None or W is not None):
                self.rt.sync()
                for name, (op, _, sa, x, R, C, rownode, col, rsum) in self._nd.items():
                    if rsum is None:
                        continue
                    den = self._nd_host[name][0]  # this call's (the _nd entries may come from a recorded call)
                    rbuf, blocks = rsum
                    rows = np.concatenate([np.asarray(rbuf[st: st + Rb], np.float64) for st, Rb in blocks])
                    drho = op.attrs["a"] * (-np.bincount(rownode, rows, minlength=N) / den**2)
                    _, dv = self._radial_col(col, E)
                    dEdr += drho[rcv] * dv  # rho = sum over the receiver's edges of the column
            if need_grad and (F is not None or W is not None):
                g = (dEdr / r)[:, None] * vec  # dE/dvec, vec = pos[rcv] - pos[snd] + shift
                if F is not None:
                    for k in range(3):
                        F[:, k] += np.bincount(snd, g[:, k], minlength=N) - np.bincount(rcv, g[:, k], minlength=N)
                if W is not None:
                    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
                    for k, (i, j) in enumerate(pairs):
                        wk = vec[:, i] * g[:, j] if i == j else 0.5 * (vec[:, i] * g[:, j] + vec[:, j] * g[:, i])
                        W[:, k] += np.bincount(rcv, wk, minlength=N)
        return node_e, F, W

    def _step_impl(self, up: tuple, species: np.ndarray, need_grad: bool):
        """Upload the graph (``up``: arguments of :meth:`_upload`) and evaluate it, as :meth:`_evaluate`.

        Launch plans (``plans``, from 1 to PLAN_MAX_EDGES edges): a step is recorded once per plan key as
        two segments, A (uploads, geometry, forward pass) and B (the late uploads, backward pass, forces),
        split where the host does its late work (sender sort, R1 strided slots). Later steps with the same
        key run the host work in the same order with the device commands dropped (``Runtime.dry``) and
        issue each segment from C in one call: A as soon as the graph arrays are ready, the late work
        while the card runs it, then B. Once a key has been replayed FUSE_AFTER times (``fuse_plans``) and the
        fused recipes prefetched from the disk cache when it was recorded have landed (at most FUSE_WAIT_MAX
        replays), each segment is fused into a few recipes (``Runtime.plan_fuse_greedy``: the longest runs of launches the
        graph compiler accepts as one graph), which removes most per-recipe launch costs; with ``fuse_async`` on a
        background thread while the key replays unfused (_fuse). The first call of a key records it: constant
        uploads do not enter the plan and buffers that grow during it are kept for the plan (#166). Results are
        bitwise those of the normal path."""
        rt = self.rt
        if not self.host_malloc_tuned and up[2] >= self.MALLOC_MIN_EDGES:
            self.host_malloc_tuned = tune_host_malloc()
        if not (self.plans and self._halo is None and self._polar_call is None and need_grad
                and 0 < up[2] < self.PLAN_MAX_EDGES):
            self._upload(*up)
            return self._evaluate(species, need_grad)
        self._replay_last = None
        with rt.dry():
            self._upload(*up)
        key = self._plan_key(species, need_grad)
        hit = self._plans.get(key)
        if hit is not None:
            plan_a, plan_b, snch, (e_op, e_bufs), (Fp, Vp) = self._plan_hit(key, hit)
            rt.replay(plan_a, skip_sync=True)
            with rt.dry():
                self._late_arrays()
            if self.g.get("snch") == snch:
                rt.replay(plan_b, skip_sync=True)
                rt.sync()
                if self._dg_resident:  # md_device's next step may replay this key without the dry pass (#168)
                    self._replay_last = (up, key)
                return self._energies(e_op, e_bufs, species), Fp, Vp
            rt.sync()  # another sender chunk count (rare): run this step on the normal path
            self._upload(*up)
            return self._evaluate(species, need_grad)
        seg = []

        def split():  # called by _run just before the host's late work
            seg.append(rt.record_stop(strict=False))
            rt.record_start()

        self._rec_split = split
        rt.record_start()
        try:
            self._upload(*up)
            res = self._evaluate(species, need_grad)
        except BaseException:
            self._rec_split = None
            for pl in seg + [rt.record_stop(strict=False)]:
                if pl:
                    rt.plan_free(pl)
            rt.sync()
            rt.free_deferred(rt.take_deferred())
            raise
        self._rec_split = None
        seg.append(rt.record_stop(strict=False))
        kept = rt.take_deferred()  # buffers that grew during the recording (the first call of a shape, #166)
        if len(seg) == 2 and all(seg):
            key = self._plan_key(species, need_grad)  # after the recorded step's allocations
            for k in [k for k in self._plans if k[0] != key[0] or len(self._plans) >= self.PLAN_CACHE]:
                self._drop_plan(k)
            self._plans[key] = (seg[0], seg[1], self.g.get("snch"), self._e_out, self._fv_out, 0)
            self._plan_kept[key] = kept
            self._plan_nd[key] = dict(self._nd)
            # read this key's fused recipes from the disk cache while the next calls run (#166); None: nothing to
            # wait for (fusion off now, so a later switch-on fuses at the next replay)
            self._plan_pf[key] = rt.plan_prefetch(seg[0], seg[1]) if self.fuse_plans else None
        else:
            for pl in seg:
                if pl:
                    rt.plan_free(pl)
            rt.free_deferred(kept)  # _evaluate has synchronised the card
        return res

    def _plan_hit(self, key, hit):
        """Book a replay of plan key ``key`` (its entry ``hit``): restore its node_div host data, swap in segments
        fused in the background, start the fusion once the key is reused. Returns (plan A, plan B, sender chunk
        count, energy outputs, force/virial outputs)."""
        rt = self.rt
        plan_a, plan_b, snch, (e_op, e_bufs), (Fp, Vp), n_rep = hit
        # host data of the key's node_div ops (rows, recorded buffers): a replay skips the forward that sets it,
        # so it must be the recording call's, not the last call's that ran its forward (another graph)
        self._nd = dict(self._plan_nd.get(key, self._nd))  # a copy: a later forward replaces this dict's entries
        job = self._fusing.get(key)
        if job is not None and not job[0].is_alive():  # fused in the background: swap the plans in
            del self._fusing[key]
            if job[1]:  # [(fused A or 0, fused B or 0)]; empty if the thread failed (the key stays unfused)
                fa, fb = job[1][0]
                for pl, f in ((plan_a, fa), (plan_b, fb)):
                    if f:
                        rt.plan_free(pl)  # the card is idle: every call ends with a sync
                plan_a, plan_b = fa or plan_a, fb or plan_b
        self._plans[key] = (plan_a, plan_b, snch, (e_op, e_bufs), (Fp, Vp), n_rep + 1)
        if (self.fuse_plans and key in self._plan_pf and n_rep + 1 >= self.FUSE_AFTER
                and (self.fuse_async or n_rep + 1 >= self.FUSE_WAIT_MAX or rt.prefetch_ready(self._plan_pf[key]))):
            # a reused key: its segments become a few recipes (greedy runs that Synapse compiles; about
            # 0.3 s once, so one-off shapes do not pay it). With a warm recipe cache the fused recipes were
            # prefetched when the key was recorded. Fusing in place waits until they have landed (the key
            # replays unfused meanwhile, so a slow file system delays the fusion instead of stalling a step);
            # a background fusion starts at once and its thread waits for the reads itself, so runs of a few
            # dozen calls also fuse when scratch is slow (#166)
            del self._plan_pf[key]
            self._fuse(key, plan_a, plan_b)
            plan_a, plan_b = self._plans[key][:2]  # fused in place unless fuse_async (the old ones are freed)
        return plan_a, plan_b, snch, (e_op, e_bufs), (Fp, Vp)

    def _replay_resident(self, up: tuple, species: np.ndarray):
        """md_device's force step without the dry host pass (#168): replay the plan key of the previous step again
        when nothing that decides it changed: the same upload tuple (topology and reference), u resident on the
        card, no allocation or free of this model's buffers since, no host terms. Returns _step's result, or None
        (then the caller takes _step)."""
        last = self._replay_last
        if (last is None or last[0] is not up or not self._dg_resident or self.host_ops or self.edge_sums
                or last[1][0] != self._alloc_gen()):
            return None
        key = last[1]
        hit = self._plans.get(key)
        if hit is None:
            return None
        plan_a, plan_b, _, (e_op, e_bufs), (Fp, Vp) = self._plan_hit(key, hit)
        self.rt.replay(plan_a, skip_sync=True)
        self.rt.replay(plan_b, skip_sync=True)
        self.rt.sync()
        return self._energies(e_op, e_bufs, species), Fp, Vp

    def _fuse(self, key, plan_a: int, plan_b: int) -> None:
        """Fuse a key's two segments (Runtime.plan_fuse_greedy). With ``fuse_async`` on a background thread, about
        1.3 ms of host work at 108 atoms with prefetched recipes (more with a cold cache, when Synapse compiles the
        recipes): the key keeps replaying its unfused segments, which the thread only reads, and the next call
        after it finishes swaps the fused plans in (#166). Otherwise in place."""
        rt = self.rt

        def work(out):
            out.append([rt.plan_fuse_greedy(pl)[0] for pl in (plan_a, plan_b)])

        if not self.fuse_async:
            res = []
            work(res)
            for pl, f in zip((plan_a, plan_b), res[0]):
                if f:
                    rt.plan_free(pl)
            old = self._plans[key]
            self._plans[key] = (res[0][0] or plan_a, res[0][1] or plan_b) + old[2:]
            return
        out = []
        t = threading.Thread(target=work, args=(out,), name="tm-gaudi-fuse", daemon=True)
        self._fusing[key] = (t, out)
        rt.bg_threads[:] = [x for x in rt.bg_threads if x.is_alive()] + [t]  # joined before the runtime shuts down
        t.start()

    def _join_fusion(self, key) -> None:
        """Wait for a key's background fusion and free its fused plans (the key is being dropped)."""
        job = self._fusing.pop(key, None)
        if job is not None:
            job[0].join()
            for f in (job[1][0] if job[1] else ()):
                if f:
                    self.rt.plan_free(f)

    def _drop_plan(self, key) -> None:
        """Free a plan key's two segments and the buffers its recording kept alive."""
        self._join_fusion(key)
        old = self._plans.pop(key)
        self._plan_nd.pop(key, None)
        self._plan_pf.pop(key, None)
        self.rt.plan_free(old[0])
        self.rt.plan_free(old[1])
        self.rt.free_deferred(self._plan_kept.pop(key, ()))

    def _evaluate(self, species: np.ndarray, need_grad: bool):
        """(per-node energies float64, forces [N, 3] float32 or None, per-node virial [N, 6] float32
        or None), all in the element-sorted order of the current device graph."""
        N = self.g["N"]
        els, starts = _sorted_unique(species, return_index=True)
        self.elem_ranges = [(int(e), int(s0), int(s1)) for e, s0, s1 in zip(els, starts, list(starts[1:]) + [N])]
        res = self._run(species, need_grad)
        if not need_grad:
            return res, None, None
        F, W = self._forces()
        return res(), F, W

    def compute(self, atoms_list, forces: bool = True, stress: bool = True, node_energy: bool = False,
                max_atoms: Optional[int] = None) -> dict:
        """Energies, forces and stresses of one or several ``ase.Atoms``, with the result layout of
        :meth:`turbomace.TurboMACE.compute`: for a single structure ``energy`` is a float and
        ``stress`` (3, 3); for a batch of B structures ``energy`` is (B,), ``stress`` (B, 3, 3) and
        ``forces`` / ``node_energy`` follow the concatenated atoms. Stress follows the engines' rule
        (``turbomace._stress.stress_volume``, #552): any cell spanning a volume above 1e-10 A^3 has
        one, including slabs and molecules in a box; otherwise it is zero. A batch is
        evaluated as one block-diagonal graph; ``max_atoms`` is accepted for compatibility and
        ignored."""
        from ..model import _atoms_sequence

        atoms_list, single = _atoms_sequence(atoms_list)  # a list (a generator could not be repeated)
        return self._retry_oom(lambda: self._compute_once(atoms_list, single, forces, stress, node_energy))

    def _compute_once(self, atoms_list, single, forces, stress, node_energy):
        if self.node_inputs:
            from ..embedding import features_from_atoms

            self.set_features(None, len(atoms_list), features_from_atoms(self.program, atoms_list))
        cells = [np.asarray(a.cell.array, np.float64) for a in atoms_list]
        pbcs = [np.asarray(a.pbc, bool) for a in atoms_list]
        disp = None
        if self.dispersion is not None:
            pos = np.concatenate([a.positions for a in atoms_list]).astype(np.float64)
            sys_in = np.repeat(np.arange(len(atoms_list)), [len(a) for a in atoms_list])
            disp = (pos, self.species_of(np.concatenate([a.numbers for a in atoms_list])), sys_in,
                    self.dispersion.charges_from_atoms(atoms_list))
        if len(atoms_list) == 1:
            perm, sp, up = self._graph_host(atoms_list[0])
            system = np.zeros(len(perm), np.int64)
            return self._finish(perm, sp, up, system, cells, pbcs, forces, stress, node_energy, single, disp)
        from ..neighbors import build_graph

        g, cells, pbcs = build_graph(atoms_list, self.r_max, self.species_of)
        return self._compute_built(atoms_list, g, cells, pbcs, forces, stress, node_energy, single, disp=disp)

    def compute_pipelined(self, batches, **kwargs):
        """Evaluate a sequence of batches (each an ``ase.Atoms`` or a list of them, as for :meth:`compute`)
        with this model and a second copy of it (same program and options, own buffers), alternating
        between two threads, so that the host work of one batch (neighbour lists, graph arrays, sorts)
        overlaps the card's work on the other. Yields the results in order. The runtime keeps dry mode
        and command recording per thread and serialises node creation; the card runs one recipe at a time
        either way. Useful for many small structures, where a batch is bound by its host work."""
        from concurrent.futures import ThreadPoolExecutor

        if self._twin is None:
            self._twin = GaudiModel(self.program, **self._init_kwargs)
        for k in ("fuse_plans", "node_buckets", "live_edges", "reuse_topology"):
            setattr(self._twin, k, getattr(self, k))
        models = (self, self._twin)
        with ThreadPoolExecutor(1) as e0, ThreadPoolExecutor(1) as e1:
            ex = (e0, e1)
            futs = [ex[i % 2].submit(models[i % 2].compute, b, **kwargs) for i, b in enumerate(batches)]
            for f in futs:
                yield f.result()

    # attributes the batched drivers (turbomace.md, turbomace.relax) and torch-sim read: tensors stay on the
    # host (there is no torch device for the card), no dispersion or polar terms
    is_cuda = False
    is_metal = False
    is_polar = False
    # atoms per batch in the drivers (their CPU default is 4096); the card's memory is the limit
    default_max_atoms = 1 << 17

    @property
    def engine(self):
        """The drivers call ``model.engine.set_present_elements``; the Gaudi model builds its element tables
        per element set on demand, so it is its own engine."""
        return self

    def memory_report(self) -> dict:
        """Device bytes held in named buffers: ``total``, ``by_owner`` (the model's own buffers, each conv,
        contraction and linear) and ``buffers`` (``owner/name`` to bytes). Recipe workspaces and kernel
        binaries are not included."""
        owners, seen = [("model", self.buf)], {id(self.buf)}
        for kind, op, obj, _ in self.steps:
            parts = [obj] + [getattr(obj, k) for k in ("conv", "lin", "sym") if hasattr(obj, k)]
            for o in parts:
                b = getattr(o, "buf", None)
                if b is not None and id(b) not in seen:
                    seen.add(id(b))
                    owners.append((f"{type(o).__name__}:{op.output}", b))
        bufs = {f"{o}/{name}": int(n) for o, b in owners for name, (_, n) in b.bufs.items()}
        by_owner = {o: int(sum(int(n) for _, n in b.bufs.values())) for o, b in owners}
        return {"total": sum(bufs.values()), "by_owner": by_owner, "buffers": bufs}

    @property
    def spline_error(self) -> float:
        """Largest relative error of the float32 radial spline table at interval midpoints (every 64th
        interval, columns normalised by their maximum), against the exact radial MLP; measured once, as
        the other engines' ``spline_error`` (a sampled diagnostic, not a bound on energies or forces)."""
        if self._spline_err is None:
            op = [o for o in self.program.ops if o.op == "radial"][0]
            ex = ReferenceExecutor(self.program)
            k = np.arange(1, self.n_int, 64)
            r = (k + 0.5) * self.h
            with torch.no_grad(), _one_torch_thread():
                z = torch.zeros(len(r), dtype=torch.long)
                exact = ex.op_radial(op, {"r": torch.as_tensor(r)}, species=z, snd=z, rcv=z).numpy()
            c = self._spline_rows.astype(np.float64)  # [n, 4, n_out] as stored on the card
            approx = c[:, 0] + 0.5 * c[:, 1] + 0.25 * c[:, 2] + 0.125 * c[:, 3]
            scale = np.maximum(np.abs(exact).max(0), 1e-30)
            self._spline_err = float((np.abs(approx - exact) / scale).max())
        return self._spline_err

    def _alloc_gen(self) -> int:
        """Allocation generation of this model: changes with every allocation or free of its device buffers (its
        own, its convs', contractions' and linears', card D3's) and every new pinned host array. Recorded plans
        hold only these addresses, so a plan stays valid while it is unchanged, whatever other models on the
        runtime allocate (the twin of compute_pipelined, a second model in one process: #179). A sum of
        counters that only grow, so it changes whenever one of them does."""
        if self._gen_bufs is None:
            seen = {id(b) for b in self._all_buffers()}
            self._gen_bufs = self._all_buffers() + [c.buf for c in self.conv_list if id(c.buf) not in seen]
        return self._pin_gen + sum(b.gen for b in self._gen_bufs)

    def _all_buffers(self):
        seen, out = set(), []
        for b in [self.buf] + [getattr(o, "buf", None) for _, _, obj, _ in self.steps
                               for o in [obj] + [getattr(obj, k) for k in ("conv", "lin", "sym") if hasattr(obj, k)]]:
            if b is not None and id(b) not in seen:
                seen.add(id(b))
                out.append(b)
        return out

    def _notice(self, msg: str) -> None:
        """Record a fallback and emit it once per model as a :class:`turbomace.TurboMACEWarning`."""
        if msg not in self.notices:
            import warnings

            from .._warn import TurboMACEWarning

            self.notices.append(msg)
            warnings.warn(msg, TurboMACEWarning, stacklevel=4)

    def _retry_oom(self, call):
        """``call()``; if it runs out of device memory, release the workspace and repeat it once (#403).

        Buffers never shrink, and the first call of a new launch-plan key keeps the buffers that grew while it
        recorded (``Runtime.defer_free``), so after larger or differently shaped batches a call that fits on its own
        can fail. The repeat runs with only what it needs. It is made only when the release freed memory that was
        held before the call (a batch too large for the card fails once, and the batched drivers' back-off takes
        over), not inside another entry point's call, and not under a halo (the other ranks are mid-exchange).
        ``oom_retry = False`` turns it off."""
        if self._oom_depth or not self.oom_retry or self._halo is not None:
            return call()
        held = self.rt.held
        self._oom_depth += 1
        try:
            try:
                return call()
            except GaudiOutOfMemory:
                self.release_workspace()  # also when the error came from outside _step (card D3)
                if self.rt.held >= held:
                    raise
            self._notice("Gaudi: a call ran out of device memory with workspace kept from earlier calls; the "
                         "workspace was released and the call repeated (launch plans are recorded again)")
            return call()
        finally:
            self._oom_depth -= 1

    def release_workspace(self) -> int:
        """Free the device workspaces and per-graph arrays (they are allocated again by the next call), after
        waiting for the card; weights and tables stay. Also drops launch plans and the stored skin-list
        grouping. Returns the bytes freed. Called automatically after a device out-of-memory error."""
        self.rt.sync()
        freed = sum(b.release() for b in self._all_buffers())
        for key in list(self._plans):
            self._drop_plan(key)
        self._plan_pf.clear()
        self._topo = None
        self._shift_cache = None
        self.g = None
        if self._d3_card is not None:
            self._d3_card.reset()  # its lists lived in the freed buffers
        return freed

    def set_present_elements(self, elements) -> None:
        """No-op: the element-only values are evaluated (and cached) per element set when first needed."""

    # ------------------------------------------------------------------ domain decomposition (#178)
    halo_host = True  # set_halo takes host tensors (DomainSystem passes them instead of device pointers)
    halo_dtype = "float32"  # the features exchanged per layer

    @property
    def halo_width(self) -> int:
        """Values per atom of the widest conv input exchanged per layer (sizes DomainSystem's buffers)."""
        w = [sum((2 * l + 1) * C for C, l in self.bmeta[x]) for kind, _, _, x in self.steps
             if kind in ("fused", "conv") and x not in self.species_vals]
        return max(w, default=1)

    def set_owned_rows(self, n_owned: int, n_total: int) -> None:
        """Atoms ``0 .. n_owned-1`` of the domain graphs are this domain's own, the rest ghosts: while a halo is set
        (:meth:`set_halo`), only owned atoms get an energy seed, so forces on ghosts are the owned atoms' energy
        derivatives, for their owners to add. Calls without a halo seed every atom."""
        self._n_owned = int(n_owned)

    def prepare_graph(self, species, system, sender, receiver, shifts, n_systems: int, version: int) -> None:
        """Keep a graph (int32 image indices as ``shifts``, used with ``cells``) for :meth:`compute_torch` calls
        that pass ``sender = receiver = shifts = None`` with the same ``version`` (DomainSystem)."""
        import torch

        sh = shifts if isinstance(shifts, torch.Tensor) else torch.as_tensor(np.asarray(shifts))
        if sh.is_floating_point():  # the CPU neighbour list returns float image indices
            sh = torch.round(sh).to(torch.int64)
        self._prepared = (species, system, sender, receiver, sh, int(n_systems), int(version))

    def set_halo(self, send_off, send_idx, recv_off, recv_idx, sendbuf, recvbuf, exchange, cap=None,
                 transport=None) -> None:
        """Exchange ghost rows with the neighbouring domains during the next calls (until :meth:`clear_halo`).

        ``send_idx``: owned atoms to send, direction by direction (``send_off`` offsets); ``recv_idx``: the ghost
        atoms, direction by direction (``recv_off``). Before every conv whose input is not a species value, the
        send rows of its input go into ``sendbuf`` (rows of ``w`` values, ``w`` a column chunk) and
        ``exchange(0, w)`` must leave the ghosts' rows in ``recvbuf``; after that conv's backward, the ghost rows'
        gradients go into ``sendbuf`` (by ``recv_off``) and ``exchange(1, w)`` must leave the owners' share in
        ``recvbuf`` (by ``send_off``), which is added to the owned rows (the ghost rows are then zeroed).
        The buffers are float32 host tensors or arrays. ``cap`` (values; default the smaller buffer's size): a round
        moves ``cap // max(send rows, ghost rows)`` columns. DomainSystem passes its rows across all ranks times the
        chunk width, so every rank exchanges the same chunks; chunks sized from a rank's own rows gave ranks with
        more halo rows an extra round, and the exchange hung (#120). With a configured HCCL ``transport``
        (#433), whole vector chunks go directly between cards on the compute stream. Other layers still
        use these host buffers."""
        def host(t, dtype):
            return t.detach().cpu().numpy().astype(dtype, copy=False) if hasattr(t, "detach") else np.asarray(t, dtype)

        if self.dispersion is not None:  # host/card D3 would run over owned atoms and ghosts alike
            raise NotImplementedError("domain decomposition with dispersion is not supported on Gaudi")
        sb = sendbuf.numpy() if hasattr(sendbuf, "numpy") else np.asarray(sendbuf)
        rb = recvbuf.numpy() if hasattr(recvbuf, "numpy") else np.asarray(recvbuf)
        if sb.dtype != np.float32 or rb.dtype != np.float32:
            raise TypeError("set_halo needs float32 exchange buffers")
        self._halo = {"send_idx": host(send_idx, np.int64), "recv_idx": host(recv_idx, np.int64), "sendbuf": sb,
                      "recvbuf": rb, "exchange": exchange, "send_off": list(send_off), "recv_off": list(recv_off),
                      "transport": transport,
                      "cap": int(min(sb.size, rb.size) if cap is None else min(int(cap), sb.size, rb.size))}

    def clear_halo(self) -> None:
        self._halo = None
        self._halo_rows = None
        self._halo_perm = None

    def _halo_device_rows(self, perm: np.ndarray):
        """(send rows, ghost rows, owned seed mask over the device nodes) for the current graph: input atom i is
        device node ``sel[inv[i]]`` (element-sorted order, then node padding)."""
        N = self.g["N"]
        inv = np.empty(len(perm), np.int64)
        inv[perm] = np.arange(len(perm))
        dev = inv if self._node_sel is None else np.asarray(self._node_sel, np.int64)[inv]
        n_own = self._n_owned if self._n_owned is not None else len(perm)
        mask = np.zeros(N, np.float32)
        mask[dev[:n_own]] = 1.0
        if self._halo is None:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), mask
        return dev[self._halo["send_idx"]], dev[self._halo["recv_idx"]], mask

    def _halo_blocks(self, name: str, host: np.ndarray):
        """Views [N, 2l+1, C] of a node value's blocks in a host copy of its device layout (TPC order [C, N*(2l+1)]:
        the C channels of each (node, m) row are contiguous)."""
        N, out = self.g["N"], []
        for b, (C, l) in enumerate(self.bmeta[name]):
            o = self._boff(name, b)
            out.append(host[o:o + C * N * (2 * l + 1)].reshape(N, 2 * l + 1, C))
        return out

    def _halo_rows_of(self, blocks, rows):
        """[len(rows), width] float32: the given nodes' values, block by block."""
        return np.concatenate([v[rows].reshape(len(rows), v.shape[1] * v.shape[2]) for v in blocks], axis=1)

    def _halo_move(self, kind: int, rows_out: np.ndarray, n_in: int) -> np.ndarray:
        """Send ``rows_out`` [n, W] through the exchange in column chunks that fit the buffers; [n_in, W] back."""
        h = self._halo
        sb, rb = h["sendbuf"], h["recvbuf"]
        n_out, W = rows_out.shape
        rows = max(h["send_off"][-1], h["recv_off"][-1], 1)  # as DomainSystem sized the cap (not this call's n_out)
        cw = max(1, min(W, h["cap"] // rows))
        back = np.empty((n_in, W), np.float32)
        for c0 in range(0, W, cw):
            w = min(cw, W - c0)
            sb[:n_out * w] = rows_out[:, c0:c0 + w].reshape(-1)
            h["exchange"](kind, w)
            back[:, c0:c0 + w] = rb[:n_in * w].reshape(n_in, w)
        return back

    def _halo_forward(self, name: str, addr: int) -> None:
        """Fill the ghost rows of conv input ``name`` (device buffer ``addr``) from their owners."""
        if self._halo.get("transport") is not None:
            from .halo import _move

            if _move(self, name, addr, backward=False):
                return
        rt = self.rt
        send_rows, ghost_rows, _ = self._halo_rows
        rt.sync()
        host = self._pinned("halo", self._size(name), np.float32)  # pinned: about 4x faster copies than pageable
        rt.d2h(addr, host)
        blocks = self._halo_blocks(name, host)
        got = self._halo_move(0, self._halo_rows_of(blocks, send_rows), len(ghost_rows))
        c0 = 0
        for v in blocks:
            _, d, C = v.shape
            v[ghost_rows] = got[:, c0:c0 + d * C].reshape(len(ghost_rows), d, C)
            c0 += d * C
        runs = self._halo_runs(ghost_rows)
        if runs is None:
            rt.h2d(host, addr)
            return
        # only the ghost rows changed: upload their runs (ghosts follow the owned atoms of each element, so a few
        # contiguous runs per block) instead of the whole value
        for b, v in enumerate(blocks):
            row = v.shape[1] * v.shape[2]
            o = self._boff(name, b)
            for r0, r1 in runs:
                rt.h2d(host[o + r0 * row:o + r1 * row], addr + 4 * (o + r0 * row))

    def _halo_runs(self, rows: np.ndarray, most: int = 64):
        """Contiguous runs [(start, end)] of the sorted device rows, or None when there are more than ``most``."""
        if not len(rows):
            return []
        r = np.sort(rows)
        cut = np.flatnonzero(np.diff(r) != 1) + 1
        if len(cut) >= most:
            return None
        starts, ends = np.r_[r[0], r[cut]], np.r_[r[cut - 1] + 1, r[-1] + 1]
        return list(zip(starts.tolist(), ends.tolist()))

    def _halo_backward(self, name: str, addr: int) -> None:
        """Send the ghost rows of the gradient of conv input ``name`` to their owners, add what comes back to the
        owned rows (an atom sent in several directions gets each share), then zero the ghost rows."""
        if self._halo.get("transport") is not None:
            from .halo import _move

            if _move(self, name, addr, backward=True):
                return
        rt = self.rt
        send_rows, ghost_rows, _ = self._halo_rows
        rt.sync()
        host = self._pinned("halo", self._size(name), np.float32)  # pinned: about 4x faster copies than pageable
        rt.d2h(addr, host)
        blocks = self._halo_blocks(name, host)
        back = self._halo_move(1, self._halo_rows_of(blocks, ghost_rows), len(send_rows))
        off = self._halo["send_off"]
        c0 = 0
        for v in blocks:
            _, d, C = v.shape
            part = back[:, c0:c0 + d * C].reshape(len(send_rows), d, C)
            for k in range(len(off) - 1):  # rows are unique within a direction: a plain indexed add per direction
                if off[k + 1] > off[k]:
                    v[send_rows[off[k]:off[k + 1]]] += part[off[k]:off[k + 1]]
            v[ghost_rows] = 0.0
            c0 += d * C
        rt.h2d(host, addr)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems: int,
                      version: int = -1, forces: bool = True, virial: bool = True, features=None,
                      node_energy: bool = False, *, check_geometry: bool = False, cells=None, pbc=None,
                      atomic_numbers=None, total_charges=None, total_spins=None, external_fields=None,
                      host_cells=None):
        """:meth:`turbomace.TurboMACE.compute_torch` for the card, on CPU tensors (host memory; the card is
        reached through the runtime, not a torch device). ``species`` are model element indices, edges
        give vectors ``pos[receiver] - pos[sender] + shift`` with Cartesian float64 ``shifts`` or, with
        ``cells``, int32 image indices of the receiver's system. A graph with ``version`` >= 0 keeps its
        grouping until the version changes (a Verlet-skin list), and only the edges inside r_max are
        evaluated (``live_edges``). Returns float64 CPU tensors ``energy`` (S,), ``forces`` (N, 3),
        ``dE_dstrain`` (S, 3, 3) and ``node_energy`` (N,) as requested. Geometry is always checked
        (``check_geometry`` is accepted for compatibility). ``host_cells``: a float64 host copy of ``cells`` with
        the same values (main's MD and relaxation drivers pass it to the dispersion correction while the cell is
        fixed); the dispersion reads it instead of ``cells``."""
        import torch

        if total_spins is not None or external_fields is not None:
            raise NotImplementedError("polar inputs are not supported by the Gaudi backend")
        if features is not None and not self.node_inputs:
            raise ValueError("features given to a model without a joint embedding")
        if sender is None or receiver is None or shifts is None:
            if self._prepared is None or (version >= 0 and self._prepared[6] != version):
                raise ValueError("compute_torch without edges needs prepare_graph with the same version first")
            _, _, sender, receiver, shifts, _, _ = self._prepared

        def host(t, dtype):
            a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
            return np.ascontiguousarray(a, dtype=dtype)

        S = int(n_systems)
        pos = host(positions, np.float64).reshape(-1, 3)
        sp = host(species, np.int32)
        sys_ = host(system, np.int64)
        snd, rcv = host(sender, np.int32), host(receiver, np.int32)
        # Cartesian shifts equal to the last call's give the same (private) array object: the stored skin-list
        # grouping re-permutes its shifts only when that object changes (_graph_edges_host). They are compared by
        # value, because the drivers form a new shift tensor every step even when the cell is fixed: matching by
        # identity re-permuted 334k shifts on every step of a relaxation (9.4 ms at 4,284 atoms, #409); the
        # comparison costs about 1 ms there. An unchanged tensor (same object and version) skips it.
        # Integer images also depend on the receiver-to-system map. Keep the objects alive for
        # identity checks. Inference tensors and NumPy inputs can change without a version bump.
        images = isinstance(shifts, torch.Tensor) and not shifts.is_floating_point()
        inputs = (shifts, cells, system, receiver) if images else (shifts,)
        tracked = all(isinstance(t, torch.Tensor) and not t.is_inference() for t in inputs)
        key = tuple(t._version for t in inputs) if tracked else None
        last = self._shift_cache
        if (last is not None and key is not None and last[0] == key
                and all(x is y for x, y in zip(last[1], inputs))):
            sh = last[2]
        else:
            sh = host(shifts, np.int64 if images else np.float64).reshape(-1, 3)
            if images:  # image indices: Cartesian shifts from the receiver's cell
                if cells is None:
                    raise ValueError("integer shifts need cells")
                c = host(cells, np.float64).reshape(-1, 3, 3)
                sh = np.einsum("ei,eij->ej", sh.astype(np.float64), c[sys_[rcv]])
            if last is not None and last[2].shape == sh.shape and np.array_equal(last[2], sh):
                sh = last[2]
            else:
                sh = np.array(sh, np.float64, order="C")  # a private copy: the caller may reuse its tensor's memory
            self._shift_cache = (key, inputs if tracked else (), sh)
        disp = None
        if self.dispersion is not None:
            dcells = cells if host_cells is None else host_cells
            disp = (None if dcells is None else host(dcells, np.float64), None if pbc is None else host(pbc, bool),
                    total_charges)
        res = self._compute_arrays(pos, sp, sys_, snd, rcv, sh, S, int(version), forces, virial, node_energy, features,
                                   disp)
        return {k: torch.from_numpy(v) for k, v in res.items()}

    def compute_graph(self, g, forces: bool = True, virial: bool = True, node_energy: bool = False,
                      features=None, *, cells=None, pbc=None, atomic_numbers=None, total_charges=None) -> dict:
        """:meth:`turbomace.TurboMACE.compute_graph` on the card: a prebuilt ``turbomace.model.Graph``
        (input atom order, any edge order, Cartesian shifts) to float64 arrays ``energy`` (S,),
        ``forces`` (N, 3), ``dE_dstrain`` (S, 3, 3) and ``node_energy`` (N,) as requested."""
        if features is not None and not self.node_inputs:
            raise ValueError("features given to a model without a joint embedding")
        f64, i32 = np.float64, np.int32
        return self._compute_arrays(np.ascontiguousarray(g.positions, f64).reshape(-1, 3),
                                    np.ascontiguousarray(g.species, i32), np.ascontiguousarray(g.system, np.int64),
                                    np.ascontiguousarray(g.sender, i32), np.ascontiguousarray(g.receiver, i32),
                                    np.ascontiguousarray(g.shifts, f64).reshape(-1, 3), int(g.n_systems),
                                    int(getattr(g, "version", -1)), forces, virial, node_energy, features,
                                    None if self.dispersion is None else (cells, pbc, total_charges))

    def _start_dispersion(self, positions, species, system, S, version, cells, pbc, total_charges, forces: bool,
                          virial: bool, node_energy: bool):
        """Start the host D3/D4 of a call on a thread (#191): it runs while the card runs the network (the native
        contexts release the GIL), into its own float64 arrays; :meth:`_join_dispersion` adds them to the outputs.
        Returns the job (thread, outputs, error holder)."""
        N = len(positions)
        outs = (np.zeros(S), np.zeros((N, 3)) if forces else None, np.zeros((S, 3, 3)) if virial else None,
                np.zeros(N) if node_energy else None)
        err = []
        pos = np.ascontiguousarray(positions, dtype=np.float64)
        if self._d3_card is not None:
            return self._start_d3_card(pos, species, system, S, cells, pbc, forces, virial, node_energy, outs, err)

        def work():
            try:
                self._add_dispersion(pos, species, system, S, version, cells, pbc, total_charges, *outs)
            except BaseException as exc:  # re-raised by _join_dispersion
                err.append(exc)

        t = threading.Thread(target=work, name="tm-gaudi-dispersion", daemon=True)
        t.start()
        return t, outs, err

    def _start_d3_card(self, pos, species, system, S, cells, pbc, forces, virial, node_energy, outs, err):
        """:meth:`_start_dispersion` on the card (gaudi/d3.py): each system's lists, CN kernel and weights now,
        and its pair and CN-reverse kernels queued before the network's step; the job's ``join`` collects
        the results into ``outs``."""
        sp = np.asarray(species, np.int64)
        sys_ = np.asarray(system, np.int64)
        cells = np.asarray(cells, np.float64).reshape(S, 3, 3)
        pbc = np.broadcast_to(np.asarray(pbc, bool), (S, 3)) if np.ndim(pbc) == 1 else np.asarray(pbc, bool)
        members = [np.flatnonzero(sys_ == s) for s in range(S)] if S > 1 else [np.arange(len(pos))]
        d3 = self._d3_card
        handles = [d3.launch(s, pos[idx], sp[idx], cells[s], pbc[s], forces, virial, node_energy) if len(idx) else None
                   for s, idx in enumerate(members)]

        class _Job:
            @staticmethod
            def join():
                try:
                    energy, F, W, NE = outs
                    for s, (idx, h) in enumerate(zip(members, handles)):
                        if h is None:
                            continue
                        r = d3.finish(h)
                        energy[s] += r["energy"]
                        if F is not None:
                            F[idx] += r["forces"]
                        if W is not None:
                            W[s] += r["dE_dstrain"]
                        if NE is not None:
                            NE[idx] += r["node_energy"]
                except BaseException as exc:  # re-raised by _join_dispersion
                    err.append(exc)

        return _Job, outs, err

    @staticmethod
    def _join_dispersion(job, energy, F, W, NE) -> None:
        """Wait for :meth:`_start_dispersion` and add its terms to the outputs in place."""
        t, (e, f, w, ne), err = job
        t.join()
        if err:
            raise err[0]
        energy += e
        for dst, src in ((F, f), (W, w), (NE, ne)):
            if dst is not None and src is not None:
                dst += src

    def _add_dispersion(self, positions, species, system, S, version, cells, pbc, total_charges, energy, F, W, NE):
        """Add each system's host D3/D4 dispersion (float64, input atom order) to the outputs in place: energy (S,),
        forces (N, 3), dE/dstrain (S, 3, 3) and node energies (N,), each optional but the energy."""
        state = self._dispersion_state
        contexts, host_cells, host_pbc = state.prepare(np.asarray(species, np.int64), np.asarray(system, np.int64),
                                                       S, version, cells, pbc, None, total_charges)
        for name, a in (("energy", energy), ("forces", F), ("virial", W), ("node_energy", NE)):
            if a is not None and not (a.dtype == np.float64 and a.flags.c_contiguous):
                raise ValueError(f"dispersion output {name} must be float64 and C-contiguous")
        state.add_host(contexts, host_cells, host_pbc, np.ascontiguousarray(positions, dtype=np.float64),
                       energy, F, W, NE)

    def _compute_arrays(self, pos, sp, sys_, snd, rcv, sh, S, version, forces, virial, node_energy,
                        features=None, disp=None) -> dict:
        """compute_torch / compute_graph on host arrays (model species, Cartesian shifts)."""
        return self._retry_oom(lambda: self._compute_arrays_once(pos, sp, sys_, snd, rcv, sh, S, version, forces,
                                                                 virial, node_energy, features, disp))

    def _compute_arrays_once(self, pos, sp, sys_, snd, rcv, sh, S, version, forces, virial, node_energy,
                             features=None, disp=None) -> dict:
        N = len(pos)
        if not (len(sp) == N and len(sys_) == N and len(snd) == len(rcv) == len(sh)):
            raise ValueError("inconsistent positions, species, system or edge array lengths")
        perm, sp_sorted, up = self._graph_edges_host(pos, sp, snd, rcv, sh, version=version)
        # device rows of the owned atoms and of the halo, made in _run once the device graph (self.g) exists
        self._halo_perm = perm if self._halo is not None else None  # owned-only seed only while a halo is set
        if self._polar_call is not None:
            self._polar_call.geometry = (perm, pos, sp, sys_)
        if self.node_inputs:
            self.set_features(sys_[perm], S, features)
        job = None
        if disp is not None:  # host D3/D4 in input atom order, overlapped with the card's step
            cells, pbc, charges = disp
            job = self._start_dispersion(pos, sp, sys_, S, version, cells, pbc, charges, forces, virial, node_energy)
        try:
            node_e, F, W = self._step(up, sp_sorted, forces or virial)
        except BaseException:
            if job is not None:
                job[0].join()
            raise
        if self._node_sel is not None:
            node_e, F, W = (x[self._node_sel] if x is not None else None for x in (node_e, F, W))
        sys_sorted = sys_[perm]
        out = {"energy": np.bincount(sys_sorted, node_e, minlength=S).astype(np.float64)}
        if forces:
            f = np.empty((N, 3))
            f[perm] = F
            out["forces"] = f
        if virial:
            w = np.stack([np.bincount(sys_sorted, W[:, k].astype(np.float64), minlength=S) for k in range(6)], 1)
            m = np.empty((S, 3, 3))
            m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = w[:, 0], w[:, 1], w[:, 2]
            m[:, 1, 2] = m[:, 2, 1] = w[:, 3]
            m[:, 0, 2] = m[:, 2, 0] = w[:, 4]
            m[:, 0, 1] = m[:, 1, 0] = w[:, 5]
            out["dE_dstrain"] = m
        if node_energy:
            e = np.empty(N)
            e[perm] = node_e
            out["node_energy"] = e
        if job is not None:
            self._join_dispersion(job, out["energy"], out.get("forces"), out.get("dE_dstrain"), out.get("node_energy"))
        return out

    def _compute_built(self, atoms_list, g, cells, pbcs, forces, stress, node_energy, single, features=None,
                       atom_virial=False, disp=None):
        """Evaluate a prebuilt graph (``turbomace.model.Graph``: input atom order, any edge order,
        Cartesian shifts; e.g. from the ASE calculator's skin list) like :meth:`compute`. ``features``: those of
        ``atoms_list`` when the caller has read them already (the ASE calculator, as for ``TurboMACE``)."""
        if atom_virial:  # the ASE calculator asks only when _check_atom_virial exists (#477)
            raise NotImplementedError("per-atom virials are not available on the Gaudi backend")
        return self._retry_oom(lambda: self._compute_built_once(atoms_list, g, cells, pbcs, forces, stress,
                                                                node_energy, single, disp, features))

    def _compute_built_once(self, atoms_list, g, cells, pbcs, forces, stress, node_energy, single, disp=None,
                            features=None):
        if self.node_inputs:  # the ASE calculator's path: charge and spin from atoms.info, as compute() reads them
            from ..embedding import features_from_atoms

            if features is None:
                features = features_from_atoms(self.program, atoms_list)
            self.set_features(None, len(atoms_list), features)
        batch = len(cells) > 1
        perm, sp, up = self._graph_edges_host(g.positions, g.species, g.sender, g.receiver, g.shifts,
                                              version=-1 if batch else int(getattr(g, "version", -1)),
                                              pad_nodes=self.node_buckets is True or (self.node_buckets == "batch"
                                                                                      and batch))
        system = np.asarray(g.system, np.int64)[perm]
        if disp is None and self.dispersion is not None:
            disp = (np.asarray(g.positions, np.float64), np.asarray(g.species), np.asarray(g.system, np.int64),
                    self.dispersion.charges_from_atoms(atoms_list))
        return self._finish(perm, sp, up, system, cells, pbcs, forces, stress, node_energy, single, disp)

    def _finish(self, perm, sp, up, system, cells, pbcs, forces, stress, node_energy, single, disp=None):
        B = len(cells)
        self._halo_perm = None  # ASE/batch path: every node seeded (no domain decomposition)
        self._feat_sys = system  # sorted order, real nodes (joint embedding)
        job = None
        if disp is not None:  # host D3/D4, input atom order, overlapped with the card's step
            pos, sp_in, sys_in, charges = disp
            job = self._start_dispersion(pos, sp_in, sys_in, B, -1, np.asarray(cells), np.asarray(pbcs), charges,
                                         forces, stress, node_energy)
        try:
            node_e, F, W = self._step(up, sp, forces or stress)
        except BaseException:
            if job is not None:
                job[0].join()
            raise
        if self._node_sel is not None:  # padded graph (_pad_nodes): the real nodes only
            sel = self._node_sel
            node_e = node_e[sel]
            F = F[sel] if F is not None else None
            W = W[sel] if W is not None else None
        out = {"energy": np.bincount(system, node_e, minlength=B)}
        N = len(perm)
        if node_energy:
            e = np.empty(N)
            e[perm] = node_e
            out["node_energy"] = e
        if forces:
            f = np.empty((N, 3))
            f[perm] = F
            out["forces"] = f
        m = None
        if stress:
            w = np.stack([np.bincount(system, W[:, k].astype(np.float64), minlength=B) for k in range(6)], 1)
            m = np.stack([np.array([[x[0], x[5], x[4]], [x[5], x[1], x[3]], [x[4], x[3], x[2]]]) for x in w])
        if job is not None:  # host D3/D4, input atom order (forces and node energies were scattered above)
            self._join_dispersion(job, out["energy"], out.get("forces"), m, out.get("node_energy"))
        if stress:
            st = np.zeros((B, 3, 3))
            for s_, (cell, pbc) in enumerate(zip(cells, pbcs)):
                vol = stress_volume(cell, pbc, self.is_polar)  # any cell with a positive volume, as the engines (#552)
                if vol:
                    st[s_] = m[s_] / vol
            out["stress"] = st
        if single:
            out = {k: (float(v[0]) if k == "energy" else v[0] if k == "stress" else v) for k, v in out.items()}
        return out
