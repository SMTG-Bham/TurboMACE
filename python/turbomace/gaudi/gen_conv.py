"""Generate a model-specialised Gaudi2 TPC-C kernel for the TurboMACE conv forward pass.

Prototype of the engine's conv code generator (experiment E3). For one exported ``conv`` op it emits
a kernel with every CG coefficient, block offset and loop trip count fixed at compile time.

Math (channelwise "uvu" tensor product, aggregated over each receiver's edges)::

    out[n][bo][M][u] = sum_{e: rcv(e)=n} sum_{k: out_block=bo} sum_{(M,m1,m2) in CG_k}
                       cg * H[snd(e)][bi][m1][u] * Y[e][sh_off+m2] * R[e][w_off+u]

Kernel design (the result of the sweep in the Gaudi report linked from docs/guide/gaudi.md; the variants that lost are in the
git history of this file):

  * One index-space member per chunk of receivers covers every instruction and every 64-channel block,
    so per-edge scalars (sender, spline interval, harmonics) and the CG.Y products are formed once
    per edge.
  * Output accumulators live in vector local memory (VLM); each is read and written once per edge.
    The first ``reg_acc`` of them can stay in registers instead.
  * Every pair accumulates with an explicit vector-scalar MAC (tpc-clang does not contract a*b+c).
  * Every tensor coordinate is a loop-variant base plus an immediate. Coordinates with a constant
    part per load are hoisted by the compiler and spilled to scalar local memory.
  * ``prefetch`` loads the next edge's scalars while the current edge computes. With precomputed R
    it also loads the next edge's sender rows and first R rows; the spline kernel has no registers to
    spare for those (13.8 vs 14.1 ns/edge with them).

Device layouts (dims fastest first, float32 unless noted)::

    H       [C, N*rows_in]   block b, node n, component m -> row N*roff_b + n*(2l_b+1) + m
    out     [C, N*rows_out]  same convention for the output irreps
    Y       [16, E]          real spherical harmonics, component normalisation
    table   [64, n_int*n_blocks*4]  radial="spline": cubic coefficients A..D,
                             row (interval*n_blocks + block)*4 + coefficient, block = 64 columns
    erow    [E] int32, et [E]       radial="spline": spline interval and offset t in [0, 1)
    R       [64, E*n_blocks]        radial="input": precomputed radial weights, row e*n_blocks + block
    snd     [E] int32           sender of each edge; edges are sorted by receiver
    rptr    [N+1] int32         CSR offsets by receiver
    chunks  [n_chunks+1] int32  receiver ranges, balanced by edge count on the host

Index space: one dimension, the chunks.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class Instr:
    """One coupling path of a conv: input and output block, harmonic and radial offsets, and its CG coefficients."""

    in_block: int
    out_block: int
    sh_off: int
    w_off: int
    triples: List[Tuple[int, int, int, float]]  # (M, m1, m2, cg)


@dataclass
class ConvSpec:
    """Channels, irreps blocks and coupling paths of one conv op (:func:`spec_from_program`)."""

    C: int
    in_l: List[int]   # l of each input block
    out_l: List[int]  # l of each output block
    instrs: List[Instr]
    col0: int = 0     # first radial column of this conv in the table

    @property
    def roff_in(self) -> List[int]:
        return _offsets(self.in_l)

    @property
    def roff_out(self) -> List[int]:
        return _offsets(self.out_l)

    @property
    def rows_in(self) -> int:
        return sum(2 * l + 1 for l in self.in_l)

    @property
    def rows_out(self) -> int:
        return sum(2 * l + 1 for l in self.out_l)

    @property
    def n_cols(self) -> int:
        """Radial columns used by this conv."""
        return max(i.w_off for i in self.instrs) + self.C - self.col0


def _offsets(ls: Sequence[int]) -> List[int]:
    out, acc = [], 0
    for l in ls:
        out.append(acc)
        acc += 2 * l + 1
    return out


def _f(x: float) -> str:
    return repr(float(x)) + "f"


def spec_from_program(program, op_index: int) -> ConvSpec:
    """Build a ConvSpec from an exported program's conv op."""
    op = program.ops[op_index]
    if op.op != "conv":
        raise ValueError(f"op {op_index} is {op.op}, not conv")
    attr = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
    ir_in, ir_out, ins = attr(op.attrs["irreps_in"]), attr(op.attrs["irreps_out"]), attr(op.attrs["instructions"])
    muls = {m for m, _, _ in ir_in} | {m for m, _, _ in ir_out}
    if len(muls) != 1:
        raise ValueError(f"conv blocks must share one multiplicity, got {sorted(muls)}")
    instrs = []
    for k, i in enumerate(ins):
        idx = program.tensors[op.params[f"cg_idx{k}"]].reshape(-1, 3).tolist()
        val = program.tensors[op.params[f"cg_val{k}"]].reshape(-1).tolist()
        instrs.append(Instr(i["in_block"], i["out_block"], i["sh_off"], i["w_off"],
                            [(int(M), int(m1), int(m2), float(c)) for (M, m1, m2), c in zip(idx, val)]))
    return ConvSpec(C=muls.pop(), in_l=[l for _, l, _ in ir_in], out_l=[l for _, l, _ in ir_out],
                    instrs=instrs, col0=min(i.w_off for i in instrs))


def generate_forward(spec: ConvSpec, radial: str = "spline", reg_acc: int = 0,
                     prefetch: bool = True) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for the conv forward kernel (see the module docstring)."""
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    if radial not in ("spline", "input"):
        raise ValueError("radial must be 'spline' or 'input'")
    spline = radial == "spline"
    ncb = spec.C // 64
    n_blocks = spec.n_cols // 64
    roff_in, roff_out = spec.roff_in, spec.roff_out
    n_acc = spec.rows_out * ncb
    if n_acc * 256 > 64 * 1024:
        raise ValueError(f"{n_acc} accumulator vectors do not fit in VLM")
    reg_acc = max(0, min(reg_acc, n_acc))
    acc_idx = lambda ob, M, cb: (roff_out[ob] + M) * ncb + cb
    acc = lambda i: f"r{i}" if i < reg_acc else f"acc[{i}]"

    # CG.Y products per (instruction, M, m1): T = sum over m2 of cg * Y[sh_off + m2]
    pairs: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}
    for k, ins in enumerate(spec.instrs):
        for M, m1, m2, cg in ins.triples:
            pairs.setdefault((k, M, m1), []).append((ins.sh_off + m2, cg))
    ys = sorted({m for terms in pairs.values() for m, _ in terms})
    h_rows = sorted({(ins.in_block, m1) for ins in spec.instrs for (_, m1, _, _) in ins.triples})
    b0 = (spec.instrs[0].w_off - spec.col0) // 64  # radial block of the first instruction

    L: List[str] = []
    w = L.append

    def edge_scalars(ed: str, sfx: str, decl: bool) -> None:
        w(f"        ci[0] = {ed};")
        w(f"        {'int ' if decl else ''}sn{sfx} = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        if spline:
            w(f"        {'int ' if decl else ''}rw{sfx} = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
            w(f"        {'float ' if decl else ''}tt{sfx} = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")

    def sender_rows(sn: str, sfx: str, decl: bool) -> None:
        for bi, m1 in h_rows:
            w(f"        ch[1] = N * {roff_in[bi]} + {sn} * {2 * spec.in_l[bi] + 1} + {m1};")
            for cb in range(ncb):
                w(f"        ch[0] = {cb * 64}; {'float64 ' if decl else ''}h{bi}_{m1}_{cb}{sfx} = "
                  f"v_f32_ld_tnsr_b(ch, H);")

    def first_radial_rows(ed: str, sfx: str, decl: bool) -> None:
        for cb in range(ncb):
            w(f"        ct[1] = ({ed}) * {n_blocks} + {b0 + cb}; {'float64 ' if decl else ''}Rf{cb}{sfx} = "
              f"v_f32_ld_tnsr_b(ct, R);")

    w("// Generated by turbomace/gaudi/gen_conv.py: conv forward, model-specialised.")
    w(f"// C={spec.C}, in l={spec.in_l}, out l={spec.out_l}, radial={radial}, reg_acc={reg_acc}, "
      f"prefetch={prefetch}")
    w(f"__local__ float64 acc[{n_acc}];  // VLM arrays must have file scope")
    if spline:
        w("void main(tensor H, tensor Y, tensor table, tensor erow, tensor et, tensor snd, tensor rptr,")
        w("          tensor chunks, tensor out, int N)")
    else:
        w("void main(tensor H, tensor Y, tensor R, tensor snd, tensor rptr, tensor chunks, tensor out, int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, cy = {0, 0, 0, 0, 0}, ch = {0, 0, 0, 0, 0};")
    w("int5 ct = {0, 0, 0, 0, 0}, co = {0, 0, 0, 0, 0};")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("    ci[0] = n + 1;")
    w("    const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    if reg_acc < n_acc:
        w(f"    for (int i = {reg_acc}; i < {n_acc}; i++) acc[i] = 0;")
    for i in range(reg_acc):
        w(f"    float64 r{i} = 0;")
    w("    if (p0 < p1) {")
    rows_ahead = prefetch and not spline  # prefetch vectors too (precomputed R only)
    if prefetch:  # values for the first edge; the loop rotates them
        edge_scalars("p0", "_n", True)
    if rows_ahead:
        sender_rows("sn_n", "_n", True)
        first_radial_rows("p0", "_n", True)
    w("    for (int ed = p0; ed < p1; ed++) {")
    if prefetch:
        w("        const int sn = sn_n;")
        if spline:
            w("        const int rw = rw_n; const float tt = tt_n;")
        if rows_ahead:
            for bi, m1 in h_rows:
                for cb in range(ncb):
                    w(f"        const float64 h{bi}_{m1}_{cb} = h{bi}_{m1}_{cb}_n;")
            for cb in range(ncb):
                w(f"        const float64 Rf{cb} = Rf{cb}_n;")
        w("        const int en = ed + 1 < p1 ? ed + 1 : ed;")
        edge_scalars("en", "_n", False)
        if rows_ahead:
            sender_rows("sn_n", "_n", False)
            first_radial_rows("en", "_n", False)
        else:
            sender_rows("sn", "", True)
    else:
        edge_scalars("ed", "", True)
        sender_rows("sn", "", True)
    w(f"        const int rb = {'rw' if spline else 'ed'} * {4 * n_blocks if spline else n_blocks};")
    w("        cy[1] = ed;")
    for m in ys:
        w(f"        cy[0] = {m}; const float y{m} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
    for k, ins in enumerate(spec.instrs):
        # this instruction's CG.Y products only, so few scalars are live at once
        for (kk, M, m1), terms in pairs.items():
            if kk == k:
                w(f"        const float T{k}_{M}_{m1} = " + " + ".join(f"{_f(cg)} * y{m}" for m, cg in terms) + ";")
        m1s = sorted({m1 for (_, m1, _, _) in ins.triples})
        for cb in range(ncb):
            b = (ins.w_off - spec.col0) // 64 + cb
            if spline:
                for j, nm in enumerate("ABCD"):
                    w(f"        ct[1] = rb + {b * 4 + j}; const float64 {nm}{k}_{cb} = v_f32_ld_tnsr_b(ct, table);")
                w(f"        float64 R{k}_{cb} = v_f32_mac_b(D{k}_{cb}, tt, C{k}_{cb}, 0, 1, 0);")
                w(f"        R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, B{k}_{cb}, 0, 1, 0);")
                w(f"        R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, A{k}_{cb}, 0, 1, 0);")
            elif rows_ahead and k == 0:
                w(f"        const float64 R{k}_{cb} = Rf{cb};")
            else:
                w(f"        ct[1] = rb + {b}; const float64 R{k}_{cb} = v_f32_ld_tnsr_b(ct, R);")
            for m1 in m1s:
                w(f"        const float64 x{k}_{m1}_{cb} = h{ins.in_block}_{m1}_{cb} * R{k}_{cb};")
            for M in range(2 * spec.out_l[ins.out_block] + 1):
                m1_terms = [m1 for (kk, MM, m1) in pairs if kk == k and MM == M]
                if not m1_terms:
                    continue
                i = acc_idx(ins.out_block, M, cb)
                w(f"        {{ float64 a = {acc(i)};")
                for m1 in m1_terms:
                    w(f"          a = v_f32_mac_b(x{k}_{m1}_{cb}, T{k}_{M}_{m1}, a, 0, 1, 0);")
                w(f"          {acc(i)} = a; }}")
    w("    }")  # edges
    w("    }")  # p0 < p1
    for ob, l in enumerate(spec.out_l):
        d = 2 * l + 1
        for M in range(d):
            w(f"    co[1] = N * {roff_out[ob]} + n * {d} + {M};")
            for cb in range(ncb):
                w(f"    co[0] = {cb * 64}; v_f32_st_tnsr(co, out, {acc(acc_idx(ob, M, cb))});")
    w("    }")  # receivers
    w("}")  # chunks
    w("}")
    meta = {"radial": radial, "reg_acc": reg_acc, "prefetch": prefetch, "n_blocks": n_blocks,
            "accumulators": n_acc}
    return "\n".join(L) + "\n", meta


# --------------------------------------------------------------------------------------------------
# Backward pass (E3 continued): receiver pass and sender segment sum.
#
# With g = dE/dout of the receiver, the gradients of one edge are
#     dE/dY[e][m]  = sum_k sum_{m1} < R_k * h[m1], U[k][m1][m] >
#     dE/dR_k[e]   = sum_{m1} h[m1] * A[k][m1]                  (vector over channels)
#     P[e][bi][m1] = sum_{k: in_block=bi} R_k * A[k][m1]        (edge's share of dE/dH[snd(e)])
# where U[k][m1][m] = sum_M cg(M, m1, m - sh_off) g[out_block][M] depends only on the receiver and is
# formed once per receiver, and A[k][m1] = sum_m Y[e][m] U[k][m1][m]. That turns the per-edge work
# into two vector MACs per (k, m1, m) term instead of one product, one MAC and one reduction per CG
# pair. The spline path chains dE/dR to dE/dt = sum_k <dE/dR_k, dR_k/dt>; the input (R1) path stores
# dE/dR for the matrix engine instead.
#
# Receiver pass outputs:
#    gyr  [64, E]               lane 16*(i%4) + i//4: dE/dY[e][ys[i]] (ys = harmonics the conv reads);
#                               lane 4 (spline): dE/dt[e] (dE/dr = dE/dt / h). See reduce_lanes().
#    gR   [64, E*n_blocks]      radial="input": dE/dR, row e*n_blocks + block
#    P    [64, E*n_p]           sender_grad: row e*n_p + hrow*ncb + cb (an edge's rows are contiguous)
# Segment sum: gH[snd] = sum over the sender's edges of P (transpose CSR, deterministic order).
# --------------------------------------------------------------------------------------------------


ORDERS = ("chain", "ilp", "rr", "lgroup", "lgroup2")


def recv_args(radial: str, sender_grad: bool, gr_offset: bool, part: str = "all", y_vec: bool = False) -> List[str]:
    """Tensor arguments of the receiver pass, in order (generate_backward_recv). The parts of a split
    pass take only what they read or write: "A" (dE/dR and P) no masks, pats or gyr; "G" (dE/dY) no Y,
    eo, gR or P, so the previous tile's dE/dh3 GEMM, which reads gR, can share G's recipe (tensors of
    one recipe must not overlap)."""
    spline = radial == "spline"
    do_a, do_g = part != "G", part != "A"
    a = ["H"] + (["Y"] if do_a else []) + (["table", "erow", "et"] if spline else ["R"])
    a += ["snd", "rptr", "chunks", "G"] + (["masks", "pats"] if do_g else []) + (["bpat"] if y_vec and do_a else [])
    a += ["eo"] if gr_offset and not spline and do_a else []
    a += ["gyr"] if do_g else []
    a += ["gR"] if not spline and do_a else []
    a += ["P"] if sender_grad and do_a else []
    return a


def backward_terms(spec: ConvSpec):
    """(h_rows, u_terms): input rows (in_block, m1) read by the conv, and the (k, m1, m) terms of U
    with their (M, cg) coefficients, in instruction order."""
    h_rows = sorted({(ins.in_block, m1) for ins in spec.instrs for (_, m1, _, _) in ins.triples})
    u: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}
    for k, ins in enumerate(spec.instrs):
        for M, m1, m2, cg in sorted(ins.triples, key=lambda t: (t[1], t[2], t[0])):
            u.setdefault((k, m1, ins.sh_off + m2), []).append((M, cg))
    return h_rows, u


def generate_backward_recv(spec: ConvSpec, radial: str = "spline", sender_grad: bool = True,
                           prefetch: bool = True, order: str = "ilp",
                           interleave: bool = True, gr_offset: bool = False, part: str = "all",
                           y_vec: bool = False) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for the conv receiver pass (see the block comment above).

    Index space and chunks as in the forward kernel. Kernel arguments: H, Y, table, erow, et (spline)
    or R (input), snd, rptr, chunks, G (dE/dout, layout of out), masks ([64, 5], reduce_masks()), pats
    ([64, 3] float32 holding the shuffle byte patterns, shuffle_patterns()), then outputs gyr, gR (input
    only), P (sender_grad only), and the scalar N.

    ``order`` is the emission order of each instruction's work. "chain" finishes one A[k][m1] chain
    and its consumers before the next; "ilp" (fastest for the spline path) runs the A chains of every
    m1 round-robin, then the dE/dY terms, then dE/dR and P; "rr" adds the dE/dY terms inside the
    round-robin; "lgroup" works through the harmonic blocks one at a time (_emit_lgroup).
    ``gr_offset`` (input only) adds an int32 [1] input ``eo`` after ``pats``: gR rows are then
    (e - eo[0]) * n_blocks + block, so dE/dR of a range of receivers can go to a buffer that holds
    only their edges (tiles; the offset is a tensor, not a scalar, so recipes stay shape-only).

    ``part`` splits the R1 pass (an lgroup order) into two kernels over the same receivers: "A" forms
    the A[k][m1] chains and writes dE/dR and P, "G" forms dE/dY (it needs no harmonics). Each has half
    the live values: MACE-MP-0 layer 2 with lgroup2, 490 + 353 bundles against 1013 fused, 17.8 against
    20.9 ms at 868k edges. The argument list then depends on the part (recv_args).

    ``interleave`` is the emission style of the lane reduction (transposing_reduction). The best
    combination differs by layer and radial path; bundles.best_backward_recv picks it by static
    bundle count. tpc-clang does not reorder these chains itself: in "chain" order over half of the
    edge loop's bundles are stall NOPs.

    The per-edge lane sums use dual-group moves and shuffles (transposing_reduction), not
    v_f32_reduce_add: that intrinsic reads its shuffle patterns through lookup tables, which forces the
    compiler's 16 KB small-VLM mode, and the U table does not fit in 16 KB.
    """
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    if radial not in ("spline", "input"):
        raise ValueError("radial must be 'spline' or 'input'")
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    if part not in ("all", "A", "G") or (part != "all" and (radial != "input" or not order.startswith("lgroup"))):
        raise ValueError("part 'A'/'G' needs radial='input' and an lgroup order")
    y_vec = y_vec and part != "G"
    if y_vec and not order.startswith("lgroup"):
        raise ValueError("y_vec needs an lgroup order")
    spline = radial == "spline"
    ncb = spec.C // 64
    n_blocks = spec.n_cols // 64
    roff_in, roff_out = spec.roff_in, spec.roff_out
    h_rows, u = backward_terms(spec)
    hidx = {r: i for i, r in enumerate(h_rows)}
    n_p = len(h_rows) * ncb
    u_keys = list(u)
    uidx = {key: i for i, key in enumerate(u_keys)}
    if len(u_keys) * ncb * 256 > 64 * 1024:
        raise ValueError(f"{len(u_keys) * ncb} U vectors do not fit in VLM")
    ys = sorted({m for (_, _, m) in u_keys})
    if max(ys) >= 16:
        raise NotImplementedError("harmonics beyond l=3")

    L: List[str] = []
    w = L.append

    def edge_scalars(ed: str, sfx: str, decl: bool) -> None:
        w(f"        ci[0] = {ed};")
        w(f"        {'int ' if decl else ''}sn{sfx} = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        if spline:
            w(f"        {'int ' if decl else ''}rw{sfx} = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
            w(f"        {'float ' if decl else ''}tt{sfx} = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")

    w("// Generated by turbomace/gaudi/gen_conv.py: conv backward receiver pass, model-specialised.")
    w(f"// C={spec.C}, in l={spec.in_l}, out l={spec.out_l}, radial={radial}, sender_grad={sender_grad}, "
      f"U terms={len(u_keys)}, h rows={len(h_rows)}")
    # "lgroup" declares U volatile: otherwise tpc-clang hoists the loop-invariant U loads out of the
    # edge loop and spills a second copy of U, which with the staging arrays overflows the 80 KB VLM.
    w(f"{'volatile ' if order in ('lgroup', 'lgroup2') else ''}__local__ float64 U[{len(u_keys) * ncb}];")
    if order in ("lgroup", "lgroup2"):
        w(f"__local__ float64 hs[{len(h_rows) * ncb}];  // this edge's sender rows")
        w(f"__local__ float64 pv[{max(n_p, 1)}];  // this edge's P rows")
        w("__local__ float64 gv[16];  // this edge's dE/dY partial vectors")
    do_a, do_g = part != "G", part != "A"
    if do_g:
        w("__local__ float64 mk[5];")
        w("__local__ uchar256 pt[3];")
    if y_vec:
        w("__local__ uchar256 bp[8];")
    gr_offset = gr_offset and not spline and do_a
    args = recv_args(radial, sender_grad, gr_offset, part, y_vec)
    w(f"// arguments: {', '.join(args)}")
    w("void main(" + ", ".join("tensor " + a for a in args) + ", int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, cy = {0, 0, 0, 0, 0}, ch = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0};")
    w("int5 cg = {0, 0, 0, 0, 0}, cq = {0, 0, 0, 0, 0}, cp = {0, 0, 0, 0, 0};")
    if do_g:
        w("for (int i = 0; i < 5; i++) { cq[1] = i; mk[i] = v_f32_ld_tnsr_b(cq, masks); }")
        w("for (int i = 0; i < 3; i++) { cq[1] = i; pt[i] = v_u8_ld_tnsr_b(cq, pats); }")
    if y_vec:
        w("for (int i = 0; i < 8; i++) { cq[1] = i; bp[i] = v_u8_ld_tnsr_b(cq, bpat); }")
    w("const int eoff = " + ("s_i32_ld_g((__global__ int*)gen_addr(cg, eo));" if gr_offset else "0;"))
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("    ci[0] = n + 1;")
    w("    const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("    if (p0 < p1) {")
    # U for this receiver, one instruction at a time (its output rows only)
    for k, ins in enumerate(spec.instrs):
        bo = ins.out_block
        d_out = 2 * spec.out_l[bo] + 1
        Ms = sorted({M for key in u_keys if key[0] == k for (M, _) in u[key]})
        for cb in range(ncb):
            w(f"    cg[0] = {cb * 64};")
            for M in Ms:
                w(f"    cg[1] = N * {roff_out[bo]} + n * {d_out} + {M}; "
                  f"const float64 g{k}_{M}_{cb} = v_f32_ld_tnsr_b(cg, G);")
            for key in u_keys:
                if key[0] != k:
                    continue
                terms = u[key]
                expr = f"g{k}_{terms[0][0]}_{cb} * {_f(terms[0][1])}"
                w(f"    {{ float64 a = {expr};")
                for M, cgv in terms[1:]:
                    w(f"      a = v_f32_mac_b(g{k}_{M}_{cb}, {_f(cgv)}, a, 0, 1, 0);")
                w(f"      U[{uidx[key] * ncb + cb}] = a; }}")
    if prefetch:
        edge_scalars("p0", "_n", True)
    w("    for (int ed = p0; ed < p1; ed++) {")
    if prefetch:
        w("        const int sn = sn_n;")
        if spline:
            w("        const int rw = rw_n; const float tt = tt_n;")
        w("        const int en = ed + 1 < p1 ? ed + 1 : ed;")
        edge_scalars("en", "_n", False)
    else:
        edge_scalars("ed", "", True)
    if spline:
        w(f"        const int rb = rw * {4 * n_blocks};")
        w("        const float t15 = 1.5f * tt; const float t2 = tt + tt;")
    else:
        w(f"        const int rb = ed * {n_blocks};")
        w(f"        const int gb = (ed - eoff) * {n_blocks};")
    if sender_grad:
        w(f"        const int pb = ed * {n_p};")
    w("        cy[1] = ed;")
    if y_vec:  # one vector load; each harmonic block broadcasts its lanes (y_broadcast) where it needs them
        w("        cy[0] = 0; const float64 yv = v_f32_ld_tnsr_b(cy, Y);")
        for x in y_broadcast("yv", ys, "yb")[:2]:
            w("        " + x)
    for m in (ys if part != "G" and not y_vec else []):
        w(f"        cy[0] = {m}; const float y{m} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
    if order in ("lgroup", "lgroup2"):
        _emit_lgroup(spec, w, u, u_keys, uidx, h_rows, hidx, ys, ncb, n_blocks, spline, sender_grad, interleave,
                     cb_interleave=order == "lgroup2", part=part, y_vec=y_vec)
    else:
        gy_set = set()
        gr_set = False
        for cb in range(ncb):
            for bi, m1 in h_rows:
                w(f"        ch[1] = N * {roff_in[bi]} + sn * {2 * spec.in_l[bi] + 1} + {m1}; ch[0] = {cb * 64}; "
                  f"const float64 h{bi}_{m1}_{cb} = v_f32_ld_tnsr_b(ch, H);")
            p_set = set()
            for k, ins in enumerate(spec.instrs):
                bi = ins.in_block
                b = (ins.w_off - spec.col0) // 64 + cb
                if spline:
                    for j, nm in enumerate("ABCD"):
                        w(f"        ct[1] = rb + {b * 4 + j}; const float64 {nm}{k}_{cb} = v_f32_ld_tnsr_b(ct, table);")
                    w(f"        float64 R{k}_{cb} = v_f32_mac_b(D{k}_{cb}, tt, C{k}_{cb}, 0, 1, 0);")
                    w(f"        R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, B{k}_{cb}, 0, 1, 0);")
                    w(f"        R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, A{k}_{cb}, 0, 1, 0);")
                    w(f"        float64 dR{k}_{cb} = v_f32_mac_b(D{k}_{cb}, t15, C{k}_{cb}, 0, 1, 0);")
                    w(f"        dR{k}_{cb} = v_f32_mac_b(dR{k}_{cb}, t2, B{k}_{cb}, 0, 1, 0);")
                else:
                    w(f"        ct[1] = rb + {b}; const float64 R{k}_{cb} = v_f32_ld_tnsr_b(ct, R);")
                m1s = sorted({m1 for (kk, m1, _) in u_keys if kk == k})
                w(f"        float64 gw{k}_{cb};")
                if order == "chain":
                    for j, m1 in enumerate(m1s):
                        h = f"h{bi}_{m1}_{cb}"
                        w(f"        {{ const float64 x = {h} * R{k}_{cb};")
                        first = True
                        for key in u_keys:
                            if key[0] != k or key[1] != m1:
                                continue
                            m = key[2]
                            w(f"          const float64 u{m} = U[{uidx[key] * ncb + cb}];")
                            w(f"          {'float64 A = ' if first else 'A = '}"
                              + (f"u{m} * y{m};" if first else f"v_f32_mac_b(u{m}, y{m}, A, 0, 1, 0);"))
                            first = False
                            if m in gy_set:
                                w(f"          Gy{m} = v_f32_mac_b(x, u{m}, Gy{m}, 0, 1, 0);")
                            else:
                                w(f"          Gy{m} = x * u{m};")
                                gy_set.add(m)
                        w(f"          gw{k}_{cb} = " + (f"{h} * A;" if j == 0 else f"v_f32_mac_b({h}, A, gw{k}_{cb}, 0, 1, 0);"))
                        if sender_grad:
                            pi = hidx[(bi, m1)]
                            if pi in p_set:
                                w(f"          P{pi} = v_f32_mac_b(R{k}_{cb}, A, P{pi}, 0, 1, 0); }}")
                            else:
                                w(f"          P{pi} = R{k}_{cb} * A; }}")
                                p_set.add(pi)
                        else:
                            w("        }")
                else:  # interleave the A chains of all m1 round-robin ("ilp": Gy after all A; "rr": Gy with A)
                    terms = {m1: [(key[2], uidx[key] * ncb + cb) for key in u_keys if key[0] == k and key[1] == m1]
                             for m1 in m1s}
                    depth = max(len(v) for v in terms.values())
                    w("        {")
                    if order == "rr":
                        for m1 in m1s:
                            w(f"          const float64 x{m1} = h{bi}_{m1}_{cb} * R{k}_{cb};")

                    def gy(m1, t, terms=terms):
                        m = terms[m1][t][0]
                        if m in gy_set:
                            w(f"          Gy{m} = v_f32_mac_b(x{m1}, u{m1}_{t}, Gy{m}, 0, 1, 0);")
                        else:
                            w(f"          Gy{m} = x{m1} * u{m1}_{t};")
                            gy_set.add(m)
                    for t in range(depth):
                        for m1 in m1s:
                            if t < len(terms[m1]):
                                m, ui = terms[m1][t]
                                w(f"          const float64 u{m1}_{t} = U[{ui}];")
                                w(f"          float64 A{m1} = u{m1}_{t} * y{m};" if t == 0 else
                                  f"          A{m1} = v_f32_mac_b(u{m1}_{t}, y{m}, A{m1}, 0, 1, 0);")
                                if order == "rr":
                                    gy(m1, t)
                    if order == "ilp":
                        for m1 in m1s:
                            w(f"          const float64 x{m1} = h{bi}_{m1}_{cb} * R{k}_{cb};")
                        for t in range(depth):
                            for m1 in m1s:
                                if t < len(terms[m1]):
                                    gy(m1, t)
                    for j, m1 in enumerate(m1s):
                        h = f"h{bi}_{m1}_{cb}"
                        w(f"          gw{k}_{cb} = " + (f"{h} * A{m1};" if j == 0 else
                                                       f"v_f32_mac_b({h}, A{m1}, gw{k}_{cb}, 0, 1, 0);"))
                    if sender_grad:
                        for m1 in m1s:
                            pi = hidx[(bi, m1)]
                            if pi in p_set:
                                w(f"          P{pi} = v_f32_mac_b(R{k}_{cb}, A{m1}, P{pi}, 0, 1, 0);")
                            else:
                                w(f"          P{pi} = R{k}_{cb} * A{m1};")
                                p_set.add(pi)
                    w("        }")
                if spline:
                    if gr_set:
                        w(f"        Gr = v_f32_mac_b(gw{k}_{cb}, dR{k}_{cb}, Gr, 0, 1, 0);")
                    else:
                        w(f"        Gr = gw{k}_{cb} * dR{k}_{cb};")
                        gr_set = True
                else:
                    w(f"        cp[1] = gb + {b}; cp[0] = 0; v_f32_st_tnsr(cp, gR, gw{k}_{cb});")
            if sender_grad:
                for pi in range(len(h_rows)):
                    val = f"P{pi}" if pi in p_set else "0"
                    w(f"        cp[1] = pb + {pi * ncb + cb}; cp[0] = 0; v_f32_st_tnsr(cp, P, {val});")
        # one output vector per edge (layout: reduce_lanes)
        w("        {")
        for line in transposing_reduction([f"Gy{m}" for m in ys], "Gr" if spline else None, interleave):
            w("        " + line)
        w("        cq[1] = ed; cq[0] = 0; v_f32_st_tnsr(cq, gyr, o);")
        w("        }")
    w("    }")  # edges
    w("    }")  # p0 < p1
    w("    }")  # receivers
    w("}")  # chunks
    w("}")
    src = "\n".join(L) + "\n"
    # Gy/P/Gr accumulators are declared on first use inside the edge loop body; hoist declarations
    decl = ["        float64 " + ", ".join([f"Gy{m}" for m in ys] + (["Gr"] if spline else [])
                                         + ([f"P{i}" for i in range(len(h_rows))] if sender_grad else [])) + ";"]
    src = src.replace("    for (int ed = p0; ed < p1; ed++) {\n",
                      "    for (int ed = p0; ed < p1; ed++) {\n" + "\n".join(decl) + "\n", 1)
    meta = {"radial": radial, "sender_grad": sender_grad, "prefetch": prefetch, "order": order,
            "interleave": interleave, "n_blocks": n_blocks, "part": part, "y_vec": y_vec,
            "u_terms": len(u_keys), "h_rows": len(h_rows), "n_p": n_p, "ys": ys}
    return src, meta



def _emit_lgroup(spec: ConvSpec, w, u, u_keys, uidx, h_rows, hidx, ys, ncb: int, n_blocks: int, spline: bool,
                 sender_grad: bool, interleave: bool = True, cb_interleave: bool = False, part: str = "all",
                 y_vec: bool = False) -> None:
    """Receiver-pass edge body grouped by harmonic block (order "lgroup").

    Every instruction reads one harmonic block (sh_off), so dE/dY[m] only receives terms from the
    instructions of m's block. Working through the blocks one at a time keeps at most 2l+1 dE/dY
    accumulators live (7 instead of 16); they go to VLM (gv) when the block is done. The edge's sender
    rows are staged in VLM (hs) and P accumulates in registers per (block, channel block), flushed into
    VLM (pv) and stored to HBM at the end of the edge.

    ``cb_interleave`` ("lgroup2"): the 64-channel blocks' statements of a harmonic block are emitted
    interleaved line by line (their chains are independent; tpc-clang does not reorder them itself)
    and each channel block has its own dE/dY accumulators, summed when the block is done, so the Gy
    chains are half as long.

    ``part`` (R1 only): "A" emits dE/dR and P only (the A[k][m1] chains), "G" dE/dY only (no harmonics
    needed), "all" both (see generate_backward_recv)."""
    roff_in = spec.roff_in
    do_a, do_g = part != "G", part != "A"
    w_outer = w
    for (bi, m1), i in hidx.items():
        w(f"        ch[1] = N * {roff_in[bi]} + sn * {2 * spec.in_l[bi] + 1} + {m1};")
        for cb in range(ncb):
            w(f"        ch[0] = {cb * 64}; hs[{i * ncb + cb}] = v_f32_ld_tnsr_b(ch, H);")
    groups: Dict[int, List[int]] = {}
    for k, ins in enumerate(spec.instrs):
        groups.setdefault(ins.sh_off, []).append(k)
    p_written = set()
    gr_set = False
    for sh in sorted(groups):
        ks = groups[sh]
        gms = sorted({m for (kk, _, m) in u_keys if kk in ks})
        gy_set = set()
        w_outer(f"        {{  // harmonic block at {sh}: instructions {ks}")
        if y_vec and do_a:  # this block's harmonics broadcast from the edge's vector (y_broadcast)
            for m in gms:
                src = "yb_lo" if m < 8 else "yb_hi"
                w_outer(f"        const float64 y{m} = v_f32_shuffle_b({src}, bp[{m % 8}], 0, {src}, 1, 0);")
        streams = []
        for cb in range(ncb):
            lines: List[str] = []
            w = lines.append if cb_interleave else w_outer
            if cb_interleave:
                gy_set = set()
            gyn = (lambda m, cb=cb: f"Gy{m}_{cb}") if cb_interleave else (lambda m: f"Gy{m}")
            rows = sorted({hidx[(spec.instrs[k].in_block, m1)] for k in ks for (kk, m1, _) in u_keys if kk == k})
            for i in rows:
                w(f"        const float64 hh{i}_{cb} = hs[{i * ncb + cb}];")
            if sender_grad and do_a:
                w("        float64 " + ", ".join(f"Pq{i}_{cb}" for i in rows) + ";")
            p_set = set()
            for k in ks:
                ins = spec.instrs[k]
                bi = ins.in_block
                b = (ins.w_off - spec.col0) // 64 + cb
                if spline:
                    for j, nm in enumerate("ABCD"):
                        w(f"        ct[1] = rb + {b * 4 + j}; const float64 {nm}{k}_{cb} = v_f32_ld_tnsr_b(ct, table);")
                    w(f"        float64 R{k}_{cb} = v_f32_mac_b(D{k}_{cb}, tt, C{k}_{cb}, 0, 1, 0);")
                    w(f"        R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, B{k}_{cb}, 0, 1, 0);")
                    w(f"        R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, A{k}_{cb}, 0, 1, 0);")
                    w(f"        float64 dR{k}_{cb} = v_f32_mac_b(D{k}_{cb}, t15, C{k}_{cb}, 0, 1, 0);")
                    w(f"        dR{k}_{cb} = v_f32_mac_b(dR{k}_{cb}, t2, B{k}_{cb}, 0, 1, 0);")
                else:
                    w(f"        ct[1] = rb + {b}; const float64 R{k}_{cb} = v_f32_ld_tnsr_b(ct, R);")
                m1s = sorted({m1 for (kk, m1, _) in u_keys if kk == k})
                terms = {m1: [(key[2], uidx[key] * ncb + cb) for key in u_keys if key[0] == k and key[1] == m1]
                         for m1 in m1s}
                depth = max(len(v) for v in terms.values())
                nm = lambda v, m1, t=None, k=k, cb=cb: f"{v}{k}_{m1}_{cb}" + ("" if t is None else f"_{t}")
                for t in range(depth):
                    for m1 in m1s:
                        if t < len(terms[m1]):
                            m, ui = terms[m1][t]
                            w(f"        const float64 {nm('u', m1, t)} = U[{ui}];")
                            if do_a:
                                w(f"        float64 {nm('A', m1)} = {nm('u', m1, t)} * y{m};" if t == 0 else
                                  f"        {nm('A', m1)} = v_f32_mac_b({nm('u', m1, t)}, y{m}, {nm('A', m1)}, 0, 1, 0);")
                for m1 in (m1s if do_g else []):
                    w(f"        const float64 {nm('x', m1)} = hh{hidx[(bi, m1)]}_{cb} * R{k}_{cb};")
                for t in (range(depth) if do_g else []):
                    for m1 in m1s:
                        if t < len(terms[m1]):
                            m = terms[m1][t][0]
                            if m in gy_set:
                                w(f"        {gyn(m)} = v_f32_mac_b({nm('x', m1)}, {nm('u', m1, t)}, {gyn(m)}, 0, 1, 0);")
                            else:
                                w(f"        float64 {gyn(m)} = {nm('x', m1)} * {nm('u', m1, t)};" if cb_interleave else
                                  f"        Gy{m} = {nm('x', m1)} * {nm('u', m1, t)};")
                                gy_set.add(m)
                if not do_a:
                    continue
                for j, m1 in enumerate(m1s):
                    h = f"hh{hidx[(bi, m1)]}_{cb}"
                    w(f"        float64 gw{k}_{cb} = {h} * {nm('A', m1)};" if j == 0 else
                      f"        gw{k}_{cb} = v_f32_mac_b({h}, {nm('A', m1)}, gw{k}_{cb}, 0, 1, 0);")
                if sender_grad:
                    for m1 in m1s:
                        pi = hidx[(bi, m1)]
                        if pi in p_set:
                            w(f"        Pq{pi}_{cb} = v_f32_mac_b(R{k}_{cb}, {nm('A', m1)}, Pq{pi}_{cb}, 0, 1, 0);")
                        else:
                            w(f"        Pq{pi}_{cb} = R{k}_{cb} * {nm('A', m1)};")
                            p_set.add(pi)
                if spline:
                    if gr_set:
                        w(f"        Gr = v_f32_mac_b(gw{k}_{cb}, dR{k}_{cb}, Gr, 0, 1, 0);")
                    else:
                        w(f"        Gr = gw{k}_{cb} * dR{k}_{cb};")
                        gr_set = True
                else:
                    w(f"        cp[1] = gb + {b}; cp[0] = 0; v_f32_st_tnsr(cp, gR, gw{k}_{cb});")
            for pi in sorted(p_set):
                slot = pi * ncb + cb
                if (pi, cb) in p_written:
                    w(f"        pv[{slot}] = pv[{slot}] + Pq{pi}_{cb};")
                else:
                    w(f"        pv[{slot}] = Pq{pi}_{cb};")
                    p_written.add((pi, cb))
            if cb_interleave:
                streams.append(lines)
        w = w_outer
        if cb_interleave:  # the channel blocks' statements, line by line
            n = max(len(x) for x in streams)
            for i in range(n):
                for x in streams:
                    if i < len(x):
                        w(x[i])
            for m in (gms if do_g else []):
                w(f"        gv[{m}] = " + " + ".join(f"Gy{m}_{cb}" for cb in range(ncb)) + ";")
        else:
            for m in (gms if do_g else []):
                w(f"        gv[{m}] = Gy{m};")
        w("        }")
    if sender_grad and do_a:
        for pi in range(len(h_rows)):
            for cb in range(ncb):
                val = f"pv[{pi * ncb + cb}]" if (pi, cb) in p_written else "0"
                w(f"        cp[1] = pb + {pi * ncb + cb}; cp[0] = 0; v_f32_st_tnsr(cp, P, {val});")
    if not do_g:
        return
    w("        {")
    for line in transposing_reduction([f"gv[{m}]" for m in ys], "Gr" if spline else None, interleave):
        w("        " + line)
    w("        cq[1] = ed; cq[0] = 0; v_f32_st_tnsr(cq, gyr, o);")
    w("        }")

# Cross-lane primitives (measured on Gaudi2, bench/gaudi probes): a float64 vector is 4 dual groups (DG)
# of 16 lanes, each 2 groups of 8. v_f32_mov_dual_group_all_b(a, mask, s0, s1, s2, s3, write, income)
# sets destination DG j to a's DG s_j where `write` enables it, else income. v_f32_mov_group_b with both
# group enables swaps the two groups of every DG. v_f32_shuffle_b(a, p) gives lane i the lane
# (p[4i] & 7) of the lower group of i's DG (bit 7 of p[4i] marks it valid); that is enough for a
# butterfly once both groups of a DG hold the same values.
_W = {j: f"SW_WR_LOWER_GROUP{j}|SW_WR_UPPER_GROUP{j}" for j in range(4)}
_ALLW = "|".join(_W[j] for j in range(4))
_ALLDG = "SW_DUAL_GROUP0_EN|SW_DUAL_GROUP1_EN|SW_DUAL_GROUP2_EN|SW_DUAL_GROUP3_EN"


def _dg(a: str, src: Tuple[int, int, int, int], write: Sequence[int], income: str) -> str:
    wr = _ALLW if len(write) == 4 else "|".join(_W[j] for j in write)
    return f"v_f32_mov_dual_group_all_b({a}, 0xFFFFFFFF, {src[0]}, {src[1]}, {src[2]}, {src[3]}, {wr}, {income}, 1, 0)"


def transposing_reduction(vecs: List[str], extra: str = None, interleave: bool = True) -> List[str]:
    """TPC-C lines that sum the 64 lanes of every vector in ``vecs`` (and of ``extra``) into one vector
    ``o`` laid out as reduce_lanes() says. Quads of inputs are folded together at the DG levels, so 16
    inputs cost about 80 vector ops instead of 16 full reductions. The quads (and ``extra``) are
    independent chains. ``interleave`` emits them level by level so that they overlap (layer 2 of
    MACE-MP-0: the quad-by-quad form was about 330 bundles per edge, two thirds stall NOPs); it keeps
    more values live, which can cost spills elsewhere (layer 1), so callers pick it by bundle count.
    Needs ``mk`` (reduce_masks) and ``pt`` (shuffle_patterns) in local memory."""
    if len(vecs) > 16:
        raise NotImplementedError("at most 16 reduced vectors")
    v = list(vecs) + ["zv"] * (-len(vecs) % 4)
    L = ["const float64 zv = 0;"] if "zv" in v else []
    quads = [v[4 * q: 4 * q + 4] for q in range(len(v) // 4)]
    if not interleave:
        return L + _reduction_by_quad(quads, extra)
    # level A: DG pairs (0,1), (2,3); a in DG 0/2, b in DG 1/3
    for q, (a, b, c, d) in enumerate(quads):
        L.append(f"const float64 rqX{q} = {_dg(b, (0, 1, 2, 3), (1, 3), a)} + "
                 f"{_dg(b, (0, 0, 2, 2), (1, 3), _dg(a, (1, 0, 3, 2), range(4), a))};")
        L.append(f"const float64 rqY{q} = {_dg(d, (0, 1, 2, 3), (1, 3), c)} + "
                 f"{_dg(d, (0, 0, 2, 2), (1, 3), _dg(c, (1, 0, 3, 2), range(4), c))};")
    if extra:
        L.append(f"float64 rqE = {extra} + {_dg(extra, (1, 0, 3, 2), range(4), extra)};")
    # level B: halves; DG j now holds input j's 16 partial sums
    for q in range(len(quads)):
        L.append(f"float64 rqZ{q} = {_dg(f'rqY{q}', (0, 1, 2, 3), (2, 3), f'rqX{q}')} + "
                 f"{_dg(f'rqY{q}', (0, 0, 0, 1), (2, 3), _dg(f'rqX{q}', (2, 3, 0, 1), range(4), f'rqX{q}'))};")
    zs = [f"rqZ{q}" for q in range(len(quads))] + (["rqE"] if extra else [])
    if extra:
        L.append(f"rqE = rqE + {_dg('rqE', (2, 3, 0, 1), range(4), 'rqE')};")
    # group swap, then the in-group butterfly
    for z in zs:
        L.append(f"{z} = {z} + v_f32_mov_group_b({z}, 0xFFFFFFFF, SW_GROUP0_EN|SW_GROUP1_EN|{_ALLDG}, {z}, 1, 0);")
    for i in range(3):
        for z in zs:
            L.append(f"{z} = {z} + v_f32_shuffle_b({z}, pt[{i}], 0, {z}, 1, 0);")
    L.append("float64 o = " + " + ".join(f"rqZ{q} * mk[{q}]" for q in range(len(quads)))
             + (" + rqE * mk[4]" if extra else "") + ";")
    return L


def _reduction_by_quad(quads, extra) -> List[str]:
    """transposing_reduction one quad (and ``extra``) at a time."""
    L = ["float64 o = 0;"]
    tail = lambda z: ([f"  {z} = {z} + v_f32_mov_group_b({z}, 0xFFFFFFFF, SW_GROUP0_EN|SW_GROUP1_EN|{_ALLDG}, {z}, 1, 0);"]
                      + [f"  {z} = {z} + v_f32_shuffle_b({z}, pt[{i}], 0, {z}, 1, 0);" for i in range(3)])
    for q, (a, b, c, d) in enumerate(quads):
        L.append(f"{{ const float64 rqX = {_dg(b, (0, 1, 2, 3), (1, 3), a)} + "
                 f"{_dg(b, (0, 0, 2, 2), (1, 3), _dg(a, (1, 0, 3, 2), range(4), a))};")
        L.append(f"  const float64 rqY = {_dg(d, (0, 1, 2, 3), (1, 3), c)} + "
                 f"{_dg(d, (0, 0, 2, 2), (1, 3), _dg(c, (1, 0, 3, 2), range(4), c))};")
        L.append(f"  float64 rqZ = {_dg('rqY', (0, 1, 2, 3), (2, 3), 'rqX')} + "
                 f"{_dg('rqY', (0, 0, 0, 1), (2, 3), _dg('rqX', (2, 3, 0, 1), range(4), 'rqX'))};")
        L += tail("rqZ")
        L.append(f"  o = v_f32_mac_b(rqZ, mk[{q}], o, 0, 1, 0); }}")
    if extra:
        L.append(f"{{ float64 rqZ = {extra} + {_dg(extra, (1, 0, 3, 2), range(4), extra)};")
        L.append(f"  rqZ = rqZ + {_dg('rqZ', (2, 3, 0, 1), range(4), 'rqZ')};")
        L += tail("rqZ")
        L.append("  o = v_f32_mac_b(rqZ, mk[4], o, 0, 1, 0); }")
    return L


def reduce_lanes(n: int, extra: bool) -> List[int]:
    """Output lane of each reduced vector: input i at 16*(i%4) + i//4, ``extra`` at lane 4."""
    return [16 * (i % 4) + i // 4 for i in range(n)] + ([4] if extra else [])


def reduce_masks():
    """[5, 64] float32 masks: row q selects the lanes of quad q's sums, row 4 the extra sum."""
    import numpy as np
    m = np.zeros((5, 64), np.float32)
    for q in range(4):
        m[q, [16 * j + q for j in range(4)]] = 1
    m[4, 4] = 1
    return m


def shuffle_patterns():
    """[3, 64] float32 rows holding the byte patterns for lane ^ 1, ^ 2, ^ 4 within a group."""
    import numpy as np
    p = np.zeros((3, 256), np.uint8)
    i = np.arange(64)
    for r, k in enumerate((1, 2, 4)):
        p[r, 0::4] = ((i ^ k) & 7) | 0x80
    return p.view(np.float32).reshape(3, 64)


def broadcast_patterns():
    """[8, 64] float32 rows holding the byte patterns of v_f32_shuffle_b that give every lane lane k of the
    lower group of its dual group (k = 0..7): with a vector's first dual group copied to all four and, for
    lanes 8..15, its groups swapped, one shuffle broadcasts one of its first 16 lanes (y_broadcast)."""
    import numpy as np
    p = np.zeros((8, 256), np.uint8)
    for k in range(8):
        p[k, 0::4] = k | 0x80
    return p.view(np.float32).reshape(8, 64)


def y_broadcast(src: str, idx: Sequence[int], name: str = "yb") -> List[str]:
    """TPC-C lines broadcasting lanes ``idx`` (< 16) of vector ``src`` to whole vectors ``{name}{i}``, one per
    entry of idx (needs ``bp``, broadcast_patterns, in local memory): one dual-group copy, one group swap if
    any lane is >= 8, then one shuffle per lane. Used instead of 16 scalar loads of an edge's harmonics,
    which cost about 2.2 ns per edge in the Z kernels (scalar global loads issue about one per 6 cycles)."""
    L = [f"const float64 {name}_lo = {_dg(src, (0, 0, 0, 0), range(4), src)};"]
    if any(m >= 8 for m in idx):
        L.append(f"const float64 {name}_hi = v_f32_mov_group_b({name}_lo, 0xFFFFFFFF, "
                 f"SW_GROUP0_EN|SW_GROUP1_EN|{_ALLDG}, {name}_lo, 1, 0);")
    for i, m in enumerate(idx):
        base = f"{name}_lo" if m < 8 else f"{name}_hi"
        L.append(f"const float64 {name}{i} = v_f32_shuffle_b({base}, bp[{m % 8}], 0, {base}, 1, 0);")
    return L


def generate_segment_sum(spec: ConvSpec, prefetch: bool = True) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for dE/dH = sum of the receiver pass's P rows by sender.

    Kernel arguments: P [64, E*n_p], sptr [N+1] (CSR by sender), sedge [E] (edge ids in sender
    order), chunks (sender ranges), output gH [C, N*rows_in] (layout of H), scalar N. Input rows the
    conv does not read are written as zero.
    """
    ncb = spec.C // 64
    h_rows, _ = backward_terms(spec)
    n_p = len(h_rows) * ncb
    roff_in = spec.roff_in
    L: List[str] = []
    w = L.append
    w("// Generated by turbomace/gaudi/gen_conv.py: conv backward sender segment sum.")
    w(f"// C={spec.C}, in l={spec.in_l}, h rows={h_rows}")
    w("void main(tensor P, tensor sptr, tensor sedge, tensor chunks, tensor gH, int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, cp = {0, 0, 0, 0, 0}, co = {0, 0, 0, 0, 0};")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int q0 = s_i32_ld_g((__global__ int*)gen_addr(ci, sptr));")
    w("    ci[0] = n + 1;")
    w("    const int q1 = s_i32_ld_g((__global__ int*)gen_addr(ci, sptr));")
    for j in range(n_p):
        w(f"    float64 a{j} = 0;")
    w("    if (q0 < q1) {")
    if prefetch:
        w("    ci[0] = q0; int ee_n = s_i32_ld_g((__global__ int*)gen_addr(ci, sedge));")
    w("    for (int q = q0; q < q1; q++) {")
    if prefetch:
        w("        const int ee = ee_n;")
        w("        ci[0] = q + 1 < q1 ? q + 1 : q; ee_n = s_i32_ld_g((__global__ int*)gen_addr(ci, sedge));")
    else:
        w("        ci[0] = q; const int ee = s_i32_ld_g((__global__ int*)gen_addr(ci, sedge));")
    w(f"        const int pb = ee * {n_p};")
    for j in range(n_p):
        w(f"        cp[1] = pb + {j}; a{j} = a{j} + v_f32_ld_tnsr_b(cp, P);")
    w("    }")
    w("    }")
    rows = set(h_rows)
    for bi, l in enumerate(spec.in_l):
        d = 2 * l + 1
        for m1 in range(d):
            w(f"    co[1] = N * {roff_in[bi]} + n * {d} + {m1};")
            for cb in range(ncb):
                val = f"a{h_rows.index((bi, m1)) * ncb + cb}" if (bi, m1) in rows else "0"
                w(f"    co[0] = {cb * 64}; v_f32_st_tnsr(co, gH, {val});")
    w("    }")
    w("}")
    w("}")
    return "\n".join(L) + "\n", {"n_p": n_p, "h_rows": len(h_rows), "prefetch": prefetch}



# --------------------------------------------------------------------------------------------------
# R1 radial kernels: the 64-wide last hidden layer of the radial MLP from a spline (forward, the
# matrix engine then forms R = h3 x W), and dE/dt = <dE/dh3, dh3/dt> (backward, after the transposed
# GEMM). One index-space member per chunk of 16-edge blocks; no CSR needed.
#    table  [64, n_int*4]   cubic coefficients, row interval*4 + coefficient (A + t(B + t(C + tD)))
#    erow   [E16] int32, et [E16]   interval and t; E16 = E rounded up to 16 (pad with interval 0, t 0)
#    h3     [64, E16]       forward output, one row per edge (the GEMM's [E, 64] input)
#    g      [64, E16]       backward input dE/dh3
#    gt     [64, E16/16]    backward output: edge 16b + i at row b, lane 16*(i%4) + i//4 (reduce_lanes)
#    blocks [n_chunks+1] int32   16-edge block ranges per member
# --------------------------------------------------------------------------------------------------


def generate_radial_hidden(backward: bool = False, prefetch: str = None, strided: bool = False) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for the R1 hidden-layer spline (see the block comment).

    ``strided`` (backward only): block b holds edges k * nbk + b (k = 0..15, scalar argument nbk =
    number of blocks) instead of 16 b + k, with edge k * nbk + b in the output lane of rank k (lanes
    sorted). The [64, nbk] output transposed to [nbk, 64] then holds edges k * nbk .. (k + 1) * nbk - 1
    contiguously in row 16 (k // 4) + k % 4, so dE/dvec reads them with plain vector loads. Only the
    dE/dh3 rows are read strided: erow and et must then be given permuted (slot 16 b + i holds edge
    rank(i) nbk + b, ``strided_slots``), because scalar loads from scattered addresses are about 50x
    slower than from one line (70 ms against 1.2 ms on 856k edges).

    ``prefetch`` loads the next block's scalars while this block computes: "all" (interval and t),
    "rw" (interval only) or "none". Default: "all" forward (2.82 -> 0.66 ns/edge), "rw" backward,
    where prefetching t as well spills scalars."""
    if prefetch is None:
        prefetch = "rw" if backward else "all"
    if prefetch not in ("all", "rw", "none"):
        raise ValueError("prefetch must be 'all', 'rw' or 'none'")
    pf_rw, pf_t = prefetch in ("all", "rw"), prefetch == "all"
    L: List[str] = []
    w = L.append
    w(f"// Generated by turbomace/gaudi/gen_conv.py: R1 radial hidden layer, {'backward' if backward else 'forward'}.")
    lanes = reduce_lanes(16, False)
    rank = {ln: k for k, ln in enumerate(sorted(lanes))}
    slot = lambda blk, i: f"{blk} * 16 + {i}"  # erow / et (permuted in strided mode)
    if strided and backward:
        edge = lambda blk, i: f"{rank[lanes[i]]} * nbk + {blk}"
    else:
        edge = slot
    if backward:
        w("__local__ float64 mk[5];")
        w("__local__ uchar256 pt[3];")
        w("void main(tensor table, tensor erow, tensor et, tensor g, tensor blocks, tensor masks, tensor pats,"
          " tensor gt" + (", int nbk)" if strided else ")"))
    else:
        w("void main(tensor table, tensor erow, tensor et, tensor blocks, tensor h3)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0}, co = {0, 0, 0, 0, 0};")
    if backward:
        w("for (int i = 0; i < 5; i++) { co[1] = i; mk[i] = v_f32_ld_tnsr_b(co, masks); }")
        w("for (int i = 0; i < 3; i++) { co[1] = i; pt[i] = v_u8_ld_tnsr_b(co, pats); }")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int b0 = s_i32_ld_g((__global__ int*)gen_addr(ci, blocks));")
    w("    ci[0] = c + 1;")
    w("    const int b1 = s_i32_ld_g((__global__ int*)gen_addr(ci, blocks));")
    # the next block's interval and t are loaded while this block computes (as in the conv kernels)
    w("    if (b0 < b1) {")
    for i in range(16):
        if pf_rw:
            w(f"    ci[0] = {slot('b0', i)}; int rwn{i} = s_i32_ld_g((__global__ int*)gen_addr(ci, erow)) * 4;")
        if pf_t:
            w(f"    ci[0] = {slot('b0', i)}; float ttn{i} = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
    w("    for (int b = b0; b < b1; b++) {")
    w("        const int bn = b + 1 < b1 ? b + 1 : b;")
    for i in range(16):
        w(f"        ci[0] = {slot('b', i)};")
        w(f"        const int rw{i} = " + (f"rwn{i};" if pf_rw else "s_i32_ld_g((__global__ int*)gen_addr(ci, erow)) * 4;"))
        w(f"        const float tt{i} = " + (f"ttn{i};" if pf_t else "s_f32_ld_g((__global__ float*)gen_addr(ci, et));"))
    for i in range(16):
        if pf_rw:
            w(f"        ci[0] = {slot('bn', i)}; rwn{i} = s_i32_ld_g((__global__ int*)gen_addr(ci, erow)) * 4;")
        if pf_t:
            w(f"        ci[0] = {slot('bn', i)}; ttn{i} = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
    for i in range(16):
        for j, nm in enumerate("ABCD"):
            w(f"        ct[1] = rw{i} + {j}; const float64 {nm}{i} = v_f32_ld_tnsr_b(ct, table);")
        if backward:
            w(f"        co[1] = {edge('b', i)}; const float64 g{i} = v_f32_ld_tnsr_b(co, g);")
            w(f"        float64 d{i} = v_f32_mac_b(D{i}, 1.5f * tt{i}, C{i}, 0, 1, 0);")
            w(f"        d{i} = v_f32_mac_b(d{i}, tt{i} + tt{i}, B{i}, 0, 1, 0);")
            w(f"        const float64 q{i} = g{i} * d{i};")
        else:
            w(f"        float64 hv{i} = v_f32_mac_b(D{i}, tt{i}, C{i}, 0, 1, 0);")
            w(f"        hv{i} = v_f32_mac_b(hv{i}, tt{i}, B{i}, 0, 1, 0);")
            w(f"        hv{i} = v_f32_mac_b(hv{i}, tt{i}, A{i}, 0, 1, 0);")
            w(f"        co[1] = b * 16 + {i}; v_f32_st_tnsr(co, h3, hv{i});")
    if backward:
        w("        {")
        for line in transposing_reduction([f"q{i}" for i in range(16)], None, True):
            w("        " + line)
        w("        co[1] = b; v_f32_st_tnsr(co, gt, o);")
        w("        }")
    w("    }")
    w("    }")
    w("}")
    w("}")
    return "\n".join(L) + "\n", {"backward": backward, "prefetch": prefetch, "strided": strided}



# --------------------------------------------------------------------------------------------------
# Element-factorised conv (the "Z path", MACE's first conv). When the conv input depends only on the
# sender's element (one 0e block: the up-projected embedding) and R = h3 W (an R1-eligible radial
# group), the conv factorises through the 64-wide last hidden layer h3:
#     out[n][ob][M][c] = sum_s sum_j Z[n][m][s][j] W'_{s,k}[j][c]      (m = sh_off_k + M)
#     Z[n][m][s][j]    = sum_{e: rcv(e) = n, elem(snd(e)) = s} Y[e][m] h3(r_e)[j]
#     W'_{s,k}[j][c]   = cg_k W[j][w_off_k - col0 + c] h_s[c]
# for convs whose every out block is written by one instruction that copies a harmonic block (triples
# (M, 0, M, cg_k), species_z_rows). Per edge that is one 64-wide spline row and one vector MAC per
# harmonic (the edge kernel) instead of the full tensor product; the rest is one GEMM per out block with
# K = P*64 for the P elements present. Backward: dZ = G W'^T (GEMMs), then per edge
#     dE/dY[e][m] = <dZ[n][m][s], h3(r_e)>,   dE/dt[e] = <sum_m Y[e][m] dZ[n][m][s], dh3/dt(r_e)>.
#    Z, dZ  [P*64, N*rows_out]  row N*roff_ob + n*d + M as the conv output; element s at columns s*64
#    esp    [E] int32           local element (0..P-1) of each edge's sender (host graph prep)
#    hid    [64, n_int*4]       h3 spline (generate_radial_hidden's table)
#    gyr    [64, E]             receiver kernel output as the R0 receiver pass (reduce_lanes(len(rows), True))
# --------------------------------------------------------------------------------------------------
Z_MAX_ELEMENTS = 12  # Z accumulators / staged dZ rows in VLM: 4 KB per element


def species_z_rows(spec: ConvSpec) -> List[Tuple[int, int, int, int]]:
    """(harmonic m, out row offset, out block size d, component M) of every harmonic an element-factorised
    conv reads, by m; raises NotImplementedError when the conv is not of that form (see above)."""
    if spec.in_l != [0]:
        raise NotImplementedError("the Z path needs a single 0e input block")
    rows, seen = [], set()
    for ins in spec.instrs:
        d = 2 * spec.out_l[ins.out_block] + 1
        if ins.in_block != 0 or ins.out_block in seen:
            raise NotImplementedError("the Z path needs one instruction per out block")
        seen.add(ins.out_block)
        if sorted((M, m1, m2) for M, m1, m2, _ in ins.triples) != [(M, 0, M) for M in range(d)]:
            raise NotImplementedError("the Z path needs instructions that copy a harmonic block")
        if len({cg for *_, cg in ins.triples}) != 1:
            raise NotImplementedError("the Z path needs one CG value per instruction")
        rows += [(ins.sh_off + M, spec.roff_out[ins.out_block], d, M) for M in range(d)]
    if len(seen) != len(spec.out_l) or len({r[0] for r in rows}) != len(rows) or len(rows) > 16:
        raise NotImplementedError("the Z path needs every out block written once from distinct harmonics")
    return sorted(rows)


def _z_edge_scalars(w, n_sp: int, first: bool) -> None:
    """The Z kernels' per-edge scalars (spline interval, t and, with several elements, the sender's
    element from ``esp``), loaded one edge ahead. ``esp`` is written by the host graph prep: on the card
    lsp[snd[e]] would be a scattered scalar load (about 15 ns per edge, measured)."""
    ld_i = lambda t: f"s_i32_ld_g((__global__ int*)gen_addr(ci, {t}))"
    ld_f = lambda t: f"s_f32_ld_g((__global__ float*)gen_addr(ci, {t}))"
    if first:
        w(f"    ci[0] = p0; int rw_n = {ld_i('erow')} * 4; float tt_n = {ld_f('et')};")
        if n_sp > 1:
            w(f"    int sp_n = {ld_i('esp')};")
        return
    w("        const int rw = rw_n; const float tt = tt_n;")
    if n_sp > 1:
        w("        const int ab = sp_n;")
    w(f"        ci[0] = ed + 1 < p1 ? ed + 1 : ed; rw_n = {ld_i('erow')} * 4; tt_n = {ld_f('et')};")
    if n_sp > 1:
        w(f"        sp_n = {ld_i('esp')};")


_Z_HEAD = "int5 ci = {0, 0, 0, 0, 0}, cy = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0}, co = {0, 0, 0, 0, 0};"


def generate_species_z(rows: Sequence[Tuple[int, int, int, int]], n_sp: int,
                       rows_ahead: bool = True, y_vec: bool = True) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) of the Z path's edge kernel (see the block comment above):
    Z[n][m][s] = sum over receiver n's edges with sender element s of Y[e][m] h3(r_e).

    Kernel arguments: hid, erow, et, Y [16, E], esp, rptr, chunks, output Z, scalar N. Index
    space: the receiver chunks. One element (n_sp = 1) keeps the accumulators in registers; otherwise
    they are in VLM, indexed by the sender's element at run time.

    ``rows_ahead`` loads the next edge's four spline rows while this edge computes (its scalars two
    edges ahead). The loop body is short (about 76 bundles), so without it every edge waits for its
    table rows: 4.7 ns/edge against 1.8 predicted by the bundle count (10,976 atoms, 3 elements).
    ``y_vec`` loads the edge's harmonics as one vector and broadcasts them (y_broadcast; kernel argument
    ``bpat`` [64, 8] = broadcast_patterns() after ``chunks``) instead of 16 scalar loads."""
    nm = len(rows)
    if not 1 <= n_sp <= Z_MAX_ELEMENTS:
        raise ValueError(f"the Z path supports 1..{Z_MAX_ELEMENTS} elements")
    reg = n_sp == 1
    L: List[str] = []
    w = L.append
    w("// Generated by turbomace/gaudi/gen_conv.py: element-factorised conv, edge accumulation of Z.")
    w(f"// harmonics {[r[0] for r in rows]}, elements {n_sp}")
    if not reg:
        w(f"__local__ float64 acc[{n_sp * nm}];")
    if y_vec:
        w("__local__ uchar256 bp[8];")
    w("void main(tensor hid, tensor erow, tensor et, tensor Y, tensor esp, tensor rptr, tensor chunks,"
      + (" tensor bpat," if y_vec else "") + " tensor Z, int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w(_Z_HEAD)
    if y_vec:
        w("for (int i = 0; i < 8; i++) { co[1] = i; bp[i] = v_u8_ld_tnsr_b(co, bpat); }")
        w("co[1] = 0;")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("    ci[0] = n + 1;")
    w("    const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    if reg:
        for i in range(nm):
            w(f"    float64 z{i} = 0;")
    else:
        w(f"    for (int i = 0; i < {n_sp * nm}; i++) acc[i] = 0;")
    w("    if (p0 < p1) {")
    if rows_ahead:
        ld_i = lambda t: f"s_i32_ld_g((__global__ int*)gen_addr(ci, {t}))"
        ld_f = lambda t: f"s_f32_ld_g((__global__ float*)gen_addr(ci, {t}))"
        sp = n_sp > 1
        w(f"    ci[0] = p0; const int rw0 = {ld_i('erow')} * 4; float tt_c = {ld_f('et')};"
          + (f" int sp_c = {ld_i('esp')};" if sp else ""))
        for j, nm_ in enumerate("ABCD"):
            w(f"    ct[1] = rw0 + {j}; float64 {nm_}n = v_f32_ld_tnsr_b(ct, hid);")
        w(f"    ci[0] = p0 + 1 < p1 ? p0 + 1 : p0; int rw_n = {ld_i('erow')} * 4; float tt_n = {ld_f('et')};"
          + (f" int sp_n = {ld_i('esp')};" if sp else ""))
        w("    for (int ed = p0; ed < p1; ed++) {")
        w("        const float64 A = An, B = Bn, C = Cn, D = Dn;")
        w("        const float tt = tt_c;" + (" const int ab = sp_c;" if sp else ""))
        for j, nm_ in enumerate("ABCD"):  # the next edge's rows (its scalars came last iteration)
            w(f"        ct[1] = rw_n + {j}; {nm_}n = v_f32_ld_tnsr_b(ct, hid);")
        w("        tt_c = tt_n;" + (" sp_c = sp_n;" if sp else ""))
        w(f"        ci[0] = ed + 2 < p1 ? ed + 2 : p1 - 1; rw_n = {ld_i('erow')} * 4; tt_n = {ld_f('et')};"
          + (f" sp_n = {ld_i('esp')};" if sp else ""))
    else:
        _z_edge_scalars(w, n_sp, True)
        w("    for (int ed = p0; ed < p1; ed++) {")
        _z_edge_scalars(w, n_sp, False)
        for j, nm_ in enumerate("ABCD"):
            w(f"        ct[1] = rw + {j}; const float64 {nm_} = v_f32_ld_tnsr_b(ct, hid);")
    w("        float64 hv = v_f32_mac_b(D, tt, C, 0, 1, 0);")
    w("        hv = v_f32_mac_b(hv, tt, B, 0, 1, 0);")
    w("        hv = v_f32_mac_b(hv, tt, A, 0, 1, 0);")
    if y_vec:
        w("        cy[0] = 0; cy[1] = ed; const float64 yv = v_f32_ld_tnsr_b(cy, Y);")
        for x in y_broadcast("yv", [r[0] for r in rows], "y"):
            w("        " + x)
    else:
        w("        cy[1] = ed;")
        for i, (m, *_) in enumerate(rows):
            w(f"        cy[0] = {m}; const float y{i} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
    for i in range(nm):
        if reg:
            w(f"        z{i} = v_f32_mac_b(hv, y{i}, z{i}, 0, 1, 0);")
        else:
            w(f"        acc[ab * {nm} + {i}] = v_f32_mac_b(hv, y{i}, acc[ab * {nm} + {i}], 0, 1, 0);")
    w("    }")  # edges
    w("    }")  # p0 < p1
    if reg:
        w("    co[0] = 0;")
        for i, (_, roff, d, M) in enumerate(rows):
            w(f"    co[1] = N * {roff} + n * {d} + {M}; v_f32_st_tnsr(co, Z, z{i});")
    else:
        w(f"    for (int sp = 0; sp < {n_sp}; sp++) {{")
        w("    co[0] = sp * 64;")
        for i, (_, roff, d, M) in enumerate(rows):
            w(f"    co[1] = N * {roff} + n * {d} + {M}; v_f32_st_tnsr(co, Z, acc[sp * {nm} + {i}]);")
        w("    }")
    w("    }")  # receivers
    w("}")  # chunks
    w("}")
    return "\n".join(L) + "\n", {"rows": list(rows), "n_sp": n_sp, "rows_ahead": rows_ahead, "y_vec": y_vec}


def generate_species_z_recv(rows: Sequence[Tuple[int, int, int, int]], n_sp: int,
                            y_vec: bool = True) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) of the Z path's receiver kernel: per edge dE/dY[e][m] =
    <dZ[n][m][s], h3> and dE/dt = <sum_m Y[e][m] dZ[n][m][s], dh3/dt>, written to gyr in the R0 receiver
    pass's lanes (reduce_lanes(len(rows), True)). The receiver's dZ rows (every element) are staged in VLM.

    Kernel arguments: hid, erow, et, Y, esp, rptr, chunks, dZ, masks, pats, [bpat, with ``y_vec``: the
    harmonics as one vector load and broadcasts, as in generate_species_z], output gyr, scalar N."""
    nm = len(rows)
    if not 1 <= n_sp <= Z_MAX_ELEMENTS:
        raise ValueError(f"the Z path supports 1..{Z_MAX_ELEMENTS} elements")
    L: List[str] = []
    w = L.append
    w("// Generated by turbomace/gaudi/gen_conv.py: element-factorised conv, receiver pass.")
    w(f"// harmonics {[r[0] for r in rows]}, elements {n_sp}")
    w(f"__local__ float64 dz[{n_sp * nm}];")
    w("__local__ float64 mk[5];")
    w("__local__ uchar256 pt[3];")
    if y_vec:
        w("__local__ uchar256 bp[8];")
    w("void main(tensor hid, tensor erow, tensor et, tensor Y, tensor esp, tensor rptr, tensor chunks, tensor dZ,"
      " tensor masks, tensor pats," + (" tensor bpat," if y_vec else "") + " tensor gyr, int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w(_Z_HEAD)
    w("for (int i = 0; i < 5; i++) { co[1] = i; mk[i] = v_f32_ld_tnsr_b(co, masks); }")
    w("for (int i = 0; i < 3; i++) { co[1] = i; pt[i] = v_u8_ld_tnsr_b(co, pats); }")
    if y_vec:
        w("for (int i = 0; i < 8; i++) { co[1] = i; bp[i] = v_u8_ld_tnsr_b(co, bpat); }")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("    ci[0] = n + 1;")
    w("    const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("    if (p0 < p1) {")
    w(f"    for (int sp = 0; sp < {n_sp}; sp++) {{")
    w("    co[0] = sp * 64;")
    for i, (_, roff, d, M) in enumerate(rows):
        w(f"    co[1] = N * {roff} + n * {d} + {M}; dz[sp * {nm} + {i}] = v_f32_ld_tnsr_b(co, dZ);")
    w("    }")
    _z_edge_scalars(w, n_sp, True)
    w("    for (int ed = p0; ed < p1; ed++) {")
    _z_edge_scalars(w, n_sp, False)
    base = "ab * %d + " % nm if n_sp > 1 else ""
    for j, nm_ in enumerate("ABCD"):
        w(f"        ct[1] = rw + {j}; const float64 {nm_} = v_f32_ld_tnsr_b(ct, hid);")
    w("        float64 hv = v_f32_mac_b(D, tt, C, 0, 1, 0);")
    w("        float64 dv = v_f32_mac_b(D, 1.5f * tt, C, 0, 1, 0);")
    w("        hv = v_f32_mac_b(hv, tt, B, 0, 1, 0);")
    w("        dv = v_f32_mac_b(dv, tt + tt, B, 0, 1, 0);")
    w("        hv = v_f32_mac_b(hv, tt, A, 0, 1, 0);")
    if y_vec:
        w("        cy[0] = 0; cy[1] = ed; const float64 yv = v_f32_ld_tnsr_b(cy, Y);")
        for x in y_broadcast("yv", [r[0] for r in rows], "y"):
            w("        " + x)
    else:
        w("        cy[1] = ed;")
        for i, (m, *_) in enumerate(rows):
            w(f"        cy[0] = {m}; const float y{i} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
    # per quad of harmonics: its dZ rows, the products with h3, its share of dE/dh3 and the first level of
    # the lane reduction, so few vectors are live at once
    red = transposing_reduction([f"q{i}" for i in range(nm)], "gt", True)
    head = [x for x in red if x.startswith("const float64 zv")]
    lvl_a = [x for x in red if x.startswith(("const float64 rqX", "const float64 rqY"))]
    rest = [x for x in red if x not in head and x not in lvl_a]
    for x in head:
        w("        " + x)
    nq = -(-nm // 4)
    for q in range(nq):
        idx = [i for i in range(4 * q, min(4 * q + 4, nm))]
        for i in idx:
            w(f"        const float64 d{i} = dz[{base}{i}];")
            w(f"        const float64 q{i} = d{i} * hv;")
        w(f"        float64 gh{q} = d{idx[0]} * y{idx[0]};")
        for i in idx[1:]:
            w(f"        gh{q} = v_f32_mac_b(d{i}, y{i}, gh{q}, 0, 1, 0);")
        for x in lvl_a[2 * q: 2 * q + 2]:
            w("        " + x)
    w("        const float64 gt = (" + " + ".join(f"gh{q}" for q in range(nq)) + ") * dv;")
    w("        {")
    for x in rest:
        w("        " + x)
    w("        co[0] = 0; co[1] = ed; v_f32_st_tnsr(co, gyr, o);")
    w("        }")
    w("    }")  # edges
    w("    }")  # p0 < p1
    w("    }")  # receivers
    w("}")  # chunks
    w("}")
    return "\n".join(L) + "\n", {"rows": list(rows), "n_sp": n_sp, "ys": [r[0] for r in rows], "y_vec": y_vec}


def strided_slots(nb: int):
    """Edge of each slot 16 b + i of the strided R1 backward (generate_radial_hidden(strided=True))."""
    import numpy as np

    lanes = reduce_lanes(16, False)
    rank = {ln: k for k, ln in enumerate(sorted(lanes))}
    r = np.array([rank[lanes[i]] for i in range(16)], np.int64)
    return (r[None, :] * nb + np.arange(nb)[:, None]).reshape(-1)
