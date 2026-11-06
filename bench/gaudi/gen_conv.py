"""Generate a model-specialised Gaudi2 TPC-C kernel for the TurboMACE conv forward pass.

Prototype of the engine's conv code generator (experiment E3). For one exported ``conv`` op it emits
a kernel with every CG coefficient, block offset and loop trip count fixed at compile time.

Math (channelwise "uvu" tensor product, aggregated over each receiver's edges):
    out[n][bo][M][u] = sum_{e: rcv(e)=n} sum_{k: out_block=bo} sum_{(M,m1,m2) in CG_k}
                       cg * H[snd(e)][bi][m1][u] * Y[e][sh_off+m2] * R[e][w_off+u]

Kernel design (the result of the sweep in docs/workflow/gaudi.md; the variants that lost are in the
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

Device layouts (dims fastest first, float32 unless noted):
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
    in_block: int
    out_block: int
    sh_off: int
    w_off: int
    triples: List[Tuple[int, int, int, float]]  # (M, m1, m2, cg)


@dataclass
class ConvSpec:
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

    w("// Generated by bench/gaudi/gen_conv.py: conv forward, model-specialised.")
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
                           prefetch: bool = True, order: str = "ilp") -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for the conv receiver pass (see the block comment above).

    Index space and chunks as in the forward kernel. Kernel arguments: H, Y, table, erow, et (spline)
    or R (input), snd, rptr, chunks, G (dE/dout, layout of out), masks ([64, 5], reduce_masks()), pats
    ([64, 3] float32 holding the shuffle byte patterns, shuffle_patterns()), then outputs gyr, gR (input
    only), P (sender_grad only), and the scalar N.

    ``order`` is the emission order of each instruction's work. "chain" finishes one A[k][m1] chain
    and its consumers before the next; "ilp" (fastest for the spline path) runs the A chains of every
    m1 round-robin, then the dE/dY terms, then dE/dR and P; "rr" adds the dE/dY terms inside the
    round-robin. tpc-clang does not reorder these chains itself: in "chain" order over half of the
    edge loop's bundles are stall NOPs.

    The per-edge lane sums use dual-group moves and shuffles (transposing_reduction), not
    v_f32_reduce_add: that intrinsic reads its shuffle patterns through lookup tables, which forces the
    compiler's 16 KB small-VLM mode, and the U table does not fit in 16 KB.
    """
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    if radial not in ("spline", "input"):
        raise ValueError("radial must be 'spline' or 'input'")
    if order not in ("chain", "ilp", "rr"):
        raise ValueError("order must be 'chain', 'ilp' or 'rr'")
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

    w("// Generated by bench/gaudi/gen_conv.py: conv backward receiver pass, model-specialised.")
    w(f"// C={spec.C}, in l={spec.in_l}, out l={spec.out_l}, radial={radial}, sender_grad={sender_grad}, "
      f"U terms={len(u_keys)}, h rows={len(h_rows)}")
    w(f"__local__ float64 U[{len(u_keys) * ncb}];")
    w("__local__ float64 mk[5];")
    w("__local__ uchar256 pt[3];")
    args = ["tensor H", "tensor Y"] + (["tensor table", "tensor erow", "tensor et"] if spline else ["tensor R"])
    args += ["tensor snd", "tensor rptr", "tensor chunks", "tensor G", "tensor masks", "tensor pats", "tensor gyr"]
    args += [] if spline else ["tensor gR"]
    args += ["tensor P"] if sender_grad else []
    w("void main(" + ", ".join(args) + ", int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, cy = {0, 0, 0, 0, 0}, ch = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0};")
    w("int5 cg = {0, 0, 0, 0, 0}, cq = {0, 0, 0, 0, 0}, cp = {0, 0, 0, 0, 0};")
    w("for (int i = 0; i < 5; i++) { cq[1] = i; mk[i] = v_f32_ld_tnsr_b(cq, masks); }")
    w("for (int i = 0; i < 3; i++) { cq[1] = i; pt[i] = v_u8_ld_tnsr_b(cq, pats); }")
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
    if sender_grad:
        w(f"        const int pb = ed * {n_p};")
    w("        cy[1] = ed;")
    for m in ys:
        w(f"        cy[0] = {m}; const float y{m} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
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
                w(f"        cp[1] = rb + {b}; cp[0] = 0; v_f32_st_tnsr(cp, gR, gw{k}_{cb});")
        if sender_grad:
            for pi in range(len(h_rows)):
                val = f"P{pi}" if pi in p_set else "0"
                w(f"        cp[1] = pb + {pi * ncb + cb}; cp[0] = 0; v_f32_st_tnsr(cp, P, {val});")
    # one output vector per edge (layout: reduce_lanes)
    w("        {")
    for line in transposing_reduction([f"Gy{m}" for m in ys], "Gr" if spline else None):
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
    meta = {"radial": radial, "sender_grad": sender_grad, "prefetch": prefetch, "order": order, "n_blocks": n_blocks,
            "u_terms": len(u_keys), "h_rows": len(h_rows), "n_p": n_p, "ys": ys}
    return src, meta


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


def transposing_reduction(vecs: List[str], extra: str = None) -> List[str]:
    """TPC-C lines that sum the 64 lanes of every vector in ``vecs`` (and of ``extra``) into one vector
    ``o`` laid out as reduce_lanes() says. Quads of inputs are folded together at the DG levels, so 16
    inputs cost about 80 vector ops instead of 16 full reductions. Needs ``mk`` (reduce_masks) and
    ``pt`` (shuffle_patterns) in local memory."""
    if len(vecs) > 16:
        raise NotImplementedError("at most 16 reduced vectors")
    v = list(vecs) + ["zv"] * (-len(vecs) % 4)
    L = ["const float64 zv = 0;"] if "zv" in v else []
    L.append("float64 o = 0;")
    for q in range(len(v) // 4):
        a, b, c, d = v[4 * q: 4 * q + 4]
        # level A: DG pairs (0,1), (2,3); a in DG 0/2, b in DG 1/3
        L.append(f"{{ const float64 x1 = {_dg(b, (0, 1, 2, 3), (1, 3), a)};")
        L.append(f"  const float64 x2 = {_dg(b, (0, 0, 2, 2), (1, 3), _dg(a, (1, 0, 3, 2), range(4), a))};")
        L.append("  const float64 X = x1 + x2;")
        L.append(f"  const float64 y1 = {_dg(d, (0, 1, 2, 3), (1, 3), c)};")
        L.append(f"  const float64 y2 = {_dg(d, (0, 0, 2, 2), (1, 3), _dg(c, (1, 0, 3, 2), range(4), c))};")
        L.append("  const float64 Yq = y1 + y2;")
        # level B: halves; DG j now holds input j's 16 partial sums
        L.append(f"  const float64 z1 = {_dg('Yq', (0, 1, 2, 3), (2, 3), 'X')};")
        L.append(f"  const float64 z2 = {_dg('Yq', (0, 0, 0, 1), (2, 3), _dg('X', (2, 3, 0, 1), range(4), 'X'))};")
        L.append("  float64 Z = z1 + z2;")
        L += _group_and_shuffle("Z")
        L.append(f"  o = v_f32_mac_b(Z, mk[{q}], o, 0, 1, 0); }}")
    if extra:
        L.append(f"{{ float64 Z = {extra} + {_dg(extra, (1, 0, 3, 2), range(4), extra)};")
        L.append(f"  Z = Z + {_dg('Z', (2, 3, 0, 1), range(4), 'Z')};")
        L += _group_and_shuffle("Z")
        L.append("  o = v_f32_mac_b(Z, mk[4], o, 0, 1, 0); }")
    return L


def _group_and_shuffle(z: str) -> List[str]:
    return [f"  {z} = {z} + v_f32_mov_group_b({z}, 0xFFFFFFFF, SW_GROUP0_EN|SW_GROUP1_EN|{_ALLDG}, {z}, 1, 0);"] + [
        f"  {z} = {z} + v_f32_shuffle_b({z}, pt[{i}], 0, {z}, 1, 0);" for i in range(3)]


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
    w("// Generated by bench/gaudi/gen_conv.py: conv backward sender segment sum.")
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


def generate_forward_blocked(spec: ConvSpec, radial: str = "spline", block: int = 16,
                             unroll: int = 1) -> Tuple[str, Dict]:
    """Conv forward with edge-block staging (experiment; same arguments and layouts as
    generate_forward). Per block of ``block`` edges of a receiver, the sender rows are gathered into
    VLM once; then each (instruction, channel block) loops over the block's edges with its output
    rows in register accumulators, which are added into the VLM accumulators once per block instead
    of once per edge. The edge scalars (spline row and t, harmonics) are staged in scalar local memory
    with the rows. ``unroll`` edges per inner iteration (1 or 2)."""
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    if unroll not in (1, 2):
        raise ValueError("unroll must be 1 or 2")
    spline = radial == "spline"
    ncb = spec.C // 64
    n_blocks = spec.n_cols // 64
    roff_in, roff_out = spec.roff_in, spec.roff_out
    n_acc = spec.rows_out * ncb
    h_rows = sorted({(ins.in_block, m1) for ins in spec.instrs for (_, m1, _, _) in ins.triples})
    hidx = {r: i for i, r in enumerate(h_rows)}
    n_h = len(h_rows) * ncb
    if (n_acc + block * n_h) * 256 > 64 * 1024:
        raise ValueError("accumulators and staged rows do not fit in VLM")
    acc_idx = lambda ob, M, cb: (roff_out[ob] + M) * ncb + cb
    L: List[str] = []
    w = L.append
    w("// Generated by bench/gaudi/gen_conv.py: conv forward with edge-block staging (experiment).")
    w(f"// C={spec.C}, radial={radial}, block={block}, unroll={unroll}")
    w(f"__local__ float64 acc[{n_acc}];")
    w(f"__local__ float64 hs[{block * n_h}];")
    ys_all = sorted({ins.sh_off + m2 for ins in spec.instrs for (_, _, m2, _) in ins.triples})
    n_s = len(ys_all) + (2 if spline else 0)  # staged scalars per edge: harmonics (+ interval, t)
    yslot = {m: i for i, m in enumerate(ys_all)}
    w(f"__local__ float ss[{block * n_s}];  // scalar local memory: staged edge scalars")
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
    w(f"    for (int i = 0; i < {n_acc}; i++) acc[i] = 0;")
    w(f"    for (int e0 = p0; e0 < p1; e0 += {block}) {{")
    w(f"    const int nb = p1 - e0 < {block} ? p1 - e0 : {block};")
    # stage sender rows
    w("    for (int j = 0; j < nb; j++) {")
    w("        ci[0] = e0 + j;")
    w("        const int sn = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
    if spline:
        w(f"        ss[j * {n_s} + {len(ys_all)}] = (float)(s_i32_ld_g((__global__ int*)gen_addr(ci, erow)) * {4 * n_blocks});")
        w(f"        ss[j * {n_s} + {len(ys_all) + 1}] = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
    w("        cy[1] = e0 + j;")
    for m in ys_all:
        w(f"        cy[0] = {m}; ss[j * {n_s} + {yslot[m]}] = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
    for (bi, m1), i in hidx.items():
        w(f"        ch[1] = N * {roff_in[bi]} + sn * {2 * spec.in_l[bi] + 1} + {m1};")
        for cb in range(ncb):
            w(f"        ch[0] = {cb * 64}; hs[j * {n_h} + {i * ncb + cb}] = v_f32_ld_tnsr_b(ch, H);")
    w("    }")
    for k, ins in enumerate(spec.instrs):
        pairs: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        for M, m1, m2, cg in ins.triples:
            pairs.setdefault((M, m1), []).append((ins.sh_off + m2, cg))
        ys = sorted({m for t in pairs.values() for m, _ in t})
        Ms = sorted({M for (M, _) in pairs})
        m1s = sorted({m1 for (_, m1) in pairs})
        for cb in range(ncb):
            b = (ins.w_off - spec.col0) // 64 + cb
            for M in Ms:
                w(f"    float64 a{k}_{M}_{cb} = 0;")
            w(f"    for (int j = 0; j < nb; j += {unroll}) {{")
            for uu in range(unroll):
                jj = f"j + {uu}" if uu else "j"
                if uu:
                    w(f"        if (j + {uu} < nb) {{")
                ind = "        " + ("    " if uu else "")
                v = f"_{uu}"
                w(f"{ind}const int ed{v} = e0 + {jj};")
                w(f"{ind}const int sb{v} = ({jj}) * {n_s};")
                if spline:
                    w(f"{ind}const int rb{v} = (int)ss[sb{v} + {len(ys_all)}];")
                    w(f"{ind}const float tt{v} = ss[sb{v} + {len(ys_all) + 1}];")
                else:
                    w(f"{ind}const int rb{v} = ed{v} * {n_blocks};")
                for m in ys:
                    w(f"{ind}const float y{m}{v} = ss[sb{v} + {yslot[m]}];")
                for (M, m1), terms in pairs.items():
                    w(f"{ind}const float T{M}_{m1}{v} = " + " + ".join(f"{_f(cg)} * y{m}{v}" for m, cg in terms) + ";")
                if spline:
                    for jn, nm in enumerate("ABCD"):
                        w(f"{ind}ct[1] = rb{v} + {b * 4 + jn}; const float64 {nm}{v} = v_f32_ld_tnsr_b(ct, table);")
                    w(f"{ind}float64 Rr{v} = v_f32_mac_b(D{v}, tt{v}, C{v}, 0, 1, 0);")
                    w(f"{ind}Rr{v} = v_f32_mac_b(Rr{v}, tt{v}, B{v}, 0, 1, 0);")
                    w(f"{ind}Rr{v} = v_f32_mac_b(Rr{v}, tt{v}, A{v}, 0, 1, 0);")
                else:
                    w(f"{ind}ct[1] = rb{v} + {b}; const float64 Rr{v} = v_f32_ld_tnsr_b(ct, R);")
                for m1 in m1s:
                    w(f"{ind}const float64 x{m1}{v} = hs[({jj}) * {n_h} + {hidx[(ins.in_block, m1)] * ncb + cb}] * Rr{v};")
                for (M, m1) in pairs:
                    w(f"{ind}a{k}_{M}_{cb} = v_f32_mac_b(x{m1}{v}, T{M}_{m1}{v}, a{k}_{M}_{cb}, 0, 1, 0);")
                if uu:
                    w("        }")
            w("    }")
            for M in Ms:
                i = acc_idx(ins.out_block, M, cb)
                w(f"    acc[{i}] = acc[{i}] + a{k}_{M}_{cb};")
    w("    }")  # blocks
    for ob, l in enumerate(spec.out_l):
        d = 2 * l + 1
        for M in range(d):
            w(f"    co[1] = N * {roff_out[ob]} + n * {d} + {M};")
            for cb in range(ncb):
                w(f"    co[0] = {cb * 64}; v_f32_st_tnsr(co, out, acc[{acc_idx(ob, M, cb)}]);")
    w("    }")  # receivers
    w("}")  # chunks
    w("}")
    return "\n".join(L) + "\n", {"radial": radial, "block": block, "unroll": unroll, "n_blocks": n_blocks,
                                 "accumulators": n_acc, "design": "blocked"}
