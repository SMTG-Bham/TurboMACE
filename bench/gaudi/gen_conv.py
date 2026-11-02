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
