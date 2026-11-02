"""Generate a model-specialised Gaudi2 TPC-C kernel for the TurboMACE conv forward pass.

This is the E3 prototype of the engine's conv code generator. For one exported ``conv`` op it
emits a kernel with every CG coefficient, block offset and loop trip count fixed at compile time
(E2 showed that compile-time block counts are what let a TPC keep enough loads in flight).

Math (channelwise "uvu" tensor product, aggregated over each receiver's edges):
    out[n][bo][M][u] = sum_{e: rcv(e)=n} sum_{k: out_block=bo} sum_{(M,m1,m2) in CG_k}
                       cg * H[snd(e)][bi][m1][u] * Y[e][sh_off+m2] * R[e][w_off+u]

Device layouts (dims fastest first, all float32 unless noted):
    H       [C, N*rows_in]   block b, node n, component m -> row N*roff_b + n*(2l_b+1) + m
    out     [C, N*rows_out]  same convention for the output irreps
    Y       [16, E]          real spherical harmonics, component normalisation
    table   [n_cols, 4, n_int]  cubic spline coefficients A..D per interval (radial columns)
    erow    [E] int32, et [E]   spline interval and offset t in [0, 1) of each edge
    snd     [E] int32           sender of each edge; edges are sorted by receiver
    rptr    [N+1] int32         CSR offsets by receiver
    chunks  [n_chunks+1] int32  receiver ranges, balanced by edge count on the host
Index space: (chunk, instruction group, 64-channel block).
"""

from __future__ import annotations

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


def _offsets(ls: Sequence[int]) -> List[int]:
    out, acc = [], 0
    for l in ls:
        out.append(acc)
        acc += 2 * l + 1
    return out


def spec_from_program(program, op_index: int) -> ConvSpec:
    """Build a ConvSpec from an exported program's conv op."""
    import ast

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
    col0 = min(i.w_off for i in instrs)
    return ConvSpec(C=muls.pop(), in_l=[l for _, l, _ in ir_in], out_l=[l for _, l, _ in ir_out],
                    instrs=instrs, col0=col0)


def group_instructions(spec: ConvSpec, row_budget: int) -> List[List[int]]:
    """Greedy contiguous packing of instructions so each group accumulates <= row_budget rows."""
    rows = {}
    for k, ins in enumerate(spec.instrs):
        rows.setdefault(ins.out_block, 2 * spec.out_l[ins.out_block] + 1)
    groups: List[List[int]] = []
    cur: List[int] = []
    cur_blocks: set = set()
    used = 0
    for k, ins in enumerate(spec.instrs):
        add = 0 if ins.out_block in cur_blocks else rows[ins.out_block]
        if cur and used + add > row_budget:
            groups.append(cur)
            cur, cur_blocks, used, add = [], set(), 0, rows[ins.out_block]
        cur.append(k)
        cur_blocks.add(ins.out_block)
        used += add
    if cur:
        groups.append(cur)
    return groups


def _f(x: float) -> str:
    return repr(float(x)) + "f"


ABLATIONS = {"snd", "row", "Y", "H", "spline"}


def generate_forward(spec: ConvSpec, row_budget: int = 21, unroll: int = 1,
                     ablate: Sequence[str] = (), prefetch: bool = False) -> Tuple[str, Dict]:
    """Return (TPC-C source, launch metadata) for the conv forward kernel.

    ``ablate`` removes one class of memory access, for locating bottlenecks only (results are
    wrong): ``snd`` (sender index load), ``row`` (spline row/t loads), ``Y`` (harmonic loads),
    ``H`` (sender feature rows), ``spline`` (coefficient rows).
    """
    ablate = set(ablate)
    if ablate - ABLATIONS:
        raise ValueError(f"unknown ablations {sorted(ablate - ABLATIONS)}")
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    ncb = spec.C // 64
    groups = group_instructions(spec, row_budget)
    roff_in, roff_out = spec.roff_in, spec.roff_out
    L: List[str] = []
    w = L.append
    w("// Generated by bench/gaudi/gen_conv.py: conv forward, model-specialised.")
    w(f"// C={spec.C}, input blocks l={spec.in_l}, output blocks l={spec.out_l}, groups={groups}, unroll={unroll}")
    w("void main(tensor H, tensor Y, tensor table, tensor erow, tensor et, tensor snd, tensor rptr,")
    w("          tensor chunks, tensor out, int N)")
    w("{")
    w("    const int5 s = get_index_space_offset();")
    w("    const int5 e = get_index_space_size() + s;")
    w("    int5 ci = {0, 0, 0, 0, 0};")
    for g, ks in enumerate(groups):
        w(f"    if (s[1] <= {g} && {g} < e[1]) {{")
        out_blocks = sorted({spec.instrs[k].out_block for k in ks})
        h_rows = sorted({(spec.instrs[k].in_block, m1) for k in ks for (_, m1, _, _) in spec.instrs[k].triples})
        ys = sorted({spec.instrs[k].sh_off + m2 for k in ks for (_, _, m2, _) in spec.instrs[k].triples})
        w(f"    for (int cb = s[2]; cb < e[2]; cb++) {{")
        w("    const int c0 = cb * 64;")
        w("    for (int c = s[0]; c < e[0]; c++) {")
        w("        ci[0] = c;")
        w("        const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
        w("        ci[0] = c + 1;")
        w("        const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
        w("        for (int n = n0; n < n1; n++) {")
        w("            ci[0] = n;")
        w("            const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
        w("            ci[0] = n + 1;")
        w("            const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
        for ob in out_blocks:
            for M in range(2 * spec.out_l[ob] + 1):
                w(f"            float64 a{ob}_{M} = 0;")
        # T for each (instruction, M, m1) pair: sum over m2 of cg * Y
        pairs: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}
        for k in ks:
            ins = spec.instrs[k]
            for M, m1, m2, cg in ins.triples:
                pairs.setdefault((k, M, m1), []).append((ins.sh_off + m2, cg))

        def scalars(u: int, ed: str) -> None:
            w(f"                ci[0] = {ed};")
            if "snd" in ablate:
                w(f"                const int sn_{u} = ({ed}) & 4095;")
            else:
                w(f"                const int sn_{u} = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
            if "row" in ablate:
                # spread rows over the table: a constant row makes every TPC hit the same addresses
                w(f"                const int rw_{u} = ({ed}) & 1023; const float tt_{u} = 0.5f;")
            else:
                w(f"                const int rw_{u} = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
                w(f"                const float tt_{u} = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
            w(f"                cy[1] = {ed};")
            for m in ys:
                if "Y" in ablate:
                    w(f"                const float y{m}_{u} = {0.1 + 0.01 * m}f;")
                else:
                    w(f"                cy[0] = {m}; const float y{m}_{u} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")

        def loads(u: int) -> None:
            for bi, m1 in h_rows:
                d1 = 2 * spec.in_l[bi] + 1
                if "H" in ablate:
                    w(f"                const float64 h{bi}_{m1}_{u} = {0.5 + 0.1 * m1}f;")
                    continue
                w(f"                ch[1] = N * {roff_in[bi]} + sn_{u} * {d1} + {m1};")
                w(f"                const float64 h{bi}_{m1}_{u} = v_f32_ld_tnsr_b(ch, H);")
            w(f"                ct[2] = rw_{u};")
            for k in ks:
                ins = spec.instrs[k]
                if "spline" in ablate:
                    for j, nm in enumerate("ABCD"):
                        w(f"                const float64 {nm}{k}_{u} = {0.3 + 0.1 * j}f;")
                    continue
                w(f"                ct[0] = {ins.w_off - spec.col0} + c0;")
                for j, nm in enumerate("ABCD"):
                    w(f"                ct[1] = {j}; const float64 {nm}{k}_{u} = v_f32_ld_tnsr_b(ct, table);")

        def compute(u: int) -> None:
            for (k, M, m1), terms in pairs.items():
                expr = " + ".join(f"{_f(cg)} * y{m}_{u}" for m, cg in terms)
                w(f"                const float T{k}_{M}_{m1}_{u} = {expr};")
            for k in ks:
                ins = spec.instrs[k]
                # Horner with explicit vector-scalar MACs (TPC clang does not contract a*b+c).
                w(f"                float64 R{k}_{u} = v_f32_mac_b(D{k}_{u}, tt_{u}, C{k}_{u}, 0, 1, 0);")
                w(f"                R{k}_{u} = v_f32_mac_b(R{k}_{u}, tt_{u}, B{k}_{u}, 0, 1, 0);")
                w(f"                R{k}_{u} = v_f32_mac_b(R{k}_{u}, tt_{u}, A{k}_{u}, 0, 1, 0);")
                for m1 in sorted({m1 for (_, m1, _, _) in ins.triples}):
                    w(f"                const float64 x{k}_{m1}_{u} = h{ins.in_block}_{m1}_{u} * R{k}_{u};")
                for (kk, M, m1) in pairs:
                    if kk == k:
                        w(f"                a{ins.out_block}_{M} = v_f32_mac_b(x{k}_{m1}_{u}, T{k}_{M}_{m1}_{u}, a{ins.out_block}_{M}, 0, 1, 0);")

        w("            int5 cy = {0, 0, 0, 0, 0};")
        w("            int5 ch = {c0, 0, 0, 0, 0};")
        w("            int5 ct = {0, 0, 0, 0, 0};")
        w("            int ed = p0;")
        if unroll > 1:
            w(f"            for (; ed + {unroll - 1} < p1; ed += {unroll}) {{")
            for u in range(unroll):
                scalars(u, f"ed + {u}")
            for u in range(unroll):
                loads(u)
            for u in range(unroll):
                compute(u)
            w("            }")
        if prefetch:
            # Software pipelining by register rotation: the next edge's scalars are loaded while
            # the current edge's vector loads and MACs run (clamped to the last edge).
            names = [("int", "sn"), ("int", "rw"), ("float", "tt")] + [("float", f"y{m}") for m in ys]
            w("            int en = ed;")
            scalars(1, "en")
            for ty, nm in names:
                w(f"            {ty} {nm}_n = {nm}_1;")
            w("            for (; ed < p1; ed++) {")
            for ty, nm in names:
                w(f"                const {ty} {nm}_0 = {nm}_n;")
            w("                en = ed + 1 < p1 ? ed + 1 : ed;")
            scalars(1, "en")
            for ty, nm in names:
                w(f"                {nm}_n = {nm}_1;")
            loads(0)
            compute(0)
            w("            }")
        else:
            w("            for (; ed < p1; ed++) {")
            scalars(0, "ed")
            loads(0)
            compute(0)
            w("            }")
        w("            int5 co = {c0, 0, 0, 0, 0};")
        for ob in out_blocks:
            d = 2 * spec.out_l[ob] + 1
            for M in range(d):
                w(f"            co[1] = N * {roff_out[ob]} + n * {d} + {M};")
                w(f"            v_f32_st_tnsr(co, out, a{ob}_{M});")
        w("        }")
        w("    }")
        w("    }")
        w("    }")
    w("}")
    meta = {"prefetch": prefetch, "ablate": sorted(ablate), "unroll": unroll, "groups": groups, "n_groups": len(groups), "ncb": ncb, "rows_in": spec.rows_in,
            "rows_out": spec.rows_out}
    return "\n".join(L) + "\n", meta


def generate_forward_vlm(spec: ConvSpec, y_from_unit: bool = False, unroll_edges: int = 1,
                         table2d: bool = False, prefetch: bool = False,
                         table_aux: bool = False, radial_input: bool = False) -> Tuple[str, Dict]:
    """Conv forward with one index-space member per receiver chunk covering every instruction and
    channel block; output accumulators live in vector local memory (VLM).

    Each output block belongs to exactly one instruction, so every accumulator row is read and
    written once per edge, while per-edge scalars (sender, spline row and t, harmonics) are loaded
    once per edge instead of once per (group, channel block) member.
    """
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    ncb = spec.C // 64
    roff_in, roff_out = spec.roff_in, spec.roff_out
    n_acc = spec.rows_out * ncb
    if n_acc * 256 > 64 * 1024:
        raise ValueError(f"{n_acc} accumulator vectors do not fit in VLM")
    acc_idx = lambda ob, M, cb: (roff_out[ob] + M) * ncb + cb
    pairs: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}
    for k, ins in enumerate(spec.instrs):
        for M, m1, m2, cg in ins.triples:
            pairs.setdefault((k, M, m1), []).append((ins.sh_off + m2, cg))
    ys = sorted({m for terms in pairs.values() for m, _ in terms})
    h_rows = sorted({(ins.in_block, m1) for ins in spec.instrs for (_, m1, _, _) in ins.triples})
    L: List[str] = []
    w = L.append
    w("// Generated by bench/gaudi/gen_conv.py: conv forward, VLM accumulators, model-specialised.")
    w(f"// C={spec.C}, in l={spec.in_l}, out l={spec.out_l}, accumulators={n_acc}, y_from_unit={y_from_unit}")
    w(f"__local__ float64 acc[{n_acc}];  // VLM arrays must have file scope")
    if radial_input:
        w("void main(tensor H, tensor Y, tensor R, tensor snd, tensor rptr, tensor chunks, tensor out, int N)")
    elif table_aux:  # auxiliary tensors follow the outputs
        w("void main(tensor H, tensor Y, tensor erow, tensor et, tensor snd, tensor rptr,")
        w("          tensor chunks, tensor out, tensor table, int N)")
    else:
        w("void main(tensor H, tensor Y, tensor table, tensor erow, tensor et, tensor snd, tensor rptr,")
        w("          tensor chunks, tensor out, int N)")
    w("{")
    w("    const int5 s = get_index_space_offset();")
    w("    const int5 e = get_index_space_size() + s;")
    w("    int5 ci = {0, 0, 0, 0, 0};")
    w("    int5 cy = {0, 0, 0, 0, 0};")
    w("    int5 ch = {0, 0, 0, 0, 0};")
    w("    int5 ct = {0, 0, 0, 0, 0};")
    w("    int5 co = {0, 0, 0, 0, 0};")
    w("    for (int c = s[0]; c < e[0]; c++) {")
    w("        ci[0] = c;")
    w("        const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("        ci[0] = c + 1;")
    w("        const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("        for (int n = n0; n < n1; n++) {")
    w("            ci[0] = n;")
    w("            const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("            ci[0] = n + 1;")
    w("            const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w(f"            for (int i = 0; i < {n_acc}; i++) acc[i] = 0;")
    if radial_input:
        w("            for (int ed = p0; ed < p1; ed++) {")
        w("                ci[0] = ed;")
        w("                const int sn = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
    elif prefetch:
        w("            ci[0] = p0 < p1 ? p0 : 0;")
        w("            int sn_n = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        w("            int rw_n = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
        w("            float tt_n = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
        w("            for (int ed = p0; ed < p1; ed++) {")
        w("                const int sn = sn_n; const int rw = rw_n; const float tt = tt_n;")
        w("                ci[0] = ed + 1 < p1 ? ed + 1 : ed;")
        w("                sn_n = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        w("                rw_n = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
        w("                tt_n = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
    else:
        w("            for (int ed = p0; ed < p1; ed++) {")
        w("                ci[0] = ed;")
        w("                const int sn = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        w("                const int rw = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
        w("                const float tt = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
    w("                cy[1] = ed;")
    for m in ys:
        w(f"                cy[0] = {m}; const float y{m} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
    for bi, m1 in h_rows:
        d1 = 2 * spec.in_l[bi] + 1
        w(f"                ch[1] = N * {roff_in[bi]} + sn * {d1} + {m1};")
        for cb in range(ncb):
            w(f"                ch[0] = {cb * 64}; const float64 h{bi}_{m1}_{cb} = v_f32_ld_tnsr_b(ch, H);")
    n_blocks = (max(i.w_off for i in spec.instrs) + spec.C - spec.col0) // 64
    if radial_input:
        w(f"                const int rb = ed * {n_blocks};")
    elif table2d:
        w(f"                const int rb = rw * {4 * n_blocks};")
    else:
        w("                ct[2] = rw;")
    for k, ins in enumerate(spec.instrs):
        d_out = 2 * spec.out_l[ins.out_block] + 1
        m1s = sorted({m1 for (_, m1, _, _) in ins.triples})
        # CG.Y products of this instruction only, so few scalars are live at once (no SLM spills).
        for (kk, M, m1), terms in pairs.items():
            if kk == k:
                expr = " + ".join(f"{_f(cg)} * y{m}" for m, cg in terms)
                w(f"                const float T{k}_{M}_{m1} = {expr};")
        for cb in range(ncb):
            if radial_input:
                b = (ins.w_off - spec.col0) // 64 + cb
                w(f"                ct[1] = rb + {b}; const float64 R{k}_{cb} = v_f32_ld_tnsr_b(ct, R);")
            elif table2d:
                b = (ins.w_off - spec.col0) // 64 + cb
                for j, nm in enumerate("ABCD"):
                    w(f"                ct[1] = rb + {b * 4 + j}; const float64 {nm}{k}_{cb} = v_f32_ld_tnsr_b(ct, table);")
            else:
                w(f"                ct[0] = {ins.w_off - spec.col0 + cb * 64};")
                for j, nm in enumerate("ABCD"):
                    w(f"                ct[1] = {j}; const float64 {nm}{k}_{cb} = v_f32_ld_tnsr_b(ct, table);")
            if not radial_input:
                w(f"                float64 R{k}_{cb} = v_f32_mac_b(D{k}_{cb}, tt, C{k}_{cb}, 0, 1, 0);")
                w(f"                R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, B{k}_{cb}, 0, 1, 0);")
                w(f"                R{k}_{cb} = v_f32_mac_b(R{k}_{cb}, tt, A{k}_{cb}, 0, 1, 0);")
            for m1 in m1s:
                w(f"                const float64 x{k}_{m1}_{cb} = h{ins.in_block}_{m1}_{cb} * R{k}_{cb};")
            for M in range(d_out):
                terms = [(m1) for (kk, MM, m1) in pairs if kk == k and MM == M]
                if not terms:
                    continue
                i = acc_idx(ins.out_block, M, cb)
                w(f"                {{ float64 a = acc[{i}];")
                for m1 in terms:
                    w(f"                  a = v_f32_mac_b(x{k}_{m1}_{cb}, T{k}_{M}_{m1}, a, 0, 1, 0);")
                w(f"                  acc[{i}] = a; }}")
    w("            }")
    for ob, l in enumerate(spec.out_l):
        d = 2 * l + 1
        for M in range(d):
            w(f"            co[1] = N * {roff_out[ob]} + n * {d} + {M};")
            for cb in range(ncb):
                w(f"            co[0] = {cb * 64}; v_f32_st_tnsr(co, out, acc[{acc_idx(ob, M, cb)}]);")
    w("        }")
    w("    }")
    w("}")
    return "\n".join(L) + "\n", {"radial_input": radial_input, "table_aux": table_aux, "prefetch": prefetch, "table2d": table2d, "n_blocks": n_blocks, "design": "vlm", "n_groups": 1, "ncb": 1, "groups": [list(range(len(spec.instrs)))],
                                 "accumulators": n_acc}


def generate_forward_vlm2(spec: ConvSpec, radial: str = "spline", edges_per_iter: int = 1,
                          prefetch: bool = False, reg_acc: int = 0) -> Tuple[str, Dict]:
    """Conv forward, one member per receiver chunk, VLM accumulators, several edges per iteration.

    radial: ``spline`` evaluates the cubic table (2D layout [64, n_int * n_blocks * 4], row
    (interval * n_blocks + block) * 4 + coefficient); ``input`` reads precomputed weights
    R [64, E * n_blocks] (row e * n_blocks + block).
    edges_per_iter: edges processed per loop iteration. Each accumulator row is loaded from and
    stored to VLM once per iteration, so VLM traffic per edge falls by this factor (a remainder
    loop handles the last edges of a receiver).
    prefetch (edges_per_iter == 1, radial input): the next edge's sender, its feature rows and the
    first instruction's radial rows are loaded while the current edge computes, so the global-load
    latency at the start of each edge is hidden. Costs 2 * ncb + rows registers across the loop.
    reg_acc: the first reg_acc accumulator vectors are kept in registers instead of VLM, saving a
    VLM load and store each per edge at the cost of register pressure.
    """
    if prefetch and (edges_per_iter != 1 or radial != "input"):
        raise NotImplementedError("prefetch is implemented for edges_per_iter=1 and radial='input'")
    if spec.C % 64:
        raise NotImplementedError("prototype requires C to be a multiple of 64")
    if radial not in ("spline", "input"):
        raise ValueError("radial must be 'spline' or 'input'")
    ncb = spec.C // 64
    roff_in, roff_out = spec.roff_in, spec.roff_out
    n_acc = spec.rows_out * ncb
    n_blocks = (max(i.w_off for i in spec.instrs) + spec.C - spec.col0) // 64
    acc_idx = lambda ob, M, cb: (roff_out[ob] + M) * ncb + cb
    reg_acc = max(0, min(reg_acc, n_acc))
    aref = lambda i: f"r{i}" if i < reg_acc else f"acc[{i}]"
    pairs: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}
    for k, ins in enumerate(spec.instrs):
        for M, m1, m2, cg in ins.triples:
            pairs.setdefault((k, M, m1), []).append((ins.sh_off + m2, cg))
    ys = sorted({m for terms in pairs.values() for m, _ in terms})
    h_rows = sorted({(ins.in_block, m1) for ins in spec.instrs for (_, m1, _, _) in ins.triples})
    L: List[str] = []
    w = L.append
    spline = radial == "spline"
    w("// Generated by bench/gaudi/gen_conv.py (generate_forward_vlm2): conv forward, model-specialised.")
    w(f"// C={spec.C}, in l={spec.in_l}, out l={spec.out_l}, radial={radial}, edges_per_iter={edges_per_iter}")
    w(f"__local__ float64 acc[{n_acc}];")
    if spline:
        w("void main(tensor H, tensor Y, tensor table, tensor erow, tensor et, tensor snd, tensor rptr,")
        w("          tensor chunks, tensor out, int N)")
    else:
        w("void main(tensor H, tensor Y, tensor R, tensor snd, tensor rptr, tensor chunks, tensor out, int N)")
    w("{")
    w("    const int5 s = get_index_space_offset();")
    w("    const int5 e = get_index_space_size() + s;")
    w("    int5 ci = {0, 0, 0, 0, 0};")
    w("    int5 cy = {0, 0, 0, 0, 0};")
    w("    int5 ch = {0, 0, 0, 0, 0};")
    w("    int5 ct = {0, 0, 0, 0, 0};")
    w("    int5 co = {0, 0, 0, 0, 0};")
    w("    for (int c = s[0]; c < e[0]; c++) {")
    w("        ci[0] = c;")
    w("        const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("        ci[0] = c + 1;")
    w("        const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("        for (int n = n0; n < n1; n++) {")
    w("            ci[0] = n;")
    w("            const int p0 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    w("            ci[0] = n + 1;")
    w("            const int p1 = s_i32_ld_g((__global__ int*)gen_addr(ci, rptr));")
    if reg_acc < n_acc:
        w(f"            for (int i = {reg_acc}; i < {n_acc}; i++) acc[i] = 0;")
    for i in range(reg_acc):
        w(f"            float64 r{i} = 0;")
    w("            int ed = p0;")

    def body(U: int) -> None:
        for u in range(U):
            w(f"                ci[0] = ed + {u};")
            w(f"                const int sn{u} = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
            if spline:
                w(f"                const int rw{u} = s_i32_ld_g((__global__ int*)gen_addr(ci, erow));")
                w(f"                const float tt{u} = s_f32_ld_g((__global__ float*)gen_addr(ci, et));")
                w(f"                const int rb{u} = rw{u} * {4 * n_blocks};")
            else:
                w(f"                const int rb{u} = (ed + {u}) * {n_blocks};")
            w(f"                cy[1] = ed + {u};")
            for m in ys:
                w(f"                cy[0] = {m}; const float y{m}_{u} = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
        for u in range(U):
            for bi, m1 in h_rows:
                d1 = 2 * spec.in_l[bi] + 1
                w(f"                ch[1] = N * {roff_in[bi]} + sn{u} * {d1} + {m1};")
                for cb in range(ncb):
                    w(f"                ch[0] = {cb * 64}; const float64 h{bi}_{m1}_{cb}_{u} = v_f32_ld_tnsr_b(ch, H);")
        for k, ins in enumerate(spec.instrs):
            d_out = 2 * spec.out_l[ins.out_block] + 1
            m1s = sorted({m1 for (_, m1, _, _) in ins.triples})
            for u in range(U):
                for (kk, M, m1), terms in pairs.items():
                    if kk == k:
                        expr = " + ".join(f"{_f(cg)} * y{m}_{u}" for m, cg in terms)
                        w(f"                const float T{k}_{M}_{m1}_{u} = {expr};")
            for cb in range(ncb):
                b = (ins.w_off - spec.col0) // 64 + cb
                for u in range(U):
                    if spline:
                        for j, nm in enumerate("ABCD"):
                            w(f"                ct[1] = rb{u} + {b * 4 + j}; const float64 {nm}{k}_{cb}_{u} = v_f32_ld_tnsr_b(ct, table);")
                        w(f"                float64 R{k}_{cb}_{u} = v_f32_mac_b(D{k}_{cb}_{u}, tt{u}, C{k}_{cb}_{u}, 0, 1, 0);")
                        w(f"                R{k}_{cb}_{u} = v_f32_mac_b(R{k}_{cb}_{u}, tt{u}, B{k}_{cb}_{u}, 0, 1, 0);")
                        w(f"                R{k}_{cb}_{u} = v_f32_mac_b(R{k}_{cb}_{u}, tt{u}, A{k}_{cb}_{u}, 0, 1, 0);")
                    else:
                        w(f"                ct[1] = rb{u} + {b}; const float64 R{k}_{cb}_{u} = v_f32_ld_tnsr_b(ct, R);")
                    for m1 in m1s:
                        w(f"                const float64 x{k}_{m1}_{cb}_{u} = h{ins.in_block}_{m1}_{cb}_{u} * R{k}_{cb}_{u};")
                for M in range(d_out):
                    terms = [m1 for (kk, MM, m1) in pairs if kk == k and MM == M]
                    if not terms:
                        continue
                    i = acc_idx(ins.out_block, M, cb)
                    w(f"                {{ float64 a = {aref(i)};")
                    for u in range(U):
                        for m1 in terms:
                            w(f"                  a = v_f32_mac_b(x{k}_{m1}_{cb}_{u}, T{k}_{M}_{m1}_{u}, a, 0, 1, 0);")
                    w(f"                  {aref(i)} = a; }}")

    if prefetch:
        k0 = spec.instrs[0]
        b0 = (k0.w_off - spec.col0) // 64
        def vec_loads(sfx: str, sn: str, edx: str) -> None:
            for bi, m1 in h_rows:
                d1 = 2 * spec.in_l[bi] + 1
                w(f"                ch[1] = N * {roff_in[bi]} + {sn} * {d1} + {m1};")
                for cb in range(ncb):
                    w(f"                ch[0] = {cb * 64}; h{bi}_{m1}_{cb}{sfx} = v_f32_ld_tnsr_b(ch, H);")
            for cb in range(ncb):
                w(f"                ct[1] = ({edx}) * {n_blocks} + {b0 + cb}; Rf{cb}{sfx} = v_f32_ld_tnsr_b(ct, R);")
        w("            if (p0 < p1) {")
        w("            ci[0] = p0;")
        w("            int sn_n = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        for bi, m1 in h_rows:
            for cb in range(ncb):
                w(f"            float64 h{bi}_{m1}_{cb}_n;")
        for cb in range(ncb):
            w(f"            float64 Rf{cb}_n;")
        vec_loads("_n", "sn_n", "p0")
        w("            for (; ed < p1; ed++) {")
        w("                const int sn0 = sn_n;")
        for bi, m1 in h_rows:
            for cb in range(ncb):
                w(f"                const float64 h{bi}_{m1}_{cb}_0 = h{bi}_{m1}_{cb}_n;")
        for cb in range(ncb):
            w(f"                const float64 Rf{cb}_0 = Rf{cb}_n;")
        w("                const int en = ed + 1 < p1 ? ed + 1 : ed;")
        w("                ci[0] = en;")
        w("                sn_n = s_i32_ld_g((__global__ int*)gen_addr(ci, snd));")
        vec_loads("_n", "sn_n", "en")
        # current edge: harmonics, then instructions; instruction 0 uses the prefetched rows
        w("                const int rb0 = ed * %d;" % n_blocks)
        w("                cy[1] = ed;")
        for m in ys:
            w(f"                cy[0] = {m}; const float y{m}_0 = s_f32_ld_g((__global__ float*)gen_addr(cy, Y));")
        for k, ins in enumerate(spec.instrs):
            d_out = 2 * spec.out_l[ins.out_block] + 1
            m1s = sorted({m1 for (_, m1, _, _) in ins.triples})
            for (kk, M, m1), terms in pairs.items():
                if kk == k:
                    expr = " + ".join(f"{_f(cg)} * y{m}_0" for m, cg in terms)
                    w(f"                const float T{k}_{M}_{m1}_0 = {expr};")
            for cb in range(ncb):
                b = (ins.w_off - spec.col0) // 64 + cb
                if k == 0:
                    w(f"                const float64 R{k}_{cb}_0 = Rf{cb}_0;")
                else:
                    w(f"                ct[1] = rb0 + {b}; const float64 R{k}_{cb}_0 = v_f32_ld_tnsr_b(ct, R);")
                for m1 in m1s:
                    w(f"                const float64 x{k}_{m1}_{cb}_0 = h{ins.in_block}_{m1}_{cb}_0 * R{k}_{cb}_0;")
                for M in range(d_out):
                    terms = [m1 for (kk, MM, m1) in pairs if kk == k and MM == M]
                    if not terms:
                        continue
                    i = acc_idx(ins.out_block, M, cb)
                    w(f"                {{ float64 a = {aref(i)};")
                    for m1 in terms:
                        w(f"                  a = v_f32_mac_b(x{k}_{m1}_{cb}_0, T{k}_{M}_{m1}_0, a, 0, 1, 0);")
                    w(f"                  {aref(i)} = a; }}")
        w("            }")
        w("            }")
    else:
        if edges_per_iter > 1:
            w(f"            for (; ed + {edges_per_iter - 1} < p1; ed += {edges_per_iter}) {{")
            body(edges_per_iter)
            w("            }")
        w("            for (; ed < p1; ed++) {")
        body(1)
        w("            }")
    for ob, l in enumerate(spec.out_l):
        d = 2 * l + 1
        for M in range(d):
            w(f"            co[1] = N * {roff_out[ob]} + n * {d} + {M};")
            for cb in range(ncb):
                w(f"            co[0] = {cb * 64}; v_f32_st_tnsr(co, out, {aref(acc_idx(ob, M, cb))});")
    w("        }")
    w("    }")
    w("}")
    meta = {"design": "vlm2", "reg_acc": reg_acc, "prefetch": prefetch, "radial": radial, "edges_per_iter": edges_per_iter, "n_blocks": n_blocks,
            "table2d": spline, "radial_input": not spline, "n_groups": 1, "ncb": 1,
            "groups": [list(range(len(spec.instrs)))], "accumulators": n_acc}
    return "\n".join(L) + "\n", meta
