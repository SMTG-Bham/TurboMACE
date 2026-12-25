"""Generate model-specialised Gaudi2 TPC-C kernels for the symmetric contraction (``symcon`` op).

Math (channelwise, per node n with element s and channel u; x = the node's input components
concatenated over the irreps blocks, 16 for l <= 3)::

    mv[m]        = prod_{p} x[mono[m][p]]                         (degree 1-3 monomials)
    out_b[M][u] += uval[t] * W_b[s][k][u] * mv[m]                 for each term t = (M, m, k)

Forward: per node and 64-channel block, every monomial is formed once and its terms accumulate
uval * mv into VLM accumulators A[(M, k)]; then out[M] = sum_k W[s][k] * A[(M, k)].
Backward: Gk[(M, k)] = W[s][k] * g[M] goes to VLM; per monomial T = sum over its terms of
uval * Gk[(M, k)]; dE/dx[comp_p] += T * prod_{q != p} x[comp_q] (registers, 16 vectors).

Device layouts (dims fastest first, float32)::

    X    [C, N*rows_in]    block b, node n, component m -> row N*roff_b + n*(2l_b+1) + m
    out  [C, N*rows_out]   same convention for the output blocks; G (dE/dout) likewise; dX like X
    W_b  [C, n_el*K_b]     row el*K_b + k
    spc  [N] int32         model element of each node
    chunks [n_chunks+1] int32  node ranges
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class SymconBlock:
    """One output block of degree ``L``: its monomials and their (M, k, coefficient) terms."""

    L: int
    K: int
    monos: List[Tuple[int, ...]]           # component indices of each used monomial
    terms: Dict[int, List[Tuple[int, int, float]]]  # monomial -> [(M, k, uval)]


@dataclass
class SymconSpec:
    """Channels, irreps blocks and element count of one symmetric contraction (:func:`symcon_spec`)."""

    C: int
    in_l: List[int]
    blocks: List[SymconBlock]
    n_el: int

    @property
    def rows_in(self) -> int:
        return sum(2 * l + 1 for l in self.in_l)

    @property
    def rows_out(self) -> int:
        return sum(2 * b.L + 1 for b in self.blocks)

    def comp_rows(self) -> List[Tuple[int, int, int]]:
        """(row offset of the block, d, m) of each input component, in concatenation order."""
        out, off = [], 0
        for l in self.in_l:
            d = 2 * l + 1
            out += [(off, d, m) for m in range(d)]
            off += d
        return out


def block_weights(program, op, b: int):
    """Weights of block ``b`` as [n_el, K, C] float64 for every element of the model: element-agnostic products
    (one weight set, [1, K, C], as in MACE-MH-1) are repeated, so the kernels index them by element as usual."""
    import numpy as np

    W = np.asarray(program.tensors[op.params[f"w{b}"]], np.float64)
    n_el = len(program.meta["atomic_numbers"])
    W = W.reshape(W.shape[0], -1, W.shape[-1])
    if W.shape[0] == 1 and n_el > 1:
        W = np.repeat(W, n_el, axis=0)
    return W


def symcon_spec(program, op_index: int) -> SymconSpec:
    """Build a SymconSpec from an exported program's ``symcon`` op."""
    op = program.ops[op_index]
    if op.op != "symcon":
        raise ValueError(f"op {op_index} is {op.op}, not symcon")
    attr = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
    ir_in = attr(op.attrs["irreps_in"])
    muls = {m for m, _, _ in ir_in}
    if len(muls) != 1:
        raise ValueError("symcon input blocks must share one multiplicity")
    blocks = []
    for b, blk in enumerate(attr(op.attrs["blocks"])):
        mono = program.tensors[op.params[f"mono{b}"]].reshape(-1, int(blk.get("correlation", 3))).tolist()
        uidx = program.tensors[op.params[f"uidx{b}"]].reshape(-1, 3).tolist()
        uval = program.tensors[op.params[f"uval{b}"]].reshape(-1).tolist()
        W = program.tensors[op.params[f"w{b}"]]
        terms: Dict[int, List[Tuple[int, int, float]]] = {}
        for (M, m, k), v in zip(uidx, uval):
            terms.setdefault(int(m), []).append((int(M), int(k), float(v)))
        monos = [tuple(int(c) for c in mono[m] if c >= 0) for m in range(len(mono))]
        blocks.append(SymconBlock(int(blk["L"]), int(W.shape[1]), monos, terms))
    n_el = len(program.meta["atomic_numbers"])  # element-agnostic weights ([1, K, C]) are repeated per element
    return SymconSpec(C=muls.pop(), in_l=[l for _, l, _ in ir_in], blocks=blocks, n_el=n_el)


def _f(x: float) -> str:
    return repr(float(x)) + "f"


def _prologue(L: List[str], args: str, vlm: List[str]) -> None:
    w = L.append
    for v in vlm:
        w(v)
    w(f"void main({args}, int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, cx = {0, 0, 0, 0, 0}, cw = {0, 0, 0, 0, 0}, co = {0, 0, 0, 0, 0};")
    w("int spl = -1;  // element whose weight rows are in wv (nodes are sorted by element)")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int sp = s_i32_ld_g((__global__ int*)gen_addr(ci, spc));")


def generate_symcon_forward(spec: SymconSpec) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for the symcon forward kernel. Arguments: X, spc, W_0..W_{B-1},
    chunks, out, N."""
    if spec.C % 64:
        raise NotImplementedError("C must be a multiple of 64")
    ncb = spec.C // 64
    rows = spec.comp_rows()
    pairs = [sorted({(M, k) for ts in b.terms.values() for (M, k, _) in ts}) for b in spec.blocks]
    n_acc = max(len(p) for p in pairs)
    if n_acc * 256 > 64 * 1024:
        raise ValueError("symcon accumulators do not fit in VLM")
    L: List[str] = []
    w = L.append
    w("// Generated by turbomace/gaudi/gen_symcon.py: symmetric contraction forward.")
    wargs = ", ".join(f"tensor W{b}" for b in range(len(spec.blocks)))
    _prologue(L, f"tensor X, tensor spc, {wargs}, tensor chunks, tensor out", [f"__local__ float64 acc[{n_acc}];"])
    out_off = 0
    for b, blk in enumerate(spec.blocks):
        pidx = {p: i for i, p in enumerate(pairs[b])}
        d_out = 2 * blk.L + 1
        used = sorted({c for m in blk.terms for c in blk.monos[m]})
        for cb in range(ncb):
            first = set()
            w("    {")
            w(f"    cx[0] = {cb * 64};")
            for i in used:
                off, d, mm = rows[i]
                w(f"    cx[1] = N * {off} + n * {d} + {mm}; const float64 x{i}_{cb} = v_f32_ld_tnsr_b(cx, X);")
            for m in sorted(blk.terms):
                comps = blk.monos[m]
                expr = " * ".join(f"x{c}_{cb}" for c in comps) if comps else "1.0f"
                w(f"    {{ const float64 mv = {expr};")
                for M, k, v in blk.terms[m]:
                    i = pidx[(M, k)]
                    if i in first:
                        w(f"      acc[{i}] = v_f32_mac_b(mv, {_f(v)}, acc[{i}], 0, 1, 0);")
                    else:
                        w(f"      acc[{i}] = mv * {_f(v)};")
                        first.add(i)
                w("    }")
            # out[M] = sum_k W[sp][k] * acc[(M, k)]
            ks = sorted({k for (_, k) in pairs[b]})
            for M in range(d_out):
                w(f"    float64 o{M} = 0;")
            for k in ks:
                w(f"    cw[0] = {cb * 64}; cw[1] = sp * {blk.K} + {k}; {{ const float64 wk = v_f32_ld_tnsr_b(cw, W{b});")
                for M in range(d_out):
                    if (M, k) in pidx:
                        w(f"      o{M} = v_f32_mac_b(wk, acc[{pidx[(M, k)]}], o{M}, 0, 1, 0);")
                w("    }")
            for M in range(d_out):
                w(f"    co[1] = N * {out_off} + n * {d_out} + {M}; co[0] = {cb * 64}; v_f32_st_tnsr(co, out, o{M});")
            w("    }")
        out_off += d_out
    w("    }")
    w("}")
    w("}")
    return "\n".join(L) + "\n", {"accumulators": n_acc}


# Code size limit. A TPC kernel whose per-node loop body is longer than about 2800 VLIW bundles
# (90 KB of code) runs 7-12x slower than its bundle count predicts (measured on the layer-1
# contraction of MACE-MP-0 medium: 2822 bundles at the predicted speed, 3259 7x slower, 3895 12x,
# 9293 10x): the body no longer fits the instruction cache. Every kernel here therefore loops over
# the 64-channel blocks at run time (one copy of the body) and is split into parts whose estimated
# body stays below BODY_BUDGET operations.
BODY_BUDGET = 1600


def _fwd_cost(blk: SymconBlock, ks) -> int:
    ks = set(ks)
    monos = [m for m, ts in blk.terms.items() if any(k in ks for _, k, _ in ts)]
    terms = sum(1 for m in monos for _, k, _ in blk.terms[m] if k in ks)
    return terms + sum(max(0, len(blk.monos[m]) - 1) for m in monos) + 3 * len(ks) * (2 * blk.L + 1)


def forward_parts(spec: SymconSpec, budget: int = BODY_BUDGET) -> List[Tuple[int, List[int]]]:
    """(block, k values) of each forward kernel: the accumulators (M, k) of a block split by ranges of
    k so that each part's body stays small (see BODY_BUDGET). The first part of a block writes its
    output rows and the others add to them."""
    parts = []
    for b, blk in enumerate(spec.blocks):
        ks_all = sorted({k for ts in blk.terms.values() for (_, k, _) in ts})
        cur: List[int] = []
        for k in ks_all:
            if cur and _fwd_cost(blk, cur + [k]) > budget:
                parts.append((b, cur))
                cur = []
            cur.append(k)
        if cur:
            parts.append((b, cur))
    return parts


def _weight_cache(L: List[str], K: int, ks: List[int], ncb: int) -> None:
    """Reload the rows W[sp][k] (k in ks, every channel block) into VLM ``wv`` when the element
    changes. Nodes are sorted by element, so this happens a few times per member instead of loading
    K rows per node and channel block from HBM (which made the kernels 2-3x slower than their bundle
    counts)."""
    w = L.append
    w("    if (sp != spl) {")
    w("        spl = sp;")
    for ki, k in enumerate(ks):
        for cb in range(ncb):
            w(f"        cw[0] = {cb * 64}; cw[1] = sp * {K} + {k}; wv[{ki * ncb + cb}] = v_f32_ld_tnsr_b(cw, W);")
    w("    }")


def generate_symcon_forward_part(spec: SymconSpec, block: int, ks: List[int], first: bool) -> Tuple[str, Dict]:
    """One forward part (see forward_parts). Arguments: X, spc, W_block, chunks, out, N. ``first``
    writes every output row of the block; otherwise the part adds its rows."""
    if spec.C % 64:
        raise NotImplementedError("C must be a multiple of 64")
    ncb = spec.C // 64
    rows = spec.comp_rows()
    blk = spec.blocks[block]
    kset = set(ks)
    terms = {m: [t for t in ts if t[1] in kset] for m, ts in blk.terms.items()}
    terms = {m: ts for m, ts in terms.items() if ts}
    pairs = sorted({(M, k) for ts in terms.values() for (M, k, _) in ts})
    pidx = {pr: i for i, pr in enumerate(pairs)}
    out_off = sum(2 * b.L + 1 for b in spec.blocks[:block])
    d_out = 2 * blk.L + 1
    used = sorted({c for m in terms for c in blk.monos[m]})
    L: List[str] = []
    w = L.append
    w(f"// Generated by turbomace/gaudi/gen_symcon.py: symmetric contraction forward, block {block}, "
      f"k {ks[0]}..{ks[-1]} ({len(pairs)} accumulators, {sum(map(len, terms.values()))} terms), first={first}.")
    _prologue(L, "tensor X, tensor spc, tensor W, tensor chunks, tensor out", [f"__local__ float64 wv[{len(ks) * ncb}];"])
    _weight_cache(L, blk.K, ks, ncb)
    w(f"    for (int cb = 0; cb < {ncb * 64}; cb += 64) {{")
    w("    const int cbi = cb >> 6;")
    w("    cx[0] = cb; cw[0] = cb; co[0] = cb;")
    for i in used:
        off, d, mm = rows[i]
        w(f"    cx[1] = N * {off} + n * {d} + {mm}; const float64 x{i} = v_f32_ld_tnsr_b(cx, X);")
    w("    float64 " + ", ".join(f"a{i}" for i in range(len(pairs))) + ";")
    seen = set()
    for m in sorted(terms):
        comps = blk.monos[m]
        expr = " * ".join(f"x{c}" for c in comps) if comps else "1.0f"
        w(f"    {{ const float64 mv = {expr};")
        for M, k, v in terms[m]:
            i = pidx[(M, k)]
            if i in seen:
                w(f"      a{i} = v_f32_mac_b(mv, {_f(v)}, a{i}, 0, 1, 0);")
            else:
                w(f"      a{i} = mv * {_f(v)};")
                seen.add(i)
        w("    }")
    for M in range(d_out):
        w(f"    float64 o{M} = 0;")
    for ki, k in enumerate(ks):
        w(f"    {{ const float64 wk = wv[{ki * ncb} + cbi];")
        for M in range(d_out):
            if (M, k) in pidx:
                w(f"      o{M} = v_f32_mac_b(wk, a{pidx[(M, k)]}, o{M}, 0, 1, 0);")
        w("    }")
    for M in range(d_out):
        w(f"    co[1] = N * {out_off} + n * {d_out} + {M};")
        if first:
            w(f"    v_f32_st_tnsr(co, out, o{M});")
        elif any(pr[0] == M for pr in pairs):
            w(f"    v_f32_st_tnsr(co, out, v_f32_ld_tnsr_b(co, out) + o{M});")
    w("    }")
    w("    }")
    w("}")
    w("}")
    return "\n".join(L) + "\n", {"accumulators": len(pairs)}


def backward_parts(spec: SymconSpec, max_monos: int = 64) -> List[Tuple[int, List[int]]]:
    """(block, monomials) of each backward kernel: tpc-clang cannot compile the fully unrolled backward
    of a large contraction (1616 terms did not finish in 200 s), so it is split into kernels of at most
    ``max_monos`` monomials; the first writes dE/dX and the others add to it."""
    parts = []
    for b, blk in enumerate(spec.blocks):
        ms = sorted(blk.terms)
        parts += [(b, ms[i: i + max_monos]) for i in range(0, len(ms), max_monos)]
    return parts


def generate_symcon_backward(spec: SymconSpec, block: int, monos: List[int], first: bool) -> Tuple[str, Dict]:
    """Return (TPC-C source, metadata) for one part of dE/dX (see backward_parts). Arguments: X, spc,
    W_block, G, chunks, dX, N. ``first`` writes every row of dX (zeros where the part adds nothing);
    otherwise the part adds its contributions to the rows it touches."""
    ncb = spec.C // 64
    rows = spec.comp_rows()
    blk = spec.blocks[block]
    pairs = sorted({(M, k) for m in monos for (M, k, _) in blk.terms[m]})
    pidx = {p: i for i, p in enumerate(pairs)}
    out_off = sum(2 * b.L + 1 for b in spec.blocks[:block])
    d_out = 2 * blk.L + 1
    used = sorted({c for m in monos for c in blk.monos[m]})
    L: List[str] = []
    w = L.append
    w(f"// Generated by turbomace/gaudi/gen_symcon.py: symmetric contraction backward, block {block}, "
      f"{len(monos)} monomials, first={first}.")
    ks = sorted({k for (_, k) in pairs})
    kidx = {k: i for i, k in enumerate(ks)}
    _prologue(L, "tensor X, tensor spc, tensor W, tensor G, tensor chunks, tensor dX",
              [f"__local__ float64 gk[{max(1, len(pairs))}];", f"__local__ float64 wv[{max(1, len(ks) * ncb)}];"])
    _weight_cache(L, blk.K, ks, ncb)
    for cb in range(1):  # one body, looped over the channel blocks at run time (code size)
        w(f"    for (int cb = 0; cb < {ncb * 64}; cb += 64) {{")
        w("    const int cbi = cb >> 6;")
        w("    cx[0] = cb; cw[0] = cb; co[0] = cb;")
        for i in used:
            off, d, mm = rows[i]
            w(f"    cx[1] = N * {off} + n * {d} + {mm}; const float64 x{i} = v_f32_ld_tnsr_b(cx, X);")
        Ms = sorted({M for (M, _) in pairs})
        for M in Ms:
            w(f"    co[1] = N * {out_off} + n * {d_out} + {M}; const float64 g{M} = v_f32_ld_tnsr_b(co, G);")
        for k in ks:
            w(f"    {{ const float64 wk = wv[{kidx[k] * ncb} + cbi];")
            for M in Ms:
                if (M, k) in pidx:
                    w(f"      gk[{pidx[(M, k)]}] = wk * g{M};")
            w("    }")
        w("    float64 " + ", ".join(f"dx{c}" for c in used) + ";")
        dx_set = set()
        for m in monos:
            comps = blk.monos[m]
            ts = blk.terms[m]
            w(f"    {{ float64 T = gk[{pidx[(ts[0][0], ts[0][1])]}] * {_f(ts[0][2])};")
            for M, k, v in ts[1:]:
                w(f"      T = v_f32_mac_b(gk[{pidx[(M, k)]}], {_f(v)}, T, 0, 1, 0);")
            for p, c in enumerate(comps):
                others = [comps[q] for q in range(len(comps)) if q != p]
                term = "T" + "".join(f" * x{o}" for o in others)
                w(f"      dx{c} = dx{c} + {term};" if c in dx_set else f"      dx{c} = {term};")
                dx_set.add(c)
            w("    }")
        for i in range(len(rows)):
            off, d, mm = rows[i]
            w(f"    cx[1] = N * {off} + n * {d} + {mm};")
            if first:
                w(f"    v_f32_st_tnsr(cx, dX, {f'dx{i}' if i in dx_set else '0'});")
            elif i in dx_set:
                w(f"    v_f32_st_tnsr(cx, dX, v_f32_ld_tnsr_b(cx, dX) + dx{i});")
        w("    }")
    w("    }")
    w("}")
    w("}")
    return "\n".join(L) + "\n", {"gk": len(pairs), "monos": len(monos)}


# ---------------------------------------------------------------------------------------------------
# Weights-first variant (experiment, 7 November). The forward above accumulates every term
# (M, m, k) with its scalar U value into one accumulator per (M, k) and contracts with W[s][k] at the
# end: 1616 MACs and 159 accumulators per node and channel block for layer 1's L = 1 block. Folding the
# weights into the U coefficients per element first,
#     cw[s][(M, m)][u] = sum_k uval(M, m, k) W[s][k][u]            (host, float64, once per model),
# leaves one vector MAC per (M, m) pair (316 for that block, 94 for L = 0) into at most 2L+1 register
# outputs: out[M][u] = sum_m cw[s][(M, m)][u] * mv[m][u]. As in MACE's own implementation, which
# contracts U with the weights before the features; here the per-element tables sit in VLM.
# The channel-block loop is outermost, so a part's VLM table holds one 64-channel block of its pairs.

WF_MAX_PAIRS = 150
WF_CHAINS = 4
WF_HORNER = True
WF_MAX_LIVE = 12
WF_BWD_MONOS = 64


def wf_pairs(blk: SymconBlock) -> List[Tuple[int, int]]:
    """(M, m) pairs of a block in table-row order: monomials ascending, then M."""
    return [(M, m) for m in sorted(blk.terms) for M in sorted({M for M, _, _ in blk.terms[m]})]


def wf_table(spec: SymconSpec, block: int, W) -> "np.ndarray":
    """float32 [n_el * P, C] table, row el * P + j = sum_k uval * W[el][k] for pair j of wf_pairs (float64
    sums). ``W`` is the block's weights [n_el * K, C] (or [n_el, K, C])."""
    import numpy as np

    blk = spec.blocks[block]
    W = np.asarray(W, np.float64).reshape(spec.n_el, blk.K, spec.C)
    pairs = wf_pairs(blk)
    U = np.zeros((len(pairs), blk.K))
    row = {pr: j for j, pr in enumerate(pairs)}
    for m, ts in blk.terms.items():
        for M, k, v in ts:
            U[row[(M, m)], k] += v
    return np.einsum("jk,ekc->ejc", U, W).reshape(spec.n_el * len(pairs), spec.C).astype(np.float32)


def wf_parts(spec: SymconSpec, max_pairs: int = WF_MAX_PAIRS) -> List[Tuple[int, List[int]]]:
    """(block, monomials) of each weights-first kernel: whole monomials, at most ``max_pairs`` (M, m)
    pairs per part (one VLM vector each)."""
    parts = []
    for b, blk in enumerate(spec.blocks):
        cur, n = [], 0
        for m in sorted(blk.terms):
            k = len({M for M, _, _ in blk.terms[m]})
            if cur and n + k > max_pairs:
                parts.append((b, cur))
                cur, n = [], 0
            cur.append(m)
            n += k
        if cur:
            parts.append((b, cur))
    return parts


def _wf_prologue(L: List[str], args: str, n_pairs: int, ncb: int) -> None:
    w = L.append
    w(f"__local__ float64 cv[{max(1, n_pairs)}];")
    w(f"void main({args}, int N)")
    w("{")
    w("const int5 s = get_index_space_offset();")
    w("const int5 e = get_index_space_size() + s;")
    w("int5 ci = {0, 0, 0, 0, 0}, cx = {0, 0, 0, 0, 0}, cw = {0, 0, 0, 0, 0}, co = {0, 0, 0, 0, 0};")
    w(f"for (int cb = 0; cb < {ncb * 64}; cb += 64) {{")
    w("cx[0] = cb; cw[0] = cb; co[0] = cb;")
    w("int spl = -1;  // element whose table rows (this channel block) are in cv")
    w("for (int c = s[0]; c < e[0]; c++) {")
    w("    ci[0] = c;")
    w("    const int n0 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    ci[0] = c + 1;")
    w("    const int n1 = s_i32_ld_g((__global__ int*)gen_addr(ci, chunks));")
    w("    for (int n = n0; n < n1; n++) {")
    w("    ci[0] = n;")
    w("    const int sp = s_i32_ld_g((__global__ int*)gen_addr(ci, spc));")


def _wf_cache(L: List[str], P: int, rows: List[int]) -> None:
    w = L.append
    w("    if (sp != spl) {")
    w("        spl = sp;")
    for j, r in enumerate(rows):
        w(f"        cw[1] = sp * {P} + {r}; cv[{j}] = v_f32_ld_tnsr_b(cw, CW);")
    w("    }")


def generate_symcon_forward_wf(spec: SymconSpec, block: int, monos: List[int], first: bool) -> Tuple[str, Dict]:
    """Weights-first forward part. Arguments: X, spc, CW (the block's wf_table, [C, n_el * P]), chunks, out,
    N. ``first`` writes every output row of the block; otherwise the part adds its rows."""
    if spec.C % 64:
        raise NotImplementedError("C must be a multiple of 64")
    ncb = spec.C // 64
    rows = spec.comp_rows()
    blk = spec.blocks[block]
    allp = wf_pairs(blk)
    prow = {pr: j for j, pr in enumerate(allp)}
    mset = set(monos)
    pairs = [pr for pr in allp if pr[1] in mset]
    out_off = sum(2 * b.L + 1 for b in spec.blocks[:block])
    d_out = 2 * blk.L + 1
    used = sorted({c for m in monos for c in blk.monos[m]})
    L: List[str] = []
    w = L.append
    w(f"// Generated by turbomace/gaudi/gen_symcon.py: weights-first symmetric contraction forward, block {block}, "
      f"{len(monos)} monomials, {len(pairs)} pairs, first={first}.")
    _wf_prologue(L, "tensor X, tensor spc, tensor CW, tensor chunks, tensor out", len(pairs), ncb)
    _wf_cache(L, len(allp), [prow[pr] for pr in pairs])
    for i in used:
        off, d, mm = rows[i]
        w(f"    cx[1] = N * {off} + n * {d} + {mm}; const float64 x{i} = v_f32_ld_tnsr_b(cx, X);")
    Ms = sorted({M for M, _ in pairs})
    # WF_CHAINS independent partial sums per output, so the MAC chains overlap (one chain per output
    # left most bundles as stall NOPs)
    nch = max(1, min(WF_CHAINS, WF_MAX_LIVE // max(1, len(Ms))))
    for M in Ms:
        for q in range(nch):
            w(f"    float64 o{M}_{q} = 0;")
    cnt = {M: 0 for M in Ms}
    if WF_HORNER:
        _emit_horner(L, blk, pairs, nch, cnt, d_out, Ms)
    else:
        # pairs in component order, so monomials sharing a degree-2 prefix are adjacent and each prefix is
        # live only for its group
        order = sorted(range(len(pairs)), key=lambda j: (blk.monos[pairs[j][1]], pairs[j][0]))
        cur = None
        for j in order:
            M, m = pairs[j]
            c = blk.monos[m]
            if len(c) == 3 and c[:2] != cur:
                if cur is not None:
                    w("    }")
                cur = c[:2]
                w(f"    {{ const float64 pp = x{c[0]} * x{c[1]};")
            elif len(c) != 3 and cur is not None:
                w("    }")
                cur = None
            e = f"pp * x{c[2]}" if len(c) == 3 else " * ".join(f"x{i}" for i in c)
            q = cnt[M] % nch
            cnt[M] += 1
            w(f"    o{M}_{q} = v_f32_mac_b({e}, cv[{j}], o{M}_{q}, 0, 1, 0);")
        if cur is not None:
            w("    }")
        for M in range(d_out):
            w(f"    const float64 o{M} = " + (" + ".join(f"o{M}_{q}" for q in range(nch)) if M in Ms else "0") + ";")
    for M in range(d_out):
        w(f"    co[1] = N * {out_off} + n * {d_out} + {M};")
        if first:
            w(f"    v_f32_st_tnsr(co, out, o{M});")
        elif M in Ms:
            w(f"    v_f32_st_tnsr(co, out, v_f32_ld_tnsr_b(co, out) + o{M});")
    w("    }")  # nodes
    w("}")  # chunks
    w("}")  # channel blocks
    w("}")
    return "\n".join(L) + "\n", {"pairs": len(pairs), "monos": len(monos)}


def spread_order(blk: SymconBlock, monos: List[int], window: int = 3) -> List[int]:
    """Monomials reordered greedily so that consecutive ones update different dE/dx accumulators (their
    MAC chains then overlap): each step takes the first remaining monomial sharing no component with the
    last ``window`` emitted ones, else the one sharing the fewest."""
    rest = list(monos)
    out: List[int] = []
    while rest:
        recent = set(c for m in out[-window:] for c in blk.monos[m])
        best = min(range(len(rest)), key=lambda i: (len(set(blk.monos[rest[i]]) & recent), i))
        out.append(rest.pop(best))
    return out


def wf_bwd_parts(spec: SymconSpec, max_monos: int = WF_BWD_MONOS) -> List[Tuple[int, List[int]]]:
    """(block, monomials) of each weights-first backward kernel (at most ``max_monos`` monomials, which
    keeps the body under the instruction-cache limit; the pairs must fit WF_MAX_PAIRS VLM vectors)."""
    parts = []
    for b, blk in enumerate(spec.blocks):
        ms = sorted(blk.terms)
        parts += [(b, ms[i: i + max_monos]) for i in range(0, len(ms), max_monos)]
    return parts


def _emit_horner(L: List[str], blk: SymconBlock, pairs, nch: int, cnt: dict, d_out: int, Ms) -> None:
    """Forward body in Horner form: degree-3 monomials grouped by their degree-2 prefix (a, b) give
    o[M] += x_a x_b * (sum_c cw[(M, abc)] x_c), one MAC per pair plus one multiply and MAC per (prefix, M);
    degree <= 2 monomials as before. Then the output stores (as generate_symcon_forward_wf)."""
    w = L.append
    groups: Dict[Tuple[int, int], List[int]] = {}
    rest = []
    for j, (M, m) in enumerate(pairs):
        c = blk.monos[m]
        (groups.setdefault(c[:2], []) if len(c) == 3 else rest).append(j)
    for j in rest:
        M, m = pairs[j]
        e = " * ".join(f"x{i}" for i in blk.monos[m])
        q = cnt[M] % nch
        cnt[M] += 1
        w(f"    o{M}_{q} = v_f32_mac_b({e}, cv[{j}], o{M}_{q}, 0, 1, 0);")
    for (a, b_), js in sorted(groups.items()):
        w(f"    {{ const float64 pp = x{a} * x{b_};")
        byM: Dict[int, List[int]] = {}
        for j in js:
            byM.setdefault(pairs[j][0], []).append(j)
        for M, jm in sorted(byM.items()):
            c0 = blk.monos[pairs[jm[0]][1]][2]
            w(f"      float64 s{M} = x{c0} * cv[{jm[0]}];")
            for j in jm[1:]:
                w(f"      s{M} = v_f32_mac_b(x{blk.monos[pairs[j][1]][2]}, cv[{j}], s{M}, 0, 1, 0);")
            q = cnt[M] % nch
            cnt[M] += 1
            w(f"      o{M}_{q} = v_f32_mac_b(pp, s{M}, o{M}_{q}, 0, 1, 0);")
        w("    }")
    for M in range(d_out):
        w(f"    const float64 o{M} = " + (" + ".join(f"o{M}_{q}" for q in range(nch)) if M in Ms else "0") + ";")


def generate_symcon_backward_wf(spec: SymconSpec, block: int, monos: List[int], first: bool) -> Tuple[str, Dict]:
    """Weights-first backward part: T_m = sum_M g[M] cw[(M, m)], dE/dx[c_p] += T_m prod_{q != p} x[c_q].
    Arguments: X, spc, CW, G, chunks, dX, N. ``first`` writes every row of dX (zeros where the part adds
    nothing); otherwise the part adds its contributions to the rows it touches."""
    ncb = spec.C // 64
    rows = spec.comp_rows()
    blk = spec.blocks[block]
    allp = wf_pairs(blk)
    prow = {pr: j for j, pr in enumerate(allp)}
    mset = set(monos)
    pairs = [pr for pr in allp if pr[1] in mset]
    pj = {pr: j for j, pr in enumerate(pairs)}
    out_off = sum(2 * b.L + 1 for b in spec.blocks[:block])
    d_out = 2 * blk.L + 1
    used = sorted({c for m in monos for c in blk.monos[m]})
    L: List[str] = []
    w = L.append
    w(f"// Generated by turbomace/gaudi/gen_symcon.py: weights-first symmetric contraction backward, block {block}, "
      f"{len(monos)} monomials, first={first}.")
    _wf_prologue(L, "tensor X, tensor spc, tensor CW, tensor G, tensor chunks, tensor dX", len(pairs), ncb)
    _wf_cache(L, len(allp), [prow[pr] for pr in pairs])
    for i in used:
        off, d, mm = rows[i]
        w(f"    cx[1] = N * {off} + n * {d} + {mm}; const float64 x{i} = v_f32_ld_tnsr_b(cx, X);")
    Ms = sorted({M for M, _ in pairs})
    for M in Ms:
        w(f"    co[1] = N * {out_off} + n * {d_out} + {M}; const float64 g{M} = v_f32_ld_tnsr_b(co, G);")
    w("    float64 " + ", ".join(f"dx{c}" for c in used) + ";")
    dx_set = set()

    def acc(p, u, v):  # dx_p += u * v
        w(f"      dx{p} = v_f32_mac_b({u}, {v}, dx{p}, 0, 1, 0);" if p in dx_set else f"      dx{p} = {u} * {v};")
        dx_set.add(p)

    if WF_HORNER:
        # reverse of the Horner forward: per degree-2 prefix (a, b) and output M, s_M = sum_c cw x_c,
        # dE/dpp = sum_M g_M s_M (pp = x_a x_b), dx_a += dE/dpp x_b, dx_b += dE/dpp x_a, and per pair
        # dx_c += (g_M pp) cw: about 2 operations per pair plus 2|M| + 3 per prefix, against about 6 per
        # monomial (repeated components are covered by the product rule over pp and s)
        groups: Dict[Tuple[int, int], List[int]] = {}
        low = []
        for m in monos:
            c = blk.monos[m]
            (groups.setdefault(c[:2], []) if len(c) == 3 else low).append(m)
        for (a, b_), ms in sorted(groups.items()):
            byM: Dict[int, List[Tuple[int, int]]] = {}
            for m in ms:
                for M, mm in pairs:
                    if mm == m:
                        byM.setdefault(M, []).append((pj[(M, m)], blk.monos[m][2]))
            w(f"    {{ const float64 pp = x{a} * x{b_};")
            for M, jc in sorted(byM.items()):
                j0, c0 = jc[0]
                w(f"      float64 s{M} = x{c0} * cv[{j0}];")
                for j, c in jc[1:]:
                    w(f"      s{M} = v_f32_mac_b(x{c}, cv[{j}], s{M}, 0, 1, 0);")
            Mk = sorted(byM)
            w(f"      float64 dpp = g{Mk[0]} * s{Mk[0]};")
            for M in Mk[1:]:
                w(f"      dpp = v_f32_mac_b(g{M}, s{M}, dpp, 0, 1, 0);")
            acc(a, "dpp", f"x{b_}")
            acc(b_, "dpp", f"x{a}")
            for M in Mk:
                w(f"      const float64 h{M} = g{M} * pp;")
                for j, c in byM[M]:
                    acc(c, f"h{M}", f"cv[{j}]")
            w("    }")
        monos = low
    for m in spread_order(blk, monos):
        comps = blk.monos[m]
        Mm = [M for M, mm in pairs if mm == m]
        t = f"g{Mm[0]} * cv[{pj[(Mm[0], m)]}]"
        w(f"    {{ float64 T = {t};")
        for M in Mm[1:]:
            w(f"      T = v_f32_mac_b(g{M}, cv[{pj[(M, m)]}], T, 0, 1, 0);")
        if len(comps) == 3:
            a, b_, c = comps
            # d/dx_a = T x_b x_c etc.; share T x_c
            w(f"      const float64 Tc = T * x{c};")
            w(f"      const float64 Tab = T * x{a};")
            for p, (u, v) in ((a, ("Tc", f"x{b_}")), (b_, ("Tc", f"x{a}")), (c, ("Tab", f"x{b_}"))):
                w(f"      dx{p} = v_f32_mac_b({u}, {v}, dx{p}, 0, 1, 0);" if p in dx_set else f"      dx{p} = {u} * {v};")
                dx_set.add(p)
        else:
            for p, cc in enumerate(comps):
                others = [comps[q] for q in range(len(comps)) if q != p]
                if not others:
                    w(f"      dx{cc} = dx{cc} + T;" if cc in dx_set else f"      dx{cc} = T;")
                else:
                    u = "T" + "".join(f" * x{o}" for o in others[:-1])
                    w(f"      dx{cc} = v_f32_mac_b({u}, x{others[-1]}, dx{cc}, 0, 1, 0);" if cc in dx_set
                      else f"      dx{cc} = {u} * x{others[-1]};")
                dx_set.add(cc)
        w("    }")
    for i in range(len(rows)):
        off, d, mm = rows[i]
        w(f"    cx[1] = N * {off} + n * {d} + {mm};")
        if first:
            w(f"    v_f32_st_tnsr(cx, dX, {f'dx{i}' if i in dx_set else '0'});")
        elif i in dx_set:
            w(f"    v_f32_st_tnsr(cx, dX, v_f32_ld_tnsr_b(cx, dX) + dx{i});")
    w("    }")  # nodes
    w("}")  # chunks
    w("}")  # channel blocks
    w("}")
    return "\n".join(L) + "\n", {"pairs": len(pairs), "monos": len(monos)}
