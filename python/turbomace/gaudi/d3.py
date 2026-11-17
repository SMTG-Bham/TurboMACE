"""D3(BJ) dispersion on the Gaudi card (#191).

The two-body D3(BJ) term with its coordination-number (CN) dependence runs as model-specialised TPC kernels,
queued without a host round trip:

1. ``cn``: the coordination number of every atom.
2. ``weights``: Gaussian reference weights w and dw/dCN from the CN, and their contractions with the reference
   C6 table, U_i^(t)[b] = sum_a w_ia C6^(s_i t)[a][b] (and dU from dw), as the host engine forms them;
   ``wgather`` copies each site's weights into its record.
3. ``pair``: energy, dE/dCN, gradient and virial of the pair term.
4. ``gather`` and ``rev``: the CN-mediated gradient and virial, sum over j of (g_i + g_j) dCN_ij/dr.

Layout. Atoms are grouped into spatially compact clusters of 64 (one per TPC vector; recursive bisection),
so a kernel's lanes are the 64 atoms of one cluster and its loop runs over candidate sites: the atoms and
their periodic images within the cutoff (plus a skin) of the cluster's bounding box, listed per element
of the site so that the per-element constants and the cluster's U vectors are loaded once per element.
Every lane computes its own atom's full sums over its directed pairs, exactly like the host engine's
owner rows, so there is no scatter. The lists are rebuilt when an atom has moved by half the skin or
the cell changed, like the host engine's neighbour cache. Distances are float32 (positions in bohr);
sums are float32 per atom (in blocks) and float64 over atoms.

The three-body (ATM) term and D4 are not ported: :func:`supported` says whether a configuration can run
here, and :class:`~turbomace.gaudi.model.GaudiModel` keeps the host path otherwise.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import re

import numpy as np

BOHR = 0.5291772105638411  # Angstrom (as the native dispersion bridge)
HARTREE = 27.211386024367243  # eV
_FAR = 1.0e7  # bohr: position of the empty lanes of the last cluster (every site is beyond the cutoff)


def supported(config) -> Optional[str]:
    """None when ``config`` (turbomace.Dispersion) can run on the card, else the reason it cannot."""
    if config.model != "d3":
        return "D4 is evaluated on the host"
    if config.resolved_parameters.get("s9", 0.0) != 0.0:
        return "the three-body (ATM) term is evaluated on the host"
    return None


def _bucket(n: int) -> int:
    """n rounded up to 2^k times 1, 1.25, 1.5 or 1.75 (at least 64): recipes are per shape."""
    n = max(int(n), 64)
    k = 1 << (n.bit_length() - 3)
    return -(-n // k) * k


# ------------------------------------------------------------------------------------------------ kernels

def _f(x: float) -> str:
    return f"{float(x):.9e}f"


# Site records: one row of REC_W floats per site, read with one vector load per listed site and broadcast to
# whole vectors with lane shuffles (gen_conv.y_broadcast): scattered scalar global loads cost a few hundred
# cycles each, a dozen of them per pair made the first version ~25x slower.
REC_W = 16
_RX, _RY, _RZ, _RID, _RW0, _RG = 0, 1, 2, 3, 4, 11  # x, y, z (bohr), atom slot (float), weights w0..w6, dE/dCN


def _head(L: List[str], args: str, bp: bool = True) -> None:
    if bp:
        L.append("__local__ uchar256 bp[8];")
    L += [f"void main({args}, int G, int P)",
          "{",
          "const int5 s = get_index_space_offset();",
          "const int5 e = get_index_space_size() + s;",
          "int5 c = {0, 0, 0, 0, 0};",
          "int5 ci = {0, 0, 0, 0, 0};",
          "int5 cr = {0, 0, 0, 0, 0};"]
    if bp:
        L.append("for (int i = 0; i < 8; i++) { cr[1] = i; bp[i] = v_u8_ld_tnsr_b(cr, bpat); }")
    # one member per (cluster g, part p of its site lists): a small system has too few clusters to fill the
    # 24 TPCs, so each cluster's lists are split into P parts with partial outputs (row p, summed later)
    L += ["for (int m = s[0]; m < e[0]; m++) {",
          "    const int g = m / P;",
          "    const int p = m - g * P;",
          "    {",
          "    c[0] = g * 64; c[1] = 0;",
          "    c[1] = 0; const float64 xi = v_f32_ld_tnsr_b(c, X);",
          "    c[1] = 1; const float64 yi = v_f32_ld_tnsr_b(c, X);",
          "    c[1] = 2; const float64 zi = v_f32_ld_tnsr_b(c, X);",
          "    c[1] = 0;"]


_BLOCK = 128  # sites per partial sum: float32 sums of ~10^4 terms per atom lose ~1e-5 relative in one chain


def _site_loop(L: List[str], S: int, t: int, lanes: List[int], accs: List[str]) -> None:
    """Open the loop over the sites of element t of cluster g: the site's record lanes ``lanes`` as whole
    vectors ``s<k>`` (k indexes ``lanes``), displacement (dx, dy, dz) from the lane's atom and r2. The sites
    run in blocks of _BLOCK whose partial sums ``b<acc>`` of the accumulators ``accs`` are added once per
    block (:func:`_site_close`)."""
    from .gen_conv import y_broadcast

    L += [f"    ci[0] = g * {S} + {t}; const int pa = s_i32_ld_g((__global__ int*)gen_addr(ci, PTR));",
          f"    ci[0] = g * {S} + {t + 1}; const int pb = s_i32_ld_g((__global__ int*)gen_addr(ci, PTR));",
          "    const int p0 = pa + ((pb - pa) * p) / P;",
          "    const int p1 = pa + ((pb - pa) * (p + 1)) / P;",
          f"    for (int qb = p0; qb < p1; qb += {_BLOCK}) {{",
          f"    const int qe = qb + {_BLOCK} < p1 ? qb + {_BLOCK} : p1;",
          "    float64 " + ", ".join(f"b{a} = 0" for a in accs) + ";",
          # software pipelined: the next site's id and record load while this one is computed (the load chain
          # id -> record -> broadcasts was the critical path)
          "    ci[0] = qb; cr[1] = s_i32_ld_g((__global__ int*)gen_addr(ci, ENT));",
          "    float64 nrec = v_f32_ld_tnsr_b(cr, REC);",
          "    for (int q = qb; q < qe; q++) {",
          "        const float64 rec = nrec;",
          "        ci[0] = q + 1 < qe ? q + 1 : q; cr[1] = s_i32_ld_g((__global__ int*)gen_addr(ci, ENT));",
          "        nrec = v_f32_ld_tnsr_b(cr, REC);"]
    L += ["        " + x for x in y_broadcast("rec", lanes, "s")]
    L += ["        const float64 dx = s0 - xi, dy = s1 - yi, dz = s2 - zi;",
          "        const float64 r2 = dx * dx + dy * dy + dz * dz;"]


def _site_close(L: List[str], accs: List[str]) -> None:
    """Close the loops of :func:`_site_loop` and the element block: add the block partial sums."""
    L += ["    }"] + [f"    {a} = {a} + b{a};" for a in accs] + ["    }", "    }"]


def _acc(lines: List[str], accs: List[str]) -> List[str]:
    """Body lines with ``a = a ...`` accumulations redirected to the block partial sums ``ba``."""
    out = []
    for x in lines:
        for a in accs:
            x = re.sub(rf"\b{a} = {a}\b", f"b{a} = b{a}", x)
        out.append(x)
    return out


def _rsqrt(out: str, v: str) -> List[str]:
    """1 / sqrt(v) without a special function: the bit-pattern seed (3.4% off) and three Newton steps (float32
    accurate). The kernels with exp and rsqrt (or reciprocal) special functions overflowed the TPC's LUT cache
    and ran ~4x slower; exp is the only one left in them."""
    return [f"        int64 {out}_b = *((int64*)&{v});",
            f"        {out}_b = 0x5f3759df - ({out}_b >> 1);",
            f"        float64 {out} = *((float64*)&{out}_b);",
            f"        {out} = {out} * (1.5f - 0.5f * {v} * {out} * {out});",
            f"        {out} = {out} * (1.5f - 0.5f * {v} * {out} * {out});",
            f"        {out} = {out} * (1.5f - 0.5f * {v} * {out} * {out});"]


def _count(k_cn: float) -> List[str]:
    """cf = 1 / (1 + exp(-k (rc / r - 1))) from r2 and krc = k rc (1 / y as rsqrt(y)^2)."""
    return (_rsqrt("ir", "r2")
            + [f"        const float64 yv = 1.0f + exp_f32({_f(k_cn)} - krc * ir);"]
            + _rsqrt("iy", "yv")
            + ["        const float64 cf = iy * iy;"])


def generate_cn(S: int, rcov: np.ndarray, k_cn: float, cn2: float) -> str:
    """CN [Npad] = sum over sites within the CN cutoff of 1 / (1 + exp(-k (rc / r - 1))), rc = rcov_i + rcov_j.
    Arguments: X [Npad, 3], RCI [Npad] (rcov of each lane's element), REC [REC_W, Ns], ENT [entries],
    PTR [G * S + 1], bpat [64, 8]; output CN [Npad]."""
    L = ["// Generated by turbomace/gaudi/d3.py: D3 coordination numbers."]
    _head(L, "tensor X, tensor RCI, tensor REC, tensor ENT, tensor PTR, tensor bpat, tensor CN")
    L += ["    const float64 rci = v_f32_ld_tnsr_b(c, RCI);", "    float64 cn = 0;"]
    for t in range(S):
        L.append(f"    {{ const float64 krc = {_f(k_cn)} * (rci + {_f(rcov[t])});")
        _site_loop(L, S, t, [_RX, _RY, _RZ], ["cn"])
        L += _acc(_count(k_cn) + [
            f"        const float64 ok = v_f32_sel_leq_f32_b(r2, {_f(cn2)}, cf, 0.0f);",
            "        cn = cn + v_f32_sel_geq_f32_b(r2, 1.0e-12f, ok, 0.0f);"], ["cn"])
        _site_close(L, ["cn"])
    L += ["    c[1] = p; v_f32_st_tnsr(c, CN, cn);", "    }", "}", "}"]
    return "\n".join(L) + "\n"


def generate_pair(S: int, R: int, nref: List[int], r4r2: np.ndarray, a1: float, a2: float, s6: float, s8: float,
                  cut2: float) -> str:
    """Pair term per lane atom i over its sites j (directed, owner rows as the host engine):
    E_i = -1/2 sum c6 f(r), g_i = dE/dCN_i, grad_i, virial (6, xx yy zz yz xz xy).
    Arguments: X, Q [Npad] (sqrt(3 r4r2) of the lane's element), LID [Npad] (lane slot, float), U, DU [Npad, S * R]
    (contractions of w and dw for element t, reference b at row t * R + b), REC, ENT, PTR, bpat; outputs E, GC
    [Npad], F [Npad, 3], V [Npad, 6]."""
    L = ["// Generated by turbomace/gaudi/d3.py: D3(BJ) pair term."]
    _head(L, "tensor X, tensor Q, tensor LID, tensor U, tensor DU, tensor REC, tensor ENT, tensor PTR, tensor bpat, "
             "tensor E, tensor GC, tensor F, tensor V")
    L += ["    const float64 qi = v_f32_ld_tnsr_b(c, Q);",
          "    const float64 lid = v_f32_ld_tnsr_b(c, LID);",
          "    float64 en = 0, gc = 0, fx = 0, fy = 0, fz = 0, vxx = 0, vyy = 0, vzz = 0, vyz = 0, vxz = 0, vxy = 0;"]
    accs = ["en", "gc", "fx", "fy", "fz", "vxx", "vyy", "vzz", "vyz", "vxz", "vxy"]
    for t in range(S):
        nb = nref[t]
        qt = float(np.sqrt(r4r2[t]))  # sqrt(kappa) = sqrt(3 r4r2_i) sqrt(r4r2_j)
        L.append("    {")
        for b in range(nb):
            L.append(f"    c[1] = {t * R + b}; const float64 u{b} = v_f32_ld_tnsr_b(c, U); "
                     f"const float64 du{b} = v_f32_ld_tnsr_b(c, DU);")
        L += ["    c[1] = 0;",
              f"    const float64 sk = qi * {_f(qt)};",
              f"    const float64 s8k = {_f(s8)} * sk * sk;",
              f"    const float64 r0 = {_f(a1)} * sk + {_f(a2)};",
              "    const float64 r02 = r0 * r0;",
              "    const float64 r06 = r02 * r02 * r02;",
              "    const float64 r08 = r06 * r02;"]
        # record lanes: x, y, z, slot, w0..w(nb-1) -> s0, s1, s2, s3, s4..
        _site_loop(L, S, t, [_RX, _RY, _RZ, _RID] + [_RW0 + b for b in range(nb)], accs)
        c6 = " + ".join(f"u{b} * s{4 + b}" for b in range(nb))
        dc6 = " + ".join(f"du{b} * s{4 + b}" for b in range(nb))
        L += _acc([f"        const float64 c6 = {c6};",
                   f"        const float64 dc6 = {dc6};",
                   "        const float64 r4 = r2 * r2;",
                   "        const float64 r6 = r4 * r2;",
                   "        const float64 t6 = reciprocal_f32(r6 + r06);",
                   "        const float64 t8 = reciprocal_f32(r4 * r4 + r08);",
                   f"        const float64 ed = {_f(s6)} * t6 + s8k * t8;",
                   f"        const float64 gd = {_f(-6.0 * s6)} * r4 * t6 * t6 - 8.0f * s8k * r6 * t8 * t8;",
                   f"        const float64 ok = v_f32_sel_leq_f32_b(r2, {_f(cut2)}, 1.0f, 0.0f);",
                   "        const float64 m = v_f32_sel_grt_f32_b(r2, 0.0f, ok, 0.0f);",
                   "        const float64 mc6 = m * c6;",
                   "        en = en - 0.5f * mc6 * ed;",
                   "        gc = gc - m * dc6 * ed;",
                   "        const float64 sc = -0.5f * mc6 * gd;",
                   "        const float64 ex = sc * dx, ey = sc * dy, ez = sc * dz;",
                   "        vxx = vxx + dx * ex; vyy = vyy + dy * ey; vzz = vzz + dz * ez;",
                   "        vyz = vyz + dy * ez; vxz = vxz + dx * ez; vxy = vxy + dx * ey;",
                   "        const float64 two = v_f32_sel_eq_f32_b(lid, s3, 0.0f, 2.0f);",
                   "        fx = fx - two * ex; fy = fy - two * ey; fz = fz - two * ez;"], accs)
        _site_close(L, accs)
    L += ["    c[1] = p; v_f32_st_tnsr(c, E, en);", "    v_f32_st_tnsr(c, GC, gc);"]
    for k, v in enumerate(("fx", "fy", "fz")):
        L.append(f"    c[1] = {k} * P + p; v_f32_st_tnsr(c, F, {v});")
    for k, v in enumerate(("vxx", "vyy", "vzz", "vyz", "vxz", "vxy")):
        L.append(f"    c[1] = {k} * P + p; v_f32_st_tnsr(c, V, {v});")
    L += ["    }", "}", "}"]
    return "\n".join(L) + "\n"


def generate_weights(S: int, R: int, nref: List[int], nr: int) -> str:
    """Reference weights w_a and dw_a/dCN of every lane's atom from its CN, and their contractions with the C6
    table, U[t R + b] = sum_a w_a C6[s_i, t, a, b] (DU from dw), as the host engine forms them. Each lane's
    references come from CNR [Npad, R] (unused ones far away, so their weight is 0) and its C6 blocks from C6L
    [Npad, S R R] (row (t R + a) R + b). The Gaussians are exp(-4 (d_a^2 - d_min^2)): the same normalised
    weights as exp(-4 d_a^2), without the float32 underflow (a bulk metal's CN is ~11 above its references).
    ``nr``: the most references of a present element. Outputs W [Npad, 8] (w, zero-padded), U, DU [Npad, S R]."""
    L = ["// Generated by turbomace/gaudi/d3.py: D3 reference weights and C6 contractions.",
         "void main(tensor CN, tensor CNR, tensor C6L, tensor W, tensor U, tensor DU, int G, int per, int P)",
         "{",
         "const int5 s = get_index_space_offset();",
         "const int5 e = get_index_space_size() + s;",
         "int5 c = {0, 0, 0, 0, 0};",
         "for (int m = s[0]; m < e[0]; m++) {",
         "    const int g0 = m * per;",
         "    const int g1 = g0 + per < G ? g0 + per : G;",
         "    for (int g = g0; g < g1; g++) {",
         "    c[0] = g * 64; c[1] = 0;",
         "    float64 cn = 0;",
         "    for (int p = 0; p < P; p++) { c[1] = p; cn = cn + v_f32_ld_tnsr_b(c, CN); }"]
    for a in range(nr):
        L += [f"    c[1] = {a}; const float64 d{a} = cn - v_f32_ld_tnsr_b(c, CNR);",
              f"    const float64 q{a} = d{a} * d{a};"]
    mn = "q0"
    for a in range(1, nr):
        L.append(f"    const float64 mn{a} = v_f32_sel_less_f32_b(q{a}, {mn}, q{a}, {mn});")
        mn = f"mn{a}"
    L.append(f"    const float64 qmin = {mn};")
    for a in range(nr):
        L += [f"    const float64 gs{a} = exp_f32(-4.0f * (q{a} - qmin));",
              f"    const float64 ex{a} = -8.0f * d{a} * gs{a};"]  # d gauss / dCN
    L += ["    const float64 nrm = " + " + ".join(f"gs{a}" for a in range(nr)) + ";",
          "    const float64 dnrm = " + " + ".join(f"ex{a}" for a in range(nr)) + ";",
          "    const float64 inv = 1.0f / nrm;"]
    for a in range(nr):
        L += [f"    const float64 w{a} = gs{a} * inv;",
              f"    const float64 dw{a} = ex{a} * inv - gs{a} * dnrm * inv * inv;",
              f"    c[1] = {a}; v_f32_st_tnsr(c, W, w{a});"]
    for a in range(nr, 8):
        L.append(f"    c[1] = {a}; v_f32_st_tnsr(c, W, 0.0f * cn);")
    for t in range(S):
        for b in range(nref[t]):
            us, ds = [], []
            for a in range(nr):
                row = (t * R + a) * R + b
                L.append(f"    c[1] = {row}; const float64 k{t}_{a}_{b} = v_f32_ld_tnsr_b(c, C6L);")
                us.append(f"w{a} * k{t}_{a}_{b}")
                ds.append(f"dw{a} * k{t}_{a}_{b}")
            L += [f"    c[1] = {t * R + b}; v_f32_st_tnsr(c, U, {' + '.join(us)});",
                  f"    v_f32_st_tnsr(c, DU, {' + '.join(ds)});"]
    L += ["    }", "}", "}"]
    return "\n".join(L) + "\n"


def generate_psum() -> str:
    """Kernel Y[i] = sum over p of X[i, p] (the per-part partial dE/dCN). Arguments: X [Npad, P], Y [Npad];
    scalars G (clusters), per, P."""
    L = [
        "// Generated by turbomace/gaudi/d3.py: sum of per-part partial outputs.",
        "void main(tensor X, tensor Y, int G, int per, int P)",
        "{",
        "const int5 s = get_index_space_offset();",
        "const int5 e = get_index_space_size() + s;",
        "int5 c = {0, 0, 0, 0, 0};",
        "for (int m = s[0]; m < e[0]; m++) {",
        "    const int g0 = m * per;",
        "    const int g1 = g0 + per < G ? g0 + per : G;",
        "    for (int g = g0; g < g1; g++) {",
        "    c[0] = g * 64;",
        "    float64 a = 0;",
        "    for (int p = 0; p < P; p++) { c[1] = p; a = a + v_f32_ld_tnsr_b(c, X); }",
        "    c[1] = 0; v_f32_st_tnsr(c, Y, a);",
        "    }",
        "}",
        "}"]
    return "\n".join(L) + "\n"


def generate_wgather() -> str:
    """REC lanes _RW0.. = W row of each site's atom (one vector load and one store per site).
    Arguments: SR [Ns] (slot, i32), W [Npad, 8]; REC [REC_W, Ns] updated in place. Index space: chunks of ``per``
    sites, G sites."""
    return "\n".join([
        "// Generated by turbomace/gaudi/d3.py: reference weights of every site's atom into its record.",
        "void main(tensor SR, tensor W, tensor REC, int G, int per)",
        "{",
        "const int5 s = get_index_space_offset();",
        "const int5 e = get_index_space_size() + s;",
        "int5 ci = {0, 0, 0, 0, 0};",
        "int5 cw = {0, 0, 0, 0, 0};",
        f"int5 co = {{{_RW0}, 0, 0, 0, 0}};",
        "for (int m = s[0]; m < e[0]; m++) {",
        "    const int q0 = m * per;",
        "    const int q1 = q0 + per < G ? q0 + per : G;",
        "    for (int q = q0; q < q1; q++) {",
        "        ci[0] = q; cw[1] = s_i32_ld_g((__global__ int*)gen_addr(ci, SR));",
        # lanes 0..7: the slot's weights (lanes past the row read 0); stored from lane _RW0 they also clear
        # the dE/dCN lane, which generate_gather fills later
        "        co[1] = q; v_f32_st_tnsr(co, REC, v_f32_ld_tnsr_b(cw, W));",
        "    }",
        "}",
        "}"]) + "\n"


def generate_gather() -> str:
    """REC[s][_RG] = GC[slot of site s] for every site (the dE/dCN the CN-reverse pass reads per site).
    Arguments: SR [Ns] (slot, i32), GC [Npad]; REC [REC_W, Ns] is updated in place (passed as output).
    Index space: chunks of ``per`` sites, G sites."""
    return "\n".join([
        "// Generated by turbomace/gaudi/d3.py: dE/dCN of every site's atom into its record.",
        "void main(tensor SR, tensor GC, tensor REC, int G, int per)",
        "{",
        "const int5 s = get_index_space_offset();",
        "const int5 e = get_index_space_size() + s;",
        "int5 ci = {0, 0, 0, 0, 0};",
        f"int5 co = {{{_RG}, 0, 0, 0, 0}};",
        "for (int m = s[0]; m < e[0]; m++) {",
        "    const int q0 = m * per;",
        "    const int q1 = q0 + per < G ? q0 + per : G;",
        "    for (int q = q0; q < q1; q++) {",
        "        ci[0] = q; const int rid = s_i32_ld_g((__global__ int*)gen_addr(ci, SR));",
        "        ci[0] = rid; const float gj = s_f32_ld_g((__global__ float*)gen_addr(ci, GC));",
        "        co[1] = q; s_f32_st_g((__global__ float*)gen_addr(co, REC), gj);",
        "    }",
        "}",
        "}"]) + "\n"


def generate_rev(S: int, rcov: np.ndarray, k_cn: float, cn2: float) -> str:
    """CN-mediated derivatives: grad_i -= sum_j (g_i + g_j) dcount/dr d/r, virial += 1/2 d (x) de.
    Arguments: X, RCI, GC [Npad] (dE/dCN of each slot), REC (with dE/dCN of each site, generate_gather), ENT,
    PTR (CN lists), bpat; outputs F, V."""
    L = ["// Generated by turbomace/gaudi/d3.py: D3 CN-mediated derivatives."]
    _head(L, "tensor X, tensor RCI, tensor GC, tensor REC, tensor ENT, tensor PTR, tensor bpat, tensor F, tensor V")
    L += ["    const float64 rci = v_f32_ld_tnsr_b(c, RCI);",
          "    const float64 gi = v_f32_ld_tnsr_b(c, GC);",
          "    float64 fx = 0, fy = 0, fz = 0, vxx = 0, vyy = 0, vzz = 0, vyz = 0, vxz = 0, vxy = 0;"]
    accs = ["fx", "fy", "fz", "vxx", "vyy", "vzz", "vyz", "vxz", "vxy"]
    for t in range(S):
        L.append(f"    {{ const float64 krc = {_f(k_cn)} * (rci + {_f(rcov[t])});")
        _site_loop(L, S, t, [_RX, _RY, _RZ, _RG], accs)
        L += _acc(_count(k_cn) + [
            # dcount/dr / r = -cf (1 - cf) k rc / r^2 / r
            "        const float64 sc0 = (gi + s3) * (cf * cf - cf) * krc * ir * ir * ir;",
            f"        const float64 ok = v_f32_sel_leq_f32_b(r2, {_f(cn2)}, sc0, 0.0f);",
            "        const float64 sc = v_f32_sel_geq_f32_b(r2, 1.0e-12f, ok, 0.0f);",
            "        const float64 ex = sc * dx, ey = sc * dy, ez = sc * dz;",
            "        fx = fx - ex; fy = fy - ey; fz = fz - ez;",
            "        vxx = vxx + dx * ex; vyy = vyy + dy * ey; vzz = vzz + dz * ez;",
            "        vyz = vyz + dy * ez; vxz = vxz + dx * ez; vxy = vxy + dx * ey;"], accs)
        _site_close(L, accs)
    for k, v in enumerate(("fx", "fy", "fz")):
        L.append(f"    c[1] = {k} * P + p; v_f32_st_tnsr(c, F, {v});")
    for k, v in enumerate(("vxx", "vyy", "vzz", "vyz", "vxz", "vxy")):
        L.append(f"    c[1] = {k} * P + p; v_f32_st_tnsr(c, V, 0.5f * {v});")
    L += ["    }", "}", "}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ host side

def clusters_of(x: np.ndarray, size: int = 64) -> List[np.ndarray]:
    """Spatially compact groups of at most ``size`` atoms (recursive bisection along the widest axis, cut
    at a multiple of ``size`` so that every group but one is full)."""
    out: List[np.ndarray] = []
    stack = [np.arange(len(x))]
    while stack:
        idx = stack.pop()
        if len(idx) <= size:
            out.append(idx)
            continue
        p = x[idx]
        ax = int(np.argmax(p.max(0) - p.min(0)))
        k = max(size, size * round(len(idx) / (2 * size)))
        k = min(k, len(idx) - 1)
        order = np.argpartition(p[:, ax], k - 1)
        stack.append(idx[order[k:]])
        stack.append(idx[order[:k]])
    return out


def image_sites(x: np.ndarray, cell: np.ndarray, pbc: np.ndarray, reach: float) -> Tuple[np.ndarray, np.ndarray]:
    """Atoms and periodic images within ``reach`` (bohr) of the atoms' bounding box: (atom index, integer image
    vector n, the site being x + n cell) per site; the atoms themselves come first."""
    N = len(x)
    if not np.any(pbc) or N == 0:
        return np.arange(N), np.zeros((N, 3))
    inv = np.linalg.inv(cell)  # frac = x @ inv
    frac = x @ inv
    lo_f, hi_f = frac.min(0), frac.max(0)
    rng = []
    for k in range(3):
        if not pbc[k]:
            rng.append(np.zeros(1, int))
            continue
        span = reach * np.linalg.norm(inv[:, k]) + (hi_f[k] - lo_f[k])
        n = int(np.ceil(span)) + 1
        rng.append(np.arange(-n, n + 1))
    lo, hi = x.min(0) - reach, x.max(0) + reach
    atoms, shifts = [np.arange(N)], [np.zeros((N, 3))]
    for a in rng[0]:
        for b in rng[1]:
            for cc in rng[2]:
                if a == 0 and b == 0 and cc == 0:
                    continue
                sh = a * cell[0] + b * cell[1] + cc * cell[2]
                y = x + sh
                keep = np.all((y >= lo) & (y <= hi), axis=1)
                if keep.any():
                    idx = np.flatnonzero(keep)
                    atoms.append(idx)
                    shifts.append(np.broadcast_to(np.array([a, b, cc], np.float64), (len(idx), 3)))
    return np.concatenate(atoms), np.concatenate(shifts)


class _Grid:
    """Sites binned on a cubic grid for box queries."""

    def __init__(self, y: np.ndarray, h: float):
        self.lo = y.min(0) - 1e-9
        self.h = h
        cells = np.floor((y - self.lo) / h).astype(np.int64)
        self.dim = cells.max(0) + 1
        lin = (cells[:, 0] * self.dim[1] + cells[:, 1]) * self.dim[2] + cells[:, 2]
        self.order = np.argsort(lin, kind="stable")
        self.start = np.searchsorted(lin[self.order], np.arange(int(np.prod(self.dim)) + 1))

    def query(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        a = np.clip(np.floor((lo - self.lo) / self.h).astype(np.int64), 0, self.dim - 1)
        b = np.clip(np.floor((hi - self.lo) / self.h).astype(np.int64), 0, self.dim - 1)
        parts = []
        for i in range(a[0], b[0] + 1):
            for j in range(a[1], b[1] + 1):
                base = (i * self.dim[1] + j) * self.dim[2]
                s0, s1 = self.start[base + a[2]], self.start[base + b[2] + 1]
                if s1 > s0:
                    parts.append(self.order[s0:s1])
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)


class GaudiD3:
    """D3(BJ) two-body dispersion of one or more systems on the card, in eV and Angstrom.

    ``elements``: atomic numbers of the model's species indices. ``config``: a turbomace.Dispersion that
    :func:`supported` accepts."""

    def __init__(self, rt, buffers, config, elements):
        from .. import _core

        why = supported(config)
        if why is not None:
            raise ValueError(why)
        self.rt, self.buf, self.config = rt, buffers, config
        p = config.resolved_parameters
        self.s6, self.s8, self.a1, self.a2 = p["s6"], p["s8"], p["a1"], p["a2"]
        self.cn_cut, self.pair_cut = p["cutoff_cn"], p["cutoff_disp2"]  # bohr
        self.skin = config.skin / BOHR
        self.Z = np.asarray(elements, np.int32)
        tab = _core.d3_reference_tables([int(z) for z in self.Z])
        self.R = int(tab["max_ref"])
        self.k_cn = float(tab["k_cn"])
        self.nref = np.asarray(tab["nref"], np.int64)
        self.rcov = np.asarray(tab["rcov"])
        self.r4r2 = np.asarray(tab["r4r2"])
        self.cnref = np.asarray(tab["cnref"])
        self.c6 = np.asarray(tab["c6"])  # [S, S, R, R]
        self._sys: Dict[int, dict] = {}
        self._kern: Dict[tuple, int] = {}
        self._bpat = None
        self._eye = None
        self.stats = {"rebuilds": 0, "evaluations": 0}

    def _eye8(self) -> int:
        if self._eye is None:
            self._eye = self.buf.put("d3_eye8", np.eye(8, dtype=np.float32))
        return self._eye

    def reset(self) -> None:
        """Forget every system's lists (after the owner freed its workspace buffers)."""
        self._sys.clear()

    # ------------------------------------------------------------------ lists
    def _build(self, st: dict, x: np.ndarray, sp: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> None:
        """Clusters, sites and per-(cluster, element) site lists of one system (positions in bohr)."""
        N = len(x)
        # kernels and tables are specialised on the elements present (a foundation model knows ~90)
        present, sp = np.unique(sp, return_inverse=True)
        S = len(present)
        groups = clusters_of(x)
        G = len(groups)
        Npad = 64 * G
        slot_atom = np.full(Npad, -1, np.int64)
        for g, idx in enumerate(groups):
            slot_atom[64 * g: 64 * g + len(idx)] = idx
        real = slot_atom >= 0
        slot_of = np.empty(N, np.int64)
        slot_of[slot_atom[real]] = np.flatnonzero(real)
        reach = max(self.cn_cut, self.pair_cut) + self.skin
        site_atom, site_img = image_sites(x, cell, pbc, reach)
        # sites ordered by element, then spatially (grid order) for locality
        y = x[site_atom] + site_img @ cell
        el = sp[site_atom]
        h = max(reach / 3.0, 1.0)
        cells = np.floor((y - y.min(0)) / h).astype(np.int64)
        lin = (cells[:, 0] * (cells[:, 1].max() + 1) + cells[:, 1]) * (cells[:, 2].max() + 1) + cells[:, 2]
        o = np.lexsort((lin, el))
        site_atom, site_img, y, el = site_atom[o], site_img[o], y[o], el[o]
        grid = _Grid(y, h)
        lists = {}
        for name, cut in (("cn", self.cn_cut + self.skin), ("pair", self.pair_cut + self.skin)):
            ptr = np.zeros(G * S + 1, np.int64)
            ents = []
            for g, idx in enumerate(groups):
                p = x[idx]
                lo, hi = p.min(0), p.max(0)
                cand = grid.query(lo - cut, hi + cut)
                d = np.maximum(np.maximum(lo - y[cand], y[cand] - hi), 0.0)
                cand = np.sort(cand[np.einsum("ij,ij->i", d, d) <= cut * cut])  # element order, then spatial
                cnt = np.bincount(el[cand], minlength=S)
                ptr[g * S + 1: g * S + S + 1] = cnt
                ents.append(cand)
            ptr = np.cumsum(ptr)
            ent = np.concatenate(ents) if ents else np.zeros(0, np.int64)
            lists[name] = (ptr.astype(np.int32), ent.astype(np.int32))
        st.update(N=N, G=G, Npad=Npad, slot_atom=slot_atom, real=real, slot_of=slot_of, site_atom=site_atom,
                  site_img=site_img, lists=lists, x0=x.copy(), cell0=np.array(cell), pbc0=np.array(pbc),
                  inv0=np.linalg.inv(cell) if np.any(pbc) else None,
                  sp=present[sp], present=present, Ns=len(site_atom))
        sl_sp = np.zeros(Npad, np.int64)
        sl_sp[real] = sp[slot_atom[real]]
        st["slot_sp"] = sl_sp
        lid = np.arange(Npad, dtype=np.float32)  # exact below 2^24
        rci = self.rcov[present][sl_sp].astype(np.float32)
        q = np.sqrt(3.0 * self.r4r2[present][sl_sp]).astype(np.float32)
        sr = slot_of[site_atom].astype(np.int32)
        st["sr"] = sr
        st.pop("rec", None)
        # device arrays of the lists (rebuild only); per-shape buffers grow, never shrink
        Ns_b = _bucket(len(site_atom))
        st["Ns_b"] = Ns_b
        up = {}
        for name in ("cn", "pair"):
            ptr, ent = lists[name]
            E_b = _bucket(len(ent))
            st[f"E_{name}"] = E_b
            entp = np.zeros(E_b, np.int32)
            entp[:len(ent)] = ent
            up[f"ptr_{name}"], up[f"ent_{name}"] = ptr, entp
        srp = np.zeros(Ns_b, np.int32)
        srp[:len(sr)] = sr
        # per-slot reference CNs (unused references far away: zero weight) and C6 blocks, for generate_weights
        R = self.R
        cnr = np.where(np.arange(R)[None, :] < self.nref[present][sl_sp][:, None], self.cnref[present][sl_sp], 1.0e4)
        c6l = self.c6[np.ix_(present, present)][sl_sp].reshape(Npad, S * R * R)  # [slot, (t R + a) R + b]
        up.update(lid=lid, rci=rci, q=q, sr=srp, cnr=np.ascontiguousarray(cnr.T, np.float32),
                  c6l=np.ascontiguousarray(c6l.T, np.float32))
        st["addr"] = {}
        for k, a in up.items():
            d = self.buf.get(f"d3{st['key']}_{k}", a.nbytes)
            self.rt.h2d(np.ascontiguousarray(a), d)
            st["addr"][k] = d
        self.stats["rebuilds"] += 1

    def _stale(self, st: dict, x, sp, cell, pbc) -> bool:
        """Whether the lists must be rebuilt: the host engine's rule (NeighborCache), which keeps them under a
        changing cell: rebuild unless 2 u + eps R < skin, with u measured from the reference positions deformed
        affinely with the cell, eps = |C0^-1 C - 1| (Frobenius) and R the largest cutoff plus the skin."""
        if "x0" not in st or st["N"] != len(x) or not np.array_equal(st["sp"], sp):
            return True
        if not np.array_equal(st["pbc0"], pbc) or not self.skin > 0:
            return True
        x0, eps = st["x0"], 0.0
        if st["inv0"] is not None:
            if not np.isfinite(cell).all():
                return True
            spacing = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)  # distances between lattice planes
            if np.any(pbc & (self.skin >= 2.0 * spacing)):
                return True
            T = st["inv0"] @ cell
            eps = float(np.linalg.norm(T - np.eye(3)))
            x0 = x0 @ T
        u = x - x0
        reach = max(self.cn_cut, self.pair_cut) + self.skin
        d = 2.0 * float(np.sqrt(np.einsum("ij,ij->i", u, u).max(initial=0.0))) + eps * reach
        return not d < self.skin

    def _kernel(self, which: str, present: np.ndarray) -> int:
        """Kernel ``which`` specialised on the model species ``present`` (sorted)."""
        key = (which, tuple(int(v) for v in present))
        k = self._kern.get(key)
        if k is None:
            S = len(present)
            if which == "cn":
                src = generate_cn(S, self.rcov[present], self.k_cn, self.cn_cut ** 2)
            elif which == "pair":
                src = generate_pair(S, self.R, [int(n) for n in self.nref[present]], self.r4r2[present], self.a1,
                                    self.a2, self.s6, self.s8, self.pair_cut ** 2)
            elif which == "gather":
                src = generate_gather()
            elif which == "psum":
                src = generate_psum()
            elif which == "wgather":
                src = generate_wgather()
            elif which == "weights":
                src = generate_weights(S, self.R, [int(n) for n in self.nref[present]], int(self.nref[present].max()))
            else:
                src = generate_rev(S, self.rcov[present], self.k_cn, self.cn_cut ** 2)
            k = self._kern[key] = self.rt.kernel(src)
        return k

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, key: int, positions: np.ndarray, species: np.ndarray, cell: np.ndarray, pbc: np.ndarray,
                 forces: bool = True, virial: bool = True, node_energy: bool = False) -> dict:
        """D3(BJ) two-body energy (eV), forces (eV/A, [N, 3]), dE/dstrain (eV, [3, 3]) and atomic energies of
        one system (positions in Angstrom, ``species`` model species indices). ``key`` names the system's
        cached lists (e.g. its index in a batch)."""
        return self.finish(self.launch(key, positions, species, cell, pbc, forces, virial, node_energy))

    def launch(self, key: int, positions: np.ndarray, species: np.ndarray, cell: np.ndarray, pbc: np.ndarray,
               forces: bool = True, virial: bool = True, node_energy: bool = False) -> tuple:
        """First part of :meth:`evaluate`: (re)builds the lists when needed, uploads the positions and queues every
        kernel (nothing waits for the card); :meth:`finish` collects the results.
        Every device buffer is allocated here, so work queued between the two (the network's step) is not
        disturbed by allocations."""
        rt, R = self.rt, self.R
        x = np.asarray(positions, np.float64) / BOHR
        sp = np.asarray(species, np.int64)
        cell_b = np.asarray(cell, np.float64).reshape(3, 3) / BOHR
        pbc = np.asarray(pbc, bool).reshape(3)
        st = self._sys.setdefault(int(key), {"key": int(key)})
        if self._stale(st, x, sp, cell_b, pbc):
            self._build(st, x, sp, cell_b, pbc)
        self.stats["evaluations"] += 1
        G, Npad, Ns, Ns_b = st["G"], st["Npad"], st["Ns"], st["Ns_b"]
        present = st["present"]
        S = len(present)
        A = st["addr"]
        b = self.buf
        k = st["key"]
        if self._bpat is None:
            from .gen_conv import broadcast_patterns
            self._bpat = b.put("d3_bpat", broadcast_patterns())
        # per-call geometry: lane positions and the site records' positions (bohr, float32)
        X = np.full((3, Npad), _FAR, np.float32)
        X[:, st["real"]] = x[st["slot_atom"][st["real"]]].T
        rec = st.get("rec")
        if rec is None:
            rec = st["rec"] = np.zeros((Ns_b, REC_W), np.float32)
            rec[:Ns, _RID] = st["sr"]
        rec[:Ns, _RX:_RZ + 1] = x[st["site_atom"]] + st["site_img"] @ cell_b
        dX = b.get(f"d3{k}_X", X.nbytes)
        dR = b.get(f"d3{k}_REC", rec.nbytes)
        rt.h2d(X, dX)
        rt.h2d(rec, dR)
        # members: (cluster, part of its site lists); enough parts that small systems fill the card's 24 TPCs
        P = max(1, min(32, -(-96 // G)))
        space, sc = [G * P], [G, P]
        bp = ([64, 8], "f32")
        E_cn, E_pair = st["E_cn"], st["E_pair"]
        # 1. coordination numbers (partial per part, summed by the weights kernel)
        dCN = b.get(f"d3{k}_CN", Npad * P * 4)
        nd = rt.node(self._kernel("cn", present), space, sc,
                     [([Npad, 3], "f32"), ([Npad], "f32"), ([REC_W, Ns_b], "f32"), ([E_cn], "i32"),
                      ([G * S + 1], "i32"), bp, ([Npad, P], "f32")], 6)
        rt.launch(nd, [dX, A["rci"], dR, A["ent_cn"], A["ptr_cn"], self._bpat, dCN])
        # 2. reference weights and their C6 contractions (generate_weights), the weights as rows per slot (an
        # exact transposing GEMM) and into every site's record (generate_wgather): no host round trip
        dW, dU, dDU = b.get(f"d3{k}_W", Npad * 32), b.get(f"d3{k}_U", Npad * S * R * 4), b.get(f"d3{k}_DU", Npad * S * R * 4)
        nd = rt.node(self._kernel("weights", present), [G], [G, 1, P],
                     [([Npad, P], "f32"), ([Npad, R], "f32"), ([Npad, S * R * R], "f32"), ([Npad, 8], "f32"),
                      ([Npad, S * R], "f32"), ([Npad, S * R], "f32")], 3)
        rt.launch(nd, [dCN, A["cnr"], A["c6l"], dW, dU, dDU])
        dWr = b.get(f"d3{k}_Wr", Npad * 32)
        rt.launch(rt.gemm(Npad, 8, 8, True, False), [dW, self._eye8(), dWr])
        per_s = max(1, -(-Ns // (24 * 16)))
        nd = rt.node(self._kernel("wgather", present), [-(-Ns // per_s)], [Ns, per_s],
                     [([Ns_b], "i32"), ([8, Npad], "f32"), ([REC_W, Ns_b], "f32")], 2)
        rt.launch(nd, [A["sr"], dWr, dR])
        # 3. pair term (partial outputs per part: rows p, k P + p)
        dE, dGC = b.get(f"d3{k}_E", Npad * P * 4), b.get(f"d3{k}_GC", Npad * P * 4)
        dF, dV = b.get(f"d3{k}_F", Npad * P * 12), b.get(f"d3{k}_V", Npad * P * 24)
        nd = rt.node(self._kernel("pair", present), space, sc,
                     [([Npad, 3], "f32"), ([Npad], "f32"), ([Npad], "f32"), ([Npad, S * R], "f32"),
                      ([Npad, S * R], "f32"), ([REC_W, Ns_b], "f32"), ([E_pair], "i32"), ([G * S + 1], "i32"), bp,
                      ([Npad, P], "f32"), ([Npad, P], "f32"), ([Npad, 3 * P], "f32"), ([Npad, 6 * P], "f32")], 9)
        rt.launch(nd, [dX, A["q"], A["lid"], dU, dDU, dR, A["ent_pair"], A["ptr_pair"], self._bpat, dE, dGC, dF, dV])
        need_grad = forces or virial
        dF2 = dV2 = None
        if need_grad:
            # 4. dE/dCN summed over the parts, into each site's record, then the CN-mediated derivatives
            dG = b.get(f"d3{k}_Gs", Npad * 4)
            nd = rt.node(self._kernel("psum", present), [G], [G, 1, P], [([Npad, P], "f32"), ([Npad], "f32")], 1)
            rt.launch(nd, [dGC, dG])
            nd = rt.node(self._kernel("gather", present), [-(-Ns // per_s)], [Ns, per_s],
                         [([Ns_b], "i32"), ([Npad], "f32"), ([REC_W, Ns_b], "f32")], 2)
            rt.launch(nd, [A["sr"], dG, dR])
            dF2, dV2 = b.get(f"d3{k}_F2", Npad * P * 12), b.get(f"d3{k}_V2", Npad * P * 24)
            nd = rt.node(self._kernel("rev", present), space, sc,
                         [([Npad, 3], "f32"), ([Npad], "f32"), ([Npad], "f32"), ([REC_W, Ns_b], "f32"),
                          ([E_cn], "i32"), ([G * S + 1], "i32"), bp, ([Npad, 3 * P], "f32"), ([Npad, 6 * P], "f32")], 7)
            rt.launch(nd, [dX, A["rci"], dG, dR, A["ent_cn"], A["ptr_cn"], self._bpat, dF2, dV2])
        return (st, forces, virial, node_energy, P, dE, dF, dV, dF2, dV2)

    def finish(self, h: tuple) -> dict:
        """Results of a :meth:`launch` (waits for the card)."""
        st, forces, virial, node_energy, P, dE, dF, dV, dF2, dV2 = h
        rt, N, Npad = self.rt, st["N"], st["Npad"]
        need_grad = forces or virial

        def parts(addr, k):  # [k, Npad] float64: the per-part partial outputs summed
            return rt.d2h(addr, np.empty((k, P, Npad), np.float32)).astype(np.float64).sum(1)

        e = parts(dE, 1)[0]
        real, atom = st["real"], st["slot_atom"][st["real"]]
        out = {"energy": float(e[real].sum()) * HARTREE}
        if node_energy:
            ne = np.empty(N)
            ne[atom] = e[real] * HARTREE
            out["node_energy"] = ne
        if need_grad:
            g = parts(dF, 3) + parts(dF2, 3)
            v = parts(dV, 6) + parts(dV2, 6)
            if forces:
                f = np.empty((N, 3))
                f[atom] = -g[:, real].T * (HARTREE / BOHR)
                out["forces"] = f
            if virial:
                s = v[:, real].sum(1) * HARTREE
                m = np.empty((3, 3))
                m[0, 0], m[1, 1], m[2, 2] = s[0], s[1], s[2]
                m[1, 2] = m[2, 1] = s[3]
                m[0, 2] = m[2, 0] = s[4]
                m[0, 1] = m[1, 0] = s[5]
                out["dE_dstrain"] = m
        return out
