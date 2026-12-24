"""Static schedule statistics of generated TPC kernels and tuning by bundle count.

On the conv receiver pass the bundle count of the edge loop (largest basic block of tpc-clang -S,
stall NOPs included) predicts the measured time within 3% at 0.0243 ns/edge per bundle
(Gaudi report linked from docs/guide/gaudi.md, E3 backward). best_backward_recv uses it to pick the emission order.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from .runtime import tpc_clang

NS_PER_BUNDLE = 0.0243  # measured: ns per edge per static bundle of the edge loop, 24 TPCs


def bundles(asm: str):
    """Bundles (lists of instructions) of the largest basic block of tpc-clang assembly."""
    blocks, cur, name = {}, [], None
    for line in asm.splitlines():
        if re.match(r"^\.?[A-Za-z_$.][\w$.]*:", line):
            if name is not None:
                blocks[name] = cur
            name, cur = line.split(":")[0], []
        else:
            cur.append(line)
    blocks[name] = cur
    body = max(blocks.values(), key=len)
    out, group, inside = [], [], False
    for x in (x.strip() for x in body):
        if not x or x.startswith(("//", ".")):
            continue
        if x == "{":
            inside, group = True, []
        elif x == "}":
            inside = False
            out.append(group)
        elif inside:
            group.append(x)
        else:
            out.append([x])
    return out


def stats(asm: str) -> dict:
    """Counts of the instructions in the largest basic block of tpc-clang assembly, and its predicted ns per edge."""
    b = bundles(asm)
    count = lambda pat: sum(1 for g in b for x in g if re.search(pat, x))
    return {"bundles": len(b), "nop": sum(1 for g in b if all(re.match(r"(?i)^nop$", x) for x in g)),
            "ld_l_v": count(r"\bld_l_v\b"), "st_l_v": count(r"\bst_l_v\b"), "ld_tnsr": count(r"\bld_tnsr\b"),
            "st_tnsr": count(r"\bst_tnsr\b"), "mac": count(r"\bmac\.f32"), "mul": count(r"\bmul\.f32"),
            "add": count(r"\badd\.f32"), "predicted_ns_per_edge": round(len(b) * NS_PER_BUNDLE, 1)}


def _count_cache() -> str:
    from .runtime import lib_dir

    return os.environ.get("TM_GAUDI_KCACHE", os.path.join(lib_dir(), "kcache"))


def count_source(src: str, cflags: str = "-O2") -> int:
    """Static bundles of a kernel source's largest basic block (compile only); a very large number
    if it does not compile (e.g. out of VLM spill space). Counts are cached on disk next to the kernel
    cache, by a hash of the compiler version, flags and source: the tuner compiles about 32 variants per
    model, 17 s of every model load before."""
    import hashlib

    h = hashlib.sha1((_clang_version() + "\n" + cflags + "\n" + src).encode()).hexdigest()
    path = os.path.join(_count_cache(), h + ".bundles")
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError):
        pass
    with tempfile.TemporaryDirectory() as tmp:
        c, s = os.path.join(tmp, "k.c"), os.path.join(tmp, "k.s")
        with open(c, "w") as f:
            f.write(src)
        r = subprocess.run([tpc_clang(), "-march=gaudi2", *cflags.split(), "-S", c, "-o", s], capture_output=True)
        if r.returncode:
            n = 1 << 30
        else:
            with open(s) as f:
                n = len(bundles(f.read()))
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + f".tmp{os.getpid()}", "w") as f:
            f.write(str(n))
        os.replace(path + f".tmp{os.getpid()}", path)
    except OSError:
        pass
    return n


_CLANG = None


def _clang_version() -> str:
    global _CLANG
    if _CLANG is None:
        try:
            _CLANG = subprocess.run([tpc_clang(), "--version"], capture_output=True, text=True).stdout.strip()
        except OSError:
            _CLANG = "?"
    return _CLANG


def best_backward_recv(spec, radial: str, sender_grad: bool = True, prefetch: bool = True,
                       orders=("chain", "ilp", "lgroup", "lgroup2"), gr_offset: bool = False):
    """Generate the receiver pass in every (order, interleave) combination and return
    (source, meta) of the one with the fewest static bundles; meta["candidates"] lists all counts.
    About one second of compile time per candidate."""
    from .gen_conv import generate_backward_recv

    best, cands = None, {}
    for order in orders:
        for inter in (True, False):
            src, meta = generate_backward_recv(spec, radial, sender_grad, prefetch, order, inter, gr_offset)
            n = count_source(src)
            cands[f"{order}/{'interleave' if inter else 'quad'}"] = n
            if best is None or n < best[0]:
                best = (n, src, meta)
    n, src, meta = best
    return src, dict(meta, bundles=n, candidates=cands)


def best_backward_recv_r1(spec, sender_grad: bool = True, gr_offset: bool = True):
    """The R1 receiver pass with the fewest static bundles: the best fused kernel (best_backward_recv) or
    the best split pair (parts "A" and "G" of an lgroup order, counted together). Returns ([(part,
    source, y_vec), ...], meta); meta["parts"] lists the parts in launch order and meta["candidates"]
    all counts. The split pays when the fused kernel is register-bound (MACE-MP-0 layer 2: 797 against
    1013 bundles); for small passes the fused kernel's single set of sender and R loads wins. Part A
    always takes its harmonics as one vector with lane broadcasts (``y_vec``): its 16 scalar loads
    cost 17% of its time (10.85 against 8.97 ms at 868k edges, bitwise the same)."""
    from .gen_conv import generate_backward_recv

    src, meta = best_backward_recv(spec, "input", sender_grad, gr_offset=gr_offset)
    best = (meta["bundles"], [("all", src, False)], meta)
    cands = dict(meta["candidates"])
    for order in ("lgroup", "lgroup2"):
        for inter in (True, False):
            pa = generate_backward_recv(spec, "input", sender_grad, True, order, inter, gr_offset, "A", True)
            pg = generate_backward_recv(spec, "input", sender_grad, True, order, inter, gr_offset, "G")
            na, ng = count_source(pa[0]), count_source(pg[0])
            cands[f"split {order}/{'interleave' if inter else 'quad'}"] = (na, ng)
            if na + ng < best[0]:
                best = (na + ng, [("A", pa[0], True), ("G", pg[0], False)], dict(pg[1], bundles=na + ng))
    n, srcs, meta = best
    return srcs, dict(meta, parts=[p for p, _, _ in srcs], candidates=cands)
