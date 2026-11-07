"""Static schedule statistics of generated TPC kernels and tuning by bundle count.

On the conv receiver pass the bundle count of the edge loop (largest basic block of tpc-clang -S,
stall NOPs included) predicts the measured time within 3% at 0.0243 ns/edge per bundle
(docs/workflow/gaudi.md, E3 backward). best_backward_recv uses it to pick the emission order.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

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
    b = bundles(asm)
    count = lambda pat: sum(1 for g in b for x in g if re.search(pat, x))
    return {"bundles": len(b), "nop": sum(1 for g in b if all(re.match(r"(?i)^nop$", x) for x in g)),
            "ld_l_v": count(r"\bld_l_v\b"), "st_l_v": count(r"\bst_l_v\b"), "ld_tnsr": count(r"\bld_tnsr\b"),
            "st_tnsr": count(r"\bst_tnsr\b"), "mac": count(r"\bmac\.f32"), "mul": count(r"\bmul\.f32"),
            "add": count(r"\badd\.f32"), "predicted_ns_per_edge": round(len(b) * NS_PER_BUNDLE, 1)}


def count_source(src: str, cflags: str = "-O2") -> int:
    """Static bundles of a kernel source's largest basic block (compile only); a very large number
    if it does not compile (e.g. out of VLM spill space)."""
    with tempfile.TemporaryDirectory() as tmp:
        c, s = os.path.join(tmp, "k.c"), os.path.join(tmp, "k.s")
        with open(c, "w") as f:
            f.write(src)
        r = subprocess.run(["tpc-clang", "-march=gaudi2", *cflags.split(), "-S", c, "-o", s], capture_output=True)
        if r.returncode:
            return 1 << 30
        with open(s) as f:
            return len(bundles(f.read()))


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
