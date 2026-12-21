"""Operation inventory of an exported TurboMACE program, with Gaudi2 backend eligibility.

Usage::

    python -m bench.op_inventory model.tmace [--json out.json]

Prints each op with its shapes and the attributes that decide kernel layouts (conv instruction
and CG counts, symmetric-contraction monomial counts, radial MLP groups), then a table of op
kinds against the Gaudi2 backend's supported set. ``R1`` marks radial groups whose last MLP
layer is affine (no activation, LayerNorm or post-transform), which is required by the low-rank
MME radial path.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from typing import Any, Dict, List

from turbomace.program import Program

# Op kinds the Gaudi2 backend implements (milestone G2); others fail at load with a reason.
GAUDI_SUPPORTED = {"embed", "linear", "elem_linear", "add", "act", "radial", "conv", "symcon", "energy"}
GAUDI_PLANNED = {"zbl": "G5", "edge_sum": "G5", "node_div": "G5", "gate": "G5", "edge_mlp": "G5",
                 "node_input": "G5"}


def _attr(v: Any) -> Any:
    """Attributes may be stored as Python-literal strings; decode them when they are."""
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def _irreps(ir) -> str:
    ir = _attr(ir)
    return "+".join(f"{m}x{l}{'e' if p > 0 else 'o'}" for m, l, p in ir)


def _rows(ir) -> int:
    return sum(2 * l + 1 for _, l, _ in _attr(ir))


def inventory(program: Program) -> Dict[str, Any]:
    ops: List[Dict[str, Any]] = []
    for i, op in enumerate(program.ops):
        a = {k: _attr(v) for k, v in op.attrs.items()}
        shapes = {k: list(program.tensors[t].shape) for k, t in op.params.items()}
        rec: Dict[str, Any] = {"index": i, "op": op.op, "inputs": list(op.inputs), "output": op.output}
        if "irreps_in" in a:
            rec["irreps_in"] = _irreps(a["irreps_in"])
        if "irreps_out" in a:
            rec["irreps_out"] = _irreps(a["irreps_out"])
        if op.op == "conv":
            ins = a["instructions"]
            n_cg = sum(shapes[f"cg_val{k}"][0] for k in range(len(ins)))
            pairs = set()
            for k in range(len(ins)):
                idx = program.tensors[op.params[f"cg_idx{k}"]]
                for M, m1, _ in idx.reshape(-1, 3).tolist():
                    pairs.add((k, M, m1))
            rec.update(instructions=len(ins), cg_triples=int(n_cg), cg_pairs=len(pairs),
                       out_rows=_rows(a["irreps_out"]), in_rows=_rows(a["irreps_in"]),
                       radial_cols=[min(x["w_off"] for x in ins),
                                    max(x["w_off"] for x in ins) + _attr(a["irreps_in"])[0][0]])
        elif op.op == "symcon":
            rec.update(blocks=[{"L": b["L"], "correlation": b["correlation"], "n_mono": b["n_mono"],
                                "u_entries": shapes[f"uval{j}"][0], "weights": shapes[f"w{j}"]}
                               for j, b in enumerate(a["blocks"])], n_comp=a.get("n_comp"))
        elif op.op == "radial":
            groups = []
            for g in _attr(a["groups"]):
                acts = [x["fn"] if isinstance(x, dict) else None for x in g.get("acts", [])]
                ln_eps = g.get("ln_eps", [])
                widths = [shapes[f"g{len(groups)}_w{j}"][1] for j in range(len(acts))]
                # R1 needs R = phi @ W_last (+ b): an affine last layer on a shared hidden phi.
                affine = (bool(acts) and acts[-1] is None and (not ln_eps or ln_eps[-1] is None)
                          and g.get("post", "none") == "none" and not g.get("pair_inputs", False))
                groups.append({"col": g["col"], "ncol": g["ncol"], "acts": acts, "widths": widths,
                               "bias": g.get("bias"), "layernorm": [e is not None for e in ln_eps],
                               "post": g.get("post", "none"), "pair_inputs": g.get("pair_inputs", False),
                               "R1_eligible": affine})
            basis = _attr(a["basis"])
            rec.update(basis=basis.get("type"), n_basis=len(basis.get("w", [])), cutoff=_attr(a["cutoff"]),
                       transform=_attr(a["transform"]).get("type"), n_out=a["n_out"], groups=groups)
        rec["params"] = shapes
        ops.append(rec)
    kinds = Counter(o["op"] for o in ops)
    from turbomace.gaudi.model import check_program  # the checks GaudiModel runs at load

    reasons = check_program(program)
    support = {k: ("supported" if k in GAUDI_SUPPORTED else f"planned ({GAUDI_PLANNED[k]})"
                   if k in GAUDI_PLANNED else "unsupported") for k in sorted(kinds)}
    return {"meta": {k: program.meta[k] for k in ("model_class", "r_max", "sh_lmax", "num_interactions", "heads")
                     if k in program.meta},
            "n_elements": len(program.meta.get("atomic_numbers", [])),
            "ops": ops, "kinds": dict(kinds), "gaudi": support, "gaudi_reasons": reasons,
            "gaudi_ready": not reasons}


def _print(inv: Dict[str, Any]) -> None:
    print(f"meta: {inv['meta']}  elements: {inv['n_elements']}")
    for o in inv["ops"]:
        line = f"{o['index']:3d} {o['op']:<12s} {','.join(o['inputs']) or '-':<14s} -> {o['output']:<8s}"
        if "irreps_out" in o:
            line += f" {o.get('irreps_in', '')} -> {o['irreps_out']}"
        print(line)
        if o["op"] == "conv":
            print(f"      instructions {o['instructions']}, CG triples {o['cg_triples']}, pairs {o['cg_pairs']}, "
                  f"rows in/out {o['in_rows']}/{o['out_rows']}, radial cols {o['radial_cols']}")
        elif o["op"] == "symcon":
            for b in o["blocks"]:
                print(f"      L={b['L']} corr={b['correlation']} monomials {b['n_mono']} U entries {b['u_entries']} "
                      f"weights {b['weights']}")
        elif o["op"] == "radial":
            print(f"      {o['basis']}x{o['n_basis']}, cutoff {o['cutoff']}, transform {o['transform']}, "
                  f"n_out {o['n_out']}")
            for g in o["groups"]:
                print(f"      group cols [{g['col']},{g['col'] + g['ncol']}) widths {g['widths']} acts {g['acts']} "
                      f"post {g['post']} R1 {'yes' if g['R1_eligible'] else 'no'}")
    print("gaudi:", ", ".join(f"{k}={v}" for k, v in inv["gaudi"].items()),
          "-> ready" if inv["gaudi_ready"] else "-> NOT ready")
    for r in inv["gaudi_reasons"]:
        print("  not supported:", r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("program")
    ap.add_argument("--json", help="also write the inventory as JSON")
    args = ap.parse_args(argv)
    inv = inventory(Program.load(args.program))
    _print(inv)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(inv, f, indent=1)
    return 0 if inv["gaudi_ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
