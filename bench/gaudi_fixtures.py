"""Portable fixtures for the Gaudi2 backend (plan G0): programs, graphs, CPU references and per-op values.

    python -m bench.gaudi_fixtures [--out build/gaudi/fixtures] [--program build/gaudi/fixtures/mp0_medium.tmace]
        [--sizes 1000,10000,100000] [--ops-atoms 108] [--no-residual]

    python -m bench.gaudi_fixtures --verify [--out build/gaudi/fixtures]

Writes one ``<case>.npz`` per case and ``manifest.json`` (case list, files, SHA-256 of each program
and case, atom and edge counts, versions, commit, host). If the input program is elsewhere, stage
it as ``mp0_medium.tmace`` beside the cases. A different program at that path is an error.

Cases:
  * ``residual_ops``: the synthetic ``residual`` architecture of the test suite (tests/support/model_cases.py),
    exported to ``residual.tmace``, on its sample structures, with per-op values and gradients.
  * ``mp0_ops_<n>``: MACE-MP-0 medium on a rattled Cu/Ni/Al fcc supercell of about ``--ops-atoms``
    atoms, with per-op values and gradients.
  * ``mp0_<n>``: the same structure type at each of ``--sizes`` atoms (rounded to whole cubic cells),
    references only.

Every case holds the structure (positions, numbers, species, system, cells, pbc), the graph as the
engine builds it (sender, receiver, Cartesian shifts, unit image shifts) and CPU references for
fp64 spline, fp32 spline and (up to 20k atoms) fp64 exact radial: energy, forces, stress and atomic
energies. ``*_ops`` cases add, from the float64 reference executor, every op output's value
(``val/<name>``) and dE/d(value) (``grad/<name>``), plus ``vec``, ``r`` and ``Y``. Node features are
stored per irreps block as ``val/<name>/<block>`` with shape [N, 2l+1, C] (the engine's device layout
is [C, N*rows] with block b, node n, component m at row N*roff_b + n*(2l+1) + m). Edge-sized radial
outputs (``R``, E x n_cols) are left out: rebuild them from ``val/r`` with the reference executor.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(out_dir):
    """Check all transferred G0 files against a trusted manifest without importing the card runtime."""
    with open(os.path.join(out_dir, "manifest.json")) as f:
        manifest = json.load(f)
    expected = {"mp0_medium.tmace"}
    seen = set()
    for case in manifest["cases"]:
        name = case["name"]
        if name in seen or not re.fullmatch(r"residual_ops|mp0_(ops_)?[0-9]+", name):
            raise ValueError(f"invalid or duplicate Gaudi case {name!r}")
        seen.add(name)
        program = "residual.tmace" if name == "residual_ops" else "mp0_medium.tmace"
        expected.add(program)
        if case["file"] != name + ".npz" or case["program"] != program:
            raise ValueError(f"{name} has an inconsistent file or program")
        if case.get("sha256") != sha256(os.path.join(out_dir, case["file"])):
            raise ValueError(f"{name} has a missing or incorrect SHA-256, check or regenerate the fixtures")
    if not any(name.startswith("mp0_ops_") for name in seen) or set(manifest["programs"]) != expected:
        raise ValueError("incomplete Gaudi program or case list")
    for name in sorted(expected):
        info = manifest["programs"][name]
        if not isinstance(info, dict) or info.get("sha256") != sha256(os.path.join(out_dir, name)):
            raise ValueError(f"{name} has a missing or incorrect SHA-256")
    print(f"Verified {len(expected)} programs and {len(seen)} cases: {', '.join(sorted(seen))}")


def alloy(n_atoms: int, seed: int = 0):
    """Rattled fcc Cu/Ni/Al supercell with about n_atoms atoms (4 per cubic cell)."""
    from ase.build import bulk

    rng = np.random.default_rng(seed)
    k = max(1, round((n_atoms / 4) ** (1 / 3)))
    a = bulk("Cu", "fcc", a=3.6, cubic=True) * (k, k, k)
    a.set_atomic_numbers(rng.choice([29, 28, 13], size=len(a), p=[0.4, 0.4, 0.2]))
    a.rattle(0.05, seed=seed)
    return a


def structure_arrays(model, atoms_list):
    from turbomace.neighbors import build_graph

    g, cells, pbcs = build_graph(atoms_list, model.program.meta["r_max"], model.species_of)
    cell_of_edge = np.stack(cells)[g.system[g.sender]]
    unit = np.rint(np.einsum("ej,eji->ei", g.shifts, np.linalg.inv(cell_of_edge))).astype(np.int32)
    return g, {
        "positions": g.positions, "numbers": np.concatenate([a.numbers for a in atoms_list]).astype(np.int32),
        "species": np.asarray(g.species, np.int32), "system": np.asarray(g.system, np.int32),
        "cells": np.stack(cells), "pbcs": np.stack(pbcs), "sender": np.asarray(g.sender, np.int32),
        "receiver": np.asarray(g.receiver, np.int32), "shifts": g.shifts, "unit_shifts": unit,
    }


def references(program, atoms_list, exact: bool):
    import turbomace

    out = {}
    modes = [("cpu_fp64_spline", "fp64", "spline"), ("cpu_fp32_spline", "fp32", "spline")]
    if exact:
        modes.append(("cpu_fp64_exact", "fp64", "exact"))
    for key, precision, radial in modes:
        m = turbomace.load(program, device="cpu", precision=precision, radial=radial)
        r = m.compute(list(atoms_list), forces=True, stress=True, node_energy=True)
        for q in ("energy", "forces", "stress", "node_energy"):
            out[f"ref/{key}/{q}"] = np.asarray(r[q], dtype=np.float64)
    return out


def per_op(program, arrays):
    """Every op output's value and dE/dvalue from the float64 reference executor."""
    import torch

    from turbomace.embedding import joint_embedding
    from turbomace.reference.executor import ReferenceExecutor

    n_sys = int(arrays["system"].max()) + 1
    ex = ReferenceExecutor(program, inputs={"joint_embedding": joint_embedding(program, arrays["system"], n_sys, None)})
    pos = torch.as_tensor(arrays["positions"], dtype=torch.float64).requires_grad_(True)
    snd = torch.as_tensor(arrays["sender"], dtype=torch.long)
    rcv = torch.as_tensor(arrays["receiver"], dtype=torch.long)
    species = torch.as_tensor(arrays["species"], dtype=torch.long)
    batch = torch.as_tensor(arrays["system"], dtype=torch.long)
    vec = pos[rcv] - pos[snd] + torch.as_tensor(arrays["shifts"], dtype=torch.float64)
    import e3nn.o3 as o3

    V = {"vec": vec, "r": torch.linalg.norm(vec, dim=-1)}
    V["Y"] = o3.spherical_harmonics(list(range(program.meta["sh_lmax"] + 1)), vec, normalize=True,
                                    normalization="component")
    for op in program.ops:
        V[op.output] = getattr(ex, "op_" + op.op)(op, V, species=species, snd=snd, rcv=rcv, N=pos.shape[0],
                                                  batch=batch, n_systems=n_sys)
    # node features are lists of irreps blocks [N, 2l+1, C]; stored as val/<name>/<block>
    flat = {}
    for name, v in V.items():
        if isinstance(v, torch.Tensor):
            flat[name] = v
        elif isinstance(v, (list, tuple)):
            flat.update({f"{name}/{b}": t for b, t in enumerate(v) if isinstance(t, torch.Tensor)})
    for v in flat.values():
        if v.requires_grad:
            v.retain_grad()
    V["E"].sum().backward()
    E = len(arrays["sender"])
    out = {}
    for name, v in flat.items():
        if v.dim() == 2 and v.shape[0] == E and name not in ("vec", "Y"):
            continue  # edge-sized radial outputs: rebuild from val/r
        out[f"val/{name}"] = v.detach().numpy()
        if v.grad is not None:
            out[f"grad/{name}"] = v.grad.numpy()
    return out


def write_case(out_dir, name, program_file, arrays, refs, ops, manifest, note):
    path = os.path.join(out_dir, name + ".npz")
    np.savez(path, **arrays, **refs, **ops)
    manifest["cases"].append({"name": name, "file": os.path.basename(path), "sha256": sha256(path),
                              "program": os.path.basename(program_file),
                              "atoms": int(len(arrays["positions"])), "edges": int(len(arrays["sender"])),
                              "systems": int(arrays["system"].max()) + 1, "per_op": bool(ops),
                              "references": sorted({k.split("/")[1] for k in refs}), "structure": note})
    print(f"{name}: {len(arrays['positions'])} atoms, {len(arrays['sender'])} edges, "
          f"{sum(k.startswith('val/') for k in ops)} values",
          flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "gaudi", "fixtures"))
    ap.add_argument("--program", default=os.path.join(ROOT, "build", "gaudi", "fixtures", "mp0_medium.tmace"),
                    help="exported MACE-MP-0 medium program (copied into --out as mp0_medium.tmace if absent)")
    ap.add_argument("--sizes", default="1000,10000,100000")
    ap.add_argument("--ops-atoms", type=int, default=108)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--verify", action="store_true", help="only check files listed in the manifest in --out")
    args = ap.parse_args()
    if args.verify:
        try:
            verify(args.out)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            ap.error(f"invalid Gaudi fixtures in {args.out}: {exc}")
        return 0
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    import turbomace
    from turbomace.program import Program

    os.makedirs(args.out, exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    manifest = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "commit": commit, "host": platform.node(), "numpy": np.__version__, "torch": torch.__version__,
                "programs": {}, "cases": []}

    # Every consumer opens this name in the fixture directory. Never pair fresh
    # references with a stale or missing program when --program points elsewhere.
    pname = "mp0_medium.tmace"
    target = os.path.join(args.out, pname)
    residual = os.path.join(args.out, "residual.tmace")
    if not args.no_residual and os.path.exists(residual) and (
            os.path.samefile(residual, args.program) or os.path.exists(target) and os.path.samefile(residual, target)):
        ap.error("the input program would be overwritten by the synthetic residual case")
    digest = sha256(args.program)
    trained = Program.load(args.program)
    if not os.path.exists(target):
        # Publish only a complete copy and leave any concurrently created target alone.
        with open(args.program, "rb") as src, tempfile.NamedTemporaryFile(dir=args.out) as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.link(dst.name, target)
    if sha256(target) != digest:
        ap.error(f"{target} differs from --program, choose a fresh --out directory")
    manifest["programs"][pname] = {"sha256": digest, "source": "MACE-MP-0 medium checkpoint export"}

    if not args.no_residual:
        from turbomace.export.mace_export import export_model

        sys.path.insert(0, os.path.join(ROOT, "tests"))
        try:
            from support.helpers import make_model, sample_structures
        finally:
            sys.path.pop(0)

        prog = export_model(make_model())
        prog.save(residual)
        manifest["programs"]["residual.tmace"] = {"sha256": sha256(residual),
                                                  "source": "tests/support/helpers.make_model()"}
        model = turbomace.load(prog)
        structs = sample_structures()
        _, arrays = structure_arrays(model, structs)
        write_case(args.out, "residual_ops", residual, arrays, references(prog, structs, True), per_op(prog, arrays),
                   manifest, "tests/support/helpers.sample_structures(): 3 systems (periodic, small triclinic, molecule)")

    prog = trained
    model = turbomace.load(prog)
    a = alloy(args.ops_atoms)
    _, arrays = structure_arrays(model, [a])
    write_case(args.out, f"mp0_ops_{len(a)}", target, arrays, references(prog, [a], True), per_op(prog, arrays),
               manifest, f"rattled fcc Cu/Ni/Al ({len(a)} atoms, a=3.6, rattle 0.05, seed 0)")
    sizes = set()
    for n in (int(x) for x in args.sizes.split(",") if x):
        a = alloy(n)
        if len(a) in sizes:  # several requests can round to the same number of whole cells
            continue
        sizes.add(len(a))
        _, arrays = structure_arrays(model, [a])
        write_case(args.out, f"mp0_{len(a)}", target, arrays, references(prog, [a], len(a) <= 20000), {},
                   manifest, f"rattled fcc Cu/Ni/Al ({len(a)} atoms, a=3.6, rattle 0.05, seed 0)")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
