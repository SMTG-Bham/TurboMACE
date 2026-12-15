"""Test radial and environment ordering for moving resident CUDA graphs.

Run as a bench module or with the repository on PYTHONPATH. Provide matching
Symmetrix foundation JSON files to include the optional public native API.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import turbomace
from ase import Atoms

from bench.compare_native import DTYPES, SKIN, _geometry_hash, _outputs, _reference_atoms
from bench.suite import _peak_rss_bytes


CASES = {"s8": "si4096", "s16": "si32768", "b16": "bto20480", "alloy": "si4096"}
METHODS = ("native", "reverse", "receiver", "shell", "distance", "env", "envdist", "resident")
clock = time.perf_counter_ns


def layout(model, graph, method):
    """Permute whole edges, keeping their geometry and topology intact."""
    d = model.device_graph(graph)
    perm = undo = None
    if method == "native":
        return d, perm, undo
    if method == "reverse":
        d.sender, d.receiver = d.receiver, d.sender
        d.shifts.neg_()
        return d, perm, undo
    s, r = d.sender, d.receiver
    n = len(d.positions)
    if n >= 2**18 or model.r_max + SKIN >= 8 or len(model.atomic_numbers) > 128:
        raise ValueError("fixture exceeds int32 sort key capacity")

    def pick(a, ix):
        return torch.index_select(a, 0, ix)

    key = r
    if method != "receiver":
        dr = pick(d.positions, r) - pick(d.positions, s) + d.shifts
        radius = (dr * dr).sum(1).sqrt()
        if method in ("env", "envdist", "resident"):
            # Group receivers by species, degree and nearest neighbour shell.
            degree = torch.zeros(n, dtype=torch.int32, device=r.device)
            degree.index_add_(0, r, torch.ones_like(r))
            first = torch.full((n,), 8., dtype=radius.dtype, device=r.device)
            first.scatter_reduce_(0, r.long(), radius, reduce="amin", include_self=True)
            code = (d.species * 4096 + degree) * 512 + (first * 50).int()
            order = torch.argsort(code, stable=True)
            inv = torch.empty(n, dtype=r.dtype, device=r.device)
            inv[order] = torch.arange(n, dtype=r.dtype, device=r.device)
            perm, undo = order.cpu().numpy(), inv.cpu().numpy()
            d.positions, d.species, d.system = [pick(a, order) for a in (d.positions, d.species, d.system)]
            d.sender, d.receiver = pick(inv, s), pick(inv, r)
            s, r = d.sender, d.receiver
        # Sort once. Every frame still evaluates each edge at its actual distance.
        key = r * 8192 + (radius * 1024).int()
        if method == "shell":
            key = r * 8192 + (radius * 8).int() * 128 + pick(d.species, s)
        if method == "env":
            key = r
    ii = torch.argsort(key, stable=True)
    d.sender, d.receiver, d.shifts = [pick(a, ii) for a in (s, r, d.shifts)]
    return d, perm, undo


def call(model, d, perm, undo, x):
    d.positions = x if perm is None else np.take(x, perm, axis=0)
    y = model.compute_graph(d, forces=True, virial=True)
    if undo is not None:
        y["forces"] = np.take(y["forces"], undo, axis=0)
    return y


def fixture(name, inputs):
    if inputs:
        with np.load(inputs / (("s8" if name == "alloy" else name) + ".npz")) as f:
            a = Atoms(**dict(f))
    else:
        a = _reference_atoms(CASES[name])
    if name == "alloy":
        a.numbers[::2] = 6
        np.random.default_rng(4).shuffle(a.numbers)
    return a


def check_reversible(g, atoms):
    """Validate both directions and image multiplicity once outside timings."""
    cell = atoms.cell.array
    size = np.diag(cell)
    if not np.array_equal(cell, np.diag(size)) or not np.all(size > 0):
        raise ValueError("reversal control needs the orthogonal fixtures")
    shift = np.rint(g.shifts / size).astype(np.int32)
    if not np.array_equal(shift * size, g.shifts) or np.max(np.abs(shift)) > 1:
        raise ValueError("unsupported image shifts")
    code = shift @ np.array([1, 3, 9], dtype=np.int64)
    n = len(atoms)
    forward = (g.sender.astype(np.int64) * n + g.receiver) * 27 + 13 + code
    backward = (g.receiver.astype(np.int64) * n + g.sender) * 27 + 13 - code
    forward.sort()
    backward.sort()
    if not np.array_equal(forward, backward):
        raise ValueError("reversing would change the multiset of edges")


def experiment(model, opt, name):
    from turbomace.neighbors import build_graph
    a = fixture(name, opt.inputs)
    g, *_ = build_graph([a], model.r_max + SKIN, model.species_of)
    frames = a.positions + np.random.default_rng(0).uniform(-.003, .003, (62, len(a), 3))
    methods = ["native"] + opt.methods
    if "reverse" in methods:
        check_reversible(g, a)
        print(name, "sender runs", 1 + np.count_nonzero(np.diff(g.sender)),
              "receiver runs", 1 + np.count_nonzero(np.diff(g.receiver)))
    tol = 1.e-10 if opt.precision == "fp64" else 2.e-5
    checks = frames[[0, 30, 44, -1]]
    out = dict(model=opt.model.stem, precision=opt.precision, case=name, n=len(a), edges=len(g.sender),
               tol=tol, geometry_sha256=_geometry_hash(a), gpu=torch.cuda.get_device_name(), error={}, data={})
    refs = []
    json_path = opt.bto_json if name == "b16" else opt.si_json
    if json_path and name != "alloy":
        from symmetrix.experimental import MACEFoundation
        other = MACEFoundation(str(json_path), device="cuda", dtype=DTYPES[opt.precision])
        compute = other.evaluator.compute
        args = (np.ascontiguousarray(a.numbers, dtype=np.int32), np.ascontiguousarray(a.cell.array),
                np.ascontiguousarray(a.pbc, dtype=bool))
        out["symmetrix"] = version("symmetrix")
        methods.append("sym")
    for method in methods:
        if method != "sym":
            ds = layout(model, g, method)
        errors = []
        for ix, x in enumerate(checks):
            if method == "sym":
                result = _outputs("sym", compute(x, *args), "native", a.get_volume(), len(a))
            else:
                result = _outputs("tm", call(model, *ds, x), "native", a.get_volume(), len(a))
            if method == "native":
                refs.append(result)
            diff = [np.max(np.abs(u - v)) for u, v in zip(refs[ix], result)]
            diff[0] /= len(a)
            errors.append(diff)
        if method != "sym":
            del ds
            if not np.isfinite(errors).all() or np.max(errors) > tol:
                raise ValueError((name, method, errors, tol))
        out["error"][method] = np.max(errors, axis=0).tolist()

    # In the diagnostic resident arm only, a hypothetical driver stores all
    # frames and outputs in the new layout. Correctness above restores forces.
    if "resident" in methods:
        ds = layout(model, g, "resident")
        preordered = np.take(frames, ds[1], axis=1)
        del ds
    for i in range(opt.rounds):
        for method in (methods if i % 2 == 0 else methods[::-1]):
            torch.cuda.synchronize()
            start = clock()
            block = frames
            if method == "sym":
                def evaluate(x):
                    return compute(x, *args)
            else:
                ds = layout(model, g, method)
                if method == "resident":
                    block = preordered
                    ds = (ds[0], None, None)

                def evaluate(x):
                    return call(model, *ds, x)
            torch.cuda.synchronize()
            ready = clock()
            evaluate(block[0])
            first = clock()
            raw = []
            for x in block[1:]:
                t = clock()
                evaluate(x)
                raw.append((clock() - t) * .001)
            torch.cuda.synchronize()
            sample = dict(raw=raw[29:])
            if method != "sym":
                sample.update(prep=(ready - start) * .001, first=(first - ready) * .001,
                              all32=(first - start) * .001 + sum(raw[:31]))
                del ds
            out["data"].setdefault(method, []).append(sample)
    for method in methods:
        rows = out["data"][method]
        wall = float(np.median([np.median(v["raw"]) for v in rows]))
        if method == "native":
            base = wall
        print(name, method, "wall_us", round(wall, 2), "saved_pct", round((1 - wall / base) * 100, 3))
    free, total = torch.cuda.mem_get_info()
    out.update(rss_bytes=int(_peak_rss_bytes()), device_snapshot=total - free,
               peak_torch_bytes=int(torch.cuda.max_memory_allocated()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("precision", choices=DTYPES)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--methods", nargs="+", choices=METHODS[1:], default=list(METHODS[1:]))
    p.add_argument("--inputs", type=Path, help="Optional directory of archived s8, s16, b16 NPZs")
    p.add_argument("--si-json", type=Path)
    p.add_argument("--bto-json", type=Path)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--output", type=Path, default="loc-" + os.getenv("SLURM_JOB_ID", "latest") + ".jsonl")
    opts = p.parse_args()
    if opts.rounds < 1 or len(set(opts.methods)) != len(opts.methods):
        p.error("use positive rounds and distinct methods")
    print(turbomace._core.__file__, opts)
    model = turbomace.load(str(opts.model), device="cuda", precision=opts.precision)
    with opts.output.open("x", encoding="utf-8") as f:
        for name in opts.cases:
            torch.cuda.reset_peak_memory_stats()
            row = experiment(model, opts, name)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    main()
