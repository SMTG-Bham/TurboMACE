"""Matched CUDA convolution benchmark and Cartesian checks for #773."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def synthetic(path):
    import torch

    torch.serialization.add_safe_globals([slice])
    from turbomace._testing import make_model
    from turbomace.export import export_model

    torch.set_default_dtype(torch.float64)
    model = make_model(
        hidden="64x0e+64x1o", max_ell=3, correlation=2, avg_num_neighbors=50
    )
    export_model(model).save(path)


def run(args):
    import torch
    from ase.build import bulk
    from turbomace import load
    from turbomace.neighbors import build_graph

    model = load(str(args.model), device="cuda", precision=args.precision)

    def cell(n):
        atoms = bulk("C", "diamond", a=3.57, cubic=True) * (n, n, n)
        atoms.rattle(0.035, seed=773)
        return atoms

    atoms = cell(2)

    def evaluate(transform=None, delta=0.0):
        if transform is None:
            transform = np.eye(3)
        a = atoms.copy()
        a.set_cell(atoms.cell @ transform, scale_atoms=True)
        a.positions[0, 1] += delta
        graph, cells, pbc = build_graph([a], model.r_max, model.species_of)
        result = model.compute_graph(
            graph, cells=cells, pbc=pbc, forces=True, virial=True
        )
        return (
            float(result["energy"][0]),
            result["forces"].copy(),
            result["dE_dstrain"][0].copy(),
        )

    e, f, v = evaluate()
    rotation = np.linalg.qr(np.random.default_rng(773).normal(size=(3, 3)))[0]
    checks = {}
    for name, q in [("rotation", rotation), ("reflection", np.diag([-1, 1, 1]))]:
        eq, fq, vq = evaluate(q)
        checks[name] = [
            abs(eq - e),
            np.abs(fq - f @ q).max(),
            np.abs(vq - q.T @ v @ q).max(),
        ]
    if args.precision == "fp64":
        h = 1e-5
        strain = np.diag([h, 0.0, 0.0])
        fd = (evaluate(delta=h)[0] - evaluate(delta=-h)[0]) / (2 * h)
        dv = (evaluate(np.eye(3) + strain)[0] - evaluate(np.eye(3) - strain)[0]) / (
            2 * h
        )
        checks["derivatives"] = [abs(fd + f[0, 1]), abs(dv - v[0, 0])]

    large = cell(args.size)
    g, cells, pbc = build_graph([large], model.r_max, model.species_of)
    dg = model.device_graph(g)
    rng = np.random.default_rng(0)
    times = []
    for i in range(10 + args.calls):
        dg.positions = large.positions + rng.normal(
            scale=1e-5, size=large.positions.shape
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model.compute_graph(dg, cells=cells, pbc=pbc, forces=True, virial=True)
        torch.cuda.synchronize()
        if i >= 10:
            times.append(1000 * (time.perf_counter() - start))
    np.savez(
        args.output,
        energy=e,
        forces=f,
        strain=v,
        times=times,
        large_energy=out["energy"],
        large_forces=out["forces"],
        large_strain=out["dE_dstrain"],
        **checks,
    )


def compare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    times = [[], []]
    errors = {}
    for i, flag in enumerate([0, 1, 1, 0]):
        out = args.output / f"run{i}.npz"
        env = dict(
            os.environ,
            TM_CG_REUSE=str(flag),
            TM_KERNEL_CACHE=str(args.output / f"cache{flag}"),
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "bench.cg_reuse",
                str(args.model),
                args.precision,
                str(out),
                "--child",
                "--size",
                str(args.size),
                "--calls",
                str(args.calls),
            ],
            check=True,
            env=env,
        )
        with np.load(out) as data:
            times[flag].append(np.median(data["times"]))
            if i == 0:
                base = {k: data[k] for k in data if k != "times"}
            if flag:
                for k, expected in base.items():
                    err = (
                        data[k]
                        if k in ("rotation", "reflection", "derivatives")
                        else abs(data[k] - expected)
                    )
                    errors[k] = np.maximum(
                        errors.get(k, 0),
                        err
                        if k in ("rotation", "reflection", "derivatives")
                        else err.max(),
                    )
    print(
        args.model,
        args.precision,
        "atoms",
        8 * args.size**3,
        "median ms",
        times,
        "ratio",
        np.median(times[1]) / np.median(times[0]),
        flush=True,
    )
    for k, value in errors.items():
        print(k, value)
    if not all(np.isfinite(v).all() for v in errors.values()):
        raise ValueError("nonfinite comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("precision", choices=["fp32", "fp64"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    (run if args.child else compare)(args)
