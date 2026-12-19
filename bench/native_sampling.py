"""Check CUDA step graph invariance and time native sampling on MACE water."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from bench.pimd import water_box
from turbomace import load
from turbomace.cv import Distance
from turbomace.md import MD, NVT, OPES, Langevin, Metadynamics

VARIANTS = ("none", "metad", "opes", "explore-direct", "explore")


def make_bias(name, path):
    cv = Distance(0, 1)
    if name == "none":
        return None
    if name == "metad":
        return Metadynamics(cv, 0.02, 0.005, 300, 8, 5, capacity=64, hills=path)
    explore = name.startswith("explore")
    return OPES(cv, 0.02, 300, 8, 0.3, 5, capacity=64, kernels=path,
                explore=explore, compression=1.0 if name == "explore" else 0.0,
                adaptive=10 if explore else 0, minimum=0.01)


def run(model, atoms, name, steps, sync=16, graph=True, path=None):
    os.environ.update(TM_MD_SYNC=str(sync), TM_MD_GRAPH=str(int(graph)))
    if path is not None:
        path.unlink(missing_ok=True)
    bias = make_bias(name, path)
    md = MD(model, ensemble=NVT(Langevin(0.01)), timestep=0.5, seed=1, noise="hash",
            skin=1.0, log_interval=1 if path else steps, trajectory_interval=int(bool(path)))
    torch.cuda.synchronize()
    start = time.perf_counter()
    out, stats = md.run(atoms, steps=steps, temperature=300, bias=bias, return_stats=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if out.failed or out.steps != steps:
        raise RuntimeError(f"{name} stopped at {out.steps}/{steps}")
    if bool(stats.graph_chunks) != graph:
        raise RuntimeError(f"{name} graph={graph} got {stats.graph_chunks} graph chunks")
    if path is None:
        return elapsed
    print(name, sync, graph, "chunks", stats.graph_chunks, "retries", stats.replays)
    if path.exists() and bias is None:
        raise RuntimeError("unexpected bias history")
    data = dict(trajectory=out.trajectory, momenta=out.atoms.get_momenta())
    data.update({f"log.{key}": out.log[key] for key in out.log.dtype.names})
    if bias is None:
        return data
    _, state, records = bias.rows[0]
    # Adaptive widths need ten samples, so Explore skips the first deposit.
    if len(records) != steps // 5 - int(name.startswith("explore")):
        raise RuntimeError("missing depositions")
    data.update(records=records, file=path.read_bytes(), **state)
    return data


def check(model, name, path):
    atoms = water_box(27)
    ref = run(model, atoms, name, 40, 1, False, path)
    ok = True
    for sync, graph in ((1, False), (16, False), (16, True)):
        actual = run(model, atoms, name, 40, sync, graph, path)
        diff = []
        for key, value in ref.items():
            a, b = np.asarray(value), np.asarray(actual[key])
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                diff.append(key)
                if key in ("trajectory", "log.bias", "log.energy"):
                    print(key, "max abs", np.max(np.abs(a - b)))
        print(name, "differing fields", diff)
        ok &= not diff
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--time-only", action="store_true")
    args = parser.parse_args()
    if not args.time_only:
        os.environ["TM_DETERMINISTIC"] = "1"
    print(torch.cuda.get_device_name(), torch.__version__, args.model)
    model = load(args.model, device="cuda", precision="fp32")
    if args.time_only:
        return measure(model)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name in VARIANTS:
            ok &= check(model, name, Path(tmp) / name)
    if not ok:
        raise SystemExit("invariance failed")


def measure(model):
    for waters in (27, 343):
        atoms = water_box(waters)
        for name in VARIANTS:
            run(model, atoms, name, 32)
            samples = []
            for _ in range(3):
                short = run(model, atoms, name, 32)
                long = run(model, atoms, name, 192)
                samples.append(1000 * (long - short) / 160)
            print(len(atoms), name, "ms/step", samples, "median", np.median(samples))


if __name__ == "__main__":
    main()
