"""Three complete four-structure OMAT relaxations per method, with time and memory per trial.

``--cell frechet`` relaxes the cell too (``FrechetCell``, zero pressure); ``--strain`` scales each starting cell by a
seeded random symmetric strain of that size, so the cell has to move (#1026, the variable-cell follow-up of #961)."""
import argparse
import os
import subprocess
import tempfile
from turbomace.relax import hessian
import resource
from time import perf_counter

import torch
from ase.build import bulk
from turbomace import load
import numpy as np
from turbomace.relax import LBFGS, FrechetCell, NoCell, Relaxation

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=4)
parser.add_argument("--size", type=int, default=2)
parser.add_argument("--trace", action="store_true", help="trace optimizer storage in a separate run")
parser.add_argument("--cell", choices=("none", "frechet"), default="none", help="fixed cell (default) or FrechetCell")
parser.add_argument("--strain", type=float, default=0.0, help="random symmetric starting strain (e.g. 0.02)")
parser.add_argument("--steps", type=int, default=200, help="step limit per relaxation")
parser.add_argument("device")
parser.add_argument("method")
parser.add_argument("mode")
parser.add_argument("model", help="path to the OMAT .tmace program")
args = parser.parse_args()
cls = {"rfo": hessian.RFO, "trust": hessian.TrustRegionQuasiNewton, "lbfgs": LBFGS}[args.method]
os.environ["TM_RELAX_SUBSPACE"] = args.mode
model = load(args.model, device=args.device, precision="fp64")
structures = []
for seed in range(args.count):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * ((args.size,) * 3)
    atoms.rattle(0.055, seed=seed)
    if args.strain:
        e = np.random.default_rng(1026 + seed).uniform(-args.strain, args.strain, (3, 3))
        atoms.set_cell(atoms.cell.array @ (np.eye(3) + (e + e.T) / 2), scale_atoms=True)
    structures.append(atoms)
model.compute(structures)
print("batch", len(structures), "atoms per structure", len(structures[0]), "cell", args.cell, "strain", args.strain)


def cell():
    return FrechetCell() if args.cell == "frechet" else NoCell()

for trial in range(3):
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    results, stats = Relaxation(model, optimizer=cls(), cell=cell()).run(
        [a.copy() for a in structures], fmax=0.01, steps=args.steps, return_stats=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert all(r.converged and not r.failed for r in results)
    print(args.device, args.method, args.mode, "trial", trial, "seconds", round(elapsed, 4),
          "steps", [r.steps for r in results], "energies", [round(r.energy, 8) for r in results],
          "batched force evaluations", stats.steps, "peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
          "peak CUDA PyTorch MiB", torch.cuda.max_memory_allocated()/2**20 if args.device == "cuda" else None,
          flush=True)


if args.device == "cuda":
    # Sample the process footprint separately from timing. This also includes native
    # CUDA workspace outside the PyTorch allocator; short-lived peaks can fall between samples.
    with tempfile.TemporaryFile(mode="w+") as samples:
        monitor = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                    "--format=csv,noheader,nounits", "-lms", "20"], stdout=samples)
        try:
            checked = Relaxation(model, optimizer=cls(), cell=cell()).run(
                [a.copy() for a in structures], fmax=0.01, steps=args.steps)
            torch.cuda.synchronize()
            assert all(r.converged for r in checked)
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        memory = []
        for line in samples:
            fields = [f.strip() for f in line.split(",")]
            if len(fields) == 2 and fields[0] == str(os.getpid()) and fields[1].isdigit():
                memory.append(int(fields[1]))
        print("sampled total process GPU MiB", max(memory, default=None), "samples", len(memory))


if args.trace:
    from unittest.mock import patch

    step = cls.step
    points = []

    def trace(self, st, lay, *a, **kw):
        result = step(self, st, lay, *a, **kw)
        state_bytes = sum(t.numel() * t.element_size() for t in st.values())
        rank = int(st["nq"].max()) if "nq" in st else 0
        capacity = st["q"].shape[-1] if "q" in st else 0
        points.append((lay.n_sys, rank, capacity, state_bytes))
        return result

    with patch.object(cls, "step", trace):
        checked = Relaxation(model, optimizer=cls(), cell=cell()).run(
            [a.copy() for a in structures], fmax=0.01, steps=args.steps)
    assert all(r.converged for r in checked)
    print("storage (systems, max rank, capacity, bytes)", points, flush=True)
