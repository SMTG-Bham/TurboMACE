"""The peak of GPU memory of ordinary calculations, so that a change that needs more of it does not go unnoticed."""

import os

import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

# A model of random weights with the sizes of medium MACE-MP-0, and cells of 5 n^3 atoms as dense as SrTiO3
SCRIPT = r'''
import sys
import numpy as np
import torch
from ase import Atoms
from support.helpers import make_model
from turbomace import load, set_cuda_allocator
from turbomace.export.mace_export import export_model

kind, precision, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
unit = Atoms("COHHH", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]], cell=np.eye(3) * 3.905, pbc=True)
cell = unit * (n, n, n)
cell.rattle(0.03, seed=1)
program = export_model(make_model(num_bessel=10, radial_MLP=(64, 64, 64), hidden="128x0e+128x1o", r_max=6.0, avg_num_neighbors=60.0))
set_cuda_allocator("torch")  # its statistics count the engine's memory and no other process
model = load(program, device="cuda", precision=precision, elements=[1, 6, 8])
before = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
if kind == "call":
    for _ in range(2):
        model.compute(cell, forces=True, stress=True)
elif kind == "batch":
    model.compute([cell] * 64, forces=True, stress=True)
elif kind == "md":
    from turbomace.md import MD, NVE
    MD(model, ensemble=NVE(), timestep=1e-3, seed=1).run([cell], temperature=300, steps=10)
else:
    from turbomace.relax import LBFGS, Relaxation
    Relaxation(model, optimizer=LBFGS()).run([cell], fmax=1e-9, steps=4)
print("PEAK", before, torch.cuda.max_memory_allocated())
'''


def peak(kind, precision, n):
    """Bytes held by the loaded model, and by the whole calculation at its peak."""
    done = run_python(SCRIPT, kind, precision, n, cwd=ROOT, env=python_env(), timeout=600)
    return tuple(map(int, done.stdout.split("PEAK", 1)[1].split()))


# KB per atom at the peak, of the calculation alone: measured on a B200 and an A100, plus a tenth of the larger one
LIMITS = {
    ("call", "fp32", 20): 0,
    ("call", "fp64", 20): 0,
    ("call", "fp32", 40): 0,
    ("batch", "fp32", 4): 0,
    ("md", "fp32", 20): 0,
    ("relax", "fp32", 30): 0,
}


@pytest.mark.parametrize("kind, precision, n", LIMITS)
def test_peak_of_gpu_memory(kind, precision, n, monkeypatch):
    skip_unless_cuda()
    for name in [k for k in os.environ if k.startswith("TM_")]:
        monkeypatch.delenv(name)
    model, top = peak(kind, precision, n)
    per_atom = (top - model) / (5 * n**3 * (64 if kind == "batch" else 1)) / 1e3
    assert per_atom < LIMITS[kind, precision, n], f"{per_atom:.1f} KB per atom beside {model / 2**20:.0f} MiB of the model"
