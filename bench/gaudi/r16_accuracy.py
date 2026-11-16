"""Accuracy of 16-bit storage of the conv radial weights (#177, emulated on the CPU, no card needed).

Energy, force and stress error against float64 when R and its gradient dE/dR are rounded once to fp32, fp16 or
bf16 (each alone and both), everything else float64, on the MACE-MP-0 medium fixture (python -m
bench.gaudi_fixtures). Usage: python bench/gaudi/r16_accuracy.py [atoms, default 864]."""
import sys, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from turbomace.program import Program
from turbomace.reference import executor as rx
from turbomace.neighbors import _single_nl
from ase import Atoms
torch.set_num_threads(16)
prog = Program.load("build/gaudi/fixtures/mp0_medium.tmace")
z = np.load("build/gaudi/fixtures/mp0_864.npz")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 864
at = Atoms(numbers=z["numbers"][:n], positions=z["positions"][:n], cell=z["cells"][0], pbc=z["pbcs"][0])
i, j, S = _single_nl(at, float(prog.meta["r_max"]))
Z = list(prog.meta["atomic_numbers"])
sp = np.array([Z.index(x) for x in at.numbers])
mode = {"dt": None}


class Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.to(mode["dt"]).to(x.dtype) if mode.get("fwd", True) else x

    @staticmethod
    def backward(ctx, g):
        return g.to(mode["dt"]).to(g.dtype) if mode.get("bwd", True) else g


orig = rx.ReferenceExecutor.op_radial
rx.ReferenceExecutor.op_radial = lambda self, *a, **k: (Round.apply(orig(self, *a, **k)) if mode["dt"] is not None
                                                        else orig(self, *a, **k))
res = {}
cases = (("fp64", None, 1, 1), ("fp32", torch.float32, 1, 1), ("fp16", torch.float16, 1, 1),
         ("bf16", torch.bfloat16, 1, 1), ("fp16 R only", torch.float16, 1, 0), ("fp16 dE/dR only", torch.float16, 0, 1))
for name, dt, fw, bw in cases:
    mode.update(dt=dt, fwd=bool(fw), bwd=bool(bw))
    res[name] = rx.compute(prog, at.positions, sp, np.stack([i, j]), S, at.cell.array, np.zeros(n, int), 1)
ref = res["fp64"]
print(f"N={n} E={len(i)}")
for name in [c[0] for c in cases[1:]]:
    r = res[name]
    print(f"  {name}: |dE|/atom {abs(r['energy'][0] - ref['energy'][0]) / n:.2e} eV, "
          f"max |dF| {np.abs(r['forces'] - ref['forces']).max():.2e} eV/A, "
          f"max |dstress| {np.abs(r['stress'] - ref['stress']).max():.2e}", flush=True)
