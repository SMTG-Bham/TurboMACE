"""Well-tempered metadynamics of a water molecule's bend in classical MD, eight replicas in one batch (#853).

Each replica has its own PLUMED input, COLVAR and HILLS under ``--run-dir``: a METAD on the H-H distance, which follows
the H-O-H angle. The same replicas run unbiased for comparison. The biased ones should spread over a wider range of
H-H distances. Needs PLUMED (``build_tools/install_plumed.sh``, ``PLUMED_KERNEL``).

    python examples/water_metad_md.py --run-dir /tmp/metad
    python examples/water_metad_md.py --synthetic --steps 400 --run-dir /tmp/metad-check
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from ase.build import molecule

import turbomace
from turbomace.md import MD, NVT, Langevin
from turbomace.pimd import PlumedBias

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--model", default=str(Path.home() / ".cache" / "mace" / "MACE-OFF23_small.tmace"))
p.add_argument("--synthetic", action="store_true", help="a small random MACE model (checks the workflow only)")
p.add_argument("--steps", type=int, default=20000, help="MD steps of 0.5 fs")
p.add_argument("--replicas", type=int, default=8)
p.add_argument("--temperature", type=float, default=300.0)
p.add_argument("--run-dir", default="water-metad")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() and turbomace._core.has_cuda else "cpu"
if args.synthetic:
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    model = turbomace.load(export_model(make_model(seed=1, zs=(1, 6, 8), r_max=4.5, num_interactions=2)),
                           device=device)
else:
    model = turbomace.load(args.model, device=device)

run_dir = Path(args.run_dir).absolute()
inputs = []
for r in range(args.replicas):
    d = run_dir / f"replica{r}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "plumed.dat").write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
hh: DISTANCE ATOMS=2,3 NOPBC
m: METAD ARG=hh SIGMA=0.03 HEIGHT=0.01 PACE=100 BIASFACTOR=10 TEMP={args.temperature} FILE={d}/HILLS
PRINT ARG=hh,m.bias STRIDE=20 FILE={d}/COLVAR
""")
    inputs.append(d / "plumed.dat")

water = molecule("H2O")
waters = [water.copy() for _ in range(args.replicas)]
md = MD(model, ensemble=NVT(Langevin(0.01)), timestep=0.5, seed=3, log_interval=20, trajectory_interval=20)
kw = dict(temperature=args.temperature, steps=args.steps, structure_ids=list(range(args.replicas)))
plain = md.run(waters, **kw)
biased = md.run(waters, bias=PlumedBias(inputs), **kw)


def hh(result):
    return np.linalg.norm(result.trajectory[:, 1] - result.trajectory[:, 2], axis=1)


print(f"{'replica':>7s} {'H-H unbiased (A)':>18s} {'H-H with METAD (A)':>20s} {'hills':>6s} {'final bias (eV)':>16s}")
for r, (a, b) in enumerate(zip(plain, biased)):
    if a.failed or b.failed:
        print(f"{r:7d} failed")
        continue
    hills = sum(1 for line in (run_dir / f"replica{r}" / "HILLS").read_text().splitlines()
                if line and not line.startswith("#"))
    x, y = hh(a), hh(b)
    print(f"{r:7d} {x.min():8.3f} - {x.max():6.3f} {y.min():10.3f} - {y.max():6.3f} {hills:6d} {b.bias:16.4f}")
print(f"the bias column and result.bias are separate from the potential: log fields {biased[0].log.dtype.names}")
print(f"PLUMED files are under {run_dir}")
