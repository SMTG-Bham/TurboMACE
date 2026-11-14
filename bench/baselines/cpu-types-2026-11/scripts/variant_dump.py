"""Energy, forces and virial of MACE-OMAT-0 medium on the rattled SrTiO3 cell of cpu_case_bench.py, for comparing builds
and switches (#315). Usage: python variant_dump.py <precision> <atoms> <out.npz>; TM_ISA etc. from the environment."""
import os
import sys

import numpy as np

sys.path.insert(0, "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/supervisor")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from cpu_case_bench import srtio3  # noqa: E402

import turbomace  # noqa: E402
from turbomace import _isa  # noqa: E402
from turbomace.neighbors import build_graph  # noqa: E402

prec, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
model = turbomace.load(os.environ.get("TM_BENCH_MODEL", "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace"),
                       device="cpu", precision=prec)
at = srtio3(n)
g, _, _ = build_graph([at], model.r_max, model.species_of)
r = model.compute_graph(g, forces=True, virial=True)
np.savez(out, energy=np.atleast_1d(r["energy"]), forces=np.asarray(r["forces"]), virial=np.asarray(r["dE_dstrain"]))
print(f"DUMP {out} isa={_isa.name} module={_isa.cpu.__file__} E={float(np.atleast_1d(r['energy'])[0]):.12f}")
