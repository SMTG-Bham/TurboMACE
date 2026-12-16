"""Validate the compiled mean across the released MACE-MH-1 checkpoint's trained task heads."""
import sys

import numpy as np
import torch
from ase.build import bulk
from turbomace import load
from turbomace.committee import Committee
from turbomace.export.mace_export import export_model
from turbomace.md import MD, NVE

checkpoint = torch.load(sys.argv[1], weights_only=False, map_location="cpu")
print("trained heads", checkpoint.heads, flush=True)
programs = [export_model(checkpoint, head=head) for head in checkpoint.heads]
committee = Committee([load(p, precision="fp64") for p in programs])
mean = committee.mean_model()
for element, lattice in (("Si", 5.43), ("Cu", 3.61)):
    atoms = bulk(element, "diamond" if element == "Si" else "fcc", a=lattice, cubic=True)
    atoms.rattle(0.045, seed=791)
    ref = committee.compute(atoms, node_energy=True)
    approx = mean.compute(atoms, node_energy=True)
    for key in ("energy", "forces", "node_energy", "stress"):
        error = np.max(np.abs(approx[key] - ref[key]))
        print(element, key, error)
        np.testing.assert_allclose(approx[key], ref[key], atol=1e-9, rtol=0)
    runs = [MD(m, ensemble=NVE(), seed=791, timestep=0.25, log_interval=1, trajectory_interval=1)
            .run([atoms.copy()], temperature=150, steps=32)[0] for m in (committee, mean)]
    assert all(r.steps == 32 and not r.failed for r in runs)
    np.testing.assert_allclose(runs[0].trajectory, runs[1].trajectory, atol=1e-9, rtol=0)
    print(element, "32-step max trajectory difference", np.max(abs(runs[0].trajectory-runs[1].trajectory)))
