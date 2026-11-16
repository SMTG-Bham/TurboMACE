"""Ring-polymer contraction of the D3 dispersion on liquid water (#137): speed and K_cv / potential against the
uncontracted run.

32 waters (``_common.water_box``), MACE-OFF23 small fp32, P = 32, 4 walkers, PILE at 300 K, 0.25 fs, the first 0.25 ps
discarded. ``Dispersion(skin=2.0)`` (see the guide). Runs: MACE alone, MACE + D3 on every bead, and MACE on every bead
with the D3 difference on P' = 4 and P' = 1 contracted beads (``pimd(..., contraction=Contraction(full, beads=P'))``).

    python examples/pimd/dispersion_contraction.py [ps per walker, default 1]
"""
import sys, time
import numpy as np
import torch
from _common import water_box
import turbomace as tm
from turbomace.pimd import PILE, pimd
from turbomace.pimd.forces import Contraction

M = "/home/lslocomb/.cache/mace/MACE-OFF23_small.tmace"
mace = tm.load(M, device="cuda", precision="fp32")
full = tm.load(M, device="cuda", precision="fp32", dispersion=tm.Dispersion(model="d3", method="pbe", skin=2.0))
box = water_box(mace, 32, 300.0)
W, P, ps, discard = 4, 32, float(sys.argv[1]) if len(sys.argv) > 1 else 1.0, 250.0
steps = int(ps * 4000)
kw = dict(beads=P, temperature=300.0, timestep=0.25, steps=steps, thermostat=PILE(tau=100.0), init="classical",
          log_interval=4, seed=7)
for label, model, contr in (("no dispersion", mace, None), ("D3 uncontracted", full, None),
                            ("D3 contracted P'=4", mace, Contraction(full, beads=4)),
                            ("D3 contracted P'=1", mace, Contraction(full, beads=1))):
    pimd([box] * W, model, **dict(kw, steps=40), contraction=contr)  # warm-up
    torch.cuda.synchronize(); t0 = time.perf_counter()
    res = pimd([box] * W, model, contraction=contr, **kw)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    out = {}
    for name in ("kinetic_cv", "potential"):
        st = [r.mean(name, discard) for r in res]
        out[name] = (np.mean([s[0] for s in st]) / 32 * 1000, np.sqrt(np.sum([s[1] ** 2 for s in st])) / W / 32 * 1000)
    print(f"{label}: {1e3 * wall / steps:.2f} ms/step; K_cv {out['kinetic_cv'][0]:.1f} +- {out['kinetic_cv'][1]:.1f}, "
          f"potential {out['potential'][0]:.1f} +- {out['potential'][1]:.1f} meV/molecule; failed {sum(r.failed for r in res)}",
          flush=True)
