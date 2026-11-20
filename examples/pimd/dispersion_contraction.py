"""Ring-polymer contraction of the D3 dispersion on liquid water (#137): speed and K_cv / potential against the
uncontracted run.

32 waters (``_common.water_box``), MACE-OFF23 small fp32, P = 32, 4 walkers, PILE at 300 K, 0.25 fs, the first 0.25 ps
discarded. ``Dispersion(skin=2.0)`` (see the guide). Runs: MACE alone, MACE + D3 on every bead, and MACE on every bead
with the D3 difference on P' = 4 and P' = 1 contracted beads (``pimd(..., contraction=Contraction(full, beads=P'))``).

    python examples/pimd/dispersion_contraction.py --model model.tmace --steps 4000
"""
import time
import numpy as np
import torch
from _common import load_model, parser, water_box
import turbomace as tm
from turbomace.pimd import PILE, pimd
from turbomace.pimd.forces import Contraction

args_parser = parser(__doc__, steps=4000)
args_parser.set_defaults(precision="fp32")
args = args_parser.parse_args()
if args.steps <= 0:
    args_parser.error("--steps must be positive")
mace = load_model(args)
full = tm.load(mace.program, device=mace.device, precision=mace.precision,
               dispersion=tm.Dispersion(model="d3", method="pbe", skin=2.0))
box = water_box(mace, 32, 300.0)
W, P = 4, 32
steps = args.steps
discard = 0.25 * steps * 0.25  # first quarter, in fs
kw = dict(beads=P, temperature=300.0, timestep=0.25, steps=steps, thermostat=PILE(tau=100.0), init="classical",
          log_interval=4, seed=7)
for label, model, contr in (("no dispersion", mace, None), ("D3 uncontracted", full, None),
                            ("D3 contracted P'=4", mace, Contraction(full, beads=4)),
                            ("D3 contracted P'=1", mace, Contraction(full, beads=1))):
    pimd([box] * W, model, **dict(kw, steps=40), contraction=contr)  # warm-up
    if mace.is_cuda:
        torch.cuda.synchronize(mace.device)
    t0 = time.perf_counter()
    res = pimd([box] * W, model, contraction=contr, **kw)
    if mace.is_cuda:
        torch.cuda.synchronize(mace.device)
    wall = time.perf_counter() - t0
    out = {}
    for name in ("kinetic_cv", "potential"):
        st = [r.mean(name, discard) for r in res]
        out[name] = (np.mean([s[0] for s in st]) / 32 * 1000, np.sqrt(np.sum([s[1] ** 2 for s in st])) / W / 32 * 1000)
    print(f"{label}: {1e3 * wall / steps:.2f} ms/step; K_cv {out['kinetic_cv'][0]:.1f} +- {out['kinetic_cv'][1]:.1f}, "
          f"potential {out['potential'][0]:.1f} +- {out['potential'][1]:.1f} meV/molecule; failed {sum(r.failed for r in res)}",
          flush=True)
