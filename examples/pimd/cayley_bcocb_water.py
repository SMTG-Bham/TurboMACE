"""Larger timesteps for a water molecule: the default step (OBABO with the exact free ring step) and BCOCB with the
Cayley step, also with hydrogens that move with four times their mass, against BCOCB and Cayley at 0.25 fs; and RPMD
correlation functions with the Cayley step against the exact step.

    python examples/pimd/cayley_bcocb_water.py                      # about 12 min on an A100 (fp64)
    python examples/pimd/cayley_bcocb_water.py --synthetic --walkers 4 --ps 0.2
"""

import time

import numpy as np
from ase.build import molecule

from _common import load_model, parser
from turbomace.pimd import PILE, pimd, replica_mean, rpmd

p = parser(__doc__.splitlines()[0], steps=0)
p.add_argument("--walkers", type=int, default=32)
p.add_argument("--ps", type=float, default=2.0, help="length of each sampling run (ps)")
args = p.parse_args()
model = load_model(args)
T, P = 300.0, 32
water = molecule("H2O")


def sample(dt, **options):
    steps = int(round(args.ps * 1000 / dt))
    every = max(1, int(round(2.0 / dt)))
    t0 = time.time()
    res = pimd([water] * args.walkers, model, beads=P, temperature=T, timestep=dt, steps=steps,
               thermostat=PILE(tau=50.0), init="classical", seed=4, log_interval=every, **options)
    return {f: replica_mean(res, f, discard=250.0) for f in ("kinetic_cv", "potential")}, time.time() - t0


long_steps = dict(splitting="bcocb", free_ring="cayley")
ref, _ = sample(0.25, **long_steps)
print(f"reference bcocb/cayley 0.25 fs: K_cv {ref['kinetic_cv'][0]:.4f} +- {ref['kinetic_cv'][1]:.4f} eV, "
      f"V {ref['potential'][0]:.4f} +- {ref['potential'][1]:.4f} eV", flush=True)
for label, options, timesteps in (
        ("default", {}, (0.25, 0.5, 1.0)), ("bcocb/cayley", long_steps, (0.5, 0.75, 1.0, 1.25)),
        ("bcocb/cayley, H at 4 x the mass", dict(long_steps, sampling_masses={"H": 4.032}), (1.0, 1.5, 2.0))):
    for dt in timesteps:
        r, wall = sample(dt, **options)
        z = [(r[f][0] - ref[f][0]) / np.hypot(r[f][1], ref[f][1]) for f in ("kinetic_cv", "potential")]
        print(f"{label} {dt} fs: K_cv {r['kinetic_cv'][0]:.4f} +- {r['kinetic_cv'][1]:.4f} "
              f"({100 * (r['kinetic_cv'][0] / ref['kinetic_cv'][0] - 1):+.1f}%, z {z[0]:+.1f}), "
              f"V {r['potential'][0]:.4f} +- {r['potential'][1]:.4f} (z {z[1]:+.1f}); {wall:.0f} s", flush=True)

# RPMD: the Cayley step against the exact step at the exact step's stable timesteps
for dt in (0.25, 0.5):
    c = {}
    for free_ring in ("exact", "cayley"):
        c[free_ring] = rpmd(water, model, beads=P, temperature=T, trajectories=args.walkers,
                            steps=int(round(500 / dt)) // 2 * 2, timestep=dt, method="rpmd", sample_interval=2,
                            equilibration=int(round(500 / dt)), free_ring=free_ring, init="classical", seed=6)
    e, k = c["exact"], c["cayley"]
    zv = np.abs(k.velocity - e.velocity) / np.hypot(k.velocity_error, e.velocity_error)
    zx = np.abs(k.position - e.position) / np.hypot(k.position_error, e.position_error)
    print(f"RPMD {dt} fs, Cayley vs exact over {len(e.times)} lags to {e.times[-1]:.0f} fs: max |z| velocity "
          f"{zv.max():.1f} (median {np.median(zv):.2f}), position {zx.max():.1f} (median {np.median(zx):.2f})")
