"""Liquid-water qualification of turbomace.pimd (#146): kinetic energies, radial distribution functions, the D2O
isotope effect, and convergence in P and timestep, with throughput.

A box of water at 1 g/cm^3 and 300 K (built and relaxed with the same model) is run classically (P = 1) and as ring
polymers (P = 32 and 64, 0.25 fs; P = 32 at 0.5 fs; D2O at P = 32). Per run, ``--walkers`` independent walkers of
``--ps`` ps each; the first ps is equilibration. Reported:

* the centroid-virial kinetic energy per H (or D) and per O atom (meV), with correlation-aware standard errors;
* the O-O, O-H and H-H radial distribution functions, from the beads (each imaginary-time slice with itself, the
  quantum RDF), their first-peak positions and heights;
* wall time and bead-steps per second.

Results go to ``--out`` (JSON, with the RDFs) and to the screen.

    python examples/pimd/liquid_water.py --out build/liquid_water.json        # about 30 min on an A100 (fp64)
    python examples/pimd/liquid_water.py --synthetic --molecules 8 --ps 0.2 --walkers 2 --runs classical P32
"""

import json
import time

import numpy as np

from _common import load_model, parser, water_box
from turbomace.pimd import PILE, mean_and_error, pimd

RUNS = {  # name: (beads, timestep fs, masses)
    "classical": (1, 0.25, None),
    "P32": (32, 0.25, None),
    "P64": (64, 0.25, None),
    "P32_dt0.5": (32, 0.5, None),
    "D2O_P32": (32, 0.25, {"H": 2.01410178}),
}
p = parser(__doc__.splitlines()[0], steps=0)
p.add_argument("--molecules", type=int, default=32)
p.add_argument("--walkers", type=int, default=8)
p.add_argument("--ps", type=float, default=5.0, help="length of each walker's run (ps)")
p.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
p.add_argument("--out", default=None, help="JSON file for the results")
args = p.parse_args()
model = load_model(args)
T = 300.0
box = water_box(model, args.molecules, T)
L = box.cell.lengths()[0]
O, H = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
edges = np.linspace(0.0, L / 2, 201)
r_mid = 0.5 * (edges[1:] + edges[:-1])
shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)


def rdf(frames, a, b):
    """g(r) between the atom sets ``a`` and ``b`` over frames ``[F, (P,) n, 3]`` (minimum image in the cubic box;
    with beads, slice j of each atom with slice j of the others). Intramolecular O-H pairs are left out."""
    x = frames.reshape(-1, frames.shape[-2], 3)  # [F * P, n, 3]
    d = x[:, a, None, :] - x[:, None, b, :]
    d -= L * np.round(d / L)
    r = np.linalg.norm(d, axis=-1)
    same = (a[:, None] // 3) == (b[None, :] // 3)  # the same molecule (atoms are O, H, H per molecule)
    r = r[:, ~same]
    counts = np.histogram(r, edges)[0] / len(x)
    density = len(b) / L ** 3
    return counts / (len(a) * density * shell) * (len(a) * len(b) / (~same).sum())


def first_peak(g, lo, hi):
    m = (r_mid >= lo) & (r_mid <= hi)
    j = np.argmax(g[m])
    return float(r_mid[m][j]), float(g[m][j])


out = {"model": args.model if not args.synthetic else "synthetic", "precision": args.precision, "T": T,
       "molecules": args.molecules, "box_A": float(L), "walkers": args.walkers, "ps": args.ps, "r": r_mid.tolist(),
       "runs": {}}
for name in args.runs:
    beads, dt, masses = RUNS[name]
    steps = int(round(args.ps * 1000 / dt))
    every = max(1, int(round(20.0 / dt)))  # a frame every 20 fs
    t0 = time.time()
    res = pimd([box] * args.walkers, model, beads=beads, temperature=T, timestep=dt, steps=steps,
               thermostat=PILE(tau=100.0), masses=masses, init="classical", trajectory_interval=every,
               beads_in_trajectory=True, log_interval=every, seed=11)
    wall = time.time() - t0
    keep = res[0].trajectory_steps * dt >= 1000.0
    kin = {}
    for el, idx in (("H", H), ("O", O)):
        stats = [mean_and_error(r.kinetic_cv_atoms[keep][:, idx].mean(1)) for r in res]
        m = float(np.mean([s[0] for s in stats])) * 1000
        e = float(np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)) * 1000
        kin[el] = (m, e)
    frames = np.concatenate([r.trajectory[keep] for r in res])
    if beads == 1:
        frames = frames[:, None]
    g = {"OO": rdf(frames, O, O), "OH": rdf(frames, O, H), "HH": rdf(frames, H, H)}
    peaks = {"OO": first_peak(g["OO"], 2.4, 3.2), "OH": first_peak(g["OH"], 1.5, 2.3),
             "HH": first_peak(g["HH"], 1.9, 2.8)}
    rate = args.walkers * beads * steps / wall
    out["runs"][name] = {"beads": beads, "timestep_fs": dt, "masses": masses, "steps": steps, "wall_s": wall,
                         "bead_steps_per_s": rate, "kinetic_meV": kin, "rdf": {k: v.tolist() for k, v in g.items()},
                         "first_peak": peaks}
    print(f"{name}: K_cv H {kin['H'][0]:.1f} +- {kin['H'][1]:.1f} meV, O {kin['O'][0]:.1f} +- {kin['O'][1]:.1f} meV; "
          f"first peaks (r A, g) O-O {peaks['OO'][0]:.2f} {peaks['OO'][1]:.2f}, O-H {peaks['OH'][0]:.2f} "
          f"{peaks['OH'][1]:.2f}, H-H {peaks['HH'][0]:.2f} {peaks['HH'][1]:.2f}; {wall:.0f} s, {rate:.0f} bead-steps/s",
          flush=True)
if args.out:
    with open(args.out, "w") as f:
        json.dump(out, f)
