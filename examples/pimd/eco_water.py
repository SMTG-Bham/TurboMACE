"""Eco against Trotter path integrals for liquid water (#373): bead sweeps of the energies, the bead spread and the
radial distribution functions against a converged Trotter reference, with wall times.

A box of water at 1 g/cm^3 (built and relaxed with the same model) is run with Trotter and Eco springs
(``path_integral="eco"``, ``omega_max = --omega-max`` cm^-1) at each ``--beads``, and with Trotter at
``--reference`` beads. Per run, ``--walkers`` independent walkers of ``--ps`` ps each at ``--timestep`` fs; the first
ps (half of a shorter run) is equilibration. Reported per run, with correlation-aware standard errors over the
walkers:

* the potential energy and the centroid-virial kinetic energy per molecule (meV), and their differences from the
  reference;
* the mean radius of gyration of H and O (A);
* the O-H and H-H radial distribution functions from the beads, and their largest deviation from the reference
  relative to its peak (the paper's Fig. 7 measure);
* the Eco fit (rms error, iterations, stop), the wall time and the time per step.

Results go to ``--out`` (JSON) and to the screen. The paper (Zeng and Manolopoulos 2026) reports, for ice at 100 K,
Eco at 48 beads closer than Trotter at 128 and RDFs at graphical accuracy with about half the beads; run
``--temperature 100`` for a quantum-sensitive low-temperature case (it needs a larger ``--reference``).

    python examples/pimd/eco_water.py --suzuki-chin --out build/water_sc.json  # include Suzuki-Chin and TI
    python examples/pimd/eco_water.py --out build/eco_water.json           # hours on an A100 (fp64)
    python examples/pimd/eco_water.py --synthetic --molecules 4 --ps 0.05 --walkers 1 --beads 4 --reference 8
"""

import json
import time

import numpy as np

from _common import load_model, parser, water_box, water_rdf
from turbomace.pimd import PILE, mean_and_error, pimd

p = parser(__doc__.splitlines()[0], steps=0)
p.add_argument("--molecules", type=int, default=32)
p.add_argument("--walkers", type=int, default=8)
p.add_argument("--ps", type=float, default=5.0, help="length of each walker's run (ps)")
p.add_argument("--timestep", type=float, default=0.25, help="fs")
p.add_argument("--temperature", type=float, default=300.0, help="K")
p.add_argument("--beads", type=int, nargs="+", default=[8, 16, 32, 64], help="bead counts of the sweep")
p.add_argument("--reference", type=int, default=128, help="beads of the Trotter reference")
p.add_argument("--omega-max", type=float, default=4000.0, help="Eco's cutoff wavenumber (cm^-1)")
p.add_argument("--suzuki-chin", action="store_true", help="also sample Suzuki-Chin and report TI-reweighted Trotter energies")
p.add_argument("--fd-epsilon", type=float, default=0.001, help="Suzuki-Chin finite displacement in Angstrom")
p.add_argument("--out", default=None, help="JSON file for the results")
args = p.parse_args()
if args.suzuki_chin and any(n % 2 for n in args.beads):
    p.error("Suzuki-Chin sampling needs even bead counts")
model = load_model(args)
T, dt = args.temperature, args.timestep
box = water_box(model, args.molecules, T)
L = box.cell.lengths()[0]
O, H = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
edges = np.linspace(0.0, L / 2, 201)
nmol = len(O)
steps = int(round(args.ps * 1000 / dt))
every = max(1, min(int(round(20.0 / dt)), steps // 4))  # a frame every 20 fs (four in a short run)
discard = min(1000.0, 500.0 * args.ps)  # fs


def walker_mean(res, values):
    stats = [mean_and_error(v) for v in values]
    return float(np.mean([s[0] for s in stats])), float(np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats))


def run(beads, scheme):
    extra = {"path_integral": scheme}
    if scheme == "eco":
        extra["omega_max"] = args.omega_max
    elif scheme == "suzuki-chin":
        extra["fd_epsilon"] = args.fd_epsilon
    t0 = time.time()
    res = pimd([box] * args.walkers, model, beads=beads, temperature=T, timestep=dt, steps=steps,
               thermostat=PILE(tau=100.0), init="classical", trajectory_interval=every, beads_in_trajectory=True,
               log_interval=every, seed=11, **extra)
    wall = time.time() - t0
    if any(r.failed or r.steps != steps for r in res):
        raise RuntimeError(f"{scheme} at P={beads} stopped before step {steps}")
    rows = res[0].log["time"] >= discard
    keep = res[0].trajectory_steps * dt >= discard
    out = {"beads": beads, "scheme": scheme, "wall_s": wall, "ms_per_step": 1000 * wall / steps}
    for name in ("potential", "kinetic_cv"):
        m, e = walker_mean(res, [r.log[name][rows] for r in res])
        out[name] = (1000 * m / nmol, 1000 * e / nmol)  # meV per molecule
        if args.suzuki_chin and scheme == "trotter":
            estimates = [r.mean(name, discard=discard, reweight="ti") for r in res]
            out[name + "_ti"] = (1000 * np.mean([m for m, _, _ in estimates]) / nmol,
                                 1000 * np.linalg.norm([e for _, e, _ in estimates]) / (nmol * len(res)))
    for el, idx in (("H", H), ("O", O)):
        out[f"rgyr_{el}"] = walker_mean(res, [r.rgyr[keep][:, idx].mean(1) for r in res])
    frames = np.concatenate([r.trajectory[keep] for r in res])
    if scheme == "suzuki-chin":
        out["fd_epsilon"] = args.fd_epsilon
        frames = frames[:, ::2]  # position operators use even beads
    out["rdf"] = {"OH": water_rdf(frames, O, H, L, edges).tolist(), "HH": water_rdf(frames, H, H, L, edges).tolist()}
    if scheme == "eco":
        (table,) = res[0].config["frequencies"]
        out["eco"] = {k: table[k] for k in ("x_max", "rms", "rms_trotter", "iterations", "stop")}
    return out


results = {"model": args.model if not args.synthetic else "synthetic", "precision": args.precision, "T": T,
           "timestep_fs": dt, "molecules": nmol, "walkers": args.walkers, "ps": args.ps, "omega_max": args.omega_max,
           "r": (0.5 * (edges[1:] + edges[:-1])).tolist(), "runs": []}
ref = run(args.reference, "trotter")
results["reference"] = ref
for beads in args.beads:
    for scheme in (("trotter", "eco", "suzuki-chin") if args.suzuki_chin else ("trotter", "eco")):
        r = run(beads, scheme)
        for name in ("potential", "kinetic_cv"):
            r[f"{name}_minus_reference"] = (r[name][0] - ref[name][0], float(np.hypot(r[name][1], ref[name][1])))
        for k in ("OH", "HH"):
            g, g0 = np.array(r["rdf"][k]), np.array(ref["rdf"][k])
            r[f"rdf_{k}_error"] = float(np.abs(g - g0).max() / g0.max())
        results["runs"].append(r)
        fit = f", fit rms {r['eco']['rms']:.1e} ({r['eco']['stop']})" if scheme == "eco" else ""
        print(f"P={beads:4d} {scheme:7s}: V-Vref {r['potential_minus_reference'][0]:+7.2f} +- "
              f"{r['potential_minus_reference'][1]:.2f}, K-Kref {r['kinetic_cv_minus_reference'][0]:+7.2f} +- "
              f"{r['kinetic_cv_minus_reference'][1]:.2f} meV/molecule; RDF error O-H {r['rdf_OH_error']:.3f}, "
              f"H-H {r['rdf_HH_error']:.3f}; {r['ms_per_step']:.1f} ms/step{fit}", flush=True)
if args.out:
    with open(args.out, "w") as f:
        json.dump(results, f)
