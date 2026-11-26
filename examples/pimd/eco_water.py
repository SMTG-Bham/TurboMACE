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
* the Eco fit (rms error, iterations, stop), setup through the first evaluated frame, propagation time per
  step, end-to-end effective frames/s and SEM squared times seconds for each energy;
* the process RSS high-water mark (includes earlier cases), and on CUDA the Torch allocator peak and engine
  memory report. Reference and sweep use independent random streams for the uncertainty of the difference.

Results go to ``--out`` (JSON) and to the screen. The paper (Zeng and Manolopoulos 2026) reports, for ice at 100 K,
Eco at 48 beads closer than Trotter at 128 and RDFs at graphical accuracy with about half the beads; run
``--temperature 100`` for a quantum-sensitive low-temperature case (it needs a larger ``--reference``).

    python examples/pimd/eco_water.py --beads 6 --reference 64 --timestep 0.1 --piglet-xml fit.xml
    python examples/pimd/eco_water.py --suzuki-chin --out build/water_sc.json  # include Suzuki-Chin and TI
    python examples/pimd/eco_water.py --out build/eco_water.json           # hours on an A100 (fp64)
    python examples/pimd/eco_water.py --synthetic --molecules 4 --ps 0.05 --walkers 1 --beads 4 --reference 8
"""

import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
import torch

from _common import load_model, parser, water_box, water_rdf
from turbomace.pimd import PIGLET, PILE, mean_and_error, pimd

p = parser(__doc__.splitlines()[0], steps=0)
p.add_argument("--molecules", type=int, default=32)
p.add_argument("--equil-steps", type=int, default=4000, help="classical water preparation at 0.5 fs/step")
p.add_argument("--walkers", type=int, default=8)
p.add_argument("--ps", type=float, default=5.0, help="length of each walker's run (ps)")
p.add_argument("--timestep", type=float, default=0.25, help="fs")
p.add_argument("--temperature", type=float, default=300.0, help="K")
p.add_argument("--beads", type=int, nargs="+", default=[8, 16, 32, 64], help="bead counts of the sweep")
p.add_argument("--reference", type=int, default=128, help="beads of the Trotter reference")
p.add_argument("--omega-max", type=float, default=4000.0, help="Eco's cutoff wavenumber (cm^-1)")
p.add_argument("--suzuki-chin", action="store_true", help="also sample Suzuki-Chin and report TI-reweighted Trotter energies")
p.add_argument("--piglet-xml", type=Path, help="also run the GLE4MD PIGLET fit at its matching bead count in --beads")
p.add_argument("--fd-epsilon", type=float, default=0.001, help="Suzuki-Chin finite displacement in Angstrom")
p.add_argument("--out", default=None, help="JSON file for the results")
args = p.parse_args()
if args.suzuki_chin and any(n % 2 for n in args.beads):
    p.error("Suzuki-Chin sampling needs even bead counts")
if args.molecules < 2 or args.walkers < 1 or args.equil_steps < 0 or args.ps <= 0 or args.timestep <= 0:
    p.error("need at least two molecules, one walker, nonnegative equilibration, and positive time")
T, dt = args.temperature, args.timestep
piglet = piglet_record = None
if args.piglet_xml:
    from io import BytesIO
    from xml.etree.ElementTree import ParseError

    try:
        fit_xml = args.piglet_xml.read_bytes()
        piglet = PIGLET.from_xml(BytesIO(fit_xml), temperature=T)
    except (OSError, ValueError, ParseError) as error:
        p.error(f"invalid PIGLET XML: {error}")
    P = len(piglet.A)
    if P < 2 or P not in args.beads:
        p.error(f"the PIGLET fit has {P} modes; include its multi-bead count in --beads")
    # Published multi-bead PIGLET fits use a thermal centroid. This verifies a
    # standalone thermostat XML, even when it contains no ensemble temperature.
    centroid_T = piglet.C[0, 0, 0] / P
    if not np.isclose(centroid_T, T, rtol=1e-6, atol=0):
        p.error(f"the fit's centroid covariance gives {centroid_T:g} K, requested {T:g} K")
    piglet_record = dict(source=str(args.piglet_xml), sha256=hashlib.sha256(fit_xml).hexdigest(),
                         beads=P, temperature_K=piglet.temperature, auxiliaries=piglet.A.shape[-1] - 1)
model = load_model(args)
box = water_box(model, args.molecules, T, equilibration=args.equil_steps)
box.set_momenta(None)
L = box.cell.lengths()[0]
O, H = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
edges = np.linspace(0.0, L / 2, 201)
nmol = len(O)
steps = args.steps or int(round(args.ps * 1000 / dt))
if steps < 4:
    p.error("the production run must include at least four steps")
every = max(1, min(int(round(20.0 / dt)), steps // 4))  # a frame every 20 fs (four in a short run)
discard = min(1000.0, 0.5 * steps * dt)  # fs


def walker_mean(values):
    stats = [mean_and_error(v) for v in values]
    return float(np.mean([s[0] for s in stats])), float(np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats))


def run(beads, scheme, seed):
    extra = {"path_integral": "trotter" if scheme == "piglet" else scheme}
    thermostat = piglet if scheme == "piglet" else PILE(tau=100.0)
    if scheme == "eco":
        extra["omega_max"] = args.omega_max
    elif scheme == "suzuki-chin":
        extra["fd_epsilon"] = args.fd_epsilon
    if model.is_cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    setup_end = None

    def started(frame):
        nonlocal setup_end
        if frame.step == 0:
            setup_end = time.perf_counter()

    t0 = time.perf_counter()
    res = pimd([box] * args.walkers, model, beads=beads, temperature=T, timestep=dt, steps=steps,
               thermostat=thermostat, init="classical", trajectory_interval=every, beads_in_trajectory=True,
               log_interval=every, callback=started, seed=seed, **extra)
    if model.is_cuda:
        torch.cuda.synchronize(model.device)
    wall = time.perf_counter() - t0
    if any(r.failed or r.steps != steps for r in res):
        raise RuntimeError(f"{scheme} at P={beads} stopped before step {steps}")
    rows = res[0].log["time"] >= discard
    keep = res[0].trajectory_steps * dt >= discard
    setup = setup_end - t0
    out = {"beads": beads, "scheme": scheme, "seed": seed, "wall_s": wall, "setup_s": setup,
           "propagation_s": wall - setup, "ms_per_step": 1000 * (wall - setup) / steps,
           "torch_peak_bytes": torch.cuda.max_memory_allocated(model.device) if model.is_cuda else None}
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["process_peak_rss_bytes"] = int(rss if platform.system() == "Darwin" else rss * 1024)
    except ImportError:
        out["process_peak_rss_bytes"] = None
    if model.is_cuda:
        out["engine_memory"] = dict(model.engine.memory_report())
    for name in ("potential", "kinetic_cv"):
        stats = [mean_and_error(1000 * r.log[name][rows] / nmol) for r in res]
        mean = np.mean([v[0] for v in stats])
        sem = np.linalg.norm([v[1] for v in stats]) / len(stats)
        out[name] = (mean, sem)  # meV per molecule
        # Equal-length, equally weighted independent walkers: effective count of the pooled mean.
        inefficiency = np.mean([v[2] for v in stats])
        out[name + "_effective_frames_per_s"] = np.count_nonzero(rows) * len(stats) / (inefficiency * wall)
        out[name + "_sem_squared_times_seconds"] = sem**2 * wall
        if args.suzuki_chin and scheme == "trotter":
            estimates = [r.mean(name, discard=discard, reweight="ti") for r in res]
            out[name + "_ti"] = (1000 * np.mean([m for m, _, _ in estimates]) / nmol,
                                 1000 * np.linalg.norm([e for _, e, _ in estimates]) / (nmol * len(res)))
    for el, idx in (("H", H), ("O", O)):
        out[f"rgyr_{el}"] = walker_mean([r.rgyr[keep][:, idx].mean(1) for r in res])
    stride = 2 if scheme == "suzuki-chin" else 1  # SC position operators use even beads
    if scheme == "piglet":
        out["fit"] = piglet_record
    if scheme == "suzuki-chin":
        out["fd_epsilon"] = args.fd_epsilon
    out["rdf"], out["rdf_sem"] = {}, {}
    for label, a, b in (("OH", O, H), ("HH", H, H)):
        g = np.stack([water_rdf(r.trajectory[keep, ::stride], a, b, L, edges) for r in res])
        out["rdf"][label] = g.mean(0).tolist()
        out["rdf_sem"][label] = (g.std(0, ddof=1) / np.sqrt(len(g))).tolist() if len(g) > 1 else None
    if scheme == "eco":
        (table,) = res[0].config["frequencies"]
        out["eco"] = {k: table[k] for k in ("x_max", "rms", "rms_trotter", "iterations", "stop")}
    return out


results = {"model": args.model if not args.synthetic else "synthetic", "precision": args.precision, "T": T,
           "timestep_fs": dt, "molecules": nmol, "walkers": args.walkers, "ps": steps * dt / 1000, "omega_max": args.omega_max,
           "device": str(model.device), "equilibration_steps": args.equil_steps, "discard_fs": discard,
           "model_sha256": None if args.synthetic else hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
           "r": (0.5 * (edges[1:] + edges[:-1])).tolist(), "runs": []}
ref = run(args.reference, "trotter", seed=11)
results["reference"] = ref
for beads in args.beads:
    schemes = ["trotter", "eco"]
    if args.suzuki_chin:
        schemes.append("suzuki-chin")
    if piglet is not None and beads == len(piglet.A):
        schemes.append("piglet")
    for scheme in schemes:
        r = run(beads, scheme, seed=12 + len(results["runs"]))
        for name in ("potential", "kinetic_cv"):
            r[f"{name}_minus_reference"] = (r[name][0] - ref[name][0], float(np.hypot(r[name][1], ref[name][1])))
        rdf_errors = []
        for k in ("OH", "HH"):
            g, g0 = np.array(r["rdf"][k]), np.array(ref["rdf"][k])
            error = float(np.abs(g - g0).max() / g0.max()) if g0.max() > 0 else None
            r[f"rdf_{k}_error"] = error
            rdf_errors.append("n/a" if error is None else f"{error:.3f}")
        results["runs"].append(r)
        fit = f", fit rms {r['eco']['rms']:.1e} ({r['eco']['stop']})" if scheme == "eco" else ""
        print(f"P={beads:4d} {scheme:7s}: V-Vref {r['potential_minus_reference'][0]:+7.2f} +- "
              f"{r['potential_minus_reference'][1]:.2f}, K-Kref {r['kinetic_cv_minus_reference'][0]:+7.2f} +- "
              f"{r['kinetic_cv_minus_reference'][1]:.2f} meV/molecule; RDF error O-H {rdf_errors[0]}, "
              f"H-H {rdf_errors[1]}; {r['ms_per_step']:.1f} ms/step{fit}", flush=True)
if args.out:
    with open(args.out, "w") as f:
        json.dump(results, f)
