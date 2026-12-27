"""Eco against Trotter path integrals for liquid water: bead sweeps of the energies, the bead spread and the
radial distribution functions against a converged Trotter reference, with wall times.

A box of water at 1 g/cm^3 (built and relaxed with the same model) is run with Trotter and Eco springs
(``path_integral="eco"``, ``omega_max = --omega-max`` cm^-1) at each ``--beads``, and with Trotter at
``--reference`` beads. Per run, ``--walkers`` independent walkers of ``--ps`` ps each at ``--timestep`` fs; the first
ps (half of a shorter run) is equilibration. Reported per run, with standard errors over the walkers (the larger of
the walkers' own errors and their scatter):

* the potential energy and the centroid-virial kinetic energy per molecule (meV), and their differences from the
  reference;
* the mean radius of gyration of H and O (A);
* the O-H and H-H radial distribution functions from the beads, and their largest deviation from the reference
  relative to its peak (the paper's Fig. 7 measure);
* the Eco fit (rms error, iterations, stop), setup through the first evaluated frame, propagation time per
  step, end-to-end effective frames/s and SEM squared times seconds for each energy;
* the process RSS high-water mark (includes earlier cases), and on CUDA the Torch allocator peak and engine
  memory report. Reference and sweep use independent random streams for the uncertainty of the difference.

With ``--out``, the JSON is updated after each completed case. Repeat the command to resume, optionally adding
bead counts. Add ``--checkpoint-interval N`` to recover an interrupted trajectory at its last checkpoint.
Two counts, such as ``--reference 64 128``, also report the difference between the reference runs. Supply a
prepared periodic water or ice structure with ``--structure`` to skip the random liquid preparation.
Use ``--assess saved.json --energy-tolerance 1`` to compare measured costs at a specified
energy accuracy (meV per molecule), including the TI-reweighted estimates; add ``--walker-sem`` to take the standard
errors from the scatter of the walker means (saved per run as ``<energy>_walker_means`` and ``<energy>_walker_sem``).
The walkers share one generated box and fixed seeds by default. ``--independent-boxes`` prepares a box per walker,
``--seed-base`` changes every case's seed and ``--discard-ps`` the equilibration discarded from each walker.

    python examples/pimd/eco_water.py --beads 6 --reference 64 --timestep 0.1 --piglet-xml fit.xml
    python examples/pimd/eco_water.py --beads 6 8 --reference 64 --timestep 0.1 --piglet-xml 6t.xml 6k.xml 8k.xml
    python examples/pimd/eco_water.py --suzuki-chin --out build/water_sc.json  # include Suzuki-Chin and TI
    python examples/pimd/eco_water.py --out build/eco_water.json           # hours on an A100 (fp64)
    python examples/pimd/eco_water.py --synthetic --molecules 4 --ps 0.05 --walkers 1 --beads 4 --reference 8
"""

import hashlib
from dataclasses import replace
import json
import platform
from pathlib import Path
import time

import numpy as np
import torch
from ase import Atoms
from ase.io import read
from filelock import FileLock

from _common import load_model, parser, prepared_water, water_box, water_rdf, water_rdf_radius
from turbomace.pimd import PIGLET, PILE, mean_and_error, pimd, pooled_mean
from turbomace.pimd.config import model_identity
from turbomace.pimd.estimators import takahashi_imada
from turbomace.pimd.noise import stage_seed
from turbomace.pimd.statistics import effective_sample_fraction


def assess_energies(report, tolerance, walker_sem=False):
    """Compare energy differences including two combined standard errors with an absolute tolerance.

    With ``walker_sem``, the standard errors of the sampled runs are the scatter of the walker means
    (``<name>_walker_sem``) even where the walkers' own errors are larger; TI-reweighted rows keep the larger one."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("energy tolerance must be finite and positive in meV per molecule")
    reference = report["reference"]

    def assess(run, ti=False):
        differences = {}
        bounds = []
        for name in ("potential", "kinetic_cv"):
            estimate, error = run[name + ("_ti" if ti else "")]
            target, target_error = reference[name]
            if walker_sem:
                target_error = reference[name + "_walker_sem"]
                if not ti:
                    error = run[name + "_walker_sem"]
            delta = estimate - target
            sem = (np.hypot(error, target_error) if error is not None and target_error is not None
                   and error >= 0 and target_error >= 0 else np.nan)
            known = np.isfinite([delta, sem]).all()
            differences[name] = dict(mean=float(delta) if np.isfinite(delta) else None,
                                     sem=float(sem) if np.isfinite(sem) else None)
            bounds.append(abs(delta) + 2 * sem if known else np.inf)
        wall = run["wall_s"]
        if wall is not None and (not np.isfinite(wall) or wall <= 0 or run.get("resumed_trajectory")):
            wall = None
        row = dict(scheme="trotter-ti" if ti else run["scheme"], beads=run["beads"], wall_s=wall,
                   difference_meV_per_molecule=differences, within_tolerance=bool(max(bounds) <= tolerance))
        if "fit" in run and not ti:
            row["fit"] = Path(run["fit"]["source"]).name
        return row

    candidates = []
    for run in report["runs"]:
        candidates.append(assess(run))
        if "potential_ti" in run:
            candidates.append(assess(run, ti=True))
    check = assess(report["reference_check"]) if "reference_check" in report else None
    eligible = [row for row in candidates if row["within_tolerance"] and row["wall_s"] is not None]
    fastest = None
    if eligible and check is not None and check["within_tolerance"]:
        best = min(eligible, key=lambda row: row["wall_s"])
        fastest = {k: best[k] for k in ("scheme", "beads", "wall_s", "fit") if k in best}
    return dict(tolerance_meV_per_molecule=tolerance,
                sem="walker scatter" if walker_sem else "larger of within walkers and scatter",
                reference_beads=reference["beads"], reference_check=check, candidates=candidates,
                fastest_measured=fastest)


def timing_identity(model):
    """Keep per-case provenance when a sweep resumes or acquires more bead counts."""
    from turbomace import _core

    build = json.loads(_core.build_info_json)
    device = torch.cuda.get_device_properties(model.device) if model.is_cuda else None
    return dict(build={k: build.get(k) for k in ("version", "commit", "dirty", "cuda_toolkit", "compiler")},
                device_uuid=str(getattr(device, "uuid", "") or ""), torch=str(torch.__version__),
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    p = parser(__doc__.splitlines()[0], steps=0)
    p.add_argument("--structure", type=Path, help="prepared periodic water or ice (any ASE-readable format)")
    p.add_argument("--molecules", type=int, default=32)
    p.add_argument("--equil-steps", type=int, default=4000, help="classical water preparation at 0.5 fs/step")
    p.add_argument("--walkers", type=int, default=8)
    p.add_argument("--ps", type=float, default=5.0, help="length of each walker's run (ps)")
    p.add_argument("--timestep", type=float, default=0.25, help="fs")
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--beads", type=int, nargs="+", default=[8, 16, 32, 64], help="bead counts of the sweep")
    p.add_argument("--reference", type=int, nargs="+", default=[128], help="one or two independent Trotter reference counts")
    p.add_argument("--checkpoint-interval", type=int, default=0, help="save active trajectories every N steps (requires --out)")
    p.add_argument("--omega-max", type=float, default=4000.0, help="Eco's cutoff wavenumber (cm^-1)")
    p.add_argument("--suzuki-chin", action="store_true", help="also sample Suzuki-Chin and report TI-reweighted Trotter energies")
    p.add_argument("--piglet-xml", type=Path, nargs="+", default=[],
                   help="also run these GLE4MD PIGLET fits, each at its matching bead count in --beads")
    p.add_argument("--fd-epsilon", type=float, default=0.001, help="Suzuki-Chin finite displacement in Angstrom")
    p.add_argument("--out", type=Path, help="save completed cases to this JSON, resuming if it already exists")
    p.add_argument("--assess", type=Path, help="read a saved sweep and compare both energies against its reference")
    p.add_argument("--energy-tolerance", type=float, help="maximum energy difference including two standard errors (meV/molecule)")
    p.add_argument("--walker-sem", action="store_true",
                   help="with --assess: standard errors from the scatter of the walker means")
    p.add_argument("--seed-base", type=int, default=11, help="base of the per-case PIMD seeds (11 = the archived runs)")
    p.add_argument("--independent-boxes", action="store_true",
                   help="start each walker from its own generated box (box seed 100 * seed base + walker)")
    p.add_argument("--discard-ps", type=float,
                   help="equilibration discarded from each walker (ps; default 1 ps, or half of a shorter run)")
    args = p.parse_args()
    if args.assess is not None or args.energy_tolerance is not None:
        if args.assess is None or args.energy_tolerance is None:
            p.error("--assess and --energy-tolerance must be supplied together")
        try:
            assessment = assess_energies(json.loads(args.assess.read_text()), args.energy_tolerance,
                                         walker_sem=args.walker_sem)
        except (KeyError, ValueError, OSError) as error:
            p.error(f"cannot assess water sweep: {error}")
        print(json.dumps(assessment, indent=2, allow_nan=False))
        return
    if args.suzuki_chin and any(n % 2 for n in args.beads):
        p.error("Suzuki-Chin sampling needs even bead counts")
    if args.molecules < 2 or args.walkers < 1 or args.equil_steps < 0 or args.ps <= 0 or args.timestep <= 0:
        p.error("need at least two molecules, one walker, nonnegative equilibration, and positive time")
    if (len(args.reference) not in (1, 2) or len(set(args.reference)) != len(args.reference)
            or min(args.reference + args.beads) < 1):
        p.error("use positive bead counts and one or two distinct reference counts")
    if args.checkpoint_interval < 0 or (args.checkpoint_interval and not args.out):
        p.error("--checkpoint-interval must be nonnegative and requires --out")
    if args.walker_sem:
        p.error("--walker-sem applies to --assess")
    if args.independent_boxes and args.structure:
        p.error("--independent-boxes generates the boxes; it cannot be combined with --structure")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.out) + ".lock", timeout=0):
            sweep(args, p)
    else:
        sweep(args, p)


def sweep(args, p):
    T, dt = args.temperature, args.timestep
    fits = {}  # sha256 -> (PIGLET, record); several fits share the reference and the Trotter/Eco runs
    for xml in args.piglet_xml:
        from io import BytesIO
        from xml.etree.ElementTree import ParseError

        try:
            fit_xml = xml.read_bytes()
            piglet = PIGLET.from_xml(BytesIO(fit_xml), temperature=T)
        except (OSError, ValueError, ParseError) as error:
            p.error(f"invalid PIGLET XML {xml}: {error}")
        P = len(piglet.A)
        if P < 2 or P not in args.beads:
            p.error(f"the PIGLET fit {xml} has {P} modes; include its multi-bead count in --beads")
        # Published multi-bead PIGLET fits use a thermal centroid. This verifies a
        # standalone thermostat XML, even when it contains no ensemble temperature.
        centroid_T = piglet.C[0, 0, 0] / P
        if not np.isclose(centroid_T, T, rtol=1e-6, atol=0):
            p.error(f"the fit {xml}'s centroid covariance gives {centroid_T:g} K, requested {T:g} K")
        sha = hashlib.sha256(fit_xml).hexdigest()
        fits.setdefault(sha, (piglet, dict(source=str(xml), sha256=sha, beads=P, temperature_K=piglet.temperature,
                                           auxiliaries=piglet.A.shape[-1] - 1)))
    model = load_model(args)
    steps = args.steps or int(round(args.ps * 1000 / dt))
    if steps < 4:
        p.error("the production run must include at least four steps")
    every = max(1, min(int(round(20.0 / dt)), steps // 4))  # a frame every 20 fs (four in a short run)
    discard = min(1000.0, 0.5 * steps * dt)  # fs
    if args.discard_ps is not None:
        discard = 1000.0 * args.discard_ps
        if not 0 <= discard < steps * dt:
            p.error("--discard-ps must be nonnegative and shorter than the run")

    grid = np.arange(0, steps + 1, every)
    keep = grid * dt >= discard
    samples = int(keep.sum())
    if samples < 2:
        p.error("need at least two regular samples after the discard for an uncertainty")

    settings = dict(model=model_identity(model), temperature=T, steps=steps, timestep=dt,
                    hardware=torch.cuda.get_device_name(model.device) if model.is_cuda else platform.machine(),
                    reference=sorted(args.reference), walkers=args.walkers, suzuki_chin=args.suzuki_chin,
                    fd_epsilon=args.fd_epsilon, omega_max=args.omega_max,
                    structure_sha256=hashlib.sha256(args.structure.read_bytes()).hexdigest() if args.structure else None,
                    generated_molecules=None if args.structure else args.molecules,
                    equil_steps=0 if args.structure else args.equil_steps, checkpoint_interval=args.checkpoint_interval)
    # Recorded only when set, so sweeps saved before these options existed still resume.
    if steps % every:  # do not append to old results that averaged the extra final log entry
        settings["uniform_interval"] = every
    if args.seed_base != 11:
        settings["seed_base"] = args.seed_base
    if args.independent_boxes:
        settings["independent_boxes"] = True
    if args.discard_ps is not None:
        settings["discard_fs"] = discard
    previous = json.loads(args.out.read_text()) if args.out and args.out.exists() else None
    # Each PIGLET run records its own fit, so the fits are not settings of the sweep: sweeps saved with one fit
    # (``piglet_sha256``) resume, and a resumed sweep can add fits.
    if previous is not None and {k: v for k, v in previous.get("settings", {}).items()
                                 if k != "piglet_sha256"} != settings:
        old = previous.get("settings", {})
        changed = ", ".join(key for key in settings if settings[key] != old.get(key))
        p.error(f"saved sweep has different settings ({changed}) or an older format; use a new --out")
    if args.independent_boxes:
        if previous is not None:
            starts = [Atoms(**record) for record in previous["generated_boxes"]]
        else:
            starts = [water_box(model, args.molecules, T, seed=100 * args.seed_base + i, equilibration=args.equil_steps)
                      for i in range(args.walkers)]
        box = starts[0]
    elif args.structure:
        box = prepared_water(read(args.structure))
    elif previous is not None:
        box = Atoms(**previous["generated_box"])
    else:
        box = water_box(model, args.molecules, T, equilibration=args.equil_steps)
    if not args.independent_boxes:
        starts = [box] * args.walkers
    if len(starts) != args.walkers:
        p.error("the saved sweep has a different number of generated boxes")
    for start in {id(start): start for start in starts}.values():
        start.set_momenta(None)
    O, H = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
    edges = np.linspace(0.0, water_rdf_radius(box.cell), 201)
    nmol = len(O)

    identity = timing_identity(model)

    def run(beads, scheme, role, fit=None):
        case_id = ("reference", "trotter", "eco", "suzuki-chin", "piglet").index(role)
        # Fits at one bead count share a seed (common random numbers for fit-against-fit differences).
        seed = stage_seed(args.seed_base, 8 * beads + case_id)
        checkpoint = None
        if args.checkpoint_interval:
            name = f"{role}-{beads}" if fit is None else f"{role}-{beads}-{fit[1]['sha256'][:12]}"
            checkpoint = args.out.with_name(args.out.name + ".checkpoints") / name
        resumed = checkpoint is not None and (checkpoint / "latest").is_file()
        extra = {"path_integral": "trotter" if scheme == "piglet" else scheme}
        thermostat = fit[0] if scheme == "piglet" else PILE(tau=100.0)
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
        res = pimd(starts, model, beads=beads, temperature=T, timestep=dt, steps=steps,
                   thermostat=thermostat, init="classical", trajectory_interval=every, beads_in_trajectory=True,
                   log_interval=every, callback=started, seed=seed, checkpoint_dir=checkpoint,
                   checkpoint_interval=args.checkpoint_interval, **extra)
        if model.is_cuda:
            torch.cuda.synchronize(model.device)
        wall = time.perf_counter() - t0
        if len(res) != len(starts) or any(r.failed or r.steps != steps for r in res):
            raise RuntimeError(f"{scheme} at P={beads} stopped before step {steps}")
        # The driver also logs the final step when it falls between frames.
        # Keep every observable, including TI reweighting, on the trajectory grid.
        if any(not np.array_equal(r.trajectory_steps, grid) or
               not np.array_equal(r.log["step"][:len(grid)], grid) for r in res):
            raise RuntimeError(f"{scheme} at P={beads} returned inconsistent sampling times")
        logs = [r.log[:len(grid)][keep] for r in res]
        setup = None if resumed else setup_end - t0
        out = {"beads": beads, "scheme": scheme, "seed": seed, "wall_s": None if resumed else wall, "setup_s": setup,
               "resumed_trajectory": resumed, "samples": samples, "sample_interval": every, "timing_identity": identity,
               "propagation_s": None if resumed else wall - setup,
               "ms_per_step": None if resumed else 1000 * (wall - setup) / steps,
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
            values = np.stack([1000 * log[name] / nmol for log in logs])
            if not np.isfinite(values).all():
                raise RuntimeError(f"non-finite {name} for {scheme} at P={beads}")
            stats = [mean_and_error(v) for v in values]
            half = samples // 2  # omit the middle frame for equal-length halves
            out[name + "_walker_drift"] = (values[:, -half:].mean(1) - values[:, :half].mean(1)).tolist()
            out[name] = pooled_mean(stats, name)  # meV per molecule
            means = [float(v[0]) for v in stats]
            out[name + "_walker_means"] = means
            out[name + "_walker_sem"] = float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else None
            # Equal-length, equally weighted independent walkers: effective count of the pooled mean.
            inefficiency = np.mean([v[2] for v in stats])
            frames = samples * len(stats) / inefficiency
            out[name + "_effective_frames_per_s"] = None if resumed else frames / wall
            out[name + "_sem_squared_times_seconds"] = None if resumed else out[name][1]**2 * wall
            if args.suzuki_chin and scheme == "trotter":
                estimate = pooled_mean([replace(r, log=log).mean(name, reweight="ti")
                                        for r, log in zip(res, logs, strict=True)], name)
                out[name + "_ti"] = tuple(1000 * x / nmol for x in estimate)
        if args.suzuki_chin and scheme == "trotter":
            out["ti_effective_sample_fraction_by_walker"] = [
                effective_sample_fraction(takahashi_imada(log, "potential", T)[1]) for log in logs]
        for el, idx in (("H", H), ("O", O)):
            out[f"rgyr_{el}"] = pooled_mean([mean_and_error(r.rgyr[keep][:, idx].mean(1)) for r in res],
                                            f"radius of gyration of {el}")
        stride = 2 if scheme == "suzuki-chin" else 1  # SC position operators use even beads
        if scheme == "piglet":
            out["fit"] = fit[1]
        if scheme == "suzuki-chin":
            out["fd_epsilon"] = args.fd_epsilon
        out["rdf"], out["rdf_sem"] = {}, {}
        for label, a, b in (("OH", O, H), ("HH", H, H)):
            g = np.stack([water_rdf(r.trajectory[keep, ::stride], a, b, box.cell.array, edges) for r in res])
            out["rdf"][label] = g.mean(0).tolist()
            out["rdf_sem"][label] = (g.std(0, ddof=1) / np.sqrt(len(g))).tolist() if len(g) > 1 else None
        if scheme == "eco":
            (table,) = res[0].config["frequencies"]
            out["eco"] = {k: table[k] for k in ("x_max", "rms", "rms_trotter", "iterations", "stop")}
        return out

    results = previous
    if results is None:
        results = {"settings": settings, "model": "synthetic" if args.synthetic else args.model,
                   "precision": args.precision, "T": T, "timestep_fs": dt, "molecules": nmol,
                   "walkers": args.walkers, "ps": steps * dt / 1000, "omega_max": args.omega_max,
                   "device": str(model.device), "equilibration_steps": settings["equil_steps"], "discard_fs": discard,
                   "model_sha256": None if args.synthetic else hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
                   "r": (0.5 * (edges[1:] + edges[:-1])).tolist(), "runs": []}
        if not args.structure:
            def record(atoms):
                return dict(numbers=atoms.numbers.tolist(), positions=atoms.positions.tolist(),
                            cell=atoms.cell.tolist(), pbc=True, masses=atoms.get_masses().tolist())

            results["generated_box"] = record(box)
            if args.independent_boxes:
                results["generated_boxes"] = [record(start) for start in starts]

    def save():
        if args.out:
            temporary = args.out.with_suffix(args.out.suffix + ".tmp")
            temporary.write_text(json.dumps(results))
            temporary.replace(args.out)

    def compare(r, ref):
        for name in ("potential", "kinetic_cv"):
            r[f"{name}_minus_reference"] = (r[name][0] - ref[name][0], float(np.hypot(r[name][1], ref[name][1])))
            if r.get(f"{name}_walker_sem") is not None and ref.get(f"{name}_walker_sem") is not None:
                r[f"{name}_minus_reference_walker"] = (
                    r[name][0] - ref[name][0], float(np.hypot(r[f"{name}_walker_sem"], ref[f"{name}_walker_sem"])))
        for k in ("OH", "HH"):
            g, g0 = np.array(r["rdf"][k]), np.array(ref["rdf"][k])
            error = float(np.abs(g - g0).max() / g0.max()) if g0.max() > 0 else None
            r[f"rdf_{k}_error"] = error

    if previous is None:
        save()
    if "reference" not in results:
        results["reference"] = run(max(args.reference), "trotter", "reference")
        save()
    ref = results["reference"]
    if len(args.reference) == 2 and "reference_check" not in results:
        check = run(min(args.reference), "trotter", "reference")
        compare(check, ref)
        results["reference_check"] = check
        save()
    done = {(row["scheme"], row["beads"], row.get("fit", {}).get("sha256")) for row in results["runs"]}
    for beads in dict.fromkeys(args.beads):
        cases = [("trotter", None), ("eco", None)]
        if args.suzuki_chin:
            cases.append(("suzuki-chin", None))
        cases += [("piglet", fit) for fit in fits.values() if beads == len(fit[0].A)]
        for scheme, fit in cases:
            if (scheme, beads, None if fit is None else fit[1]["sha256"]) in done:
                continue
            r = run(beads, scheme, scheme, fit)
            compare(r, ref)
            results["runs"].append(r)
            save()
            errors = (r["rdf_OH_error"], r["rdf_HH_error"])
            rdf_errors = ["n/a" if error is None else f"{error:.3f}" for error in errors]
            label = f", {Path(fit[1]['source']).name}" if fit is not None else ""
            if scheme == "eco":
                label = f", fit rms {r['eco']['rms']:.1e} ({r['eco']['stop']})"
            timing = "resumed" if r["resumed_trajectory"] else f"{r['ms_per_step']:.1f} ms/step"
            print(f"P={beads:4d} {scheme:7s}: V-Vref {r['potential_minus_reference'][0]:+7.2f} +- "
                  f"{r['potential_minus_reference'][1]:.2f}, K-Kref {r['kinetic_cv_minus_reference'][0]:+7.2f} +- "
                  f"{r['kinetic_cv_minus_reference'][1]:.2f} meV/molecule; RDF error O-H {rdf_errors[0]}, "
                  f"H-H {rdf_errors[1]}; {timing}{label}", flush=True)


if __name__ == "__main__":
    main()
