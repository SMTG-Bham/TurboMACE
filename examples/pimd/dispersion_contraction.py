"""Compare all-bead and contracted D3 on 32 waters at 300 K with MACE-OFF23 small.

    python -m bench.pimd contraction --model model.tmace --steps 4000 --output water.json

The default is four walkers of 1 ps each, discarding the first quarter. Output includes the potential and
centroid-virial kinetic energy per molecule and intermolecular, bead-resolved O-O, O-H and H-H RDFs for each
walker. Corresponding walkers use the same starting box and noise stream in each run.
A case such as 4/8 evaluates D3 on 4 beads at every 8th step only.
Use --fixed-paths to evaluate paired force and estimator differences on new short base-model paths.
Use --summarize water.json to compute paired differences and speedups from an existing equilibrium report.
To isolate the interval, use --reference 4 --cases 4 4/2 4/4 4/8, keeping the contracted bead count fixed.
To continue a saved equilibrium sweep, repeat its command with --resume and the same --output file.
"""

from hashlib import sha256
import json
import math
import time
from pathlib import Path

import numpy as np

if __package__:
    from ._common import (load_model, parser, restore_generated_water, save_water_report,
                          water_box, water_box_record, water_rdf)
    from ._common import paired_water_comparisons as paired_comparisons
else:
    from _common import (load_model, parser, restore_generated_water, save_water_report,
                         water_box, water_box_record, water_rdf)
    from _common import paired_water_comparisons as paired_comparisons


def contraction_case(text):
    """A value of ``--cases``: ``base``, ``full``, or D3 beads with an optional interval, ``4`` or ``4/8``."""
    if text not in ("base", "full"):
        beads, slash, interval = text.partition("/")
        if not (beads.isdigit() and 1 <= int(beads) <= 32) or slash and not (interval.isdigit() and int(interval)):
            raise ValueError(f"a case is base, full, or 1 to 32 D3 beads with an optional interval (4/8), got {text!r}")
    return text


def screen_path(run, base, full, cases, molecules, max_atoms=None):
    """Compare each contraction with full D3 on the same continuous final bead coordinates."""
    import torch
    from turbomace.pimd.config import array_digest
    from turbomace.pimd.estimators import kinetic_cv_atoms
    from turbomace.pimd.forces import path_forces
    from turbomace.pimd.state import RingPolymerState

    atoms, path = run.atoms, run.beads
    temperature = run.config["temperature"][run.config["structure_ids"].index(run.structure_id)]
    st = RingPolymerState.build([atoms.positions], [atoms.numbers], [atoms.get_masses()], [atoms.cell.array],
                                [atoms.pbc.all()], [run.structure_id], [temperature], len(path),
                                torch.device(base.device) if base.is_cuda else torch.device("cpu"))
    st.q.copy_(torch.as_tensor(path, device=st.device))
    spread = float((st.q - st.centroid()).square().sum(-1).mean().sqrt())
    if not np.isfinite(spread) or spread <= 1e-10:
        raise ValueError("the contraction screen needs a finite, noncollapsed path")
    reference = path_forces(full, st, [atoms], max_atoms=max_atoms)
    energy, force, _ = reference(st, rebuild=True)
    e_ref, f_ref = energy.mean(), force.clone()
    k_ref = kinetic_cv_atoms(st, f_ref).sum()
    del reference, energy, force
    differences = {}
    for p2 in cases:
        adapter = path_forces(base, st, [atoms], (full, p2, 1), max_atoms=max_atoms)
        energy, force, _ = adapter(st, rebuild=True)
        differences[str(p2)] = dict(
            potential_meV_per_molecule=float(energy.mean() - e_ref) * 1000 / molecules,
            kinetic_cv_meV_per_molecule=float(kinetic_cv_atoms(st, force).sum() - k_ref) * 1000 / molecules,
            force_component_rms_eV_per_A=float((force - f_ref).square().mean().sqrt()),
        )
        del adapter, energy, force
    return dict(walker=run.structure_id, path_sha256=array_digest(path), rms_bead_spread_A=spread,
                contracted_minus_full=differences)


def _label(case):
    return {"1": "centroid", "4": "four"}.get(case, case)


def common_intervals(cases, steps):
    """Keep log and trajectory times identical, including with slower D3 kicks."""
    stride = math.lcm(*(int(case.split("/")[1]) for case in cases if "/" in case))
    if steps < 1 or steps % stride:
        raise ValueError(f"--steps must be a positive multiple of {stride} for the requested corrections")
    return tuple(max(1, min(target, steps) // stride) * stride for target in (4, 80))


def _digest(report):
    """Detect accidental changes to the shared starting box or completed results."""
    contents = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(contents.encode()).hexdigest()


def _save_sweep(path, report):
    save_water_report(path, dict(report, sweep_sha256=_digest(report)))


def _resume_sweep(path, settings):
    saved = json.loads(path.read_text())
    if not isinstance(saved, dict) or any(k not in saved or saved[k] != v for k, v in settings.items()):
        raise ValueError("saved contraction report has different settings or lacks restart data")
    checksum = saved.pop("sweep_sha256", None)
    if checksum != _digest(saved):
        raise ValueError("saved contraction report is incomplete or has been edited")
    return restore_generated_water(saved["box"], settings["molecules"]), saved["runs"]


def main(argv=None):
    p = parser(__doc__, steps=4000)
    p.set_defaults(precision="fp32", steps=None)
    p.add_argument("--summarize", type=Path,
                   help="print paired comparisons from an existing equilibrium JSON report and exit")
    p.add_argument("--reference", type=contraction_case,
                   help="reference for paired differences, e.g. 4 for an interval sweep at four beads")
    p.add_argument("--molecules", type=int, default=32, help="number of water molecules in the periodic box")
    p.add_argument("--walkers", type=int, default=4)
    p.add_argument("--walker-batch", type=int, help="maximum concurrent walkers (default: all)")
    p.add_argument("--output", type=Path, help="write timings and per-walker observables as JSON")
    p.add_argument("--resume", action="store_true",
                   help="reuse the starting box and completed equilibrium cases in --output if it exists")
    p.add_argument("--fixed-paths", action="store_true",
                   help="screen contraction on each walker's final base-model path (default 8 steps, cases 8 and 16)")
    p.add_argument("--box-equilibration", type=int, help="classical preparation steps (default 4000, or 40 for fixed paths)")
    p.add_argument("--max-atoms", type=int, help="maximum atoms per bead force microbatch")
    p.add_argument("--cases", nargs="+", type=contraction_case,
                   help="short-range base, full D3, number of D3 beads, or beads and interval in steps (4/8)")
    args = p.parse_args(argv)
    if args.resume and (not args.output or args.fixed_paths or args.summarize):
        p.error("--resume requires --output for an equilibrium sweep")
    if args.summarize:
        report = json.loads(args.summarize.read_text())
        reference = _label(args.reference) if args.reference else report.get("reference") or "full"
        if reference not in report.get("runs", {}):
            p.error(f"--summarize needs an equilibrium report containing reference case {reference}")
        print(json.dumps(paired_comparisons(report["runs"], reference), indent=1, allow_nan=False))
        return
    args.reference = args.reference or "full"
    reference = _label(args.reference)
    if args.steps is None:
        args.steps = 8 if args.fixed_paths else 4000
    if args.box_equilibration is None:
        args.box_equilibration = 40 if args.fixed_paths else 4000
    if args.cases is None:
        args.cases = ["8", "16"] if args.fixed_paths else ["base", "full", "4", "1"]
    if args.molecules < 2:
        p.error("intermolecular RDFs need at least two water molecules")
    if args.reference != "full" and (args.fixed_paths or args.reference not in args.cases):
        p.error("a contracted reference must be an equilibrium case in --cases")
    try:
        log_every, stride = common_intervals(args.cases, args.steps)
    except ValueError as exc:
        p.error(str(exc))
    if args.fixed_paths and any(not c.isdigit() for c in args.cases):
        p.error("the fixed-path screen uses numeric --cases and always includes the full reference")
    batch = args.walker_batch if args.walker_batch is not None else (1 if args.fixed_paths else args.walkers)
    if min(args.steps, args.walkers, batch, args.box_equilibration) < 1 or (
            args.max_atoms is not None and args.max_atoms < 1):
        p.error("step counts, walker counts and atom budgets must be positive")

    import torch
    from turbomace import Dispersion, load
    from turbomace.pimd import PILE, pimd
    from turbomace.pimd.config import dispersion_identity, model_identity
    from turbomace.pimd.forces import Contraction

    base = load_model(args)
    full = load(base.program, device=base.device, precision=base.precision,
                dispersion=Dispersion(model="d3", method="pbe", skin=2.0))
    dt, beads, seed = 0.25, 32, 7
    kw = dict(beads=beads, temperature=300.0, timestep=dt, thermostat=PILE(tau=100.0),
              init="classical", seed=seed, max_atoms=args.max_atoms)
    report = dict(model="synthetic" if args.synthetic else Path(args.model).name, device=str(base.device),
                  gpu=torch.cuda.get_device_name(base.device) if base.is_cuda else None, precision=base.precision,
                  beads=beads, molecules=args.molecules, walkers=args.walkers, steps=args.steps, timestep_fs=dt,
                  temperature_K=300, seed=seed, walker_batch=min(batch, args.walkers),
                  dispersion="D3(BJ), PBE, skin 2.0 Å", box_equilibration=args.box_equilibration, max_atoms=args.max_atoms)
    if not args.synthetic:
        report["model_sha256"] = sha256(Path(args.model).read_bytes()).hexdigest()
    cases = list(dict.fromkeys(args.cases))
    if not args.fixed_paths:
        report.update(cases=cases, base_model=model_identity(base), correction=dispersion_identity(full),
                      discard_fs=args.steps * dt / 4, log_interval=log_every, trajectory_interval=stride,
                      reference=reference if args.reference in cases else None)
    runs = {}
    if args.resume and args.output.exists():
        try:
            box, runs = _resume_sweep(args.output, report)
        except ValueError as exc:
            p.error(f"{exc}. Choose a fresh --output.")
    else:
        box = water_box(base, args.molecules, 300.0, equilibration=args.box_equilibration)
        box.set_momenta(None)
    if args.fixed_paths:
        report.update(mode="fixed-paths", path_source="base, classical initialization", samples=[])
        counts = [int(case) for case in cases]
        for first in range(0, args.walkers, batch):
            ids = list(range(first, min(first + batch, args.walkers)))
            results = pimd([box] * len(ids), base, steps=args.steps, structure_ids=ids, **kw)
            for r in results:
                if r.failed or r.steps != args.steps:
                    raise RuntimeError(f"screen walker {r.structure_id} stopped at step {r.steps}")
                report["samples"].append(screen_path(r, base, full, counts, args.molecules, args.max_atoms))
        if args.output:
            save_water_report(args.output, report)
        print(json.dumps(report, indent=1, allow_nan=False))
        return
    length = box.cell.lengths()[0]
    edges = np.linspace(0, length / 2, 51)
    oxygen, hydrogen = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
    pairs = {"OO": (oxygen, oxygen), "OH": (oxygen, hydrogen), "HH": (hydrogen, hydrogen)}
    discard = report["discard_fs"]
    report.update(box=water_box_record(box), rdf_edges_A=edges.tolist(), runs=runs)
    if args.output and not args.output.exists():
        _save_sweep(args.output, report)
    frame_steps = np.arange(0, args.steps + 1, stride)
    log_steps = np.r_[np.arange(0, args.steps, log_every), args.steps]
    for case in cases:
        label = _label(case)
        if label in runs:
            print(f"{label} already complete", flush=True)
            continue
        model = full if case == "full" else base
        corr = Contraction(full, *map(int, case.split("/"))) if case[0].isdigit() else None
        every = corr.interval if corr else 1  # energies are complete at multiples of it
        pimd([box] * min(batch, args.walkers), model, steps=max(1, min(40, args.steps) // every) * every,
             log_interval=every, contraction=corr, **kw)
        if base.is_cuda:
            torch.cuda.synchronize(base.device)
        start = time.perf_counter()
        results = []
        for first in range(0, args.walkers, batch):
            ids = list(range(first, min(first + batch, args.walkers)))
            results.extend(pimd([box] * len(ids), model, steps=args.steps, structure_ids=ids, contraction=corr,
                                log_interval=log_every,
                                trajectory_interval=stride, beads_in_trajectory=True, **kw))
        if base.is_cuda:
            torch.cuda.synchronize(base.device)
        ms = 1000 * (time.perf_counter() - start) / args.steps
        if sorted(r.structure_id for r in results) != list(range(args.walkers)):
            raise RuntimeError(f"{label} did not return the requested walkers")
        samples = []
        for r in results:
            if r.failed or r.steps != args.steps:
                raise RuntimeError(f"{label} stopped at step {r.steps}")
            if not (np.array_equal(r.trajectory_steps, frame_steps) and np.array_equal(r.log["step"], log_steps)):
                raise RuntimeError(f"{label} is missing trajectory frames or log entries")
            frames = r.trajectory[r.trajectory_steps * dt >= discard]
            log = r.log[r.log["step"] * dt >= discard]
            if not (np.isfinite(frames).all() and np.isfinite(log["kinetic_cv"]).all()
                    and np.isfinite(log["potential"]).all()):
                raise RuntimeError(f"{label} has nonfinite observations")
            samples.append(dict(walker=r.structure_id, kinetic_cv_meV_per_molecule=float(log["kinetic_cv"].mean() * 1000 / args.molecules),
                                potential_meV_per_molecule=float(log["potential"].mean() * 1000 / args.molecules),
                                frames=len(frames),
                                rdf={k: water_rdf(frames, a, b, length, edges).tolist() for k, (a, b) in pairs.items()}))
        report["runs"][label] = dict(ms_per_step=ms, samples=samples)
        if reference in report["runs"]:
            report["case_minus_" + reference] = paired_comparisons(report["runs"], reference)
        kinetic = np.mean([s["kinetic_cv_meV_per_molecule"] for s in samples])
        potential = np.mean([s["potential_meV_per_molecule"] for s in samples])
        print(f"{label} took {ms:.2f} ms/step for {args.walkers} walkers, "
              f"K_cv {kinetic:.3f} and potential {potential:.3f} meV/molecule", flush=True)
        if args.output:
            _save_sweep(args.output, report)


if __name__ == "__main__":
    main()
