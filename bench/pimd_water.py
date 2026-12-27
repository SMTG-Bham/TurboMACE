"""Compare static water observables on matched physical time grids.

Default cases use PILE. Supplying PIGLET XML files selects a separate
OBABO versus BCOCB comparison for each fit at its own bead count.
"""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
from xml.etree.ElementTree import ParseError

import numpy as np

from examples.pimd._common import (load_model, paired_water_comparisons, prepared_water, water_box, water_rdf,
                                   water_rdf_radius)
from turbomace.pimd import PIGLET, PILE, pimd
from turbomace.pimd.noise import stage_seed

TEMPERATURE = 300.
MOTION = "centroid_com_rms_A_per_step"


def schedules(beads, fits):
    """Each group has one fixed reference. Never pool different thermostat fits."""
    if not fits:
        yield "pile", beads, PILE(tau=100.), [
            ("obabo-0.25", .25, "obabo", "exact", 1),
            ("bcocb-0.25", .25, "bcocb", "cayley", 1),
            ("bcocb-0.5", .5, "bcocb", "cayley", 1),
            ("bcocb-0.75", .75, "bcocb", "cayley", 1),
            ("bcocb-1", 1., "bcocb", "cayley", 1),
            ("bcocb-H4-2", 2., "bcocb", "cayley", 4),
        ]
    for digest, bath in fits.items():
        yield digest, len(bath.A), bath, [
            ("obabo-0.1", .1, "obabo", "exact", 1),
            ("bcocb-0.25", .25, "bcocb", "exact", 1),
            ("bcocb-0.5", .5, "bcocb", "exact", 1),
        ]


def piglet_fit(path):
    raw = path.read_bytes()
    bath = PIGLET.from_xml(BytesIO(raw), temperature=TEMPERATURE)
    p = len(bath.A)
    if p < 2 or not np.isclose(bath.C[0, 0, 0] / p, TEMPERATURE, rtol=1e-6, atol=0):
        raise ValueError(f"{path} needs a multibead fit with a thermal centroid at {TEMPERATURE:g} K")
    return hashlib.sha256(raw).hexdigest(), bath


def molecular_motion(centroids, box):
    """One-step displacement of the physical molecular centre of mass, averaged over steps and molecules."""
    cell = box.cell.array
    scaled = np.diff(centroids, axis=0) @ np.linalg.inv(cell)
    dx = (scaled - np.rint(scaled)) @ cell
    weights = box.get_masses().reshape(-1, 3)
    weights /= weights.sum(axis=1, keepdims=True)
    com = np.einsum("tmij,mi->tmj", dx.reshape(len(dx), -1, 3, 3), weights)
    return float(np.sqrt(np.mean(np.sum(com**2, axis=2))))


def analyse(result, box, edges, steps, every, discard):
    if result.failed or result.steps != steps:
        raise RuntimeError(f"walker {result.structure_id} stopped at step {result.steps} of {steps}")
    # Match eco_water.py at a positive discard boundary. Always leave out
    # the initial classical path, including in short workflow checks.
    start = max(discard, every)
    expected = np.arange(start, steps + 1, every)
    log = result.log[result.log["step"] >= start]
    keep = result.trajectory_steps >= start
    if not (np.array_equal(log["step"], expected) and np.array_equal(result.trajectory_steps[keep], expected)):
        raise ValueError("missing observations on the common sampling grid")
    frames = result.trajectory[keep]
    if not np.isfinite(frames).all():
        raise ValueError("nonfinite water trajectory")
    o, h = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
    rdf = {key: water_rdf(frames, first, second, box.cell.array, edges).tolist()
           for key, first, second in (("OO", o, o), ("OH", o, h), ("HH", h, h))}
    return dict(walker=result.structure_id, frames=len(frames), rdf=rdf,
                kinetic_cv_meV_per_molecule=float(log["kinetic_cv"].mean() * 1000 / len(o)),
                potential_meV_per_molecule=float(log["potential"].mean() * 1000 / len(o)))


def run_case(args, model, box, edges, beads, thermostat, case):
    from bench.pimd import engine_device_bytes
    from bench.suite import _peak_rss_bytes

    _, dt, splitting, ring, factor = case
    steps, every, discard = (round(t / dt) for t in (args.duration_fs, args.sample_fs, args.discard_fs))
    # The archived eco_water.py PIGLET sweeps assign role 4 to this fit.
    seed = stage_seed(args.seed, 8 * beads + 4) if isinstance(thermostat, PIGLET) else args.seed
    sampling = None
    if factor != 1:
        sampling = (box.get_masses() * np.where(box.numbers == 1, factor, 1)).tolist()
    kw = dict(beads=beads, temperature=TEMPERATURE, timestep=dt, thermostat=thermostat,
              splitting=splitting, free_ring=ring, sampling_masses=sampling, max_atoms=args.max_atoms)

    def sync():
        if model.is_cuda:
            import torch
            torch.cuda.synchronize(model.device)

    # Exclude warmup, RDF calculation and the separate one-step motion probe.
    pimd([box] * args.walker_batch, model, steps=1, seed=seed, **kw)
    sync()
    wall = 0.
    peak = engine = None
    samples = []
    for start in range(0, args.walkers, args.walker_batch):
        ids = list(range(start, min(args.walkers, start + args.walker_batch)))
        sync()
        if model.is_cuda:
            import torch
            torch.cuda.reset_peak_memory_stats(model.device)
        t0 = time.perf_counter()
        results = pimd([box] * len(ids), model, steps=steps, structure_ids=ids, seed=seed,
                       trajectory_interval=every, log_interval=every, beads_in_trajectory=True, **kw)
        sync()
        wall += time.perf_counter() - t0
        if model.is_cuda:
            peak = max(peak or 0, torch.cuda.max_memory_allocated(model.device))
            engine = max(engine or 0, engine_device_bytes(model))
        batch = {r.structure_id: analyse(r, box, edges, steps, every, discard) for r in results}
        if len(results) != len(ids) or set(batch) != set(ids):
            raise ValueError("water run did not return all requested walkers")
        if args.motion_steps and not isinstance(thermostat, PIGLET):
            # Reuse final paths with fresh thermal momenta. Saving
            # just the centroids makes a frame per force evaluation cheap.
            probes = pimd([box] * len(ids), model, steps=args.motion_steps, seed=args.seed + 1,
                          structure_ids=[r.structure_id for r in results], initial_beads=[r.beads for r in results],
                          trajectory_interval=1, **kw)
            for r in probes:
                if r.failed or not np.array_equal(r.trajectory_steps, np.arange(args.motion_steps + 1)):
                    raise RuntimeError(f"incomplete centroid motion probe for walker {r.structure_id}")
                batch[r.structure_id][MOTION] = molecular_motion(r.trajectory, box)
        samples.extend(batch[i] for i in ids)
    return dict(timestep_fs=dt, steps=steps, seed=seed, sampling_masses=sampling, splitting=splitting, free_ring=ring,
                wall_s=wall, ms_per_step=1000 * wall / steps, walker_fs_per_s=args.duration_fs * args.walkers / wall,
                bead_atom_steps_per_s=len(box) * args.walkers * beads * steps / wall,
                peak_torch_bytes=peak, engine_device_bytes=engine, process_peak_rss_bytes=_peak_rss_bytes(),
                samples=samples)


def save(path, report):
    """Commit one complete case at a time, leaving a usable file after interruption."""
    text = json.dumps(report, indent=1, allow_nan=False)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / "report.json"
        candidate.write_text(text + "\n")
        candidate.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="trusted local .tmace file")
    source.add_argument("--synthetic", action="store_true", help="check the workflow with a random model")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--precision", default="fp64", choices=("fp64", "fp32"))
    parser.add_argument("--structure", type=Path, help="prepared periodic water box readable by ASE")
    parser.add_argument("--molecules", type=int, default=32, help="waters in a generated box")
    parser.add_argument("--box-equilibration", type=int, default=4000, help="classical steps for a generated box")
    parser.add_argument("--beads", type=int, help="PILE beads (default 32)")
    parser.add_argument("--piglet-xml", type=Path, nargs="+", help="run these PIGLET fits instead of PILE")
    parser.add_argument("--walkers", type=int, default=4)
    parser.add_argument("--walker-batch", type=int, help="maximum concurrent walkers")
    parser.add_argument("--max-atoms", type=int, help="atom budget per force microbatch")
    parser.add_argument("--duration-fs", type=int, default=6000, help="total fs per walker including equilibration")
    parser.add_argument("--discard-fs", type=int, default=1200, help="discard observations before this time and always omit step zero")
    parser.add_argument("--sample-fs", type=int, default=12, help="spacing of stored frames and energy samples")
    parser.add_argument("--motion-steps", type=int, default=64, help="extra PILE steps to measure motion (0 disables)")
    parser.add_argument("--seed", type=int, default=11, help="walker seed or base seed for PIGLET")
    parser.add_argument("--output", type=Path, required=True, help="JSON report, updated after each completed case")
    args = parser.parse_args(argv)
    if args.piglet_xml and args.beads is not None:
        parser.error("PIGLET bead counts come from the fits, omit --beads")
    args.beads = 32 if args.beads is None else args.beads
    if args.beads < 2 or args.walkers < 1 or args.motion_steps < 0 or args.seed < 0:
        parser.error("need multiple beads, positive walkers and nonnegative motion steps and seed")
    if not args.structure and (args.molecules < 2 or args.box_equilibration < 1):
        parser.error("a generated box requires at least two waters and positive equilibration steps")
    if args.walker_batch is None:
        args.walker_batch = args.walkers
    if args.walker_batch < 1 or (args.max_atoms is not None and args.max_atoms < 1):
        parser.error("walker batches and atom budgets must be positive")
    args.walker_batch = min(args.walker_batch, args.walkers)
    if (args.sample_fs <= 0 or (not args.piglet_xml and args.sample_fs % 6)
            or not 0 <= args.discard_fs < args.duration_fs
            or args.duration_fs % args.sample_fs or args.discard_fs % args.sample_fs):
        parser.error("use positive sample spacing (a multiple of 6 fs for PILE) and aligned discard and end times")
    try:
        fits = dict(piglet_fit(path) for path in args.piglet_xml or ())
    except (OSError, ValueError, ParseError) as exc:
        parser.error(str(exc))
    model = load_model(args)
    metadata = dict(first_sample_fs=max(args.discard_fs, args.sample_fs),
                    model_sha256=None if args.synthetic else hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
                    synthetic=args.synthetic, device=str(model.device), precision=args.precision,
                    temperature_K=TEMPERATURE, walkers=args.walkers, seed=args.seed, walker_batch=args.walker_batch,
                    max_atoms=args.max_atoms, motion_steps=0 if fits else args.motion_steps,
                    duration_fs=args.duration_fs, discard_fs=args.discard_fs, sample_fs=args.sample_fs,
                    pile_beads=None if fits else args.beads, piglet_sha256=sorted(fits))
    if model.is_cuda:
        import torch
        metadata["gpu"] = torch.cuda.get_device_name(model.device)
    if args.structure:
        metadata["structure_sha256"] = hashlib.sha256(args.structure.read_bytes()).hexdigest()
    else:
        metadata.update(molecules=args.molecules, box_equilibration=args.box_equilibration,
                        box_seed=0 if fits else args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = None
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report.get("settings") != metadata:
            parser.error("saved water report has different settings, choose a new --output")
    if args.structure:
        from ase.io import read

        # Reapply the O,H,H permutation to the original ASE object. Positions,
        # cell and masses alone lose constraints, fields and per-atom inputs.
        box = prepared_water(read(args.structure))
    elif report is not None:
        from ase import Atoms

        # A generated box has no user inputs. Reuse it without equilibrating again.
        initial = report["box"]
        box = Atoms(numbers=[8, 1, 1] * initial["molecules"], positions=initial["positions_A"],
                    cell=initial["cell_A"], masses=initial["masses_u"], pbc=True)
    else:
        box = water_box(model, args.molecules, TEMPERATURE, seed=metadata["box_seed"],
                        equilibration=args.box_equilibration)
    box.set_momenta(None)
    initial = dict(molecules=len(box) // 3, cell_A=box.cell.array.tolist(), positions_A=box.positions.tolist(),
                   masses_u=box.get_masses().tolist())
    if report is None:
        report = dict(settings=metadata, box=initial, groups={},
                      rdf_edges_A=np.linspace(0, water_rdf_radius(box.cell.array), 51).tolist())
        save(args.output, report)
    elif report.get("box") != initial:
        parser.error("saved water box differs from the prepared structure, choose a new --output")
    edges = np.asarray(report["rdf_edges_A"])
    for key, beads, bath, cases in schedules(args.beads, fits):
        reference = cases[0][0]
        group = report["groups"].setdefault(key, dict(beads=beads, reference=reference, runs={}))
        runs = group["runs"]
        for case in cases:
            name = case[0]
            if name in runs:
                continue
            run = run_case(args, model, box, edges, beads, bath, case)
            runs[name] = run
            group["case_minus_reference"] = paired_water_comparisons(
                runs, reference, timing="wall_s", extra=(MOTION,) if metadata["motion_steps"] else ())
            save(args.output, report)
            print(f"{key[:12]} {name} at {beads} beads took {run['wall_s']:.3f} s", flush=True)
    return report


if __name__ == "__main__":
    main()
