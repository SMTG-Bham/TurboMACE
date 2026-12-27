"""Compare classical MD, QTB and adaptive QTB on liquid-density water, optionally against PIMD.

    python -m bench.suite qtb-water --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda \
        --steps 40000 --discard 10000 --reference-beads 32 64 --output build/qtb-water.json
"""

import argparse
import json
import time
from pathlib import Path


def add_arguments(parser):
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    parser.add_argument("--molecules", type=int, default=32)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--discard", type=int, default=10000, help="equilibration steps")
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--timestep", type=float, default=0.25)
    parser.add_argument("--friction", type=float, default=0.002)
    parser.add_argument("--segment", type=int, default=256)
    parser.add_argument("--cutoff", type=float, default=5000.)
    parser.add_argument("--group-by", choices=["atom", "element", "both"], default="atom",
                        help="run both feedback rules on matched starts to share the PIMD references")
    parser.add_argument("--rate", type=float, default=0.03)
    parser.add_argument("--memory", type=float, default=0.9)
    parser.add_argument("--smooth", action="store_true", help="use the smooth noise filter on both baths")
    parser.add_argument("--reference-beads", type=int, nargs="*", default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=[13],
                        help="distinct velocity and thermostat seeds. Each seed runs all methods")
    parser.add_argument("--starts", type=Path, help="optional ASE file with one periodic water frame per seed")
    parser.add_argument("--output", type=Path, required=True)


def observation_steps(steps, discard, stride):
    import numpy as np

    # MD trajectories start after step 0, PIMD can include the initial state,
    # and both logs can contain an extra final step outside the saving grid.
    if not 0 <= discard < steps or stride < 1:
        raise ValueError("need 0 <= discard < steps and a positive stride")
    first = max(1, (discard + stride - 1) // stride) * stride
    keep = np.arange(first, steps + 1, stride)
    if len(keep) < 2:
        raise ValueError("need at least two regular frames after discard")
    return keep


def _select(records, steps, keep):
    import numpy as np

    steps = np.asarray(steps)
    if steps.shape != (len(records),) or np.any(steps[1:] <= steps[:-1]):
        raise ValueError("need a strictly increasing step for each record")
    i = np.searchsorted(steps, keep)
    if i[-1] >= len(records) or not np.array_equal(steps[i], keep):
        raise ValueError("missing scheduled water observations")
    if i[-1] - i[0] + 1 == len(i):
        return records[i[0]:i[-1] + 1]  # avoid duplicating full bead trajectories
    return records[i]


def oxygen_contacts(frames, steps, cell):
    """Check O,H,H neighbours per saved configuration, separately for each PIMD bead."""
    import numpy as np
    from ase.geometry import find_mic

    snapshots = frames.reshape(-1, *frames.shape[-2:])
    beads = len(snapshots) // len(steps)
    # Count strict changes only. Each molecule is in its starting O,H,H order.
    n = frames.shape[-2] // 3
    parent = np.repeat(np.arange(n), 2)
    orthogonal = np.array_equal(cell, np.diag(np.diag(cell)))
    side = np.diag(cell)
    counts = []
    longest = 0.
    # Bound temporary storage even when the trajectory contains many beads.
    chunk = max(1, 65536 // (n * n))
    for first in range(0, len(snapshots), chunk):
        xyz = snapshots[first:first + chunk].reshape(-1, n, 3, 3)
        if not np.isfinite(xyz).all():
            raise ValueError("nonfinite water trajectory")
        h = xyz[:, :, 1:].reshape(len(xyz), 2 * n, 3)
        v = h[:, :, None] - xyz[:, None, :, 0]
        if orthogonal:
            distance = np.linalg.norm(v - side * np.rint(v / side), axis=-1)
        else:
            distance = find_mic(v.reshape(-1, 3), cell)[1].reshape(v.shape[:-1])
        original = distance[:, np.arange(2 * n), parent]
        longest = max(longest, float(original.max()))
        counts.extend((distance.min(axis=-1) < original).sum(axis=1))
    counts = np.asarray(counts).reshape(-1, beads)
    changed = np.flatnonzero(counts.any(axis=1))
    return {"slices": int(counts.size), "hydrogen_observations": int(counts.size * 2 * n),
            "nearer_other_oxygen": int(counts.sum()), "max_in_one_slice": int(counts.max()),
            "last_step_max": int(counts[-1].max()), "steps_affected": len(changed),
            "first_step": int(steps[changed[0]]) if len(changed) else None,
            "longest_parent_OH_A": longest}


def energy_summary(values):
    """Means of equal first and last windows diagnose drift, without treating them as independent."""
    from turbomace.pimd import mean_and_error

    mean, error, g = mean_and_error(values)
    half = len(values) // 2
    first, last = float(values[:half].mean()), float(values[-half:].mean())
    return [mean, error], {"effective_samples": len(values) / g, "frames_per_half": half,
                           "first_half_eV": first, "last_half_eV": last, "change_eV": last - first}


def _starts(args):
    import numpy as np
    from ase import Atoms
    from ase.io import read

    from bench.pimd import water_box
    from examples.pimd._common import prepared_water

    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("need distinct nonnegative seeds")
    if args.starts is None:
        # Reproduce the original benchmark. Only the velocity and thermostat draws change.
        box = water_box(args.molecules)
        return [box.copy() for _ in args.seeds]
    configs = read(args.starts, index=":")
    if len(configs) != len(args.seeds):
        raise ValueError("supply one start per seed")
    boxes = []
    for atoms in configs:
        ordered = prepared_water(atoms)
        if len(ordered) != 3 * args.molecules or not np.allclose(ordered.cell, configs[0].cell, atol=1e-10, rtol=0.):
            raise ValueError("all starts need the same cell and the requested number of molecules")
        # Start from the same coordinates for all methods. Draw velocities from the seed.
        boxes.append(Atoms(ordered.numbers, positions=ordered.positions, cell=ordered.cell, pbc=True))
    return boxes


def _comparisons(samples, reference):
    """Pair the same starting coordinates and seed. Each run contributes one sample per observable."""
    import numpy as np

    def estimate(differences):
        x = np.asarray(differences, dtype=float)
        se = x.std(axis=0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else None
        return {"mean": x.mean(axis=0).tolist(), "sem": None if se is None else se.tolist()}

    out = {}
    for name in samples[0]:
        if name == reference:
            continue
        pairs = [(runs[name], runs[reference]) for runs in samples]
        row = {}
        for key in ("potential_eV_per_molecule", "kinetic_eV_per_molecule"):
            row[key] = estimate([a[key][0] - b[key][0] for a, b in pairs])
        for key in ("rdf_OO", "rdf_OH", "rdf_HH"):
            row[key] = estimate([np.subtract(a[key], b[key]) for a, b in pairs])
        out[name] = row
    return {"reference": reference, "pairs": len(samples), "differences": out}


def run(args):
    import numpy as np

    from bench.suite import _file_hash
    from examples.pimd._common import water_rdf_radius
    from turbomace import load
    from turbomace.md import Langevin, MD, NVT

    keep = observation_steps(args.steps, args.discard, args.stride)
    if any(p < 1 for p in args.reference_beads) or len(set(args.reference_beads)) != len(args.reference_beads):
        raise ValueError("need distinct positive reference bead counts")
    if args.molecules < 2:
        raise ValueError("the intermolecular RDF needs at least two waters")
    boxes = _starts(args)
    cell = boxes[0].cell.array
    edges = np.linspace(0., water_rdf_radius(cell), 101)
    model = load(args.model, device=args.device, precision=args.precision)
    out = {"model": str(args.model), "device": args.device, "precision": args.precision,
           "temperature_K": 300., "molecules": args.molecules, "timestep_fs": args.timestep,
           "steps": args.steps, "discard": args.discard, "stride": args.stride, "friction_per_fs": args.friction,
           "segment": args.segment, "cutoff_cm_inv": args.cutoff, "smooth": args.smooth,
           "group_by": args.group_by, "rate": args.rate, "memory": args.memory,
           "observations": {"first": int(keep[0]), "last": int(keep[-1]), "count": len(keep)},
           "rdf_r_A": (0.5*(edges[:-1]+edges[1:])).tolist(),
           "seeds": args.seeds, "cell_A": cell.tolist(), "model_sha256": _file_hash(args.model),
           "starts_sha256": _file_hash(args.starts) if args.starts else None}
    # The first call initialises spline tables and graph kernels.
    warm = MD(model, ensemble=NVT(Langevin(args.friction)), timestep=args.timestep).run(boxes[0].copy(), steps=2)
    if warm.failed or warm.steps != 2:
        raise RuntimeError("water benchmark warmup failed")
    samples = [_sample(args, model, box, seed, edges, keep) for seed, box in zip(args.seeds, boxes, strict=True)]
    if len(samples) == 1:
        out["runs"] = samples[0]  # preserve the single-run report
    else:
        out["replicates"] = [{"seed": seed, "runs": runs} for seed, runs in zip(args.seeds, samples, strict=True)]
    if args.reference_beads:
        out["comparison"] = _comparisons(samples, f"PIMD_P{max(args.reference_beads)}")
    if args.group_by == "both":
        adaptive = [{k: v for k, v in sample.items() if k.startswith("AdaptiveQTB_")} for sample in samples]
        out["feedback_comparison"] = _comparisons(adaptive, "AdaptiveQTB_atom")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def _sample(args, model, box, seed, edges, keep):
    import numpy as np

    from bench.pimd import _sync
    from examples.pimd._common import water_rdf
    from turbomace.md import AdaptiveQTB, Langevin, MD, NVT, QTB
    from turbomace.pimd import PILE, pimd

    runs = {}
    o, h = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
    # Reproduce the published water comparison with its original noise filter.
    common = dict(friction=args.friction, cutoff=args.cutoff, segment=args.segment, smooth=args.smooth)
    baths = {"Langevin": Langevin(args.friction), "QTB": QTB(**common)}
    groups = ("atom", "element") if args.group_by == "both" else (args.group_by,)
    for group in groups:
        key = f"AdaptiveQTB_{group}" if len(groups) > 1 else "AdaptiveQTB"
        baths[key] = AdaptiveQTB(**common, group_by=group, rate=args.rate, memory=args.memory)
    for scheme in [*baths, *args.reference_beads]:
        _sync(args.device)
        start = time.perf_counter()
        if isinstance(scheme, int):
            result = pimd(box.copy(), model, temperature=300., beads=scheme, thermostat=PILE(tau=100.),
                          timestep=args.timestep, steps=args.steps, seed=seed, log_interval=args.stride,
                          trajectory_interval=args.stride, beads_in_trajectory=True)
            fields = ("potential", "kinetic_cv")
            name = f"PIMD_P{scheme}"
        else:
            bath = baths[scheme]
            result = MD(model, ensemble=NVT(bath), timestep=args.timestep, log_interval=args.stride,
                        trajectory_interval=args.stride, seed=seed, noise="hash", fix_com=False).run(
                            box.copy(), temperature=300., steps=args.steps)
            fields = ("energy", "kinetic")
            name = scheme
        _sync(args.device)
        elapsed = time.perf_counter() - start
        if result.failed or result.steps != args.steps:
            raise RuntimeError(f"{name} stopped before the requested final step")
        data = _select(result.log, result.log["step"], keep)
        frames = _select(result.trajectory, result.trajectory_steps, keep)
        row = {"wall_s": elapsed, "atom_steps_per_s": args.steps*len(box)/elapsed,
               "rdf_OH": water_rdf(frames, o, h, box.cell.array, edges).tolist(),
               "rdf_OO": water_rdf(frames, o, o, box.cell.array, edges).tolist(),
               "rdf_HH": water_rdf(frames, h, h, box.cell.array, edges).tolist()}
        row["oxygen_contacts"] = oxygen_contacts(frames, keep, box.cell.array)
        row["drift_per_molecule"] = {}
        for label, field in zip(("potential", "kinetic"), fields):
            energy, stats = energy_summary(data[field] / args.molecules)
            row[label + "_eV_per_molecule"] = energy
            row["drift_per_molecule"][label] = stats
        row["wall_vs_langevin"] = elapsed / runs.get("Langevin", row)["wall_s"]
        if "qtb_fdt" in data.dtype.names:
            val = float(data["qtb_fdt"][-1])
            row["final_fdt_rms"] = val if np.isfinite(val) else None
        del result, data, frames
        runs[name] = row
        print(f"seed {seed} {name}  {elapsed:.3f} s, {row['wall_vs_langevin']:.2f}x classical", flush=True)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())
