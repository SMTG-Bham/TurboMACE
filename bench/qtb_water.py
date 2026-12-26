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
    parser.add_argument("--group-by", choices=["atom", "element"], default="atom")
    parser.add_argument("--rate", type=float, default=0.03)
    parser.add_argument("--memory", type=float, default=0.9)
    parser.add_argument("--smooth", action="store_true", help="use the smooth noise filter on both baths")
    parser.add_argument("--reference-beads", type=int, nargs="*", default=[])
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
    return records[i]


def run(args):
    import numpy as np

    from bench.pimd import _sync, water_box
    from examples.pimd._common import water_rdf
    from turbomace import load
    from turbomace.md import AdaptiveQTB, Langevin, MD, NVT, QTB
    from turbomace.pimd import PILE, mean_and_error, pimd

    keep = observation_steps(args.steps, args.discard, args.stride)
    if any(p < 1 for p in args.reference_beads) or len(set(args.reference_beads)) != len(args.reference_beads):
        raise ValueError("need distinct positive reference bead counts")
    if args.molecules < 2:
        raise ValueError("the intermolecular RDF needs at least two waters")
    model = load(args.model, device=args.device, precision=args.precision)
    box = water_box(args.molecules)
    length = box.cell.lengths()[0]
    o, h = np.flatnonzero(box.numbers == 8), np.flatnonzero(box.numbers == 1)
    edges = np.linspace(0., length / 2, 101)
    out = {"model": str(args.model), "device": args.device, "precision": args.precision,
           "temperature_K": 300., "molecules": args.molecules, "timestep_fs": args.timestep,
           "steps": args.steps, "discard": args.discard, "stride": args.stride, "friction_per_fs": args.friction,
           "segment": args.segment, "cutoff_cm_inv": args.cutoff, "smooth": args.smooth,
           "group_by": args.group_by, "rate": args.rate, "memory": args.memory,
           "observations": {"first": int(keep[0]), "last": int(keep[-1]), "count": len(keep)},
           "rdf_r_A": (0.5*(edges[:-1]+edges[1:])).tolist(),
           "runs": {}}
    # Reproduce the published water comparison with its original noise filter.
    baths = [Langevin(args.friction), QTB(args.friction, args.cutoff, args.segment, smooth=args.smooth),
             AdaptiveQTB(args.friction, args.cutoff, args.segment, smooth=args.smooth, group_by=args.group_by,
                         rate=args.rate, memory=args.memory)]
    # The model initialises spline tables and graph kernels on its first call.
    MD(model, ensemble=NVT(baths[0]), timestep=args.timestep).run(box, steps=2)
    for scheme in [type(b).__name__ for b in baths] + list(args.reference_beads):
        _sync(args.device)
        start = time.perf_counter()
        if isinstance(scheme, int):
            result = pimd(box, model, temperature=300., beads=scheme, thermostat=PILE(tau=100.),
                          timestep=args.timestep, steps=args.steps, seed=13, log_interval=args.stride,
                          trajectory_interval=args.stride, beads_in_trajectory=True)
            fields = ("potential", "kinetic_cv")
            name = f"PIMD_P{scheme}"
        else:
            bath = next(b for b in baths if type(b).__name__ == scheme)
            result = MD(model, ensemble=NVT(bath), timestep=args.timestep, log_interval=args.stride,
                        trajectory_interval=args.stride, seed=13, noise="hash", fix_com=False).run(
                            box, temperature=300., steps=args.steps)
            fields = ("energy", "kinetic")
            name = scheme
        _sync(args.device)
        elapsed = time.perf_counter() - start
        if result.failed or result.steps != args.steps:
            raise RuntimeError(f"{name} stopped before the requested final step")
        data = _select(result.log, result.log["step"], keep)
        frames = _select(result.trajectory, result.trajectory_steps, keep)
        row = {"wall_s": elapsed, "atom_steps_per_s": args.steps*len(box)/elapsed,
               "rdf_OH": water_rdf(frames, o, h, length, edges).tolist(),
               "rdf_OO": water_rdf(frames, o, o, length, edges).tolist(),
               "rdf_HH": water_rdf(frames, h, h, length, edges).tolist()}
        for label, field in zip(("potential", "kinetic"), fields):
            mean, error, _ = mean_and_error(data[field] / args.molecules)
            row[label + "_eV_per_molecule"] = [mean, error]
        row["wall_vs_langevin"] = elapsed / out["runs"].get("Langevin", row)["wall_s"]
        if "qtb_fdt" in data.dtype.names:
            val = float(data["qtb_fdt"][-1])
            row["final_fdt_rms"] = val if np.isfinite(val) else None
        out["runs"][name] = row
        print(f"{name}: {elapsed:.3f} s, {row['wall_vs_langevin']:.2f}x classical", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())
