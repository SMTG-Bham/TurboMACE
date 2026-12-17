"""Explicit offline approximations. Normal model loading never calls these functions."""

from dataclasses import replace

import numpy as np

from turbomace._zero_projection import prune_zero_projection
from turbomace.program import Program


def approximate_angular_projection(program: Program) -> Program:
    """Return an explicitly approximate copy with negligible angular paths removed.

    This changes the fp64 model. Save the result separately and validate against
    the original before use. The guard bounds a local scalar contraction in
    real arithmetic, not final energies, forces or accumulated roundoff.

    For B >= 1 bounding each input component of the linear projection, the
    absolute change in one contraction output is at most 2**-538 * B**3.
    The directional derivative changes by at most 3 * 2**-538 * B**2 * D,
    where D bounds each input component's directional derivative. See the
    checks below. Reject other shapes, coefficients or unsupported models.
    """
    tag = "angular_projection_approximation"
    if tag in program.meta:
        raise ValueError("program already contains an angular approximation")
    out = prune_zero_projection(program)
    if out is program:
        raise ValueError("no eligible angular projection")
    i = next(i for i, op in enumerate(out.ops) if op is not program.ops[i])
    linear, sym = program.ops[i + 1:i + 3]
    paths = linear.attrs["paths"]
    weights = [program.tensors[linear.params[f"w{j}"]] for j in range(len(paths))]
    peak = max(float(np.abs(w).max()) for w, (_, dest) in zip(weights, paths) if dest)
    # Sum over at most 2**12 inputs. Each angular component is bounded
    # by 2**-287 B, each scalar by 2**16 B. Check scalars separately.
    if (not 0 < peak <= 2.**-299 or sum(w.shape[0] for w in weights) > 4096
            or any(not np.all(np.abs(w) <= 16) for w in weights)):
        raise ValueError("projection outside coefficient bounds")
    mono, idx, vals, channels = (program.tensors[sym.params[k]] for k in ("mono0", "uidx0", "uval0", "w0"))
    angular_count = (mono[idx[:, 1]] > 0).sum(axis=1)
    # At least two angular factors and at most one more factor per term.
    # Sum <= 2**12 terms, each multiplied by at most 16 * 16.
    if (len(idx) > 4096 or mono.shape[1] > 3 or np.any(angular_count == 1)
            or not np.all(np.abs(vals) <= 16) or not np.all(np.abs(channels) <= 16)):
        raise ValueError("contraction outside coefficient bounds")
    metadata = dict(program.meta)
    metadata[tag] = {
        "approximate": True,
        "linear": linear.output,
        "removed_paths": len(paths) - len(out.ops[i + 1].attrs["paths"]),
        "max_abs_weight": peak,
    }
    return replace(out, meta=metadata)


def main(argv=None):
    """Write a separate research checkpoint. Never replace an existing file."""
    import argparse
    import json
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(
        description="Research only. This approximate angular projection changes the fp64 model. "
                    "Validate the result against the original on your own structures."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists")
    approximate = approximate_angular_projection(Program.load(str(args.input)))
    with TemporaryDirectory(dir=args.output.parent) as staging:
        path = Path(staging) / "model.tmace"
        approximate.save(str(path))
        os.link(path, args.output)  # atomic non-overwriting installation on the same filesystem
    print(json.dumps(approximate.meta["angular_projection_approximation"], sort_keys=True))


if __name__ == "__main__":
    main()
