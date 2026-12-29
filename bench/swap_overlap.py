"""Measure how much nearest-site attribution misses for a pair of overlapping alloy moves.

The model is never sampled with these approximate costs. For each pair we score both changes
alone, then together. The same attribution is compared both with the initial state and with
the other proposal accepted. These two alternatives cover every earlier decision for a pair.
Measured extremes do not bound future decisions or chains with larger batches.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _distances(at, sites):
    """Minimum distance to the set of sites, in a periodic orthorhombic cell."""
    box = at.cell.diagonal()
    offsets = at.positions[:, None] - at.positions[sites]
    offsets -= box * np.rint(offsets / box)
    return np.sqrt(np.einsum("ijk,ijk->ij", offsets, offsets).min(axis=1))


def _region(at, anchor, size, radius, clear, rng):
    """Include the anchor and preserve binary composition unless this is a single flip."""
    if size == 1:
        return np.array([anchor])
    candidates = clear & (_distances(at, [anchor]) <= radius)
    candidates[anchor] = False
    sites = [anchor]
    for z in np.unique(at.numbers):
        pool = np.flatnonzero(candidates & (at.numbers == z))
        count = size // 2 - int(at.numbers[anchor] == z)
        if len(pool) < count:
            return None
        sites.extend(rng.choice(pool, size=count, replace=False))
    return np.sort(sites)


def draw_pair(at, size, radius, gap, width, rng):
    """The distance of the closest two changed sites lies in [gap, gap + width)."""
    for _ in range(256):
        i = rng.integers(len(at))
        distance = _distances(at, [i])
        near = np.flatnonzero((gap <= distance) & (distance < gap + width))
        if not len(near):
            continue
        j = rng.choice(near)
        left = _region(at, i, size, radius, _distances(at, [j]) >= gap, rng)
        if left is None:
            continue
        right = _region(at, j, size, radius, _distances(at, left) >= gap, rng)
        if right is not None:
            return left, right
    raise ValueError(f"could not fit two {size}-site changes at {gap:g} Å, check the cell and radius")


def _scorer(model, at):
    """Return all per-site energy differences from the fixed initial occupation."""
    from turbomace.md._swap_sums import Stages, StoredSums
    from turbomace.md.swap import _local_layers

    if _local_layers(model) is None:
        raise ValueError("need a local TurboMACE model")
    z = np.unique(at.numbers)
    if len(z) != 2 or not at.pbc.all() or not at.cell.orthorhombic or not at.cell.volume:
        raise ValueError("need a binary alloy in a periodic orthorhombic cell")
    graph = StoredSums(Stages(model), at)

    def evaluate(sites):
        species = model.species_of(z.sum() - at.numbers[sites])
        rows, trial = graph.propose_sites(sites, species)
        delta = np.zeros(len(at))
        delta[rows] = trial - graph.site_energy[rows]
        if not np.isfinite(delta).all():
            raise ValueError("site energy changes must be finite")
        return delta

    return evaluate


def attribution(at, evaluate, left, right):
    """Errors in eV for the two moves on each possible background, and their interaction."""
    d1, d2 = _distances(at, left), _distances(at, right)
    alone = np.array([evaluate(left).sum(), evaluate(right).sum()])
    together = evaluate(np.sort(np.r_[left, right]))
    # Split ties symmetrically so the ordering of the moves is immaterial.
    share = together[d1 < d2].sum() + .5 * together[d1 == d2].sum()
    joint = together.sum()
    credited = np.array([share, joint - share])
    interaction = joint - alone.sum()
    return credited - alone, credited - (joint - alone[::-1]), interaction


def measure(at, evaluate, size, radius, gap, width, pairs, seed):
    rng = np.random.default_rng(seed)
    scores = [attribution(at, evaluate, *draw_pair(at, size, radius, gap, width, rng)) for _ in range(pairs)]
    initial, after, cross = (1000 * np.array(col) for col in zip(*scores))
    both = np.stack([initial, after])

    def rms(values):
        return float(np.sqrt(np.mean(values ** 2)))

    return dict(gap=gap, size=size, pairs=pairs, initial_rms_mev=rms(initial), initial_max_mev=float(abs(initial).max()),
                after_rms_mev=rms(after), either_max_mev=float(abs(both).max()), interaction_rms_mev=rms(cross),
                interaction_max_mev=float(abs(cross).max()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("structure", type=Path, help="binary alloy in a periodic orthorhombic cell")
    parser.add_argument("--gaps", nargs="+", type=float, default=[24., 20., 17., 14., 12., 10.],
                        help="lower edges of bins for the shortest distance between changed sites, in Å")
    parser.add_argument("--width", type=float, default=.6)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 12], help="one flip or an even number of sites")
    parser.add_argument("--radius", type=float, default=5.4)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.pairs, args.threads) < 1 or args.seed < 0:
        parser.error("use positive counts and a nonnegative seed")
    if not all(0 < x < np.inf for x in [*args.gaps, args.radius, args.width]):
        parser.error("all distances must be positive and finite")
    if not all(n == 1 or n > 0 and n % 2 == 0 for n in args.sizes):
        parser.error("use one flip or a positive even number of sites")
    if args.output and args.output.exists() and any(p.exists() and args.output.samefile(p)
                                                    for p in (args.model, args.structure)):
        parser.error("choose an output distinct from both inputs")

    from ase.io import read
    from turbomace import load

    from bench.suite import _file_hash

    at = read(args.structure)
    model = load(str(args.model), device="cpu", precision="fp64", radial="exact", num_threads=args.threads)
    evaluate = _scorer(model, at)
    rows = []
    for size in args.sizes:
        for gap in args.gaps:
            row = measure(at, evaluate, size, args.radius, gap, args.width, args.pairs, args.seed)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if args.output:
        meta = dict(atoms=len(at), model_sha256=_file_hash(args.model), structure_sha256=_file_hash(args.structure),
                    seed=args.seed, radius=args.radius, width=args.width, threads=args.threads)
        args.output.write_text(json.dumps(dict(meta=meta, rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
