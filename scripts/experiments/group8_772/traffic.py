"""Count sparse rows on large cubic cells and model sender scratch traffic.

This stand-alone calculation needs ASE, NumPy and SciPy. It does not use CUDA.
The L2 model assumes uncompressed lines and a write-back cache. It is not a
measurement of DRAM bytes.
"""

import argparse
import json

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read
from scipy.spatial import cKDTree


def order(atoms):
    """The default single-system species/Morton rank of cuda_graph.cu."""
    n = len(atoms)
    key = np.zeros(n, dtype=np.int64)
    if n >= 16384:
        x = atoms.positions
        bins = np.clip((x - x.min(axis=0)) / np.ptp(x, axis=0) * 1024, 0, 1023).astype(np.int64)
        for axis in range(3):
            for bit in range(10):
                key |= ((bins[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(np.lexsort((key, atoms.numbers)))


def count(atoms, label, l2):
    # Require at most one image per directed pair for this independent check.
    cell = atoms.cell
    assert cell.orthorhombic and atoms.pbc.all() and min(cell.lengths()) > 12
    rank = order(atoms)
    lengths = cell.lengths()
    graph = cKDTree(atoms.positions % lengths, boxsize=lengths)
    pairs = graph.query_pairs(6., output_type="ndarray")
    left, right = rank[pairs].T
    n, edges = len(atoms), 2 * len(left)
    for width in (4, 8):
        records = np.concatenate([(left // width) * n + right, (right // width) * n + left])
        _, counts = np.unique(records, return_counts=True)
        assert counts.max() <= width
        # Four input components, 128 channels, fp32. Each edge contributes
        # four 16-element geometry slices, stored separately from dH.
        rows = len(counts)
        metadata = 20 * rows + 8 * edges + 8 * (n + 1) + 4 * ((n + width - 1) // width + 1)
        old = 2048 * edges
        new = 2048 * rows + 256 * edges
        print(json.dumps(dict(cell=label, atoms=n, edges=edges, group=width, rows=rows,
                              retained=rows / edges, full_edges=width * int(sum(counts == width)),
                              old=old, new=new, metadata=metadata, l2=l2,
                              old_floor=2 * max(0, old - l2), new_floor=2 * max(0, new - l2))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--l2", type=int, required=True, help="measured size of the entire L2 cache in bytes")
    p.add_argument("--liquid", help="optional cubic liquid snapshot with box length over 12 Å")
    args = p.parse_args()
    if args.l2 <= 0:
        p.error("provide a positive L2 size")
    ox = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
               cell=np.eye(3) * 3.905, pbc=True)
    for atoms, label in [(ox * 16, "sto16"), (bulk("Si", "diamond", a=5.43, cubic=True) * 14, "si14"),
                         (bulk("Cu", "fcc", a=3.615, cubic=True) * 17, "cu17")]:
        atoms.rattle(0.02, seed=0)
        count(atoms, label, args.l2)
    if args.liquid:
        count(read(args.liquid), "liquid", args.l2)


if __name__ == "__main__":
    main()
