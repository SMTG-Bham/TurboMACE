"""Measure Si spline row reuse by neighbour shell for MP-0 and MPA-0 (#807).

This CPU diagnostic samples the unrounded radial network through the reference
executor. Row counts describe a single frame. Cache misses require separate profiling.
"""

import argparse

import numpy as np
import torch
from ase.build import bulk

from turbomace.neighbors import build_graph
from turbomace.program import Program
from turbomace.reference.executor import ReferenceExecutor

RMIN, RMAX, NSEG, TOL = 0.4, 6.0, 32, 1e-7


def silicon():
    crystal = bulk("Si", "diamond", a=5.43, cubic=True) * 16
    atoms = crystal.copy()
    atoms.rattle(0.02, seed=0)
    graph, *_ = build_graph([atoms], RMAX + 0.012, lambda z: np.zeros(len(z), dtype=np.int32))

    def distance(x):
        return np.linalg.norm(x[graph.receiver] - x[graph.sender] + graph.shifts, axis=1)

    ideal = distance(crystal.positions)
    r = distance(atoms.positions + np.random.default_rng(29).uniform(-0.003, 0.003, atoms.positions.shape))
    active = r < RMAX
    return r[active], ideal[active].round(4)


def hermite_error(x, dx, values, slopes, scale, valid):
    """Max sampled scaled error per output, including physical derivatives."""
    width = x[:, 1:2] - x[:, :1]
    a = values[:, 0]
    b = slopes[:, 0] * width / dx[:, :1]
    end = slopes[:, 1] * width / dx[:, 1:2]
    change = values[:, 1] - a
    c, d = 3 * change - 2 * b - end, b + end - 2 * change
    error = np.zeros_like(scale)
    for j in range(2, 5):
        t = (x[:, j:j + 1] - x[:, :1]) / width
        y = a + t * (b + t * (c + t * d))
        dy = (b + t * (2 * c + t * 3 * d)) * dx[:, j:j + 1] / width
        diff = np.maximum(abs(y - values[:, j]), 0.1 * abs(dy - slopes[:, j]))
        error = np.maximum(error, diff[valid[:, j]].max(axis=0, initial=0))
    return error / scale


def fit(path, mapped):
    program = Program.load(path)
    ref = ReferenceExecutor(program)
    op, = [op for op in program.ops if op.op == "radial"]
    transform = op.attrs["transform"]
    si = program.meta["atomic_numbers"].index(14)
    if op.attrs["cutoff"]["r_max"] != RMAX or transform["type"] != ("agnesi" if mapped else "none"):
        raise ValueError("Expected a 6 Å MP-0 or MPA-0 model in the indicated order")

    def evaluate(r):
        v = torch.as_tensor(r.ravel(), dtype=torch.float64)
        ids = torch.zeros(len(v), dtype=torch.long)
        species = torch.tensor([si])

        def radial(x):
            return ref.op_radial(op, {"r": x}, species, ids, ids)

        return tuple(t.numpy().reshape(*r.shape, -1) for t in torch.func.jvp(radial, (v,), (torch.ones_like(v),)))

    def agnesi(r):
        u = r / transform["radii"][si]
        q, p = transform["q"], transform["p"]
        power = u ** (q - p)
        f = transform["a"] * u**q / (1 + power)
        x = 1 / (1 + f)
        return x, -x**2 * f * (q - (q - p) * power / (1 + power)) / r

    values, _ = evaluate(RMIN + (RMAX - RMIN) * (np.arange(600) + 0.5) / 600)
    scale = abs(values).max(axis=0)
    scale = np.maximum(scale, scale.max() * 1e-6)
    last = [g for g in op.attrs["groups"] if g["ncol"] > 1][-1]
    columns = slice(last["col"], last["col"] + last["ncol"])
    counts = {"shared": [], "last_conv": []}
    if mapped:
        counts["agnesi"] = []
    for segment in range(NSEG):
        picked = {}
        for exponent in range(2, 13):
            n = 2**exponent
            # Include the last interval even if the stride skips it.
            idx = np.unique(np.r_[np.arange(0, n, max(1, n // 64)), n - 1])
            r = (segment + (idx[:, None] + [0, 1, 0.25, 0.5, 0.75]) / n) * RMAX / NSEG
            r = r[r[:, 1] >= RMIN].clip(1e-4, RMAX * (1 - 1e-12))
            if not len(r):
                picked = dict.fromkeys(counts, n)
                break
            y, dy = evaluate(r)
            error = hermite_error(r, np.ones_like(r), y, dy, scale, r >= RMIN)
            if error.max() <= TOL:
                picked.setdefault("shared", n)
            if error[columns].max() <= TOL:
                picked.setdefault("last_conv", n)
            if mapped and "agnesi" not in picked:
                if hermite_error(*agnesi(r), y, dy, scale, r >= RMIN).max() <= TOL:
                    picked["agnesi"] = n
            if len(picked) == len(counts):
                break
        for key in counts:
            if key not in picked:
                raise ValueError(f"{key} did not meet the sampled tolerance in segment {segment}")
            counts[key].append(picked[key])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mp0")
    parser.add_argument("mpa0")
    args = parser.parse_args()
    r, shell = silicon()
    segment = (r * NSEG / RMAX).astype(int)
    print("shells (Å), active edges", np.unique(shell, return_counts=True))
    for model, path in [("MP-0", args.mp0), ("MPA-0", args.mpa0)]:
        for label, sizes in fit(path, model == "MPA-0").items():
            offsets = np.r_[0, np.cumsum(sizes)]
            local = ((r * NSEG / RMAX - segment) * np.array(sizes)[segment]).astype(int)
            rows = offsets[segment] + local
            print(model, label, "intervals", sum(sizes), sizes)
            print("distinct rows", len(np.unique(rows)), "by shell",
                  [len(np.unique(rows[shell == value])) for value in np.unique(shell)])


if __name__ == "__main__":
    main()
