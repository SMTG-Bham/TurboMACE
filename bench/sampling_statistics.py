"""Seeded local Metropolis tests of native sampling updates on finite CV grids."""

from types import SimpleNamespace

import numpy as np
import torch
from ase.units import kB
from turbomace.cv import Distance
from turbomace.md import OPES, Metadynamics

KT = 300 * kB
DEPOSITS = 512
SEEDS = (730, 731, 732)


def landscape(case):
    # Midpoints avoid ambiguity about the dividing surface x=0.
    x = (np.arange(30) - 14.5) / 10
    axes = [x, np.arange(-6, 7) / 5] if case == "surface" else [x]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = grid.reshape(-1, len(axes))
    x = points[:, 0]
    u = (12 if case.startswith("opes") else 5) * (1 - x**2) ** 2 + 0.6 * x
    if len(axes) == 2:
        u += 3 * (points[:, 1] - 0.45 * x) ** 2

    # Symmetric rectangular proposals. Attempts outside the grid stay put.
    shape = grid.shape[:-1]
    shifts = [np.arange(-4, 5)] + [np.arange(-2, 3)] * (len(shape) - 1)
    delta = np.stack(np.meshgrid(*shifts, indexing="ij"), axis=-1)
    index = np.indices(shape).reshape(len(shape), -1).T
    dest = index[:, None] + delta.reshape(-1, len(shape))
    outside = ((dest < 0) | (dest >= shape)).any(-1)
    moves = np.ravel_multi_index(dest.T, shape, mode="clip").T
    moves[outside] = np.nonzero(outside)[0]
    return points, u, moves


def advance(rng, site, moves, energy, steps):
    proposals = rng.integers(moves.shape[1], size=(steps, len(site)))
    noise = rng.exponential(size=proposals.shape)
    for choice, threshold in zip(proposals, noise):
        new = moves[site, choice]
        site = np.where(energy[new] - energy[site] < threshold, new, site)
        yield site


def train(case, walkers, points, u, moves, rng):
    w, d = walkers, points.shape[1]
    cvs = [Distance(0, i + 1) for i in range(d)]
    options = {"capacity": DEPOSITS, "walkers": [0] * w}
    if case.startswith("opes"):
        bias = OPES(
            cvs,
            0.08,
            300,
            20,
            (50 if case == "opes50" else 20) * KT,
            1,
            fixed=True,
            **options,
        )
    else:
        bias = Metadynamics(cvs, [0.16, 0.28][:d], 0.5 * KT, 300, 10, 1, **options)
    pos = torch.zeros((w * (d + 1), 3), dtype=torch.float64)
    batch = SimpleNamespace(
        S=w,
        pos=pos,
        cell=torch.eye(3, dtype=pos.dtype).repeat(w, 1, 1),
        offsets=np.arange(w + 1) * (d + 1),
        system=torch.arange(w).repeat_interleave(d + 1),
        items=[SimpleNamespace(index=i, pbc=np.zeros(3, bool)) for i in range(w)],
    )
    rounds = DEPOSITS // w
    bias.start(w, 0, rounds, 1.0)
    state = bias.init_state(batch)
    batch.comp_state = [state]
    bound = bias.bind(batch)
    distances = torch.from_numpy(points + 2).expand(w, -1, -1)
    site = np.full(w, u.argmin())
    for step in range(1, rounds + 2):
        v = bound.potential(distances, state, step)[0] / KT
        if step > rounds:
            break
        for next_site in advance(rng, site, moves, u + v[0].numpy(), 12):
            site = next_site
        pos.view(w, d + 1, 3)[:, 1:, 0] = distances[0, site]
        batch.step = step
        energy = pos.new_zeros(w)
        bound.apply(batch, step, energy, torch.zeros_like(pos), None)
        torch.testing.assert_close(energy / KT, v[torch.arange(w), site])
    torch.testing.assert_close(state["count"], pos.new_full((w,), DEPOSITS))
    torch.testing.assert_close(bound.data, bound.data[:1].expand_as(bound.data))
    torch.testing.assert_close(v, v[:1].expand_as(v))
    return v[0].numpy()


def sample(rng, x, moves, u, v):
    start = np.full(256, u.argmin())
    hist = np.zeros_like(u)
    crossings = 0
    left = x[start] < 0
    for i, site in enumerate(advance(rng, start, moves, u + v, 10240)):
        # Count completed passages between cores, excluding saddle recrossings.
        now = np.where(abs(x[site]) >= 0.65, x[site] < 0, left)
        if i >= 2048:
            crossings += np.count_nonzero(left != now)
            hist += np.bincount(site, minlength=len(u))
        left = now
    return hist * np.exp(v - v.max()), crossings


def measure(case, walkers, seed):
    points, u, moves = landscape(case)
    x = points[:, 0]
    rng = np.random.default_rng(seed)
    v = train(case, walkers, points, u, moves, rng)
    weights, crossings = sample(rng, x, moves, u, v)
    control = sample(np.random.default_rng(seed), x, moves, u, np.zeros_like(u))[1]

    def gap(p):
        return np.log(p[x < 0].sum() / p[x > 0].sum())

    mask = u - u.min() <= (13 if case.startswith("opes") else 6)
    residual = -np.log(weights[mask]) - u[mask]
    error = residual - residual.mean()
    return (
        gap(np.exp(-u)),
        gap(weights),
        np.sqrt(np.mean(error**2)),
        abs(error).max(),
        crossings,
        control,
    )


def main():
    torch.set_num_threads(1)
    print("case W seed exact gap rms max passages control")
    passed = True
    for case in ("well", "surface", "opes", "opes50"):
        for walkers in (1,) if case == "surface" else (1, 4, 16):
            for seed in SEEDS:
                row = measure(case, walkers, seed)
                print(
                    case,
                    walkers,
                    seed,
                    *(f"{n:.5f}" for n in row[:4]),
                    *row[4:],
                    flush=True,
                )
                exact, gap, _, worst, biased, control = row
                passed &= abs(exact - gap) < 0.5 and worst < 0.5 and biased > control
    if not passed:
        raise SystemExit("sampling validation failed")


if __name__ == "__main__":
    main()
