"""Diagnostics for 300 K in the 50 ps and matched-start OFF23 water runs."""

import argparse
from pathlib import Path

import numpy as np
from ase.units import kB
from scipy.stats import t, ttest_ind

from .expanded_long_analysis import load_series

KT = kB * 300
SLOPES = 1 / (kB * np.array([290.0, 300.0, 310.0])) - 1 / KT


def normalized(a):
    w = np.exp(a - a.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def original(folder):
    x, w = load_series(folder / "temperature-73300.npz")
    y, _ = load_series(folder / "temperature-73302.npz")
    a, b = (x * w[1]).sum(axis=1), y.mean(axis=1)
    print(
        "Original 300 K means, raw gap, reweighting shift, final gap",
        a.mean(),
        b.mean(),
        x.mean() - y.mean(),
        a.mean() - x.mean(),
        a.mean() - b.mean(),
    )
    print("Weight ESS (ignores time correlations)", (1 / (w[1] ** 2).sum(1)).min())
    p = ttest_ind(a, b, equal_var=False).pvalue
    print("Welch p, Bonferroni bound for six comparisons", p, min(6 * p, 1))
    loo = np.concatenate(
        [
            ((a.sum() - a) / (len(a) - 1) - b.mean()),
            (a.mean() - (b.sum() - b) / (len(b) - 1)),
        ]
    )
    print("Remove one trajectory, range", loo.min(), loo.max())
    for start in (0, 2000, 4000, 6000):
        weights = w[1, :, start:]
        delta = (x[:, start:] * weights).sum(1) / weights.sum(1) - y[:, start:].mean(1)
        print("Original discard ps", 10 + start / 200, "gap", delta.mean())
    for i, slope in enumerate(SLOPES):
        u, _ = load_series(folder / f"temperature-{73301 + i}.npz")
        reverse = normalized((u - u.mean()) * slope)
        means = (reverse * u).sum(axis=1)
        print(
            "NVT",
            290 + 10 * i,
            "to 300 K, mean and SE",
            means.mean(),
            means.std(ddof=1) / np.sqrt(len(means)),
        )
        expected = normalized(np.log(w[1]) - slope * (x - x.mean()))
        np.testing.assert_allclose(w[i], expected, rtol=1e-9, atol=0)


def replay(logs):
    """Direct running sums, centered to avoid exponentiating the cell energy offset."""
    u = logs["U"]
    np.testing.assert_array_equal(
        logs["step"], np.broadcast_to(10 * np.arange(u.shape[1]), u.shape)
    )
    # The initial observation period ends at step 1000, then update every 20.
    offset = u[:, :1]
    boltzmann = np.exp(-(u - offset)[:, :, None] * SLOPES)
    sums = boltzmann[:, 2:101:2].mean(axis=1)
    total = np.ones(len(u))
    count = 1
    bias = np.zeros_like(u)
    normalizer = np.zeros_like(u)
    for j in range(101, u.shape[1]):
        mix = (boltzmann[:, j] / sums).mean(axis=1) * total
        bias[:, j] = -KT * np.log(mix)
        normalizer[:, j] = KT * np.log(total / count)
        if j % 2 == 0:
            total += 1 / mix
            sums += boltzmann[:, j] / mix[:, None]
            count += 1
    df = KT * (offset * SLOPES - np.log(sums / total[:, None]))
    return bias, df, normalizer


def paired(folder):
    def join(kind):
        return np.concatenate([np.load(folder / f"{kind}-{i}.npy") for i in range(2)])

    def expanded(field):
        return np.concatenate(
            [np.load(folder / f"expanded-{i}.npz")[field] for i in range(2)]
        )

    warm = join("warm")
    for field in ("energy", "temperature"):
        print(
            "Preparation",
            field,
            "2 ps windows",
            warm[field][:, 1:].reshape(16, 10, -1).mean((0, 2)),
        )
    direct, control, logs = join("direct"), join("control"), expanded("logs")
    np.testing.assert_array_equal(direct["step"], logs["step"])
    np.testing.assert_array_equal(logs["step"][:, -1], 100000)
    np.testing.assert_array_equal(control["step"][:, -1], 4000)
    np.testing.assert_allclose(
        logs["U"][:, 0], direct["energy"][:, 0], rtol=0, atol=1e-9
    )
    bias, df, rct = replay(logs)
    print(
        "Max error in bias, final offsets, logged U, control bias, control U",
        np.max(abs(logs["bias"] - bias)),
        np.max(abs(expanded("df") - df)),
        np.max(abs(logs["U"] - logs["energy"])),
        np.max(abs(control["bias"])),
        np.max(abs(control["U"] - direct["energy"][:, : control.shape[1]])),
    )
    keep = slice(2001, None)
    x, y, w = logs["U"][:, keep], direct["energy"][:, keep], expanded("weights")
    print(
        "Max relative weight residual",
        np.max(abs(normalized(bias[:, keep] / KT) / w - 1)),
    )
    print(
        "Temperature means",
        logs["temperature"][:, keep].mean(),
        direct["temperature"][:, keep].mean(),
    )
    ref = (w * x).sum(axis=1)
    alt = normalized((bias[:, keep] - rct[:, keep]) / KT)
    print("Weighted and direct means", ref.mean(), y.mean())
    for name, estimates in [("expanded", ref), ("direct", y.mean(axis=1))]:
        print(
            name,
            "SE and batch means",
            estimates.std(ddof=1) / np.sqrt(len(estimates)),
            estimates.reshape(2, 8).mean(axis=1),
        )
    print(
        "Reweighting shift, rct sensitivity",
        ref.mean() - x.mean(),
        (alt * x).sum(axis=1).mean() - ref.mean(),
    )
    for name, s in [
        ("full", slice(None)),
        ("first", slice(None, 4000)),
        ("last", slice(4000, None)),
    ]:
        delta = (w[:, s] * x[:, s]).sum(axis=1) / w[:, s].sum(axis=1) - y[:, s].mean(
            axis=1
        )
        se = delta.std(ddof=1) / np.sqrt(len(delta))
        margin = se * t.ppf(0.975, len(delta) - 1)
        print(
            name,
            "paired gap, SE, 95% limits, batch means",
            delta.mean(),
            se,
            delta.mean() - margin,
            delta.mean() + margin,
            delta.reshape(2, 8).mean(axis=1),
        )
    print("5 ps block means")
    for raw, weights in [(x, w), (y, np.ones_like(y))]:
        print(
            (
                (raw * weights).reshape(16, 8, -1).sum(2)
                / weights.reshape(16, 8, -1).sum(2)
            ).mean(0)
        )
    np.testing.assert_allclose(logs["bias"], bias, atol=1e-8, rtol=0)
    np.testing.assert_allclose(expanded("df"), df, atol=1e-8, rtol=0)
    np.testing.assert_allclose(normalized(bias[:, keep] / KT), w, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(control["bias"], 0)
    np.testing.assert_array_equal(control["U"], direct["energy"][:, : control.shape[1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("paired", type=Path, nargs="?")
    args = parser.parse_args()
    original(args.original)
    if args.paired:
        paired(args.paired)
