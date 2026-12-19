"""Compare independent expanded and direct averages from bench.expanded_long."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t


def load_series(path):
    with np.load(path) as data:
        return data["values"], data["weights"]


def block_error(x, weights, blocks):
    """SE of the mean of eight ratios from delete-one-block jackknifes."""
    n = x.shape[0]
    weights = weights / weights.sum(axis=1, keepdims=True)
    mass = weights.reshape(n, blocks, -1).sum(axis=-1)
    sums = (x * weights).reshape(n, blocks, -1).sum(axis=-1)
    leave_out = (sums.sum(axis=1, keepdims=True) - sums) / (1 - mass)
    return np.sqrt((blocks - 1) * leave_out.var(axis=1).sum()) / n


def compare(x, w, y):
    # For each run, normalize weights separately over the selected window.
    a = (w * x).sum(axis=1) / w.sum(axis=1)
    b = y.mean(axis=1)
    se_a = a.var(ddof=1) / len(a)
    se_b = b.var(ddof=1) / len(b)
    se = np.sqrt(se_a + se_b)
    df = (se_a + se_b) ** 2 / (se_a**2 / (len(a) - 1) + se_b**2 / (len(b) - 1))
    delta = a.mean() - b.mean()
    radius = t.ppf(0.975, df) * se
    return a.mean(), b.mean(), delta, se, delta - radius, delta + radius


def report(folder, mode):
    base, targets = (
        (73300, [290, 300, 310])
        if mode == "temperature"
        else (73310, [0.05, 0.10, 0.15])
    )
    x, weights = load_series(folder / f"{mode}-{base}.npz")
    print(
        mode,
        "expanded direct delta SE lower upper | 1, 2, 5, 10 ps block SE | first/last 20 ps delta",
    )
    for i, target in enumerate(targets):
        y, ones = load_series(folder / f"{mode}-{base + i + 1}.npz")
        w = weights[i]
        errors = [
            np.hypot(block_error(x, w, n), block_error(y, ones, n))
            for n in (40, 20, 8, 4)
        ]
        halves = [
            compare(x[:, s], w[:, s], y[:, s])[2]
            for s in (slice(0, 4000), slice(4000, None))
        ]
        print(target, *(f"{z:.5f}" for z in (*compare(x, w, y), *errors, *halves)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for mode in ("temperature", "pressure"):
        report(args.folder, mode)
