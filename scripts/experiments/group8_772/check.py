"""Compare energy, forces and strain arrays from two run.py --validate --save prefixes."""

import argparse
from pathlib import Path

import numpy as np


def compare(ref, candidate):
    errors = {}
    with np.load(ref) as x, np.load(candidate) as y:
        assert set(x.files) == set(y.files) and x.files
        for k in x.files:
            a, b = x[k], y[k]
            assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            peak = float(np.max(np.abs(a - b)))
            # Existing fp32 convolution tests scale each output independently.
            assert peak <= 2e-5 * max(1.0, float(np.abs(a).max())), (candidate, k, peak)
            if k.endswith("energy"):
                assert np.array_equal(a, b), (candidate, k)
            errors[k] = peak
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    refs = sorted(args.reference.parent.glob(args.reference.name + "-*.npz"))
    if not refs:
        p.error("no reference outputs")
    for ref in refs:
        test = args.candidate.parent / (args.candidate.name + ref.name[len(args.reference.name):])
        print(test, compare(ref, test))


if __name__ == "__main__":
    main()
