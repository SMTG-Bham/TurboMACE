"""Audit signed column merges from a trusted export and write Lean input."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/turbomace/export"))
from _symcon import merge_columns  # noqa: E402


def certify(index, values, weights, exact):
    reduced, coeff, packed, steps = merge_columns(index, values, weights, exact=exact)
    if not steps:
        return []

    # Express all binary64 coefficients in this block at a common power-of-two scale.
    scale = max(float(v).as_integer_ratio()[1] for v in values)
    columns = [[] for _ in range(weights.shape[1])]
    for (out, mono, k), v in zip(index.tolist(), values.tolist(), strict=True):
        n, d = v.as_integer_ratio()
        columns[k].append(dict(out=out, mono=mono, coeff=n * (scale // d)))

    live = dict(enumerate(weights.swapaxes(0, 1).copy()))
    pairs = []
    rounded = 0
    for j, k, subtract in steps:
        pairs.append(dict(left=columns[j], right=columns[k], subtract=subtract))
        a, b = live[j], live.pop(k)
        for i, (x, y) in enumerate(zip(a.flat, b.flat)):
            total = Fraction(float(x)) + Fraction(float(-y if subtract else y))
            result = float(total)
            if total != result:
                if exact:
                    raise ValueError("inexact sum in exact mode")
                rounded += 1
            a.flat[i] = result

    # Rebuild the output from the surviving original columns independently.
    remap = {k: j for j, k in enumerate(live)}
    expected = [(o, m, remap[k], v) for (o, m, k), v in zip(index.tolist(), values) if k in live]
    actual = [(*row, v) for row, v in zip(reduced.tolist(), coeff, strict=True)]
    if expected != actual or not np.array_equal(np.stack(list(live.values()), axis=1), packed):
        raise ValueError("incorrect retained terms or packed weights")
    saved = weights.nbytes + index.nbytes + values.nbytes - packed.nbytes - reduced.nbytes - coeff.nbytes
    print(f"K {len(columns)} -> {len(live)}, terms {len(index)} -> {len(reduced)}, "
          f"{rounded} rounded sums, {saved} bytes saved")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("exact", "fp64"), default="exact")
    args = parser.parse_args()
    pairs = []
    with safe_open(args.model, framework="numpy") as f:
        for op in json.loads(f.metadata()["turbomace"])["ops"]:
            if op["op"] == "symcon":
                for b in range(len(op["attrs"]["blocks"])):
                    tensors = [f.get_tensor(op["params"][f"{role}{b}"]) for role in ("uidx", "uval", "w")]
                    pairs.extend(certify(*tensors, exact=args.mode == "exact"))
    print(f"{len(pairs)} merges")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(pairs, file)


if __name__ == "__main__":
    main()
