"""Produce Lean input from a trusted, pre-compaction .tmace file."""

import argparse
import json
from pathlib import Path
import sys

from safetensors import safe_open

# Use the checkout's exporter without importing torch or a native engine.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/turbomace/export"))
from _symcon import compact_symcon  # noqa: E402


def terms(index):
    return [dict(out=o, m=m, k=k) for o, m, k in index.tolist()]


def certificate(mono, index, weights):
    compact, remapped, packed, ms, ks = compact_symcon(mono, index, weights)
    # The Lean theorem assumes the selected rows are copied verbatim.
    for old, new, selector, axis in ((mono, compact, ms, 0), (weights, packed, ks, 1)):
        selected = old.take(selector, axis=axis)
        if (selected.shape != new.shape or selected.dtype != new.dtype
                or selected.tobytes() != new.tobytes()):
            raise ValueError("selected data changed")
    rows = set()
    for row in compact.tolist():
        path = tuple(i for i in row if i >= 0)
        if not path or path in rows or (len(path) > 1 and path[:-1] not in rows):
            raise ValueError("invalid monomial tree")
        rows.add(path)
    print(f"monomials {len(mono)} -> {len(compact)}, weights {weights.shape[1]} -> {packed.shape[1]}, "
          f"{len(index)} terms, {mono.nbytes + weights.nbytes - compact.nbytes - packed.nbytes} bytes saved")
    return dict(monos=ms.tolist(), weights=ks.tolist(), before=terms(index), after=terms(remapped))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blocks = []
    with safe_open(args.model, framework="numpy") as f:
        for op in json.loads(f.metadata()["turbomace"])["ops"]:
            if op["op"] == "symcon":
                for b in range(len(op["attrs"]["blocks"])):
                    blocks.append(certificate(*(f.get_tensor(op["params"][f"{role}{b}"])
                                                for role in ("mono", "uidx", "w"))))
    if not blocks:
        parser.error("no symmetric contractions")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(blocks, file)


if __name__ == "__main__":
    main()
