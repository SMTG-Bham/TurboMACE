"""Write Lean input comparing two trusted .tmace programs before and after factor_symcon."""

import argparse
from collections import Counter
import json
from pathlib import Path

from safetensors import safe_open


def terms(file, mono_key, index_key, count):
    mono = file.get_tensor(mono_key)
    index = file.get_tensor(index_key)
    if len(mono) != count or mono.dtype.kind != "i" or index.dtype.kind != "i":
        raise ValueError("invalid integer table")
    rows = []
    seen = set()
    for row in mono.tolist():
        t = tuple(i for i in row if i >= 0)
        if (not t or row != list(t) + [-1] * (len(row) - len(t)) or t in seen
                or (len(t) > 1 and t[:-1] not in seen)):
            raise ValueError("invalid monomial tree")
        rows.append(t)
        seen.add(t)
    result = []
    for out, m, k in index.tolist():
        if not 0 <= m < count:
            raise ValueError("invalid monomial index")
        result.append(dict(out=out, k=k, factors=rows[m]))
    return result


def compare(left, right):
    a, b = [json.loads(f.metadata()["turbomace"]) for f in (left, right)]
    uses = Counter(key for op in a["ops"] for key in op["params"].values())
    editable = set()
    blocks = []
    for old, new in zip(a["ops"], b["ops"], strict=True):
        if old["op"] != "symcon":
            continue
        for i, block in enumerate(old["attrs"]["blocks"]):
            m, u = [old["params"][f"{role}{i}"] for role in ("mono", "uidx")]
            if uses[m] == uses[u] == 1:
                editable.update((m, u))
            count = new["attrs"]["blocks"][i]["n_mono"]
            blocks.append(dict(before=terms(left, m, u, block["n_mono"]), after=terms(right, m, u, count)))
            block["n_mono"] = count
    if a != b or set(left.keys()) != set(right.keys()) or not blocks:
        raise ValueError("expected matching programs with symmetric contractions")
    for key in set(left.keys()) - editable:
        x, y = left.get_tensor(key), right.get_tensor(key)
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            raise ValueError(f"changed tensor {key}")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with safe_open(args.before, framework="numpy") as left, safe_open(args.after, framework="numpy") as right:
        blocks = compare(left, right)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(blocks, out)


if __name__ == "__main__":
    main()
