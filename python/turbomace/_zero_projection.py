"""Remove angular channels killed by an exactly zero CUDA float32 projection."""

from dataclasses import replace

import numpy as np


def prune_zero_projection(program):
    """Build a private lowering view for conv -> linear -> scalar symcon.

    Require a one-to-one path from each convolution instruction to its linear
    weight. If all nonscalar weights round to zero, their outputs and every
    contraction monomial containing them vanish. The scalar paths keep their
    original order and radial offsets. Keep the source program untouched.
    """
    ops = program.ops
    for i in range(len(ops) - 2):
        c, l, s = ops[i:i + 3]
        if (c.op, l.op, s.op) != ("conv", "linear", "symcon"):
            continue
        if l.inputs != [c.output] or s.inputs != [l.output] or len(c.inputs) != 3:
            continue
        if any(sum(op.inputs.count(name) for op in ops) != 1 for name in (c.output, l.output)):
            continue
        if (set(l.attrs) != {"irreps_in", "irreps_out", "paths"}
                or set(s.params) != {"mono0", "uidx0", "uval0", "w0"}):
            continue
        ir = l.attrs["irreps_out"]
        ins = c.attrs["instructions"]
        paths = l.attrs["paths"]
        if (len(ir) < 2 or ir[0][1:] != [0, 1] or any(b[1] == 0 for b in ir[1:])
                or s.attrs["irreps_in"] != ir or len(s.attrs["blocks"]) != 1
                or s.attrs["irreps_out"] != ir[:1] or s.attrs["blocks"][0]["L"] != 0
                or c.attrs["irreps_out"] != l.attrs["irreps_in"]
                or len(ins) != len(paths) or len(ins) != len(l.attrs["irreps_in"])
                or any(t["out_block"] != j or paths[j][0] != j for j, t in enumerate(ins))
                or set(c.params) != {f"{k}{j}" for j in range(len(ins)) for k in ("cg_idx", "cg_val")}
                or set(l.params) != {f"w{j}" for j in range(len(paths))}):
            continue
        n = sum(y == 0 for x, y in paths)
        if (not 0 < n < len(paths) or any(y != 0 for x, y in paths[:n])
                or any(y < 1 or y >= len(ir) for x, y in paths[n:])):
            continue
        for j in range(n, len(paths)):
            w = program.tensors[l.params[f"w{j}"]]
            if w.shape != (l.attrs["irreps_in"][j][0], ir[paths[j][1]][0]):
                break
            # No numerical threshold. Even a single surviving subnormal prevents pruning.
            with np.errstate(under="ignore", over="ignore"):
                if w.astype(np.float32).any():
                    break
        else:
            mono, idx, val = (program.tensors[s.params[key]] for key in ("mono0", "uidx0", "uval0"))
            if (mono.ndim != 2 or idx.ndim != 2 or idx.shape[1] != 3 or val.shape != (len(idx),)
                    or (mono < -1).any() or (idx[:, 1] < 0).any() or (idx[:, 1] >= len(mono)).any()):
                continue
            keep = (mono <= 0).all(axis=1)  # scalar component is 0, padding is -1
            selected = keep[idx[:, 1]]
            if not selected.any():
                continue
            new_idx = idx[selected].copy()
            new_idx[:, 1] = (np.cumsum(keep) - 1)[new_idx[:, 1]]
            p = replace(program, tensors=program.tensors.copy(), ops=ops.copy())
            params = s.params.copy()
            for key, data in (("mono0", mono[keep]), ("uidx0", new_idx), ("uval0", val[selected])):
                params[key] = p.add_tensor(key, data, dtype=data.dtype)
            p.ops[i] = replace(c, attrs=dict(c.attrs, instructions=ins[:n], irreps_out=c.attrs["irreps_out"][:n]),
                               params={f"{k}{j}": c.params[f"{k}{j}"] for j in range(n) for k in ("cg_idx", "cg_val")})
            p.ops[i + 1] = replace(l, attrs=dict(l.attrs, paths=paths[:n], irreps_in=l.attrs["irreps_in"][:n],
                                                 irreps_out=ir[:1]),
                                   params={f"w{j}": l.params[f"w{j}"] for j in range(n)})
            p.ops[i + 2] = replace(s, attrs=dict(s.attrs, irreps_in=ir[:1], n_comp=1,
                                                 blocks=[dict(s.attrs["blocks"][0], n_mono=int(keep.sum()))]),
                                   params=params)
            return p
    return program
