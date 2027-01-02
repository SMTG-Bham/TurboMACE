"""Remove angular channels killed by a projection that is zero in float32.

prune_zero_projection and flush_tiny_weights have a C++ counterpart for hosts without Python, drop_dead_weights in
cpp/src/common/tmace_reader.cpp. Change both together: tests/export/test_tmace_reader.py compares them.
"""

from dataclasses import replace

import numpy as np

from ._env import env_str


def _fp32_live(w):
    """Test round-to-nearest-even without flushing representable subnormals."""
    if w.dtype.kind == "f" and w.itemsize == 4:
        # Arithmetic (including a comparison with zero) can treat a stored
        # fp32 subnormal as zero when the caller enabled denormal flushing.
        bits = w.view(np.dtype("u4").newbyteorder(w.dtype.byteorder))
        return (bits & 0x7fff_ffff) != 0
    # Half the smallest positive fp32 is normal in float64. The exact tie
    # rounds to zero. Keep non-finite inputs visible to the full path.
    return ~(np.abs(w.astype(np.float64, copy=False)) <= 2.0**-150)


def _activation_scales(attrs):
    # Each activation is a separate factor, even when an MLP stores them in one list.
    for spec in (attrs.get("act_scalars"), attrs.get("act_gates")):
        if spec is not None:
            yield spec["cst"]
    for block in (attrs, *attrs.get("groups", ())):
        for spec in block.get("acts", ()):
            if spec is not None:
                yield spec["cst"]


def _radial_scale(op, peaks):
    """Multiply successive scales and take the maximum at sums and parallel branches."""
    if op.op == "edge_mlp":
        product = 1.0
        for j, act in enumerate(op.attrs["acts"]):
            product *= peaks.get("w_r" if j == 0 else f"w{j}", 1.0)
            if act is not None:
                product *= max(1.0, abs(float(act["cst"])))
        return product

    largest = 1.0
    for i, group in enumerate(op.attrs["groups"]):
        prefix = f"g{i}_"
        # Source and target tables are concatenated with the basis.
        product = max(peaks.get(prefix + "src", 1.0), peaks.get(prefix + "tgt", 1.0))
        for j, act in enumerate(group["acts"]):
            product = max(product * peaks.get(prefix + f"w{j}", 1.0), peaks.get(prefix + f"b{j}", 1.0))
            product = max(product * peaks.get(prefix + f"lng{j}", 1.0), peaks.get(prefix + f"lnb{j}", 1.0))
            if act is not None:
                product *= max(1.0, abs(float(act["cst"])))
        largest = max(largest, product)
    return largest


def rescaled(program):
    """Screen fp64 programs with large factors before discarding tiny ones.

    A factor of 2**97 brings 2**-150 up to half an ulp at one. Count
    amplifications on either side of the small weight, including scales
    split across maps. A separate check follows scales along the graph,
    including repeated uses of a feature in a monomial. Neither check
    bounds activations or derivatives.
    """
    gain = 1.0
    paths = {}
    for op in program.ops:
        largest = 1.0
        peaks = {}
        for key, name in op.params.items():
            w = program.tensors[name]
            if w.dtype.kind == "f" and w.size:
                # Two reductions avoid a temporary as large as the tensor.
                peak = max(-float(w.min()), float(w.max()))
                peaks[key] = max(peak, 1.0)
                largest = max(largest, peak)
                gain *= max(peak, 1.0)
                if not gain < 2.0**97:  # also keep nonfinite inputs visible
                    return True
        for key in ("scale", "scales", "cst"):
            if key in op.attrs:
                peak = float(np.max(np.abs(op.attrs[key]), initial=0.0))
                largest = max(largest, peak)
                gain *= max(peak, 1.0)
                if not gain < 2.0**97:
                    return True
        for scale in _activation_scales(op.attrs):
            largest = max(largest, abs(float(scale)))
            gain *= max(abs(float(scale)), 1.0)
            if not gain < 2.0**97:
                return True

        if op.op in ("radial", "edge_mlp"):
            largest = max(largest, _radial_scale(op, peaks))

        # A sum selects the larger input scale. A convolution multiplies
        # its inputs. The padded monomial width bounds the polynomial degree.
        inputs = [paths.get(x, 1.0) for x in op.inputs]
        if op.op == "conv":
            for factor in inputs:
                largest *= factor
        else:
            upstream = max(inputs, default=1.0)
            largest *= upstream
            if op.op == "symcon" and upstream > 1:
                width = max((program.tensors[v].shape[1] for k, v in op.params.items()
                             if k.startswith("mono")), default=1)
                for _ in range(1, width):
                    largest *= upstream
                    if not np.isfinite(largest):
                        return True
        paths[op.output] = largest
    peak = max(paths.values(), default=1.0)
    if peak < 2.0**97:
        return False
    if not np.isfinite(peak):
        return True
    # A deep path can exceed the threshold even if all omitted weights
    # are far smaller than 2**-150. Check their actual magnitudes then.
    for op in program.ops:
        if op.op in ("linear", "elem_linear", "symcon"):
            for key, name in op.params.items():
                w = program.tensors[name]
                if key.startswith("w") and w.dtype.kind == "f":
                    a = np.abs(w)
                    tiny = float(np.max(a, where=a <= 2.0**-150, initial=0.0))
                    if peak * tiny >= 2.0**-53:
                        return True
    return False


def flush_tiny_weights(program, *, enabled=None):
    """Set weights that round to zero in float32 to zero, in a private lowering view for a float64 CPU engine.

    Weight decay leaves weights of 1e-90 to 1e-130 behind channels that training did not use. Products of three
    of them are subnormal, which a CPU computes 10 to 100 times slower. Each weight of at most 2**-150 is 30 orders
    of magnitude below the rounding of a sum with weights of one (docs/guide/compute.md links the proof).
    TM_FLUSH_SUBNORMAL=0 keeps them, like the subnormal weights that an engine sets to zero itself.
    """
    if enabled is None:
        enabled = not env_str("TM_FLUSH_SUBNORMAL").startswith("0")
    if not enabled:
        return program
    tensors = program.tensors.copy()
    for op in program.ops:
        if op.op not in ("linear", "elem_linear", "symcon"):
            continue
        for key, name in op.params.items():
            w = program.tensors[name]
            if key[0] == "w" and w.dtype.kind == "f":
                tiny = (w != 0) & ~_fp32_live(w)
                if tiny.any():
                    tensors[name] = np.where(tiny, 0.0, w)
    return program if all(tensors[k] is v for k, v in program.tensors.items()) else replace(program, tensors=tensors)


def prune_zero_projection(program, double=False):
    """Build a private lowering view for conv -> linear -> scalar symcon.

    Require a one-to-one path from each convolution instruction to its linear
    weight. If all nonscalar weights round to zero in float32, their outputs and
    every contraction monomial containing them vanish. The scalar paths keep their
    original order and radial offsets. Keep the source program untouched.

    With double, for a float64 engine, the weights do not vanish, but none is above
    2**-150. Then also require two of the killed components in every dropped monomial,
    as a scalar has from rotations. Every dropped term of the energy and of its
    derivatives has two such weights as factors, so it is at most 2**-300 of what a term
    with weights of one would be (docs/guide/compute.md links the proof). The weights of
    MACE-MP-0 are below 1e-96, and its energies, forces and stresses keep all their bits.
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
            if _fp32_live(w).any():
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
            if double and ((mono > 0).sum(axis=1)[idx[~selected, 1]] < 2).any():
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


def trim_radial_suffix(program):
    """Drop unread final projection columns after pruning, for exact radial evaluation.

    Inspect every reader of the shared radial output. Taking a prefix leaves
    all instruction offsets unchanged, including overlapping channel ranges.
    Splines must keep the full projection for adaptive grid selection.
    """
    radials = [(i, op) for i, op in enumerate(program.ops) if op.op == "radial"]
    if len(radials) != 1:
        return program
    i, radial = radials[0]
    groups = radial.attrs.get("groups")
    if not groups:
        return program
    g = groups[-1]
    last = len(g["acts"]) - 1
    if (last < 1 or g["post"] != "none" or g.get("pair_inputs")
            or g["acts"][last] is not None or ("bias" in g and g["bias"][last])
            or ("ln_eps" in g and g["ln_eps"][last] is not None)
            or g["col"] + g["ncol"] != radial.attrs["n_out"]
            or any(h["col"] + h["ncol"] > g["col"] for h in groups[:-1])):
        return program

    end = 0
    for op in program.ops:
        if radial.output not in op.inputs:
            continue
        if (op.op != "conv" or len(op.inputs) != 3 or op.inputs[2] != radial.output
                or radial.output in op.inputs[:2]):
            return program
        for t in op.attrs["instructions"]:
            width = op.attrs["irreps_in"][t["in_block"]][0]
            if width != op.attrs["irreps_out"][t["out_block"]][0]:
                return program
            end = max(end, t["w_off"] + width)

    keep = end - g["col"]
    if not 0 < keep < g["ncol"]:
        return program
    key = f"g{len(groups) - 1}_w{last}"
    w = program.tensors[radial.params[key]]
    if w.ndim != 2 or w.shape[1] != g["ncol"]:
        return program
    p = replace(program, tensors=program.tensors.copy(), ops=program.ops.copy())
    params = radial.params.copy()
    params[key] = p.add_tensor(key, w[:, :keep], dtype=w.dtype)
    attrs = dict(radial.attrs, n_out=end, groups=[*groups[:-1], dict(g, ncol=keep)])
    p.ops[i] = replace(radial, attrs=attrs, params=params)
    return p


def pack_angular_channels(program):
    """Permute a private conv→linear→symcon→linear chain to put live channels first.

    The symmetric contraction never mixes channels. Permute its coefficients
    with the projection columns and the next linear's rows to preserve the
    external channel order. The CUDA kernel independently verifies its input.
    """
    ops = program.ops
    ir = [[128, j, (-1) ** j] for j in range(4)]
    for i in range(len(ops) - 3):
        conv, left, sym, right = ops[i:i + 4]
        if [op.op for op in (conv, left, sym, right)] != ["conv", "linear", "symcon", "linear"]:
            continue
        if any(b.inputs != [a.output] or sum(op.inputs.count(a.output) for op in ops) != 1
               for a, b in ((conv, left), (left, sym), (sym, right))):
            continue
        if (left.attrs != dict(irreps_in=ir, irreps_out=ir, paths=[[j, j] for j in range(4)])
                or right.attrs != dict(irreps_in=ir[:2], irreps_out=ir[:2], paths=[[0, 0], [1, 1]])
                or sym.attrs["irreps_in"] != ir or sym.attrs["irreps_out"] != ir[:2]
                or set(left.params) != {"w0", "w1", "w2", "w3"} or set(right.params) != {"w0", "w1"}):
            continue
        proj, middle, output = ([program.tensors[op.params[f"w{j}"]] for j in range(n)]
                                for op, n in ((left, 4), (sym, 2), (right, 2)))
        if any(v.shape != (128, 128) for v in proj + output) or any(v.shape[-1] != 128 for v in middle):
            continue
        live = np.logical_or.reduce([_fp32_live(v).any(axis=0) for v in proj[1:]])
        if live.sum() > 40 or not live[40:].any():
            continue
        order = np.r_[np.flatnonzero(live), np.flatnonzero(~live)]
        p = replace(program, tensors=program.tensors.copy(), ops=ops.copy())
        for k, arrays in enumerate((proj, middle, output), start=i + 1):
            op = ops[k]
            params = op.params.copy()
            for j, value in enumerate(arrays):
                packed = value[order] if op is right else value[..., order]
                params[f"w{j}"] = p.add_tensor("packed", packed, dtype=value.dtype)
            p.ops[k] = replace(op, params=params)
        return p
    return program
