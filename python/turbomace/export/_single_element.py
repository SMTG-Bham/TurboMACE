"""Element-restricted MACE exports and the first-convolution radial basis."""

import copy
from dataclasses import replace

import numpy as np

from ..program import Program


def single_element(program: Program, atomic_number: int) -> Program:
    """Restrict an ordinary single-head MACE export to one atomic number.

    The returned program shares unmodified tensors. Other elements become
    invalid inputs. Keep the full graph on disk so the Python loader can
    factor a compatible first convolution on CPU and in CUDA exact mode.
    """
    return restrict_elements(program, [atomic_number])


def restrict_elements(program: Program, atomic_numbers) -> Program:
    """Keep a nonempty subset of species in the program's original order.

    Species-independent tensors are shared. A singleton gives the same
    program as single_element. Two species allow the CUDA exact loader to
    share a radial basis across the angular paths of the first convolution.
    """
    zs = program.meta["atomic_numbers"]
    selected = set()
    for z in atomic_numbers:
        if isinstance(z, bool) or not isinstance(z, (int, np.integer)) or z not in zs:
            raise ValueError(f"expected a supported integer atomic number, got {z!r}")
        if z in selected:
            raise ValueError(f"duplicate atomic number {z}")
        selected.add(int(z))
    if not selected:
        raise ValueError("expected at least one atomic number")
    label = "single-element" if len(selected) == 1 else "element-restricted"
    allowed = {"embed", "radial", "zbl", "conv", "linear", "elem_linear", "symcon",
               "add", "edge_sum", "node_div", "act", "energy"}
    if (program.meta.get("model_class") not in ("MACE", "ScaleShiftMACE")
            or program.meta.get("embedding") or len(program.meta.get("heads") or []) > 1
            or program.meta.get("program_heads") or any(op.op not in allowed for op in program.ops)):
        raise ValueError(f"{label} export requires a standard single-head MACE program")

    indices = [i for i, z in enumerate(zs) if z in selected]
    meta = dict(program.meta, atomic_numbers=[int(zs[i]) for i in indices])
    meta.pop("restricted_elements", None)
    meta["single_element" if len(indices) == 1 else "restricted_elements"] = True
    result = replace(program, meta=meta, ops=copy.deepcopy(program.ops), tensors=program.tensors.copy())
    sliced = set()
    keep = set()
    for op in result.ops:
        if op.op == "radial":
            if any(g.get("pair_inputs") for g in op.attrs["groups"]):
                raise ValueError(f"{label} export does not support pair inputs")
            transform = op.attrs["transform"]
            if "radii" in transform:
                transform["radii"] = [transform["radii"][i] for i in indices]
        if op.op == "zbl":
            for key in ("Z", "radii"):
                op.attrs[key] = [op.attrs[key][i] for i in indices]
        species_weights = op.op == "elem_linear" or (op.op == "symcon" and not op.attrs["agnostic"])
        for role, key in op.params.items():
            by_element = ((op.op, role) in (("embed", "table"), ("energy", "e0"))
                          or (species_weights and role.startswith("w")))
            (sliced if by_element else keep).add(key)
    if sliced & keep:
        raise ValueError("an element table is shared with a species-independent parameter")
    for key in sliced:
        table = program.tensors[key]
        if table.shape[0] != len(zs):
            raise ValueError(f"unexpected element count for {key}")
        result.tensors[key] = table[indices]
    return result


def factor_radial_basis(program: Program) -> Program:
    """Move the first radial projection after the neighbour sum in a private lowering view."""
    species = len(program.meta["atomic_numbers"])
    if species not in (1, 2) or program.meta.get("embedding"):
        return program
    ops = program.ops
    # Match the exported scalar embedding -> up -> conv -> message chain.
    # There must be no residual or other reader of the embedding or up.
    start = next((i for i, op in enumerate(ops) if op.op == "conv"), -1)
    if start < 3 or start + 1 >= len(ops) or ops[0].op != "embed" or ops[1].op != "radial":
        return program
    e, r = ops[:2]
    up, conv, msg = ops[start - 1:start + 2]
    if (up.op != "linear" or msg.op != "linear" or up.inputs != [e.output]
            or conv.inputs != [up.output, "Y", r.output] or msg.inputs != [conv.output]
            or any(sum(o.inputs.count(x.output) for o in ops) != 1 for x in (e, up, conv))
            or any(r.output in o.inputs and o.op not in ("conv", "edge_sum") for o in ops)):
        return program
    groups = r.attrs["groups"]
    if not groups:
        return program
    g = groups[0]
    last = len(g["acts"]) - 1
    paths = conv.attrs["instructions"]
    blocks = conv.attrs["irreps_out"]
    scalar = [[128, 0, 1]]
    if (g["col"] != 0 or g["ncol"] != 512 or g["post"] != "none" or g.get("pair_inputs")
            or last < 1 or g["acts"][last] is not None or g["bias"][last]
            or ("ln_eps" in g and g["ln_eps"][last] is not None)
            or up.attrs.get("bias_blocks") or up.attrs["paths"] != [[0, 0]]
            or e.attrs["irreps_out"] != scalar or up.attrs["irreps_in"] != scalar
            or up.attrs["irreps_out"] != scalar or conv.attrs["irreps_in"] != scalar
            or len(paths) != 4 or len(blocks) != 4 or blocks != msg.attrs["irreps_in"]
            or msg.attrs["paths"] != [[i, i] for i in range(4)]
            or any(t["in_block"] != 0 or t["out_block"] != i or t["w_off"] != i * 128
                   or blocks[i][0] != 128 for i, t in enumerate(paths))):
        return program
    key = f"g0_w{last}"
    projection = program.tensors[r.params[key]]
    if projection.shape != (64, 512):
        return program
    # Each sender species z gets its own 64-channel sum. For angular
    # coefficient y, sum_{e in z} y_e ((b_e A) * h_z) M =
    # (sum_{e in z} y_e b_e) (A diag(h_z) M). Stack the maps vertically.
    out = replace(program, ops=copy.deepcopy(ops), tensors=program.tensors.copy())
    e, r = out.ops[:2]
    up, conv, msg = out.ops[start - 1:start + 2]
    h = out.tensors[e.params["table"]] @ out.tensors[up.params["w0"]]
    for i, t in enumerate(conv.attrs["instructions"]):
        a = projection[:, t["w_off"]:t["w_off"] + 128]
        role = f"w{i}"
        weight = np.vstack([(a * row) @ out.tensors[msg.params[role]] for row in h])
        if not np.isfinite(weight).all():
            return program
        msg.params[role] = out.add_tensor("basis", weight)
        t["w_off"] = 0
    width = species * 64
    e.params["table"] = out.add_tensor("mask", np.repeat(np.eye(species), 64, axis=1))
    e.output = up.output
    out.ops.pop(start - 1)
    for ir in (e.attrs["irreps_out"], conv.attrs["irreps_in"], conv.attrs["irreps_out"], msg.attrs["irreps_in"]):
        for block in ir:
            block[0] = width
    g = r.attrs["groups"][0]
    if species == 1:
        del r.params[key]
        for field in ("acts", "bias", "ln_eps"):
            if field in g:
                g[field].pop()
    else:
        # Duplicate the hidden row before the sender mask selects one half.
        r.params[key] = out.add_tensor("repeat", np.tile(np.eye(64), (1, species)))
    g["ncol"] = width
    shift = 512 - width
    r.attrs["n_out"] -= shift
    for group in r.attrs["groups"][1:]:
        group["col"] -= shift
    for op in out.ops:
        if r.output not in op.inputs or op is conv:
            continue
        for item in op.attrs["instructions"] if op.op == "conv" else [op.attrs]:
            col = "w_off" if op.op == "conv" else "col"
            if item[col] < 512:
                return program
            item[col] -= shift
    return out
