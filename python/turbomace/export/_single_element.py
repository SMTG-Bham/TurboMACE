"""One-element MACE exports and the first-convolution radial basis."""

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
    zs = program.meta["atomic_numbers"]
    if (isinstance(atomic_number, bool) or not isinstance(atomic_number, (int, np.integer))
            or atomic_number not in zs):
        raise ValueError(f"expected a supported integer atomic number, got {atomic_number!r}")
    allowed = {"embed", "radial", "zbl", "conv", "linear", "elem_linear", "symcon",
               "add", "edge_sum", "node_div", "act", "energy"}
    if (program.meta.get("model_class") not in ("MACE", "ScaleShiftMACE")
            or program.meta.get("embedding") or len(program.meta.get("heads") or []) > 1
            or program.meta.get("program_heads") or any(op.op not in allowed for op in program.ops)):
        raise ValueError("single-element export requires a standard single-head MACE program")

    index = zs.index(atomic_number)
    result = replace(program, meta=dict(program.meta, atomic_numbers=[int(atomic_number)], single_element=True),
                     ops=copy.deepcopy(program.ops), tensors=program.tensors.copy())
    sliced = set()
    keep = set()
    for op in result.ops:
        if op.op == "radial":
            if any(g.get("pair_inputs") for g in op.attrs["groups"]):
                raise ValueError("single-element export does not support pair inputs")
            transform = op.attrs["transform"]
            if "radii" in transform:
                transform["radii"] = [transform["radii"][index]]
        if op.op == "zbl":
            for key in ("Z", "radii"):
                op.attrs[key] = [op.attrs[key][index]]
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
        result.tensors[key] = table[index:index + 1].copy()
    return result


def factor_radial_basis(program: Program) -> Program:
    """Move the first radial projection after the neighbour sum in a private lowering view."""
    if len(program.meta["atomic_numbers"]) != 1 or program.meta.get("embedding"):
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
    # Every angular block now reads the same 64 hidden activations. Only the
    # following projection depends on the block. For scalar sender h and
    # angular coefficient y, sum_e y_e ((b_e A) * h) M = (sum_e y_e b_e) (A diag(h) M).
    out = replace(program, ops=copy.deepcopy(ops), tensors=program.tensors.copy())
    e, r = out.ops[:2]
    up, conv, msg = out.ops[start - 1:start + 2]
    h = out.tensors[e.params["table"]] @ out.tensors[up.params["w0"]]
    for i, t in enumerate(conv.attrs["instructions"]):
        a = projection[:, t["w_off"]:t["w_off"] + 128]
        role = f"w{i}"
        weight = (a * h) @ out.tensors[msg.params[role]]
        if not np.isfinite(weight).all():
            return program
        msg.params[role] = out.add_tensor("basis", weight)
        t["w_off"] = 0
    e.params["table"] = out.add_tensor("ones", np.ones((1, 64)))
    e.output = up.output
    out.ops.pop(start - 1)
    for ir in (e.attrs["irreps_out"], conv.attrs["irreps_in"], conv.attrs["irreps_out"], msg.attrs["irreps_in"]):
        for block in ir:
            block[0] = 64
    g = r.attrs["groups"][0]
    del r.params[key]
    for field in ("acts", "bias", "ln_eps"):
        if field in g:
            g[field].pop()
    g["ncol"] = 64
    shift = 512 - 64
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
