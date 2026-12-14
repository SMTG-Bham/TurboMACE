"""The mean of a shared-trunk committee as one program (#791).

Members that share everything but their readouts (the heads of one multi-head model, or separately exported models
whose backbone weights are identical) evaluate the same descriptors and differ only in the small scalar networks
that read them. Their mean energy is then one program: the shared ops once, and per energy term one readout that
computes the mean of the members' readouts exactly,

- a single linear readout ``x W_h + b_h``: the weighted mean of the matrices and biases;
- a readout network ``x -> linear -> act -> ... -> linear -> 1``: the first linears side by side (one wider hidden
  vector from the shared input), the middle linears block-diagonal, the elementwise activations on the wide vector,
  and the last linears stacked, each scaled by its member's weight, so the network sums the members' outputs and
  never averages weights inside a nonlinearity.

The energy op's per-element offsets and shift are averaged. A member's scale multiplies its scaled terms, so the
merged op takes the mean scale and each member's scaled readout carries the ratio of its scale to the mean (the
shared scaled terms, such as a ZBL pair term, are then scaled by the mean scale, as the mean requires).

The program evaluates the mean energy and its derivatives (forces, virial, per-atom energies) in one pass. It has no
member values, so no variance or force deviation: use :class:`~turbomace.committee.Committee` for those. Members
that are not eligible raise :class:`CommitteeMergeError` with the reason; nothing is approximated.
"""

import hashlib
import json

import numpy as np

__all__ = ["CommitteeMergeError", "mean_program"]

#: Program metadata that names the member rather than describing the model (not compared).
_META_OWN = ("head",)
#: The attributes a mergeable linear may carry, and an activation's.
_LINEAR_ATTRS = {"irreps_in", "irreps_out", "paths", "bias_blocks"}
_ACT_ATTRS = {"fn", "cst"}


class CommitteeMergeError(ValueError):
    """The members cannot be merged into one mean program (the message says why)."""


def _digest(array) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha1(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _signatures(program):
    """Value name -> a digest of everything that determines the value: the op kind, its attributes, its weights'
    contents and its inputs' digests (program inputs by name). Equal digests in two programs: the same value."""
    tensor_digest = {}
    sig = {}
    for op in program.ops:
        if op.output in sig:
            raise CommitteeMergeError(f"value {op.output!r} is written twice")
        params = []
        for role, name in sorted(op.params.items()):
            if name not in tensor_digest:
                tensor_digest[name] = _digest(program.tensors[name])
            params.append((role, tensor_digest[name]))
        ins = [sig.get(x, "input:" + x) for x in op.inputs]
        blob = json.dumps([op.op, op.attrs, params, ins], sort_keys=True, default=str)
        sig[op.output] = hashlib.sha1(blob.encode()).hexdigest()
    return sig


def _energy_op(program, where):
    energy = [o for o in program.ops if o.op == "energy"]
    if len(energy) != 1:
        raise CommitteeMergeError(f"{where}: expected one energy op, found {len(energy)}")
    e = energy[0]
    if "n_heads" in e.attrs:
        raise CommitteeMergeError(f"{where}: a multi-head energy op (select a head, or pass the program alone)")
    return e


def _check_supported(program, where):
    from .polar import is_polar

    if is_polar(program) or "field" in program.meta or any(o.op == "lr_les" for o in program.ops):
        raise CommitteeMergeError(f"{where}: long-range (polar, LES) and field models are not merged")


def _scalar_block(irreps, where):
    if len(irreps) != 1 or int(irreps[0][1]) != 0:
        raise CommitteeMergeError(f"{where}: a readout with non-scalar or several hidden blocks")
    return int(irreps[0][0])


def _linear_parts(program, op, where):
    """A scalar readout linear: {path (bi, bo): W [mul_in, mul_out]}, the bias [mul_out] or None, and its widths."""
    extra = set(op.attrs) - _LINEAR_ATTRS
    if extra:
        raise CommitteeMergeError(f"{where}: linear {op.output!r} has attributes {sorted(extra)}")
    d_out = _scalar_block(op.attrs["irreps_out"], where)
    W = {}
    for k, (bi, bo) in enumerate(op.attrs["paths"]):
        if int(bo) != 0 or int(op.attrs["irreps_in"][int(bi)][1]) != 0:
            raise CommitteeMergeError(f"{where}: linear {op.output!r} is not a scalar readout")
        W[(int(bi), 0)] = np.asarray(program.tensors[op.params[f"w{k}"]], dtype=np.float64)
    bias = None
    if op.attrs.get("bias_blocks"):
        if [int(b) for b in op.attrs["bias_blocks"]] != [0]:
            raise CommitteeMergeError(f"{where}: linear {op.output!r} has an unexpected bias layout")
        bias = np.asarray(program.tensors[op.params["b0"]], dtype=np.float64).reshape(d_out)
    return W, bias, d_out


def _chain(program, producer, uses, common, value, where):
    """The member's own readout ops that compute the energy term ``value``, from a shared value: [ops], shared input.
    Only scalar linears and activations, each read once, and ending in a single-channel linear."""
    ops = []
    while value not in common:
        op = producer.get(value)
        if op is None:
            raise CommitteeMergeError(f"{where}: input {value!r} differs between the members")
        if op.op not in ("linear", "act") or len(op.inputs) != 1:
            raise CommitteeMergeError(f"{where}: op {op.op} {op.output!r} differs between the members; only the "
                                      "readouts (scalar linears and activations) may differ")
        if uses.get(op.output, 0) != 1:
            raise CommitteeMergeError(f"{where}: the readout value {op.output!r} has {uses.get(op.output, 0)} readers")
        ops.append(op)
        value = op.inputs[0]
    ops.reverse()
    if not ops:
        return ops, value
    if ops[0].op != "linear" or ops[-1].op != "linear":
        raise CommitteeMergeError(f"{where}: a readout must start and end with a linear")
    if _scalar_block(ops[-1].attrs["irreps_out"], where) != 1:
        raise CommitteeMergeError(f"{where}: a readout must end in one scalar channel")
    for op in ops:
        if op.op == "act" and set(op.attrs) - _ACT_ATTRS:
            raise CommitteeMergeError(f"{where}: activation {op.output!r} has attributes "
                                      f"{sorted(set(op.attrs) - _ACT_ATTRS)}")
    return ops, value


def _merge_chain(out, chains, weights, programs, x, name):
    """Append to ``out`` (a Program) the ops of one readout computing sum_h weights[h] * chain_h(x); return the
    output value's name. ``chains[h]`` are member h's ops, ``programs[h]`` its program."""
    H = len(chains)
    kinds = [[o.op for o in c] for c in chains]
    if any(k != kinds[0] for k in kinds):
        raise CommitteeMergeError(f"energy term {name}: the members' readouts have different layers {kinds}")
    for j, op in enumerate(chains[0]):
        if op.op == "act" and any(c[j].attrs != op.attrs for c in chains):
            raise CommitteeMergeError(f"energy term {name}: the members' activations differ")
    parts = [[_linear_parts(programs[h], o, f"energy term {name}") if o.op == "linear" else None for o in chains[h]]
             for h in range(H)]
    first = chains[0][0]
    if any(set(p[0][0]) != set(parts[0][0][0]) for p in parts) or \
            any(c[0].attrs["irreps_in"] != first.attrs["irreps_in"] for c in chains):
        raise CommitteeMergeError(f"energy term {name}: the members' readouts read different input blocks")
    L = len(chains[0])
    lin = [j for j in range(L) if chains[0][j].op == "linear"]
    v = x
    width = None  # the merged hidden width after the last linear
    for j in range(L):
        op = chains[0][j]
        outname = f"{name}_{j}"
        if op.op == "act":
            v = out.add_op("act", [v], outname, dict(op.attrs))
            continue
        P = [parts[h][j] for h in range(H)]
        if len(lin) == 1:  # one linear: the weighted mean
            paths = {k: sum(weights[h] * P[h][0][k] for h in range(H)) for k in P[0][0]}
            bias = None if all(p[1] is None for p in P) else \
                sum(weights[h] * (P[h][1] if P[h][1] is not None else 0.0) for h in range(H))
            d_out = 1
        elif j == lin[0]:  # first: side by side
            paths = {k: np.concatenate([p[0][k] for p in P], axis=1) for k in P[0][0]}
            bias = None if all(p[1] is None for p in P) else \
                np.concatenate([p[1] if p[1] is not None else np.zeros(p[2]) for p in P])
            d_out = sum(p[2] for p in P)
        elif j == lin[-1]:  # last: stacked, each member's rows times its weight
            paths = {(0, 0): np.concatenate([weights[h] * P[h][0][(0, 0)] for h in range(H)], axis=0)}
            bias = None if all(p[1] is None for p in P) else \
                sum(weights[h] * (P[h][1] if P[h][1] is not None else 0.0) for h in range(H))
            d_out = 1
        else:  # middle: block-diagonal
            rows = [p[0][(0, 0)].shape[0] for p in P]
            cols = [p[2] for p in P]
            W = np.zeros((sum(rows), sum(cols)))
            r = c = 0
            for p, nr, nc in zip(P, rows, cols):
                W[r:r + nr, c:c + nc] = p[0][(0, 0)]
                r += nr
                c += nc
            paths = {(0, 0): W}
            bias = None if all(p[1] is None for p in P) else \
                np.concatenate([p[1] if p[1] is not None else np.zeros(p[2]) for p in P])
            d_out = sum(cols)
        keys = sorted(paths)
        irreps_in = first.attrs["irreps_in"] if j == lin[0] else [[width, 0, 1]]
        attrs = {"irreps_in": irreps_in, "irreps_out": [[d_out, 0, 1]], "paths": [list(k) for k in keys]}
        params = {f"w{k}": out.add_tensor("committee_w", paths[key]) for k, key in enumerate(keys)}
        if bias is not None:
            attrs["bias_blocks"] = [0]
            params["b0"] = out.add_tensor("committee_b", np.asarray(bias).reshape(d_out))
        v = out.add_op("linear", [v], outname, attrs, params)
        width = d_out
    return v


def _members(programs):
    """The member programs: a list of single-head programs, or every head of one multi-head program."""
    from .embedding import available_heads, program_heads, select_head
    from .program import Program

    programs = [p if isinstance(p, Program) else Program.load(str(p)) for p in programs]
    if len(programs) == 1 and program_heads(programs[0]):
        names = available_heads(programs[0])
        return [select_head(programs[0], h) for h in names], [str(h) for h in names]
    if len(programs) < 2:
        raise CommitteeMergeError("a committee mean needs two or more members (or one multi-head program)")
    for p in programs:
        if program_heads(p):
            raise CommitteeMergeError("a multi-head program among several members: select its heads first")
    return programs, [str(p.meta.get("head", "default")) for p in programs]


def mean_program(programs, weights=None):
    """One program evaluating the mean energy of a shared-trunk committee.

    Parameters
    ----------
    programs : sequence of Program or path-like
        Two or more single-head programs, or one multi-head program (its heads are the members). Every member must
        have the same metadata (except its head name), the same ops with identical weights up to its readouts, and
        readouts made of scalar linears and activations of the same layout (widths may differ).
    weights : sequence of float, optional
        The members' weights, summing to one (default: ``1/n`` each, the mean), for example a weighted committee.

    Returns
    -------
    Program
        A new single-head program (its head ``"committee_mean"``; ``meta["committee"]`` records the members' heads and
        weights). The members are not modified.

    Raises
    ------
    CommitteeMergeError
        If the members are not eligible (the message names the first difference found).
    """
    from .program import Op, Program

    members, heads = _members(programs)
    H = len(members)
    w = np.full(H, 1.0 / H) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape != (H,) or not np.all(np.isfinite(w)) or abs(float(w.sum()) - 1.0) > 1e-12:
        raise CommitteeMergeError(f"weights: expected {H} finite values summing to one")

    ref = members[0]
    meta0 = {k: v for k, v in ref.meta.items() if k not in _META_OWN}
    for h, p in enumerate(members):
        _check_supported(p, f"member {h}")
        meta = {k: v for k, v in p.meta.items() if k not in _META_OWN}
        if json.dumps(meta, sort_keys=True, default=str) != json.dumps(meta0, sort_keys=True, default=str):
            diff = sorted(k for k in set(meta) | set(meta0) if meta.get(k) != meta0.get(k))
            raise CommitteeMergeError(f"member {h}: metadata differs from member 0 ({', '.join(diff)})")

    sigs = [_signatures(p) for p in members]
    energies = [_energy_op(p, f"member {h}") for h, p in enumerate(members)]
    common = set.intersection(*(set(s.values()) for s in sigs))
    e_ref = energies[0]
    n_terms, n_scaled = len(e_ref.inputs), int(e_ref.attrs.get("n_scaled", len(e_ref.inputs)))
    for h, e in enumerate(energies):
        if len(e.inputs) != n_terms or int(e.attrs.get("n_scaled", len(e.inputs))) != n_scaled:
            raise CommitteeMergeError(f"member {h}: the energy op has other terms than member 0's")
        extra = set(e.attrs) - {"scale", "shift", "n_scaled"}
        if extra:
            raise CommitteeMergeError(f"member {h}: energy op attributes {sorted(extra)}")
    scales = np.array([float(e.attrs.get("scale", 1.0)) for e in energies])
    shifts = np.array([float(e.attrs.get("shift", 0.0)) for e in energies])
    s_bar = float(w @ scales)  # the shared scaled terms' scale; the members' readouts carry s_h / s_bar
    if n_scaled and not (np.isfinite(s_bar) and s_bar != 0):
        raise CommitteeMergeError("the members' weighted mean energy scale is zero")

    # each member's own readout of every energy term, from shared values
    common_names = [{name for name, s in sig.items() if s in common} for sig in sigs]
    chains = []  # [term][member] -> ops
    shared_in = []  # [term] -> the shared value's name in member 0 (or the shared term itself)
    for k in range(n_terms):
        row, xs = [], []
        for h, (p, e) in enumerate(zip(members, energies)):
            producer = {o.output: o for o in p.ops}
            uses = {}
            for o in p.ops:
                for x in o.inputs:
                    uses[x] = uses.get(x, 0) + 1
            ops, x = _chain(p, producer, uses, common_names[h], e.inputs[k], f"member {h}, energy term {k}")
            row.append(ops)
            xs.append(sigs[h].get(x, "input:" + x))
        if len(set(xs)) != 1:
            raise CommitteeMergeError(f"energy term {k}: the members' readouts read different shared values")
        if any(bool(r) != bool(row[0]) for r in row):
            raise CommitteeMergeError(f"energy term {k}: shared in some members, a readout in others")
        chains.append(row)
        shared_in.append(row[0][0].inputs[0] if row[0] else e_ref.inputs[k])

    # every op that differs must be one of the readouts found above
    for h, p in enumerate(members):
        mine = {o.output for row in chains for o in row[h]}
        for o in p.ops:
            if o.op != "energy" and sigs[h][o.output] not in common and o.output not in mine:
                raise CommitteeMergeError(f"member {h}: op {o.op} {o.output!r} differs from the other members and "
                                          "is not a readout of the energy")

    # the merged program: member 0's shared ops, then the merged readouts and the energy op where its energy op was
    removed = {o.output for row in chains for o in row[0]} | {e_ref.output}
    ops = []
    taken = {o.output for o in ref.ops}
    out = Program(dict(ref.meta), ops, dict(ref.tensors))  # (new tensors get names member 0 does not use)
    out._counter = len(out.tensors)
    for o in ref.ops:
        if o.output not in removed:
            ops.append(Op(o.op, list(o.inputs), o.output, dict(o.attrs), dict(o.params)))
            continue
        if o is not e_ref:
            continue
        terms = []
        for k in range(n_terms):
            if not chains[k][0]:
                terms.append(shared_in[k])
                continue
            tw = [w[h] * (scales[h] / s_bar if k < n_scaled else 1.0) for h in range(H)]
            base = f"committee_t{k}"
            while any(n.startswith(base) for n in taken):
                base += "_"
            terms.append(_merge_chain(out, [chains[k][h] for h in range(H)], tw, members, shared_in[k], base))
        e0 = sum(w[h] * np.asarray(members[h].tensors[energies[h].params["e0"]], dtype=np.float64)
                 for h in range(H))
        attrs = {"scale": s_bar, "shift": float(w @ shifts), "n_scaled": n_scaled}
        out.add_op("energy", terms, e_ref.output, attrs, {"e0": out.add_tensor("committee_e0", e0)})
    used = {t for o in ops for t in o.params.values()}
    dropped = {t for o in ref.ops if o.output in removed for t in o.params.values()} - used
    for name in dropped:
        del out.tensors[name]
    out.meta["head"] = "committee_mean"
    out.meta["committee"] = {"heads": heads, "weights": [float(x) for x in w]}
    return out
