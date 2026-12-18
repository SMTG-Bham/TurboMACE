"""Save the native CPU linear folding pass in an inference program."""

from dataclasses import replace
import json

import numpy as np

from .. import _core
from ..lowering import _native_lowering
from ..program import Op, Program


def fold_linears(program: Program) -> Program:
    """Precompute eligible linear compositions in a new inference program.

    Uses the same binary64 compositions and exclusions as the CPU loader,
    independently of the runtime TM_LIN_FOLD setting. The original program
    is unchanged. Unmodified ops, tensors and metadata can be shared.
    Folded parameters are unsuitable for continuing training. CUDA uses
    different fusions, so keep the original for GPU benchmarking.
    """
    # Disable the unrelated nl_gate rewrite. Only the linear rewrites have a
    # representation here in the original, backend-independent file format.
    description = json.dumps({"meta": program.meta, "ops": [op.to_json() for op in program.ops]})
    lowered, _, ids = _native_lowering(_core._lower_program, description, program.tensors, False, True)
    calls = _core._lowered_calls(lowered)
    result = replace(program, ops=[], tensors=program.tensors.copy())
    if len(calls) == len(program.ops):
        result.ops = program.ops.copy()
        return result

    names = {i: name for name, i in ids.items()}
    original = {op.output: op for op in program.ops}
    for kind, inputs, output, ints, reals in calls:
        name = names[output]
        sources = [names[i] for i in inputs]
        old = original[name]
        if kind in ("linear", "elem_linear", "embed"):
            attrs = {"irreps_out": ints["irreps_out"].reshape(-1, 3).tolist()}
            if kind != "embed":
                attrs["irreps_in"] = ints["irreps_in"].reshape(-1, 3).tolist()
                attrs["paths"] = ints["paths"].reshape(-1, 2).tolist()
                if "bias_blocks" in ints:
                    attrs["bias_blocks"] = ints["bias_blocks"].ravel().tolist()
            params = {}
            for role, value in reals.items():
                key = old.params.get(role)
                if key is not None and value is program.tensors[key]:
                    params[role] = key
                else:
                    if not np.isfinite(value).all():
                        raise ValueError(f"non-finite folded weight in {name}.{role}")
                    # Copy out of the native lowering capsule before it dies.
                    params[role] = result.add_tensor(f"folded_{role}", value)
            result.ops.append(Op(kind, sources, name, attrs, params))
        elif kind == "node_div":
            # A composition across the division exchanges the output names.
            attrs = {k: reals[k].item() for k in ("a", "b")}
            result.ops.append(Op(kind, sources, name, attrs))
        elif kind == "add":
            result.ops.append(Op(kind, sources, name))
        else:
            if old.op != kind or old.inputs != sources:
                raise ValueError(f"unexpected change to {name} during linear folding")
            result.ops.append(old)

    # Keep tensors outside the rewritten ops, including shared parameters
    # and metadata-only tables. Never prune by a tensor-name prefix.
    previous = {key for op in program.ops for key in op.params.values()}
    current = {key for op in result.ops for key in op.params.values()}
    for key in previous - current:
        del result.tensors[key]
    return result
