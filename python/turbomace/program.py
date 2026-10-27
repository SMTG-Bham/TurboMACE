"""The TurboMACE op program: an architecture-independent description of a model.

A program is a list of typed ops plus named weight tensors. The exporter
produces it from a mace-torch model; the reference executor and the C++
engine both consume it.

Feature layout ("block-major"): a node feature value is a list of irrep
blocks. Block ``b`` with irrep ``(mul, l, p)`` is a contiguous array of shape
``[N, 2l+1, mul]`` (component-major, channel-fastest).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

FORMAT_VERSION = 1

# Irreps are lists of [mul, l, parity] triples.
Irreps = List[List[int]]


def irreps_dim(irreps: Irreps) -> int:
    return sum(mul * (2 * l + 1) for mul, l, _ in irreps)


def block_offsets(irreps: Irreps) -> List[int]:
    """Offsets of each block in the e3nn flat "mul_ir" layout."""
    offs, o = [], 0
    for mul, l, _ in irreps:
        offs.append(o)
        o += mul * (2 * l + 1)
    return offs


@dataclass
class Op:
    op: str
    inputs: List[str]
    output: str
    attrs: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, str] = field(default_factory=dict)  # role -> tensor name

    def to_json(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "inputs": self.inputs,
            "output": self.output,
            "attrs": self.attrs,
            "params": self.params,
        }

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Op":
        return Op(d["op"], list(d["inputs"]), d["output"], d["attrs"], d["params"])


@dataclass
class Program:
    meta: Dict[str, Any]
    ops: List[Op]
    tensors: Dict[str, np.ndarray]

    _counter: int = 0

    def add_tensor(self, prefix: str, array: np.ndarray, dtype=np.float64) -> str:
        name = f"{prefix}#{self._counter}"
        self._counter += 1
        self.tensors[name] = np.ascontiguousarray(np.asarray(array, dtype=dtype))
        return name

    def add_op(self, op: str, inputs, output: str, attrs=None, params=None) -> str:
        self.ops.append(Op(op, list(inputs), output, attrs or {}, params or {}))
        return output

    # ------------------------------------------------------------- serialisation
    def save(self, path: str) -> None:
        from safetensors.numpy import save_file

        header = {
            "format_version": FORMAT_VERSION,
            "meta": self.meta,
            "ops": [o.to_json() for o in self.ops],
        }
        save_file(
            {k: np.ascontiguousarray(v) for k, v in self.tensors.items()},
            path,
            metadata={"turbomace": json.dumps(header)},
        )

    @staticmethod
    def load(path: str) -> "Program":
        from safetensors import safe_open

        with safe_open(path, framework="numpy") as f:
            header = json.loads(f.metadata()["turbomace"])
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        if header["format_version"] > FORMAT_VERSION:
            raise ValueError(
                f"{path} uses format version {header['format_version']}, "
                f"this turbomace supports <= {FORMAT_VERSION}"
            )
        ops = [Op.from_json(o) for o in header["ops"]]
        prog = Program(header["meta"], ops, tensors)
        prog._counter = len(tensors)
        return prog
