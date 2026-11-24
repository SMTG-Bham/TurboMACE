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

FORMAT_VERSION = 2  # the newest format version load() accepts
# save() writes version 1 unless the program needs a newer reader: 2 for several heads in one program (#516), so
# older readers refuse such a file with a clear message instead of failing on its energy op.

# Irreps are lists of [mul, l, parity] triples.
Irreps = List[List[int]]


def irreps_dim(irreps: Irreps) -> int:
    """Return the total dimension of a list of irreps.

    Parameters
    ----------
    irreps : list of list of int
        Irreps as ``[mul, l, parity]`` triples.

    Returns
    -------
    int
        ``sum(mul * (2 * l + 1))`` over the irreps.
    """
    return sum(mul * (2 * l + 1) for mul, l, _ in irreps)


def block_offsets(irreps: Irreps) -> List[int]:
    """Return the offset of each block in the e3nn flat "mul_ir" layout.

    Parameters
    ----------
    irreps : list of list of int
        Irreps as ``[mul, l, parity]`` triples.

    Returns
    -------
    list of int
        Start index of every block in the flat feature vector, in block order.
    """
    offs, o = [], 0
    for mul, l, _ in irreps:
        offs.append(o)
        o += mul * (2 * l + 1)
    return offs


@dataclass
class Op:
    """One typed operation of a :class:`Program`.

    Parameters
    ----------
    op : str
        Op kind, for example ``"linear"``, ``"conv"`` or ``"energy"``. The kinds the engine
        accepts are those handled by :func:`turbomace.lowering.lower`.
    inputs : list of str
        Names of the values consumed by the op.
    output : str
        Name of the value the op produces.
    attrs : dict of str to Any
        Op-specific, JSON-serialisable attributes (irreps, instructions, constants).
    params : dict of str to str
        Maps the role of each weight to the name of a tensor in ``Program.tensors``.
    """

    op: str
    inputs: List[str]
    output: str
    attrs: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, str] = field(default_factory=dict)  # role -> tensor name

    def to_json(self) -> Dict[str, Any]:
        """Return the op as a JSON-serialisable dict.

        Returns
        -------
        dict
            With keys ``"op"``, ``"inputs"``, ``"output"``, ``"attrs"`` and ``"params"``.
        """
        return {
            "op": self.op,
            "inputs": self.inputs,
            "output": self.output,
            "attrs": self.attrs,
            "params": self.params,
        }

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Op":
        """Build an op from the dict produced by :meth:`to_json`.

        Parameters
        ----------
        d : dict
            Must contain the keys ``"op"``, ``"inputs"``, ``"output"``, ``"attrs"`` and
            ``"params"``.

        Returns
        -------
        Op
            The reconstructed op.

        Raises
        ------
        KeyError
            If a key is missing.
        """
        return Op(d["op"], list(d["inputs"]), d["output"], d["attrs"], d["params"])


@dataclass
class Program:
    """An architecture-independent description of a model: metadata, ops and weights.

    Parameters
    ----------
    meta : dict of str to Any
        JSON-serialisable model metadata. The engine reads ``atomic_numbers`` (atomic numbers of
        the model's elements, in model order), ``sh_lmax`` (maximum spherical-harmonics degree)
        and ``r_max`` (cutoff radius in Angstrom); ``embedding`` describes an optional joint
        embedding of per-system or per-atom features.
    ops : list of Op
        Operations in execution order.
    tensors : dict of str to numpy.ndarray
        Named weight tensors referenced by ``Op.params``.
    """

    meta: Dict[str, Any]
    ops: List[Op]
    tensors: Dict[str, np.ndarray]

    _counter: int = 0

    def add_tensor(self, prefix: str, array: np.ndarray, dtype=np.float64) -> str:
        """Store a weight tensor under a new unique name.

        Parameters
        ----------
        prefix : str
            Human-readable prefix of the name.
        array : numpy.ndarray
            Values; copied to a C-contiguous array of type ``dtype``.
        dtype : numpy.dtype, optional
            Storage type (default ``numpy.float64``).

        Returns
        -------
        str
            The name ``"<prefix>#<counter>"`` under which the tensor was stored.
        """
        name = f"{prefix}#{self._counter}"
        while name in self.tensors:
            self._counter += 1
            name = f"{prefix}#{self._counter}"
        self._counter += 1
        self.tensors[name] = np.array(array, dtype=dtype, copy=True, order="C", ndmin=1)
        return name

    def add_op(self, op: str, inputs, output: str, attrs=None, params=None) -> str:
        """Append an op to the program.

        Parameters
        ----------
        op : str
            Op kind.
        inputs : iterable of str
            Names of the input values.
        output : str
            Name of the output value.
        attrs : dict, optional
            Op attributes (default: empty).
        params : dict of str to str, optional
            Role to tensor-name mapping (default: empty).

        Returns
        -------
        str
            ``output``, so that it can be used as the input of the next op.
        """
        self.ops.append(Op(op, list(inputs), output, attrs or {}, params or {}))
        return output

    # ------------------------------------------------------------- serialisation
    def save(self, path: str) -> None:
        """Write the program to a safetensors file.

        The metadata, ops and format version are stored as JSON in the safetensors header under
        the key ``"turbomace"``, and the weights as tensors.

        Parameters
        ----------
        path : str
            Output file path (conventionally with the suffix ``.tmace``).
        """
        from safetensors.numpy import save_file

        header = {
            "format_version": 2 if len(self.meta.get("program_heads") or ()) > 1 else 1,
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
        """Read a program written by :meth:`save`.

        Parameters
        ----------
        path : str
            Path of the safetensors file.

        Returns
        -------
        Program
            The loaded program.

        Raises
        ------
        ValueError
            If the file was written with a newer format version than ``FORMAT_VERSION``.
        """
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
