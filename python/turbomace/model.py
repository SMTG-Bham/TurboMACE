"""Python front-end of the TurboMACE engine."""

from __future__ import annotations

import itertools
import operator
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import _core
from .program import Program

ACT_CODES = {"identity": 0, "silu": 1, "tanh": 2, "abs": 3, "sigmoid": 4}
RESERVED = {"Y": 0, "r": 1, "E": 2}
_nl_versions = itertools.count(1)


def _flat(irreps) -> np.ndarray:
    return np.asarray([v for b in irreps for v in b], dtype=np.int64).reshape(-1)


def _i64(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.int64))


def _f64(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def lower(program: Program, engine_cls=None, spline: bool = True, spline_tol: float = 1e-7,
          spline_mem_budget: int = 512 << 20):
    """Build a C++ engine from a program."""
    ids: Dict[str, int] = dict(RESERVED)
    for op in program.ops:
        for name in list(op.inputs) + [op.output]:
            if name not in ids:
                ids[name] = len(ids)
    meta = program.meta
    n_el = len(meta["atomic_numbers"])
    eng = (engine_cls or _core.Engine)(len(ids), n_el, meta["sh_lmax"], meta["r_max"])
    eng.set_options(spline, spline_tol, spline_mem_budget)
    T = program.tensors
    for op in program.ops:
        a, prm = op.attrs, op.params
        ints: Dict[str, np.ndarray] = {}
        reals: Dict[str, np.ndarray] = {}
        k = op.op
        if k == "embed":
            ints["irreps_out"] = _flat(a["irreps_out"])
            reals["table"] = _f64(T[prm["table"]])
        elif k in ("linear", "elem_linear"):
            ints["irreps_in"] = _flat(a["irreps_in"])
            ints["irreps_out"] = _flat(a["irreps_out"])
            ints["paths"] = _i64(a["paths"]).reshape(-1)
            for j in range(len(a["paths"])):
                w = T[prm[f"w{j}"]]
                reals[f"w{j}"] = _f64(w)
                if k == "elem_linear":
                    ints["n_el"] = _i64([w.shape[0]])
            if a.get("bias_blocks"):
                ints["bias_blocks"] = _i64(a["bias_blocks"])
                for bo in a["bias_blocks"]:
                    reals[f"b{bo}"] = _f64(T[prm[f"b{bo}"]])
        elif k in ("radial", "edge_mlp"):
            b, c, t = a["basis"], a["cutoff"], a["transform"]
            ints["basis"] = _i64([{"bessel": 0, "gaussian": 1, "chebyshev": 2}[b["type"]]])
            if b["type"] == "bessel":
                reals["basis_w"] = _f64(b["w"])
                reals["prefactor"] = _f64([b["prefactor"]])
            elif b["type"] == "gaussian":
                reals["basis_w"] = _f64(b["w"])
                reals["gcoeff"] = _f64([b["coeff"]])
            else:
                ints["n_basis"] = _i64([b["n"]])
            reals["cutoff_rmax"] = _f64([c["r_max"]])
            ints["cutoff_p"] = _i64([c["p"]])
            ints["transform"] = _i64([{"none": 0, "agnesi": 1, "soft": 2}[t["type"]]])
            if t["type"] == "agnesi":
                reals["t_q"], reals["t_p"], reals["t_a"] = (_f64([t["q"]]), _f64([t["p"]]),
                                                            _f64([t["a"]]))
            elif t["type"] == "soft":
                reals["t_alpha"] = _f64([t["alpha"]])
            if t["type"] != "none":
                reals["radii"] = _f64(t["radii"])
            ints["apply_cutoff"] = _i64([int(a["apply_cutoff"])])
            ints["n_out"] = _i64([a["n_out"]])
            groups, acts, csts, flags, eps = [], [], [], [], []
            if k == "edge_mlp":
                reals["r_max"] = _f64([a["r_max"]])
                ints["mlp_acts"] = _i64([-1 if x is None else ACT_CODES[x["fn"]] for x in a["acts"]])
                reals["mlp_csts"] = _f64([1.0 if x is None else x["cst"] for x in a["acts"]])
                reals["w_r"] = _f64(T[prm["w_r"]])
                for j in range(1, len(a["acts"])):
                    reals[f"w{j}"] = _f64(T[prm[f"w{j}"]])
            for g, grp in enumerate(a.get("groups", [])):
                pair = bool(grp.get("pair_inputs", False))
                groups += [len(grp["acts"]), 1 if grp["post"] == "tanh_sq" else 0,
                           grp["col"], grp["ncol"], int(pair)]
                nl = len(grp["acts"])
                biases = grp.get("bias", [False] * nl)
                lneps = grp.get("ln_eps", [None] * nl)
                for j, act in enumerate(grp["acts"]):
                    acts.append(-1 if act is None else ACT_CODES[act["fn"]])
                    csts.append(1.0 if act is None else act["cst"])
                    flags += [int(biases[j]), int(lneps[j] is not None)]
                    eps.append(0.0 if lneps[j] is None else lneps[j])
                    reals[f"g{g}_w{j}"] = _f64(T[prm[f"g{g}_w{j}"]])
                    if biases[j]:
                        reals[f"g{g}_b{j}"] = _f64(T[prm[f"g{g}_b{j}"]])
                    if lneps[j] is not None:
                        reals[f"g{g}_lng{j}"] = _f64(T[prm[f"g{g}_lng{j}"]])
                        reals[f"g{g}_lnb{j}"] = _f64(T[prm[f"g{g}_lnb{j}"]])
                if pair:
                    reals[f"g{g}_src"] = _f64(T[prm[f"g{g}_src"]])
                    reals[f"g{g}_tgt"] = _f64(T[prm[f"g{g}_tgt"]])
            ints["groups"], ints["acts"], reals["csts"] = _i64(groups), _i64(acts), _f64(csts)
            ints["lflags"], reals["ln_eps"] = _i64(flags), _f64(eps)
        elif k == "zbl":
            reals["c"] = _f64(a["c"])
            reals["radii"] = _f64(a["radii"])
            reals["Z"] = _f64(a["Z"])
            reals["a_exp"] = _f64([a["a_exp"]])
            reals["a_prefactor"] = _f64([a["a_prefactor"]])
            ints["p"] = _i64([a["p"]])
        elif k == "conv":
            ints["irreps_in"] = _flat(a["irreps_in"])
            ints["irreps_out"] = _flat(a["irreps_out"])
            ins = []
            for j, i in enumerate(a["instructions"]):
                ins += [i["in_block"], i["out_block"], i["sh_off"], i["w_off"]]
                ints[f"cg_idx{j}"] = _i64(T[prm[f"cg_idx{j}"]])
                reals[f"cg_val{j}"] = _f64(T[prm[f"cg_val{j}"]])
            ints["instructions"] = _i64(ins)
        elif k == "edge_sum":
            ints["col"] = _i64([a["col"]])
        elif k == "node_div":
            reals["a"], reals["b"] = _f64([a["a"]]), _f64([a["b"]])
        elif k == "add":
            pass
        elif k == "gate":
            ints["irreps_in"] = _flat(a["irreps_in"])
            ints["irreps_out"] = _flat(a["irreps_out"])
            ints["n_scalars"] = _i64([a["n_scalars"]])
            ints["acts"] = _i64([ACT_CODES[a["act_scalars"]["fn"]], ACT_CODES[a["act_gates"]["fn"]]])
            reals["csts"] = _f64([a["act_scalars"]["cst"], a["act_gates"]["cst"]])
            ints["gated"] = _i64(a["gated"]).reshape(-1)
        elif k == "act":
            ints["fn"] = _i64([ACT_CODES[a["fn"]]])
            reals["cst"] = _f64([a["cst"]])
        elif k == "symcon":
            ints["irreps_in"] = _flat(a["irreps_in"])
            ints["irreps_out"] = _flat(a["irreps_out"])
            ints["agnostic"] = _i64([int(a["agnostic"])])
            for j in range(len(a["blocks"])):
                ints[f"mono{j}"] = _i64(T[prm[f"mono{j}"]])
                ints[f"uidx{j}"] = _i64(T[prm[f"uidx{j}"]])
                reals[f"uval{j}"] = _f64(T[prm[f"uval{j}"]])
                reals[f"w{j}"] = _f64(T[prm[f"w{j}"]])
        elif k == "node_input":
            ints["irreps_out"] = _flat(a["irreps_out"])
        elif k == "energy":
            ints["n_scaled"] = _i64([a.get("n_scaled", len(op.inputs))])
            reals["scale"], reals["shift"] = _f64([a["scale"]]), _f64([a["shift"]])
            reals["e0"] = _f64(T[prm["e0"]])
        else:
            raise ValueError(f"cannot lower op {k}")
        eng.add_op(k, [ids[i] for i in op.inputs], ids[op.output], ints, reals)
    return eng, ids


@dataclass
class Graph:
    """A (batched) neighbour graph in the engine's input convention."""

    positions: np.ndarray  # [N, 3]
    species: np.ndarray    # [N] model element index (int32)
    system: np.ndarray     # [N] system index (int32)
    sender: np.ndarray     # [E] int32
    receiver: np.ndarray   # [E] int32
    shifts: np.ndarray     # [E, 3] cartesian shift vectors
    n_systems: int
    version: int = -1      # neighbour-list version (reuse cached graph metadata)


class TurboMACE:
    """A loaded TurboMACE model."""

    def __init__(self, program: Program, device: str = "cpu", radial: str = "spline",
                 spline_tol: float = 1e-7, elements: Optional[Sequence[int]] = None,
                 precision: str = "fp64"):
        self.device = str(device)
        if self.device != "cpu" and re.fullmatch(r"cuda(?::[0-9]+)?", self.device) is None:
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:<nonnegative index>'")
        if radial not in ("exact", "spline"):
            raise ValueError("radial must be 'exact' or 'spline'")
        if precision not in ("fp64", "fp32"):
            raise ValueError("precision must be 'fp64' or 'fp32'")
        self.is_cuda = self.device.startswith("cuda")
        if self.is_cuda:
            idx = int(self.device.split(":")[1]) if ":" in self.device else 0
            self.device = f"cuda:{idx}"  # match the native engine even if the current device changes
        if not self.is_cuda and precision != "fp64":
            raise ValueError("the CPU backend supports only precision='fp64'")
        if self.is_cuda and not _core.has_cuda:
            raise RuntimeError("turbomace was built without CUDA support (no nvcc at build time)")
        self.program = program
        self.meta = program.meta
        self.r_max = float(self.meta["r_max"])
        self.atomic_numbers = list(self.meta["atomic_numbers"])
        self._z2idx = np.full(119, -1, dtype=np.int32)
        for i, z in enumerate(self.atomic_numbers):
            self._z2idx[z] = i
        engine_cls = None
        if self.is_cuda:
            import functools

            if radial != "spline":
                raise ValueError("the CUDA backend evaluates radial functions from spline tables")
            cls = {"fp64": "CudaEngine", "fp32": "CudaEngineF32"}[precision]
            engine_cls = functools.partial(getattr(_core, cls), device=idx)
        self.engine, self.value_ids = lower(program, engine_cls=engine_cls,
                                            spline=(radial == "spline"), spline_tol=spline_tol)
        self._hx_id = self.value_ids.get("hx")
        if elements is not None:
            self.engine.set_present_elements([int(self._z2idx[z]) for z in elements])

    @property
    def spline_error(self) -> float:
        return float(self.engine.spline_error)

    def species_of(self, numbers) -> np.ndarray:
        numbers = np.asarray(numbers)
        sp = self._z2idx[numbers]
        if (sp < 0).any():
            bad = sorted(set(numbers[sp < 0].tolist()))
            raise ValueError(f"elements {bad} are not supported by this model")
        return sp.astype(np.int32)

    def _set_features(self, system, n_systems, features):
        """Evaluate the joint embedding (if any) and hand it to the engine."""
        if self._hx_id is None:
            return None
        from .embedding import joint_embedding

        sys_np = system.cpu().numpy() if hasattr(system, "cpu") else np.asarray(system)
        feats = {k: (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))
                 for k, v in (features or {}).items()}
        hx = joint_embedding(self.program, sys_np, n_systems, feats)
        if self.is_cuda:
            import torch

            t = torch.as_tensor(hx, dtype=torch.float64, device=self.device).contiguous()
            self.engine.set_input_ptr(self._hx_id, t.data_ptr(), t.numel())
            return t  # keep alive for the call
        self.engine.set_input(self._hx_id, _f64(hx))
        return None

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems: int,
                      version: int = -1, forces: bool = True, virial: bool = True,
                      features=None, node_energy: bool = False):
        """Zero-copy evaluation on torch tensors (CPU or CUDA, the model's device).

        Index tensors must be int32, float tensors float64 and contiguous; outputs
        are freshly allocated torch tensors on the same device. Tensor metadata
        is checked without copying or synchronizing device data. Callers must
        provide valid geometry and update ``version`` when graph metadata changes.
        """
        import torch

        if isinstance(n_systems, torch.Tensor):
            raise TypeError("n_systems must be a host integer, not a tensor")
        try:
            S = operator.index(n_systems)
        except TypeError:
            raise TypeError("n_systems must be an integer") from None
        if isinstance(n_systems, (bool, np.bool_)) or S < 0 or S > np.iinfo(np.int32).max:
            raise ValueError("n_systems must be a nonnegative int32-sized integer")
        if self.is_cuda:
            device_index = int(self.device.split(":")[1]) if ":" in self.device else 0
            expected_device = torch.device("cuda", device_index)
        else:
            expected_device = torch.device("cpu")
        tensors = (("positions", positions, torch.float64), ("species", species, torch.int32),
                   ("system", system, torch.int32), ("sender", sender, torch.int32),
                   ("receiver", receiver, torch.int32), ("shifts", shifts, torch.float64))
        for name, tensor, dtype in tensors:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tensor.device != expected_device:
                raise ValueError(f"{name} must be on {expected_device}, got {tensor.device}")
            if tensor.dtype != dtype:
                raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
            if tensor.layout != torch.strided or not tensor.is_contiguous():
                raise ValueError(f"{name} must be a contiguous strided tensor")
            if tensor.is_neg() or tensor.is_conj():
                raise ValueError(f"{name} must resolve negative/conjugate view bits before evaluation")
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        if sender.ndim != 1:
            raise ValueError("sender must have shape (E,)")
        N, E = positions.shape[0], sender.shape[0]
        if max(N, E) > np.iinfo(np.int32).max:
            raise ValueError("atom and edge counts must fit int32 indices")
        if N and S == 0:
            raise ValueError("n_systems must be positive for nonempty positions")
        for name, tensor, shape in (("species", species, (N,)), ("system", system, (N,)),
                                    ("receiver", receiver, (E,)), ("shifts", shifts, (E, 3))):
            if tensor.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
        dev = positions.device
        _keep = self._set_features(system, S, features)  # noqa: F841
        energy = torch.empty(S, dtype=torch.float64, device=dev)
        F = torch.empty((N, 3), dtype=torch.float64, device=dev) if forces else None
        W = torch.empty((S, 3, 3), dtype=torch.float64, device=dev) if virial else None
        NE = torch.empty(N, dtype=torch.float64, device=dev) if node_energy else None
        if self.is_cuda:
            ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
            stream = torch.cuda.current_stream(dev).cuda_stream
            self.engine.compute_ptr(N, E, S, ptr(positions), ptr(species),
                                    ptr(system), ptr(sender), ptr(receiver), ptr(shifts),
                                    int(version), forces, virial, ptr(energy), ptr(F), ptr(W), ptr(NE),
                                    stream)
        else:
            self.engine.compute(positions.numpy(), species.numpy(), system.numpy(),
                                sender.numpy(), receiver.numpy(), shifts.numpy(), S, int(version),
                                forces, virial, energy.numpy(),
                                None if F is None else F.numpy(),
                                None if W is None else W.numpy(),
                                None if NE is None else NE.numpy())
        out = {"energy": energy}
        if forces:
            out["forces"] = F
        if virial:
            out["dE_dstrain"] = W
        if node_energy:
            out["node_energy"] = NE
        return out

    def compute_graph(self, g: Graph, forces: bool = True, virial: bool = True,
                      node_energy: bool = False, features=None) -> Dict[str, np.ndarray]:
        if self.is_cuda:
            import torch

            dev = torch.device(self.device)
            t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa
            res = self.compute_torch(
                t(g.positions, torch.float64), t(g.species, torch.int32),
                t(g.system, torch.int32), t(g.sender, torch.int32), t(g.receiver, torch.int32),
                t(np.asarray(g.shifts).reshape(-1, 3), torch.float64), g.n_systems, g.version,
                forces, virial, features, node_energy=node_energy)
            return {k: v.cpu().numpy() for k, v in res.items()}
        N, S = len(g.positions), int(g.n_systems)
        self._set_features(g.system, S, features)
        out = {"energy": np.empty(S)}
        F = np.empty((N, 3)) if forces else None
        W = np.empty((S, 3, 3)) if virial else None
        NE = np.empty(N) if node_energy else None
        self.engine.compute(
            _f64(g.positions), np.ascontiguousarray(g.species, dtype=np.int32),
            np.ascontiguousarray(g.system, dtype=np.int32),
            np.ascontiguousarray(g.sender, dtype=np.int32),
            np.ascontiguousarray(g.receiver, dtype=np.int32), _f64(g.shifts).reshape(-1, 3),
            S, g.version, forces, virial, out["energy"], F, W, NE)
        if forces:
            out["forces"] = F
        if virial:
            out["dE_dstrain"] = W  # sym(sum_e vec_e (x) dE/dvec_e) per system
        if node_energy:
            out["node_energy"] = NE
        return out

    def compute(self, atoms_list, forces: bool = True, stress: bool = True,
                node_energy: bool = False):
        """Energies/forces/stresses for one or several ase.Atoms.

        Optional ``node_energy`` is a flat array in input atom order, including
        for batches, whose per-system sums equal the total energies.
        """
        from .neighbors import build_graph

        single = not isinstance(atoms_list, (list, tuple))
        if single:
            atoms_list = [atoms_list]
        from .embedding import features_from_atoms

        g, cells, pbcs = build_graph(atoms_list, self.r_max, self.species_of)
        res = self.compute_graph(g, forces=forces, virial=stress,
                                 features=features_from_atoms(self.program, atoms_list),
                                 node_energy=node_energy)
        out = {"energy": res["energy"]}
        if node_energy:
            out["node_energy"] = res["node_energy"]
        if forces:
            out["forces"] = res["forces"]
        if stress:
            st = np.zeros((len(atoms_list), 3, 3))
            for s, (cell, pbc) in enumerate(zip(cells, pbcs)):
                vol = abs(np.linalg.det(cell))
                if np.all(pbc) and vol > 1e-10:
                    st[s] = res["dE_dstrain"][s] / vol
            out["stress"] = st
        if single:
            out = {k: (v[0] if k in ("energy", "stress") else v) for k, v in out.items()}
        return out


def load(path_or_program, device: str = "cpu", radial: str = "spline",
         spline_tol: float = 1e-7, elements=None, precision: str = "fp64") -> TurboMACE:
    prog = path_or_program if isinstance(path_or_program, Program) else Program.load(
        str(path_or_program))
    return TurboMACE(prog, device=device, radial=radial, spline_tol=spline_tol, precision=precision,
                     elements=elements)
