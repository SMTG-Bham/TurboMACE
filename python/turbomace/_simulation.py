"""Configuration and geometry shared by simulation drivers.

Configuration objects never own a live run. Native models may cache workspaces, so
independent runs using the same model must still execute sequentially.
"""

import os
from types import MappingProxyType

import numpy as np
import torch


class _SimulationConfig:
    """Read-only options and lazy, backend-aware model resolution."""

    _run_options = frozenset()
    # Finite-displacement workflows submit host arrays through compute(). The
    # MD and relaxation drivers instead need the resident ROCm tensor API.
    _hip_host_compute = False

    def _configure(self, model, options):
        options = dict(options)
        from .model import TurboMACE, as_model, load_options
        from .program import Program

        given = load_options(options)
        if given and isinstance(model, TurboMACE):
            as_model(model, **given)  # a loaded model must match them
        elif given and not isinstance(model, (Program, str, os.PathLike)):
            raise ValueError(f"{type(self).__name__}: {', '.join(sorted(given))} configure a TurboMACE model loaded "
                             f"from a path; a {type(model).__name__} was given, so set them when building it")
        if options.get("domains") is not None:
            if not getattr(model, "supports_domains", True):
                raise NotImplementedError(f"{type(model).__name__} does not support domains=")
            from copy import deepcopy
            from .domain_decomposition.grid import Grid

            if isinstance(options["domains"], Grid):
                options["domains"] = deepcopy(options["domains"])
        object.__setattr__(self, "_model_source", model)
        object.__setattr__(self, "_resolved_model", None)
        object.__setattr__(self, "_options", MappingProxyType(options))

    def __setattr__(self, name, value):
        raise AttributeError("simulation configuration is read-only; construct a new object")

    def __getattr__(self, name):
        options = self.__dict__.get("_options", {})
        if name in options:
            return options[name]
        raise AttributeError(name)

    @property
    def model(self):
        """The supplied model or model path."""
        return self._model_source

    def _resolve_model(self, device=None):
        if self._resolved_model is None:
            model = self.model
            if not hasattr(model, "compute_torch") and not hasattr(model, "_batched_evaluator"):
                from .model import load_options

                load = load_options(self._options)
                if self.domains is not None and isinstance(model, (str, os.PathLike)):
                    from .domain_decomposition.execution import _device, _model

                    if device is None:
                        device = load.pop("device", None) or _device()
                    else:
                        load.pop("device", None)
                    model = _model(model, device, **load)
                else:
                    from .model import resolve_potential

                    model = resolve_potential(model, type(self).__name__,
                                              needs=("compute_torch", "_batched_evaluator"), **load)
            if getattr(model, "is_hip", False) and not self._hip_host_compute:
                from ._hip_sim import require_opt_in

                require_opt_in("TM_HIP_SIMULATION", "HIP MD/relaxation")
                if self.domains is not None:
                    raise NotImplementedError("HIP simulation needs a single device without domains")
            object.__setattr__(self, "_resolved_model", model)
        return self._resolved_model

    @classmethod
    def _run_with_options(cls, structures, model, **options):
        """Split dynamically assembled options in dispatchers and benchmark workers."""
        run = {k: v for k, v in options.items() if k in cls._run_options}
        config = {k: v for k, v in options.items() if k not in cls._run_options}
        return cls(model, **config).run(structures, **run)

    def _multi_gpu(self, structures, run_options):
        from .multi_gpu import MultiGPU

        if not isinstance(self.model, MultiGPU):
            return False, None
        if self.domains is not None:
            raise ValueError("domains= uses one model per rank, not MultiGPU")
        options = dict(self._options, **run_options)
        md = "temperature" in self._run_options
        result = self.model._per_structure(
            type(self)._run_with_options, structures, ("temperature",) if md else (), options, global_ids=md
        )
        return True, result


def sync_interval(var, defaults, kind):
    """Most steps between host syncs of a speculative-chunk driver: the environment variable ``var`` if set (any
    device), else ``defaults[kind]``, else 1 (the CPU, where operations finish before they return and a sync costs
    nothing). Raises ``ValueError`` naming ``var`` unless its value is a positive integer."""
    v = os.environ.get(var, "")
    if v.strip():
        n = int(v)
        if n < 1:
            raise ValueError(f"{var} must be a positive integer")
        return n
    return defaults.get(kind, 1)


def driver_kind(tm, device):
    """The backend owning the device allocator, independent of the PyTorch spelling."""
    if getattr(tm, "is_hip", False):
        return "hip"
    return "cuda" if device.type == "cuda" else "cpu"


def state_device(tm, unsupported=None, atoms=None, min_atoms=0):
    """``(device, real dtype)`` of a single-device driver's packed state (positions, velocities, forces, cells and the
    optimiser or thermostat state).

    CUDA and HIP models keep float64 state on their device; CPU models float64 state on the CPU. Metal models can keep
    float32 state on ``mps``, where ``compute_torch`` reads and writes it in place (Apple GPUs have no float64), so a
    step makes no host round trip beyond the drivers' neighbour-list and finiteness checks and the log rows.
    ``unsupported``: why this run cannot keep its state on ``mps`` (``None`` when it can); it then keeps float64 state
    on the CPU, as every Metal run did before. ``atoms``: the atoms of one engine call of the run; below
    ``min_atoms`` the CPU state is faster (every small torch operation on ``mps`` costs about 15 us of launch, which
    the update of a small batch does not earn back from the engine's host copies; see the drivers' thresholds) and
    is kept. ``TM_METAL_STATE``: ``auto`` (default, as above), ``mps`` (the device state at any size; raises
    ``NotImplementedError`` with the reason for a run it does not cover) or ``cpu`` (always the host state).
    """
    if getattr(tm, "is_hip", False):
        from ._hip_sim import simulation_device

        return simulation_device(tm, torch, "MD/relaxation"), torch.float64
    if getattr(tm, "is_cuda", False):
        return torch.device(tm.device), torch.float64
    if getattr(tm, "is_metal", False):
        mode = os.environ.get("TM_METAL_STATE", "").strip().lower() or "auto"
        if mode not in ("auto", "mps", "cpu"):
            raise ValueError(f"TM_METAL_STATE must be auto, mps or cpu, got {mode!r}")
        if mode != "cpu":
            if not torch.backends.mps.is_available():
                if mode == "mps":
                    raise NotImplementedError("TM_METAL_STATE=mps needs torch with the MPS backend")
            elif unsupported is None:
                if mode == "mps" or atoms is None or atoms >= min_atoms:
                    return torch.device("mps"), torch.float32
            elif mode == "mps":
                raise NotImplementedError(f"GPU-resident Metal state (TM_METAL_STATE=mps) does not support "
                                          f"{unsupported}; unset TM_METAL_STATE to run it with the state on the CPU")
    return torch.device("cpu"), torch.float64


class BatchGeometry:
    """Pack input geometry once; algorithm-specific coordinates remain in the batch."""

    def __init__(self, items, dev, species_of, real=torch.float64):
        self.items = list(items)
        self.counts = [it.n for it in self.items]
        self.S = len(self.items)
        self.n_atoms = sum(self.counts)
        numbers = np.concatenate([it.numbers for it in self.items])
        self.species = torch.as_tensor(np.ascontiguousarray(species_of(numbers), dtype=np.int32), device=dev)
        self.pos = torch.as_tensor(
            np.concatenate([it.positions for it in self.items]), dtype=real, device=dev
        )
        self.cell = torch.as_tensor(np.stack([it.cell for it in self.items]), dtype=real, device=dev)
        self.pbc = torch.as_tensor(np.stack([it.pbc for it in self.items]), dtype=torch.bool, device=dev)

    @staticmethod
    def system_indices(counts, dev, system=None):
        if system is None:
            system = np.repeat(np.arange(len(counts)), counts)
        system = torch.as_tensor(system, dtype=torch.int64, device=dev)
        return system, system.to(torch.int32)


def has_constraints(constraints, structures):
    """Whether ``constraints`` (``md``'s or ``relax``'s argument) gives any structure a constraint."""
    from ase import Atoms

    if constraints is None:
        return False
    if isinstance(constraints, str):
        items = (
            [structures]
            if isinstance(structures, Atoms)
            else (list(structures) if isinstance(structures, (list, tuple)) else [])
        )
        return any(len(getattr(at, "constraints", ()) or ()) for at in items)
    try:
        return any(
            x is not None and (not isinstance(x, (list, tuple)) or len(x))
            for x in ([constraints] if not isinstance(constraints, (list, tuple)) else constraints)
        )
    except TypeError:
        return True
