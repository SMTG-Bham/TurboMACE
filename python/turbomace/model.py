"""Python front-end of the TurboMACE engine.

Loads a :class:`~turbomace.program.Program` into the C++ engine and evaluates it. Geometry
(positions, cell, shifts) and outputs are float64 on CPU/CUDA/HIP and the Metal host-array path;
resident Metal tensors use float32. Energies are in eV, forces in eV/Angstrom, stresses in
eV/Angstrom^3 and the virial ``dE_dstrain`` in eV. The program-to-engine lowering is in
:mod:`turbomace.lowering`.
"""

from __future__ import annotations

import operator
import os
import re
import sys
import time
import warnings
import weakref
from contextlib import contextmanager as _contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import _core
from . import _isa
from ._warn import TurboMACEWarning
from . import _cuda_io
from ._env import env_get, env_is, env_off, env_set, env_str
from ._graph_version import next_graph_version
from ._memory import _is_oom
from ._threads import omp_threads
from ._stress import stress_volume, stress_volumes
from ._hip_backend import serialized as _hip_serialized
from .lowering import _f64, _lin_fold_enabled, lower
from .program import Program

# compute() on CUDA builds the neighbour list on the GPU from this many atoms per call; below it the host list is
# faster (the lists cross near 90-130 atoms, depending on the density).
_CUDA_NL_MIN_ATOMS = 128
# With MACE-OMAT-0 medium the GPU list is faster from about 3000 expected edges of a periodic cell, but with a small
# model it is slower there: the crossover depends on the model's cost, so the rule stays by atoms rather than by
# expected edges.
# With a non-periodic axis (molecules, clusters, slabs) the GPU search has no cached preparation (its bins follow the
# extent of the atoms) and the host list has fewer pairs per atom to find: the host list wins up to about 135 atoms and
# the GPU list from about 320. The atoms of such structures therefore count 1 / _CUDA_NL_OPEN_FACTOR towards the threshold
# above: a call of them alone takes the GPU list from 256 atoms.
_CUDA_NL_OPEN_FACTOR = 2


# Up to this many atoms the engine searches the neighbours itself and builds its graph in the same step
# (engine.prepare_graph_search, the limit of its one-block binning). On SM100 that also replaces the host list below the
# thresholds above: for periodic structures at any size, and from _ENGINE_SEARCH_OPEN_ATOMS atoms per call when a
# structure has a non-periodic axis (a new bin table every call: 0.41 against 0.34 ms for ethanol, equal at 60 atoms).
# TM_NL_ENGINE=0: the separate search and graph build (A/B).
_ENGINE_SEARCH_MAX_ATOMS = 4096
_ENGINE_SEARCH_OPEN_ATOMS = 64


def _cuda_gpu_list(atoms_list) -> bool:
    """Whether :meth:`TurboMACE.compute` builds the neighbour list of this call on the GPU (see the two constants)."""
    n_atoms = sum(len(a) for a in atoms_list)
    if n_atoms < _CUDA_NL_MIN_ATOMS:
        return False
    if n_atoms >= _CUDA_NL_OPEN_FACTOR * _CUDA_NL_MIN_ATOMS:  # whatever is periodic
        return True
    n_open = sum(len(a) for a in atoms_list if not np.all(a.pbc))
    return n_atoms - n_open + n_open / _CUDA_NL_OPEN_FACTOR >= _CUDA_NL_MIN_ATOMS
# a polar model's total multipoles per atom are [q, p_y, p_z, p_x] (l = 1 in the order of the harmonics of (y, z, x),
# PolarMACE's frame; charge-only models have column 0 alone): the columns of the charges and Cartesian dipoles
_CHARGE_COLS, _DIPOLE_COLS = [0], [3, 1, 2]
# compute()'s per-atom outputs, rows in the order of the concatenated atoms; every other output has one row per
# structure. Whatever splits a batch and puts the results back (the HIP species regrouping, MultiGPU.compute) moves
# these structure by structure: a new per-atom output must be added here.
_PER_ATOM_OUTPUTS = ("forces", "node_energy", "atom_virial", "charges", "dipoles", "spins", "spin_charge_density",
                     "latent_charges", "les_node_energy")
_CUDA_RELEASE_CACHE_ATOMS = 1 << 20  # compute(): free torch's cached neighbour-list blocks before larger engine calls
# Up to this many atoms per call: packed host transfers (_cuda_io) and Verlet-skin lists kept on the device. Larger calls
# copy per array, and the engine may regenerate their edges tile by tile (_CUDA_RELEASE_CACHE_ATOMS).
_PACKED_IO_MAX_ATOMS = (1 << 20) - 1
# From this many atoms a call takes a graph without edges: the search only counts each atom's neighbours, and the engine
# finds them itself, 5 bytes per edge instead of the 36 that the list and the graph build take. With fewer atoms the list
# is faster (on a B200 by 7% for 40,000 atoms; equal from 135,000).
_COUNTS_GRAPH_ATOMS = 1 << 17
_REGEN_CHECK_ATOMS = 1 << 18  # above this, a plan that regenerates edges (regen_edges=1) gets no stored skin list
_INT32_MAX = int(np.iinfo(np.int32).max)
# compute_graph(atom_virial=...) of the inner call that runs with the per-atom virial output already set
_ATOM_VIRIAL_SET = object()


def _raw_stream(torch, index: int) -> int:
    """The current CUDA stream of device ``index`` as an address (torch's raw-stream query where it has one: a tenth
    of ``torch.cuda.current_stream(index).cuda_stream``'s host time)."""
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    return raw(index) if raw is not None else torch.cuda.current_stream(index).cuda_stream
# The next neighbour list next to a large engine (W2): the search peaks at about 25 bytes per edge (OMAT-0 medium,
# SrTiO3) and its 20-byte list stays alive while the engine builds its graph (24 bytes per edge at that peak), so
# the engine's workspace is kept when this much per edge (estimated from its last graph) is free; otherwise it is
# released (the arena is then allocated again, about 1.2 s at 12M atoms). TM_NL_RELEASE=1: always release.
_LIST_BYTES_PER_EDGE = int(os.environ.get("TM_NL_BYTES_PER_EDGE", "64") or 64)
# From this many atoms an engine can hold first-layer basis products of over 4 GiB (memory_report: conv_basis_large). They
# leave room for a list of the same size, so a larger structure checks for room below _CUDA_RELEASE_CACHE_ATOMS too.
_LARGE_BASIS_ATOMS = 1 << 16


def _free_bytes(device):
    """Device memory a new allocation can use: the driver's free memory plus the blocks torch's caching allocator
    holds unused (``_memory._auto_max_atoms`` reads the driver's figure alone, on purpose)."""
    import torch

    free, _ = torch.cuda.mem_get_info(device)
    return free + (torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


def _release_for_list(engine, n_atoms, device=None, per_atom=0):
    """Release a large CUDA engine's workspace before a neighbour-list build of ``n_atoms`` unless it fits beside it.

    ``per_atom``: a counts-only search (no edge arrays, see ``_counts_graph``) needs only about this many bytes per
    atom, whatever the engine's last graph held.
    """
    if n_atoms < _CUDA_RELEASE_CACHE_ATOMS and (
            per_atom or n_atoms < _LARGE_BASIS_ATOMS or not engine.memory_report().get("conv_basis_large", 0)):
        return
    if per_atom:  # the search needs this much, not the list estimate below
        if not env_is("TM_NL_RELEASE", "1"):
            try:
                free = _free_bytes(device)
                if free >= per_atom * n_atoms + (1 << 30):
                    return
            except Exception:  # noqa: BLE001 - no estimate: release as before
                pass
        engine.release_workspace()
        return
    if not env_is("TM_NL_RELEASE", "1"):
        try:
            rep = engine.memory_report()
            n_prev, e_prev = int(rep.get("n_nodes", 0)), int(rep.get("n_edges", 0))
            if n_prev > 0 and e_prev > 0:
                edges = 1.05 * e_prev * n_atoms / n_prev
                free = _free_bytes(device)
                if env_set("TM_DEBUG"):
                    need = _LIST_BYTES_PER_EDGE * edges + (1 << 30)
                    print(f"neighbour list: free {free / 2**30:.1f} GiB, estimate {need / 2**30:.1f} GiB "
                          f"({_LIST_BYTES_PER_EDGE} B x {edges:.3g} edges)", file=sys.stderr)
                if free >= _LIST_BYTES_PER_EDGE * edges + (1 << 30):
                    return
        except Exception:  # noqa: BLE001 - no estimate: release as before
            pass
    engine.release_workspace()


def _host_free_bytes():
    """Host memory a new allocation can use, or ``None`` when it cannot be read (not Linux): ``MemAvailable`` of
    ``/proc/meminfo``, capped by the free part (limit minus usage) of every memory-limited cgroup from this process's
    own up to the root (cgroup v2 ``memory.max`` / ``memory.current``, v1 ``memory.limit_in_bytes`` /
    ``memory.usage_in_bytes``), so a batch job's memory request counts, not only the node's."""
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().splitlines()
    except OSError:
        return free
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":  # v2
            root, limit_name, usage_name = "/sys/fs/cgroup", "memory.max", "memory.current"
        elif "memory" in parts[1].split(","):  # v1
            root, limit_name, usage_name = "/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        path = parts[2].rstrip("/")
        while True:
            try:
                with open(f"{root}{path}/{limit_name}") as f:
                    lim = f.read().strip()
                with open(f"{root}{path}/{usage_name}") as f:
                    use = int(f.read().strip())
                if lim != "max" and int(lim) < (1 << 62):
                    free = min(free, max(0, int(lim) - use))
            except (OSError, ValueError):
                pass
            if not path:
                break
            path = path.rsplit("/", 1)[0]
    return free


# The CPU search's peak per edge (about 146 bytes while the list is built, 65.5 kept), with some margin
_CPU_LIST_BYTES_PER_EDGE = 160


def _release_cpu_for_list(engine, n_atoms):
    """The MD and relaxation drivers' rebuilds from 2^20 atoms on the CPU: release the engine's workspace before
    the next neighbour list only when the list (``_CPU_LIST_BYTES_PER_EDGE`` per edge, estimated from the engine's last
    graph, plus 1 GiB) would not fit in the free host memory beside it (the CUDA rule W2 above). A released arena is
    faulted in again by the next call, which costs 25-40 ms per GB of arena (about 2-3 s per rebuild at 1M atoms).
    ``TM_NL_RELEASE=1`` always releases; no estimate (not Linux, no graph yet) releases.
    """
    if n_atoms < _CUDA_RELEASE_CACHE_ATOMS:
        return
    if not env_is("TM_NL_RELEASE", "1"):
        try:
            rep = engine.memory_report()
            n_prev, e_prev = int(rep.get("n_nodes", 0)), int(rep.get("n_edges", 0))
            free = _host_free_bytes()
            if n_prev > 0 and e_prev > 0 and free is not None:
                edges = 1.05 * e_prev * n_atoms / n_prev
                if free >= _CPU_LIST_BYTES_PER_EDGE * edges + (1 << 30):
                    return
        except Exception:  # noqa: BLE001 - no estimate: release as before
            pass
    engine.release_workspace()


# The counts-only search (no edge arrays) of a regen plan peaks at about this many bytes per atom (cell list, bins, sort
# temporaries, counts; measured 10M atoms), so the engine's workspace is kept beside it when this much is free.
_COUNTS_SEARCH_BYTES_PER_ATOM = 300
# The stored path's peak per edge: the search's 20-byte list plus the graph build's 16 bytes (sort ping-pong buffers).
_STORED_GRAPH_BYTES_PER_EDGE = 36

_MiB = 1 << 20


class _StageMarks:
    """TM_PROFILE: wall time of the host stages of :meth:`TurboMACE.compute` on CUDA (synchronised at each mark)."""

    def __init__(self, device):
        import time

        self.on = os.environ.get("TM_PROFILE", "") not in ("", "0")
        self.device, self.rows, self.time = device, [], time
        self.t = self._now()

    def _now(self):
        if not self.on:
            return 0.0
        import torch

        torch.cuda.synchronize(self.device)
        return self.time.perf_counter()

    def __call__(self, name):
        if self.on:
            now = self._now()
            self.rows.append((name, now - self.t))
            self.t = self._now()

    def report(self):
        if self.on:
            print("compute stages: " + ", ".join(f"{n} {1e3 * s:.0f} ms" for n, s in self.rows), file=sys.stderr)


def default_spline_budget(device: str = "cpu") -> int:
    """Default spline-table memory budget (bytes) for a device.

    CUDA/HIP: 1/16 of the GPU's memory, between 512 MiB and 4 GiB (4 GiB on an 80 GB A100, 1 GiB on a 16 GB card);
    MACE-OMAT-0 medium needs 232 MiB (fp32) and 464 MiB (fp64) for three elements with per-pair grids
    (TM_PAIR_GRID=0, the shared grid: 871 / 1742 MiB) and 1979 MiB in fp64 for eight
    ((Sr,Ba,Ca)(Ti,Zr,Hf,Nb)O3, pairs with equal radii sums sharing tables). CPU: 4 GiB (host memory is rarely the limit, and over budget the CPU
    falls back to the exact MLP, which is 1.8-2.3x slower).

    For Metal this returns the automatic **quintic** limit, 1/16 of total unified memory clamped
    to 512 MiB–4 GiB (512 MiB if unknown). Automatic cubic selection stops at 512 MiB.
    Passing the returned integer explicitly applies it to both table types.
    """
    if device.startswith("cuda"):
        try:
            import torch

            idx = int(device.split(":")[1]) if ":" in device else 0
            total = int(torch.cuda.get_device_properties(idx).total_memory)
        except Exception:  # no torch or no device information: a middle value
            total = 32 << 30
        return int(min(4096 * _MiB, max(512 * _MiB, total // 16)))
    if device.startswith("hip"):
        from ._hip_backend import load_backend

        idx = int(device.split(":")[1]) if ":" in device else 0
        total = int(load_backend().device_info(idx)["total_memory"])
        return int(min(4096 * _MiB, max(512 * _MiB, total // 16)))
    if device == "metal":
        return _core.metal_quintic_budget() if _core.has_metal else 512 * _MiB
    return 4096 * _MiB


@dataclass
class Graph:
    """A (batched) neighbour graph in the engine's input convention.

    Parameters
    ----------
    positions : numpy.ndarray
        Atom positions of all systems, shape ``(N, 3)``, in Angstrom.
    species : numpy.ndarray
        Model element index of each atom (not the atomic number), shape ``(N,)``, int32.
    system : numpy.ndarray
        Index of the system each atom belongs to, shape ``(N,)``, int32.
    sender : numpy.ndarray
        Sender atom of each edge, shape ``(E,)``, int32. Atom indices are global in the batch.
    receiver : numpy.ndarray
        Receiver atom of each edge, shape ``(E,)``, int32. The edge vector is
        ``positions[receiver] - positions[sender] + shifts``.
    shifts : numpy.ndarray
        Cartesian periodic-image shift vector of each edge, shape ``(E, 3)``, in Angstrom. On the CPU
        engine ``compute_graph(..., cells=...)`` also accepts an integer array of image indices
        (``build_graph(..., images=True)``); the engine then forms ``n . cell`` itself.
    n_systems : int
        Number of systems in the batch.
    version : int, optional
        Neighbour-list version. The engine reuses its cached graph metadata when the version
        is non-negative and equal to the previous call (and the atom, edge and system counts
        match); a negative value (default ``-1``) rebuilds it on every call. Change it whenever
        the sender, receiver, species or system arrays change (a CUDA model also keeps its device copy of
        those arrays for the version). :meth:`TurboMACE.device_graph` gives a copy with a version and device
        arrays, the fastest way to call ``compute_graph`` repeatedly on one topology. Take new versions from
        :func:`turbomace.next_graph_version`: the ASE calculator and the torch-sim model use the same
        process-wide counter, so one model can serve several front ends without them being handed each
        other's cached graph. Versions chosen by hand can collide with theirs.
    """

    positions: np.ndarray  # [N, 3]
    species: np.ndarray    # [N] model element index (int32)
    system: np.ndarray     # [N] system index (int32)
    sender: np.ndarray     # [E] int32
    receiver: np.ndarray   # [E] int32
    shifts: np.ndarray     # [E, 3] cartesian shift vectors
    n_systems: int
    version: int = -1      # neighbour-list version (reuse cached graph metadata)


def _device_layout(arrays, device, n, edges):
    """In-place metadata changes can preserve both identity and data_ptr()."""
    import torch

    sp, sy, sn, rc, sh = arrays
    return (sp.shape == sy.shape == (n,) and sn.shape == rc.shape == (edges,)
            and sh.shape == (edges, 3) and sh.dtype == torch.float64
            and sp.dtype == sy.dtype == sn.dtype == rc.dtype == torch.int32
            and all(a.device == device and a.is_contiguous() and not a.is_neg() for a in arrays))


def _check_pending_result(model):
    # A snapshot or warning can call user code while the shared slots are
    # still in use. Even a second calculator can share this model.
    if getattr(model, "_result_pending", False):
        raise RuntimeError("Cannot reuse this model while a result is pending")


def _guarded_evaluator(model, evaluate):
    """Prepared evaluators can submit directly, without going through compute_graph."""
    from functools import wraps

    @wraps(evaluate)
    def run(*args, **kwargs):
        _check_pending_result(model)
        return evaluate(*args, **kwargs)

    return run


def _skin_species(model):
    """A model-owned list must not keep its own engine alive until cyclic GC."""
    convert = model.species_of
    if getattr(convert, "__self__", None) is not model:
        return convert
    # Resolve the method only while the caller holds the model. Public
    # standalone builders retain their supplied callable as before.
    owner = weakref.proxy(model)
    return lambda numbers: owner.species_of(numbers)


class TurboMACE:
    """A loaded TurboMACE model that evaluates energies, forces and stresses.

    Parameters
    ----------
    program : Program
        Model program, usually from :meth:`Program.load` or the exporter.
    device : str, optional
        ``"cpu"`` (default), ``"cuda"``, ``"cuda:<index>"`` or ``"metal"`` (Apple GPU; needs
        ``precision="fp32"``; NumPy arrays and CPU tensors are used directly through unified memory).
        ``"hip"`` / ``"hip:<index>"`` selects the experimental AMD backend. Its host-array
        path uploads inputs and returns float64 outputs; an experimental capability-gated ROCm resident path is separate.
    radial : str, optional
        ``"spline"`` (default) evaluates the radial functions from splines; ``"exact"`` evaluates
        the radial MLP directly (every backend; on Metal the convolutions keep their model-specialised
        kernels, but the MLP is evaluated for every edge on each call and its values and r derivatives take
        16 bytes per edge per radial output column).
    spline_tol : float, optional
        Spline accuracy relative to the column maximum (default ``1e-7``). Ignored for
        ``radial="exact"``.
    spline_mem_budget : int, optional
        Coefficient limit in bytes per radial operator. With ``None``, :func:`default_spline_budget`
        gives the upper limit. Metal tries cubic up to 512 MiB and then quintic up to that upper
        limit. An explicit integer sets both limits. If neither table fits the engine warns and
        evaluates the exact MLP.
    elements : sequence of int, optional
        Atomic numbers of the elements to prepare the engine for in advance. Elements that
        appear in a graph are always added automatically, so this only avoids re-preparing the
        engine when a new element shows up. Entries must be integer atomic numbers of elements
        supported by the model, checked before being passed to the engine. On CUDA the spline
        tables and kernels for these elements are then built during loading instead of in the
        first call (``TM_PREPARE_AT_LOAD=0`` defers them to the first call).
    precision : str, optional
        ``"fp64"`` (default), ``"fp32"`` or ``"mixed"``. ``"fp32"`` uses the single-precision engine
        (float32 node features and spline tables). ``"mixed"`` (CUDA only) is that engine with faster
        arithmetic where it keeps the fp32 accuracy: tensor-core linears and the first interaction layer
        through its radial basis (see the accuracy documentation). Positions, shifts and outputs remain
        float64 on CPU/CUDA/HIP and the Metal host-array path; resident MPS tensors are float32.
    dispersion : Dispersion, optional
        Optional DFT-D2, D3 (BJ, zero, D3M) or D4 correction. Geometry and outputs
        remain in Angstrom/eV. CUDA adds the correction within its native call, in float64. The
        terms of D2 and D3's atom pairs without a neighbour list and of the three-body term of D3 and D4 are float32,
        unless ``precision="fp64"`` (``TM_D3_FP32``).
        CPU and Metal use float64 OpenMP. HIP defaults to a synchronous host
        correction for host arrays. Set ``TM_HIP_DISPERSION=1`` before loading
        to use AMD kernels for host arrays and resident tensors.
    num_threads : int, optional
        CPU models: OpenMP threads of this model's engine calls (default ``None``: up to ``OMP_NUM_THREADS``,
        whatever is fastest); see :attr:`num_threads`.
    polar_open_cell : str, optional
        Polar models exported with ``pbc_handling`` ``"pbc"`` or ``"slab"``: the periodic cell of the k-space sum of
        an open structure (no periodic flag). ``"box"`` is mace-torch's box around the atoms (their extent plus
        ``2 r_max + 1`` along x, y and z), as mace-torch's calculator uses; ``"given"`` is the cell given with the
        structure (mace-torch's torch-sim model uses the state's cell too, and so does
        :class:`~turbomace.torchsim.TorchSimModel` by default). ``None`` (default)
        keeps the program's choice, ``"box"`` unless it was saved with another. The CPU, Metal and CUDA engines
        build the box (on CUDA: the k-vectors follow the positions, so such a call reads the atoms' extent
        back and runs without a CUDA graph). Stored in :attr:`program` (the long-range ops' ``open_cell`` attribute).

    Attributes
    ----------
    device : str
        Normalised device name, ``"cpu"``, ``"cuda:<index>"``, ``"hip:<index>"`` or ``"metal"``.
    is_cuda : bool
        Whether the model runs on a CUDA device.
    is_hip : bool
        Whether the model uses the AMD HIP backend.
    radial : str
        Radial mode, ``"spline"`` or ``"exact"``.
    spline_tol : float
        Spline tolerance as a float.
    program : Program
        The program the model was built from.
    meta : dict
        ``program.meta``.
    r_max : float
        Cutoff radius in Angstrom.
    atomic_numbers : list of int
        Atomic numbers supported by the model, in model element order.
    engine : object
        The underlying C++ engine.
    value_ids : dict of str to int
        Engine value ids by value name.

    Raises
    ------
    ValueError
        If ``device``, ``radial`` or ``precision`` is invalid.
    RuntimeError
        If a CUDA device is requested but the package was built without CUDA support,
        or the optional HIP extension is missing or cannot be loaded.
    NotImplementedError
        If HIP is requested with an older development-only extension without inference support.
    """

    is_metal = False  # set per instance; a class default keeps partially built test doubles valid
    _metal_auto_budget = False
    is_polar = False  # long-range electrostatics (PolarMACE); set per instance
    is_les = False  # latent Ewald summation (MACELES); set per instance
    is_field = False  # a MACEField model: reads the system's external field; set per instance
    takes_system_inputs = False  # is_polar or is_field: the engine reads per-system inputs (cells, charge, spin, field)
    is_hip = False
    dispersion = None
    _skin_nl = None  # compute(skin=...): the kept neighbour list
    _bricks = "auto"  # see bricks
    _brick_run = None
    _brick_atoms = None  # a structure of this many atoms did not fit on the device in tiles

    def __init__(self, program: Program, device: str = "cpu", radial: str = "spline",
                 spline_tol: float = 1e-7, elements: Optional[Sequence[int]] = None,
                 precision: str = "fp64", dispersion=None, spline_mem_budget: Optional[int] = None,
                 num_threads: Optional[int] = None, polar_open_cell: Optional[str] = None):
        from ._hip_backend import canonical_device
        from .polar import is_polar, with_open_cell

        self.device = canonical_device(str(device))
        if self.device not in ("cpu", "metal") and re.fullmatch(r"(?:cuda|hip)(?::[0-9]+)?", self.device) is None:
            raise ValueError("device must be 'cpu', 'cuda', 'cuda:<nonnegative index>', 'metal', "
                             "'hip' or 'hip:<nonnegative index>'")
        if radial not in ("exact", "spline"):
            raise ValueError("radial must be 'exact' or 'spline'")
        if precision not in ("fp64", "fp32", "mixed"):
            raise ValueError("precision must be 'fp64', 'fp32' or 'mixed'")
        self.is_hip = self.device.startswith("hip")
        self.is_cuda = self.device.startswith("cuda")
        if precision == "mixed" and not self.is_cuda:
            raise ValueError("precision='mixed' runs on CUDA only; use 'fp32' on this device")
        engine_precision = "fp32" if precision == "mixed" else precision
        if program is not None and len(program.meta.get("program_heads") or ()) > 1 and self.device != "cpu":
            # a head per structure runs on the CPU only: elsewhere the file's default head alone
            from .embedding import select_head

            heads = program.meta["program_heads"]
            program = select_head(program, program.meta["head"])
            warnings.warn(f"this multi-head program evaluates one head per structure on the CPU only; on {self.device} "
                          f"its default head {program.meta['head']!r} of {heads} is used for every structure "
                          "(choose one with load(..., head=...))", TurboMACEWarning, stacklevel=3)
        if dispersion is not None:
            from .dispersion import Dispersion
            if getattr(dispersion, "model", None) == "fourier_d3":  # opt-in native turbomace.FourierD3
                dispersion._check_native(self.device)
            elif not isinstance(dispersion, Dispersion):
                raise TypeError("dispersion must be a turbomace.Dispersion or turbomace.FourierD3 configuration "
                                "or None")
            elif self.is_cuda and not getattr(_core, "has_dispersion", False):
                raise RuntimeError("turbomace was built without CUDA dispersion support")
            if not self.is_cuda and not getattr(_core, "has_host_dispersion", False):
                raise RuntimeError("turbomace was built without dispersion support (TURBOMACE_DISPERSION=OFF)")
        hip_backend = None
        if self.is_hip:
            from ._hip_backend import initialize_loaded_torch, load_backend

            initialize_loaded_torch()
            hip_backend = load_backend()
        self._hip_dispersion = self.is_hip and dispersion is not None and os.environ.get("TM_HIP_DISPERSION") == "1"
        if self._hip_dispersion and not getattr(hip_backend, "has_experimental_dispersion", False):
            raise RuntimeError("rebuild the HIP extension with dispersion enabled")
        self.dispersion = dispersion
        self.precision = precision
        if self.is_cuda or self.is_hip:
            idx = int(self.device.split(":")[1]) if ":" in self.device else 0
            self.device = f"{'hip' if self.is_hip else 'cuda'}:{idx}"  # pin the native engine's device
        if self.is_cuda and not _core.has_cuda:
            raise RuntimeError("turbomace was built without CUDA support (no nvcc at build time)")
        self.is_metal = self.device == "metal"
        if self.is_metal:
            if not _core.has_metal:
                raise RuntimeError("turbomace was built without Metal support (macOS only)")
            if precision != "fp32":
                raise ValueError("the Metal backend computes in float32 (Apple GPUs have no float64): "
                                 "pass precision='fp32'")
        self.radial = radial
        self.spline_tol = float(spline_tol)
        self._warned: set = set()
        if polar_open_cell is not None:  # kept in the program, so copies of the model (MultiGPU, files) keep it
            program = with_open_cell(program, polar_open_cell)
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

            from ._cuda_alloc import allocator_from_env

            allocator_from_env()  # TM_CUDA_ALLOCATOR
            cls = {"fp64": "CudaEngine", "fp32": "CudaEngineF32"}[engine_precision]
            engine_cls = functools.partial(getattr(_core, cls), device=idx)
        elif self.is_hip:
            import functools

            cls = {"fp64": "HipEngine", "fp32": "HipEngineF32"}[precision]
            engine_cls = functools.partial(getattr(hip_backend, cls), device=idx)
        elif self.is_metal:
            engine_cls = _core.MetalEngine
        elif precision == "fp32":
            engine_cls = _isa.cpu.EngineF32
        self._metal_auto_budget = self.is_metal and spline_mem_budget is None
        if spline_mem_budget is None:
            spline_mem_budget = default_spline_budget(self.device)
        if isinstance(spline_mem_budget, bool) or not isinstance(spline_mem_budget, (int, np.integer)) or \
                spline_mem_budget < 0:
            raise ValueError("spline_mem_budget must be a non-negative number of bytes or None")
        self.spline_mem_budget = int(spline_mem_budget)
        self.is_polar = is_polar(program)
        self.is_field = "field" in program.meta
        les_ops = [op for op in program.ops if op.op == "lr_les"]
        # MACELES: the latent Ewald op reads each system's cell and periodic flags, as the polar ops do
        self.is_les = bool(les_ops)
        self.takes_system_inputs = self.is_polar or self.is_field or self.is_les
        if self.is_field and self.is_hip:
            raise NotImplementedError("MACEField models run on the CPU, CUDA and Metal engines so far: their field "
                                      f"blocks have no {self.device} kernels yet")
        if self.is_field and self.is_metal and any(op.op == "field_tp" for op in program.ops):
            raise NotImplementedError("MACEField models with l >= 2 hidden features (the field_tp op) run on "
                                      "the CPU and CUDA engines so far, not on Metal")
        if self.is_les and self.is_hip:
            raise NotImplementedError("MACELES models run on the CPU, CUDA and Metal engines so far: the latent "
                                      "Ewald op has no HIP kernels yet")
        if len(les_ops) > 1:
            raise NotImplementedError("a program with more than one lr_les op is not supported")
        # CPU engines take the linear compositions from the lowering (#771); CUDA composes its own
        on_cpu = not (self.is_cuda or self.is_hip or self.is_metal)
        fold = on_cpu and _lin_fold_enabled()
        lowered_program = program
        # Exact radial evaluation would materialise the final projection and
        # its derivative per edge. CUDA splines already have their own basis.
        exact_cuda = self.is_cuda and radial == "exact" and precision != "mixed"
        single = self.meta.get("single_element") and (fold or exact_cuda)
        binary = exact_cuda and self.meta.get("restricted_elements") and len(self.meta["atomic_numbers"]) == 2
        if (single or binary) and not self.takes_system_inputs:
            from .export._single_element import factor_radial_basis

            lowered_program = factor_radial_basis(program)
        fp32_cuda = self.is_cuda and engine_precision == "fp32"
        # A CPU swap walker may lower individual layers much later, even after the switches have changed.
        # Remember only which rewrites survived the scale check, without retaining private copies of weights.
        self._cpu_pruned = self._cpu_flushed = False
        if (on_cpu or self.is_cuda) and not self.takes_system_inputs and not env_off("TM_ZERO_PROJECTION"):
            from ._zero_projection import flush_tiny_weights, prune_zero_projection, rescaled, trim_radial_suffix

            projected = prune_zero_projection(lowered_program, double=engine_precision == "fp64")
            pruned = projected
            if exact_cuda and pruned is not lowered_program:
                pruned = trim_radial_suffix(pruned)
            if on_cpu and engine_precision == "fp64":
                pruned = flush_tiny_weights(pruned)
            # Check the original factors, including those just omitted.
            if engine_precision == "fp64" and pruned is not lowered_program and rescaled(lowered_program):
                pruned = lowered_program
            if on_cpu and pruned is not lowered_program:
                self._cpu_pruned = projected is not lowered_program
                self._cpu_flushed = pruned is not projected
            lowered_program = pruned
        if (fp32_cuda and not self.takes_system_inputs and env_is("TM_PACK_ANGULAR", "1")
                and self._sm100_repeated()):
            from ._zero_projection import pack_angular_channels

            lowered_program = pack_angular_channels(lowered_program)
        self.engine, self.value_ids = lower(lowered_program, engine_cls=engine_cls,
                                            spline=(radial == "spline"), spline_tol=spline_tol,
                                            spline_mem_budget=self._spline_budget_option, fold=fold)
        if precision == "mixed":  # before the first preparation, which chooses its kernels and tables
            self.engine.mixed = True
        self._hx_id = self.value_ids.get("hx")
        # several heads in one program: the program-head index of every system, one row per system that the
        # engine gathers to the atoms; set again only when the rows change
        from .embedding import available_heads, program_heads

        self._head_id = self.value_ids["head_index"] if program_heads(program) else None
        #: The heads this model evaluates: every head of a multi-head program (each structure picks one), else
        #: the one head it was exported or loaded with.
        self.available_heads = available_heads(program)
        #: The default head (of structures that name none).
        self.head = self.meta.get("head", self.available_heads[0])
        self._head_cache = None
        # polar models: the total multipoles per atom (charges, dipoles) are read back after every call
        self._rho_id = self._spin_id = None
        self._field_id = None
        if self.is_field:  # dE/dfield of every system is read back after a call with forces: the dipole
            self._field_id = self.value_ids[self.meta["field"]["input"]]
            self.engine.add_grad_output(self._field_id)
        if self.is_polar:
            self._rho_id = self.value_ids[self.meta["polar"]["rho"]]
            self.engine.add_output(self._rho_id)
            self._rho_dipoles = self.engine.value_width(self._rho_id) >= 4
            # the spin-resolved multipoles (two channels of [q, p_y, p_z, p_x]), for spins and spin_charge_density
            self._spin_id = self.value_ids.get(self.meta["polar"].get("charges", ""))
            if self._spin_id is not None:
                self.engine.add_output(self._spin_id)
                self._spin_width = int(self.engine.value_width(self._spin_id))
        # MACELES: the latent charges and the per-atom long-range energies are read back after every call
        self._les_q_id = self._les_e_id = None
        if self.is_les:
            self._les_q_id = self.value_ids[les_ops[0].inputs[0]]
            self._les_e_id = self.value_ids[les_ops[0].output]
            self.engine.add_output(self._les_q_id)
            self.engine.add_output(self._les_e_id)
        # joint embedding with per-system features only: the engine gathers one row per system to the atoms, and
        # the last rows are reused while the features do not change (TM_EMB_SYSTEM=0: per-atom rows, A/B)
        from .embedding import per_system

        self._hx_per_system = (self._hx_id is not None and per_system(program)
                               and os.environ.get("TM_EMB_SYSTEM", "1") not in ("0", ""))
        self._hx_cache = None  # (key, rows: numpy array (CPU, Metal) or device tensor (CUDA))
        self._prepared = None  # (version, N, E, S) of the graph the CUDA engine owns (prepare_graph)
        self._graph_cache = _cuda_io.GraphIndexCache()  # compute_graph's device index arrays (CUDA)
        self._prepared_counts = False  # it was prepare_graph_counts (may exceed 2^31 edges)
        self._set_dispersion(dispersion)
        if elements is not None:
            self.engine.set_present_elements(self.species_of(elements).tolist())
            prepare = getattr(self.engine, "prepare", None) if self.is_cuda else None
            if prepare is not None and os.environ.get("TM_PREPARE_AT_LOAD", "1") not in ("0", ""):
                # spline tables, coefficients and NVRTC kernels now, not in the first compute
                prepare()
                self._flush_notices()
        # Resolve the optional CUDA policy at load time for torch users.
        # Loading a standalone model should never force a torch import.
        self._auto_compute = None
        if self.is_cuda and self.r_max == 6. and "torch" in sys.modules:
            from ._auto_skin import evaluate

            self._auto_compute = evaluate
        if num_threads is not None:
            self.num_threads = num_threads

    @property
    def bricks(self):
        """``"auto"``, ``0`` or int: when :meth:`compute` cuts a large structure into bricks.

        A brick is a box of the cell. It is evaluated on its own with the atoms around it (as many cutoffs as the
        model has layers), and the results of all bricks add up to those of the whole structure. Only the brick in
        work is on the device, so its memory no longer limits the size of the structure. Host memory does, with about
        60 bytes per atom beside the structure. Results equal those of an ordinary call to rounding.

        ``"auto"`` (the default): a CUDA call cuts a structure of 131,072 atoms or more that does not fit on the GPU
        in tiles with their inputs in host memory. The model remembers the size that did not fit. ``0``: never, such
        a call raises. A positive number: always, with at most this many atoms in a brick with its surroundings (CPU
        and CUDA).

        For models without long-range terms, external fields, joint embeddings, several heads or dispersion.
        """
        return self._bricks

    @bricks.setter
    def bricks(self, value) -> None:
        if isinstance(value, str) and value == "auto":
            pass
        elif isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("bricks must be 'auto', 0 or a positive number of atoms")
        elif value:
            from ._bricks import unsupported

            reason = unsupported(self)
            if reason or self.is_hip or self.is_metal:
                raise NotImplementedError("bricks run on CPU and CUDA models" if not reason else
                                          f"a structure in bricks cannot have {reason}")
            value = int(value)
        self._bricks, self._brick_run, self._brick_atoms = value, None, None

    @property
    def _spline_budget_option(self) -> Optional[int]:
        # Keep the numeric upper limit public, but replay the original two-limit policy on copies.
        return None if self._metal_auto_budget else self.spline_mem_budget

    @property
    def num_threads(self) -> int:
        """int: OpenMP threads of this model's CPU engine calls; ``0`` (the default) uses up to ``OMP_NUM_THREADS``.

        By default calls use all threads. After 100 calls on one structure, as in MD, the model takes at most one for
        each atom, then times half of them, a quarter and so on, as long as that is faster, and the run keeps the best
        count. Small cells on nodes with many cores need this: starting 100 threads takes longer than their share of
        the work. Longer calls and models with long-range terms, an ATM term or D4 always use all threads, and
        ``TM_AUTO_THREADS=0`` turns the search off.

        Set it (or pass ``num_threads=`` to :func:`load`) to run this model's engine calls with that many threads
        whatever ``OMP_NUM_THREADS`` says, for example several models in one process. The count is set on the
        calling thread for each call and restored afterwards, so other models, NumPy and torch keep their own.
        Results are the same bits as a process started with ``OMP_NUM_THREADS`` equal to it. It covers the engine
        call (graph build, spline tables, forward and backward) and the host neighbour search of
        :meth:`compute` and of the ASE calculator and drivers, and the host dispersion. The neighbour list (edges,
        their order, image indices) is the same at every thread count. The D3/D4 sums of the dispersion add their
        per-thread partial results in thread order (the ATM term and the EEQ gradient), so they are the same bits
        as a process with ``OMP_NUM_THREADS`` equal to ``num_threads``, and agree with other thread counts to
        rounding only. CPU models only.
        """
        return int(getattr(self.engine, "num_threads", 0))

    @num_threads.setter
    def num_threads(self, n) -> None:
        if self.is_cuda or self.is_hip or self.is_metal:
            raise ValueError("num_threads applies to CPU models only")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("num_threads must be 0 (OMP_NUM_THREADS) or a positive integer")
        self.engine.num_threads = int(n)

    @property
    def spline_error(self) -> float:
        """float: Largest radial spline error measured when the engine was last prepared.

        Samples the stored coefficients after rounding: values and derivatives (scaled by
        0.1 angstrom) are normalized by the sampled column maximum. Polynomial diagnostics
        use float64 arithmetic; backend evaluation roundoff is excluded. This is a sampled
        radial diagnostic, not a global bound or an energy/force error guarantee.
        It is ``0.0`` before the engine is first prepared (in the first evaluation, or while
        loading when ``elements`` are given on CUDA) and when splines are not in use.
        """
        return float(self.engine.spline_error)

    @property
    def notices(self) -> List[str]:
        """Fallback and spline-accuracy notices recorded so far (also emitted as warnings).

        Examples are the exact radial MLP used because the spline tables exceed the memory
        budget (CPU), or the generic CUDA kernels used because NVRTC specialisation was not
        possible. The list fills when the engine prepares a graph, so it is empty before the
        first call.
        """
        return list(getattr(self.engine, "notices", ()) or ())

    def _flush_notices(self) -> None:
        """Emit each new engine notice once as a :class:`TurboMACEWarning`."""
        notices = getattr(self.engine, "notices", None)
        if not notices:
            return
        for msg in notices:
            if msg not in self._warned:
                self._warned.add(msg)
                # A custom warning handler can start another calculation
                # between a launch and the copy out of the shared buffers.
                pending = getattr(self, "_result_pending", False)
                self._result_pending = True
                try:
                    warnings.warn(msg, TurboMACEWarning, stacklevel=3)
                finally:
                    self._result_pending = pending

    @property
    def dispersion_stats(self):
        """Native dispersion cache/allocation statistics, one entry per system or one for a batch evaluated as a
        whole, or an empty list."""
        state = getattr(self, "_dispersion_state", None)
        return [] if state is None else state.stats

    def species_of(self, numbers) -> np.ndarray:
        """Convert atomic numbers to model element indices.

        Parameters
        ----------
        numbers : array_like of int
            Atomic numbers, for example ``atoms.numbers``. Values must lie in ``[0, 118]``.

        Returns
        -------
        numpy.ndarray or numpy.int32
            int32 array of the same shape with the index of each element in
            :attr:`atomic_numbers`, or an int32 scalar for a scalar input.

        Raises
        ------
        TypeError
            If atomic numbers are not integers.
        ValueError
            If an element is not supported by the model.
        IndexError
            If an atomic number is outside ``[0, 118]``.
        """
        numbers = np.asarray(numbers)
        if numbers.size == 0:
            return np.empty(numbers.shape, dtype=np.int32)
        if numbers.dtype.kind not in "iu":
            raise TypeError("atomic numbers must be integers")
        if (numbers < 0).any() or (numbers >= len(self._z2idx)).any():
            raise IndexError("atomic numbers must lie in [0, 118]")
        sp = self._z2idx[numbers]
        if (sp < 0).any():
            bad = sorted(set(numbers[sp < 0].tolist()))
            raise ValueError(f"elements {bad} are not supported by this model")
        return sp.astype(np.int32)

    def _set_features(self, system, n_systems, features):
        """Evaluate the joint embedding (if any) and hand it to the engine, with the heads of a multi-head program."""
        if self._head_id is not None:
            self._set_heads(int(n_systems), (features or {}).get("head"))
        if self._hx_id is None:
            return None
        feats = {k: (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))
                 for k, v in (features or {}).items() if k != "head"}
        if self._hx_per_system:
            return self._set_system_features(int(n_systems), feats)
        from .embedding import joint_embedding

        sys_np = system.cpu().numpy() if hasattr(system, "cpu") else np.asarray(system)
        hx = joint_embedding(self.program, sys_np, n_systems, feats)
        if self.is_cuda:
            import torch

            t = torch.as_tensor(hx, dtype=torch.float64, device=self.device).contiguous()
            self.engine.set_input_ptr(self._hx_id, t.data_ptr(), t.numel())
            return t  # keep alive for the call
        self.engine.set_input(self._hx_id, _f64(hx))
        return None

    def _set_heads(self, n_systems, value):
        """Hand the engine the program-head index of every system, when it changed since the last call."""
        from .embedding import head_rows

        rows = head_rows(self.program, n_systems, value)
        key = rows.tobytes()
        if self._head_cache != key:
            self._head_cache = None  # the rows below replace the engine's; keep no stale key on failure
            self.engine.set_input(self._head_id, rows.astype(np.float64), True)
            self._head_cache = key

    def _set_system_features(self, n_systems, feats):
        """Per-system embedding rows (``graph_embedding``), cached by feature values; the engine gathers them."""
        from .embedding import graph_embedding

        key = None  # object arrays' bytes are pointers, not values: no cache
        if all(v.dtype.kind in "biuf" for v in feats.values()):
            key = (n_systems,) + tuple(sorted((k, v.dtype.str, v.shape, v.tobytes()) for k, v in feats.items()))
        c = self._hx_cache
        if key is not None and c is not None and c[0] == key:
            rows = c[1]
            if self.is_cuda:  # the engine holds a raw pointer: the cached tensor keeps it alive
                self.engine.set_input_ptr(self._hx_id, rows.data_ptr(), rows.numel(), True)
            return rows  # CPU: the engine still holds these rows
        hx = graph_embedding(self.program, n_systems, feats)
        if self.is_cuda:
            import torch

            rows = torch.as_tensor(hx, dtype=torch.float64, device=self.device).contiguous()
            self.engine.set_input_ptr(self._hx_id, rows.data_ptr(), rows.numel(), True)
        else:
            rows = hx
            if self.is_hip:
                # A failed native input-buffer growth discards its old pointer.
                # Do not let a later retry reuse a Python cache for those old rows.
                self._hx_cache = None
            self.engine.set_input(self._hx_id, _f64(hx), True)
        self._hx_cache = (key, rows)
        return rows

    @_hip_serialized
    def prepare_graph(self, species, system, sender, receiver, image_shifts, n_systems: int, version: int,
                      positions=None):
        """CPU, CUDA, Metal and experimental ROCm: own a neighbour list and its integer image indices.

        Later :meth:`compute_torch` calls with the same ``version`` (and atom and system counts) may pass
        ``sender=receiver=shifts=None`` and the current ``cells``: the engine reads none of the caller's edge
        arrays again, so they can be freed (about 20 bytes per edge, the largest part of large-system memory
        outside the engine). The engine keeps the indices as int8 when they fit (3 bytes per edge).

        CUDA enqueues work on the current PyTorch stream. On that stream, dropping the input tensors
        after this call is safe. If you prepare the graph on a different stream from the one that
        allocated the inputs, order the producer and preparation streams and call
        ``tensor.record_stream(preparation_stream)`` on the inputs or keep them alive until preparation
        finishes. Before using the graph on another stream, call
        ``consumer_stream.wait_stream(preparation_stream)``.

        On Metal the tensors are int32 on the CPU or on ``mps`` (read in place: unified memory); the engine sorts
        the graph on the host once, and later calls form the shifts from the image indices and ``cells`` on the GPU
        (resident MPS calls) or in float64 on the host. :meth:`prepare_graph_search` builds the graph with the GPU
        neighbour search instead.

        Parameters
        ----------
        species, system : torch.Tensor
            int32 ``(N,)`` on the model's device (CPU tensors for a CPU model).
        sender, receiver : torch.Tensor
            int32 ``(E,)``.
        image_shifts : torch.Tensor
            int32 ``(E, 3)`` integer image indices (``batched_neighbor_list(..., compact=True)``).
        n_systems : int
            Number of systems ``S``.
        version : int
            Graph version (``next_graph_version()``), non-negative.
        positions : torch.Tensor, optional
            CPU and CUDA: ``(N, 3)`` positions of this list. From ``TM_MORTON_MIN`` atoms (CPU 3072, CUDA
            16384) the engine then orders the atoms along a Morton curve within each system and species, so input in
            any order runs as fast as spatially ordered input (``TM_MORTON=0`` off). Results change at rounding level only.
        """
        _check_pending_result(self)
        if self.is_hip:
            from ._hip_torch import prepare_graph

            return prepare_graph(self, species, system, sender, receiver, image_shifts, n_systems, version)
        import torch

        if self.is_metal:
            return self._metal_prepare_graph(species, system, sender, receiver, image_shifts, n_systems, version)
        if not self.is_cuda:  # the CPU engine keeps the graph and the image indices on the host
            N, E, S = int(species.shape[0]), int(sender.shape[0]), int(n_systems)
            arrays = []
            for name, t, shape in (("species", species, (N,)), ("system", system, (N,)), ("sender", sender, (E,)),
                                   ("receiver", receiver, (E,)), ("image_shifts", image_shifts, (E, 3))):
                if not (isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.int32
                        and t.is_contiguous() and t.shape == shape):
                    raise ValueError(f"{name} must be a contiguous int32 CPU tensor of shape {shape}")
                arrays.append(t.numpy())
            if int(version) < 0:
                raise ValueError("prepare_graph needs a non-negative graph version")
            pos = None
            if positions is not None:
                pos = torch.as_tensor(positions).detach().to("cpu", torch.float64).contiguous()
                if tuple(pos.shape) != (N, 3):
                    raise ValueError(f"positions must have shape ({N}, 3)")
                pos = pos.numpy()
            self.engine.prepare_graph(*arrays, S, int(version), pos)
            self._prepared = (int(version), N, E, S)
            self._prepared_counts = False
            return
        dev = torch.device("cuda", int(self.device.split(":")[1]) if ":" in self.device else 0)
        N, E, S = int(species.shape[0]), int(sender.shape[0]), int(n_systems)
        for name, t, shape in (("species", species, (N,)), ("system", system, (N,)), ("sender", sender, (E,)),
                               ("receiver", receiver, (E,)), ("image_shifts", image_shifts, (E, 3))):
            if not (isinstance(t, torch.Tensor) and t.device == dev and t.dtype == torch.int32
                    and t.is_contiguous() and t.shape == shape):
                raise ValueError(f"{name} must be a contiguous int32 tensor of shape {shape} on {dev}")
        if int(version) < 0:
            raise ValueError("prepare_graph needs a non-negative graph version")
        self._order_positions(positions, N, dev)
        stream = torch.cuda.current_stream(dev).cuda_stream
        try:
            self.engine.prepare_graph(N, E, S, species.data_ptr(), system.data_ptr(), sender.data_ptr(),
                                      receiver.data_ptr(), image_shifts.data_ptr(), int(version), stream)
        except Exception as exc:
            # a failed build may have overwritten the owned graph (the device build reads its check at the end):
            # no call may take the earlier version without edge arrays any more
            self._prepared = None
            if isinstance(exc, RuntimeError) and _is_oom(exc):
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory in the TurboMACE engine ({exc})") from exc
            raise
        self._prepared = (int(version), N, E, S)
        self._prepared_counts = False

    def _metal_prepare_graph(self, species, system, sender, receiver, image_shifts, n_systems, version):
        import torch

        N, E, S = int(species.shape[0]), int(sender.shape[0]), int(n_systems)
        dev = species.device if isinstance(species, torch.Tensor) else None
        if dev is None or dev.type not in ("cpu", "mps"):
            raise ValueError("species must be a contiguous int32 CPU or mps tensor")
        for name, t, shape in (("species", species, (N,)), ("system", system, (N,)), ("sender", sender, (E,)),
                               ("receiver", receiver, (E,)), ("image_shifts", image_shifts, (E, 3))):
            if not (isinstance(t, torch.Tensor) and t.device == dev and t.dtype == torch.int32
                    and t.is_contiguous() and t.shape == shape):
                raise ValueError(f"{name} must be a contiguous int32 tensor of shape {shape} on {dev}")
        if int(version) < 0:
            raise ValueError("prepare_graph needs a non-negative graph version")
        if S < 0 or (N and S == 0) or S > _INT32_MAX:
            raise ValueError("n_systems must be positive for nonempty positions and fit int32")
        if dev.type == "mps":
            torch.mps.synchronize()  # the engine reads the buffers in place
        self._prepared = None
        self.engine.prepare_graph(N, E, S, *(_metal_ref(t) for t in (species, system, sender, receiver,
                                                                      image_shifts)), int(version))
        self._prepared = (int(version), N, E, S)
        self._prepared_counts = False

    def prepare_graph_search(self, positions, species, system, cells, pbc, n_systems: int, version: int,
                             cutoff=None):
        """Metal: build the engine's graph with the neighbour search on the Apple GPU.

        A cell-list search (:func:`turbomace.neighbors.metal_neighbor_list`, float32) runs in the engine's node
        order and its output is the engine's graph: the receiver CSR comes from its count pass, the senders and
        integer image indices from its fill pass, and the sender transpose is sorted on the GPU, so no edge array is
        copied, sorted or validated on the host. Later :meth:`compute_torch` calls with the same ``version`` pass
        ``sender=receiver=shifts=None`` and the current ``cells``, as after :meth:`prepare_graph`.

        Parameters
        ----------
        positions : torch.Tensor
            ``(N, 3)``: float32 on ``mps`` (read in place) or float64 on the CPU (rounded to float32 for the
            search).
        species, system : torch.Tensor
            int32 ``(N,)`` on the CPU or ``mps``.
        cells : array_like
            Row-vector cells ``(S, 3, 3)`` of the search (ignored along non-periodic axes).
        pbc : array_like
            Periodic flags ``(S, 3)`` or ``(3,)``.
        n_systems : int
            Number of systems ``S``.
        version : int
            Graph version (``next_graph_version()``), non-negative.
        cutoff : float, optional
            List cutoff; default the model's ``r_max`` (pass ``r_max + skin`` for a Verlet list).

        Returns
        -------
        int
            The number of edges.
        """
        _check_pending_result(self)
        import torch

        from .neighbors import _metal_search_args

        if not self.is_metal:
            raise ValueError("prepare_graph_search needs a Metal model (CUDA: batched_neighbor_list + prepare_graph)")
        if not (isinstance(positions, torch.Tensor) and positions.ndim == 2 and positions.shape[1] == 3
                and positions.device.type in ("cpu", "mps")):
            raise ValueError("positions must be an (N, 3) CPU or mps tensor")
        N, S = int(positions.shape[0]), int(n_systems)
        for name, t in (("species", species), ("system", system)):
            if not (isinstance(t, torch.Tensor) and t.dtype == torch.int32 and t.is_contiguous()
                    and t.shape == (N,) and t.device.type in ("cpu", "mps")):
                raise ValueError(f"{name} must be a contiguous int32 CPU or mps tensor of shape ({N},)")
        if int(version) < 0:
            raise ValueError("prepare_graph_search needs a non-negative graph version")
        if S <= 0 and N:
            raise ValueError("n_systems must be positive for nonempty positions")
        cell_np = np.ascontiguousarray((cells.detach().cpu().to(torch.float64).numpy() if torch.is_tensor(cells)
                                        else np.asarray(cells, dtype=np.float64))).reshape(-1, 3, 3)
        if cell_np.shape[0] != S:
            raise ValueError(f"cells must have shape ({S}, 3, 3)")
        pbc_np = np.asarray(pbc.detach().cpu().numpy() if torch.is_tensor(pbc) else pbc, dtype=bool).reshape(-1, 3)
        if pbc_np.shape[0] == 1 and S != 1:
            pbc_np = np.repeat(pbc_np, S, axis=0)
        if pbc_np.shape != (S, 3):
            raise ValueError(f"pbc must have shape (3,) or ({S}, 3)")
        cutoff = float(self.r_max if cutoff is None else cutoff)
        if species.device.type == "mps" or system.device.type == "mps":
            torch.mps.synchronize()
        _, _, total_bins, ref, sys_h, tab, _keep = _metal_search_args(positions, cell_np, pbc_np, cutoff, system)
        self._prepared = None
        E = self.engine.prepare_graph_search(N, S, total_bins, ref, sys_h, tab, cutoff, _metal_ref(species),
                                             int(version))
        self._prepared = (int(version), N, int(E), S)
        self._prepared_counts = False
        return int(E)

    def set_cell_list(self, cells: dict):
        """Hand the engine the cell list of the CUDA or HIP neighbour search that built the prepared graph (the
        ``cells`` dict filled by :func:`turbomace.neighbors.batched_neighbor_list`), so that with
        ``engine.regen_edges = 1`` fully tiled plans can drop the stored senders and image shifts and rebuild
        each tile's in the same order."""
        _check_pending_result(self)
        if self.is_hip:
            if not hasattr(self.engine, "_prepare_cells"):
                raise NotImplementedError("rebuild the HIP extension for device cell lists")
            from ._hip_counts import attach

            return attach(self, cells)
        if self.is_metal:
            raise NotImplementedError("Metal engines keep their edges (no per-tile edge regeneration); a cell list "
                                      "is not needed")
        import torch

        if self._prepared is None:
            raise ValueError("set_cell_list needs a graph from prepare_graph first")
        pos = cells["positions"]
        dev = pos.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        self.engine.set_cell_list(int(pos.shape[0]), int(cells["n_systems"]), pos.data_ptr(), cells["system"].data_ptr(),
                                  cells["tab"].data_ptr(), cells["bin_id"].data_ptr(), cells["wrap"].data_ptr(),
                                  cells["xw"].data_ptr(), cells["order"].data_ptr(), cells["bin_start"].data_ptr(),
                                  int(cells["bin_start"].numel()), float(cells["cutoff"]),
                                  bool(cells["self_interaction"]), stream)

    def prepare_graph_counts(self, species, system, cells, n_systems: int, version: int, positions=None):
        """Build a CUDA or HIP graph from the neighbour degrees and cell list, without explicit edge arrays.

        For HIP set ``engine.regen_edges = 1`` before the search and pass its original, unmodified dictionary.
        The search counts receiver degrees directly. Empty lists return stored arrays and use :meth:`prepare_graph`.

        ``cells`` is the dict ``batched_neighbor_list(..., cells=cells, counts_only=True)`` filled: the per-atom
        degree (``counts``) gives ``row_ptr`` (20 bytes per edge of pair
        arrays and 24 of sort scratch are never allocated), and every edge is regenerated per tile from the cell list
        (``set_cell_list`` follows at once). A plan that is not fully tiled materialises the edges by regeneration
        first. Later ``compute_torch`` calls with ``version`` pass no edge arrays, as after :meth:`prepare_graph`.
        """
        _check_pending_result(self)
        if self.is_hip:
            if not hasattr(self.engine, "_prepare_cells"):
                raise NotImplementedError("rebuild the HIP extension for counts-only graphs")
            from ._hip_counts import attach

            return attach(self, cells, (species, system, n_systems, version))
        if self.is_metal:
            raise NotImplementedError(
                "Metal has no counts-only graph: it exists so that fully tiled CUDA plans can regenerate every "
                "tile's edges from the cell list instead of storing them, and the Metal engine is not tiled; use "
                "prepare_graph_search (the GPU search builds the stored graph without host edge arrays)")
        import torch

        if not self.is_cuda:
            raise ValueError("prepare_graph_counts needs a CUDA model")
        dev = torch.device("cuda", int(self.device.split(":")[1]) if ":" in self.device else 0)
        N, S, E = int(species.shape[0]), int(n_systems), int(cells["n_edges"])
        counts = cells["counts"]
        ghost = cells.get("ghost_counts")  # a domain's search (receiver_limit): owned atoms' ghost neighbours
        checks = [("species", species, (N,), torch.int32), ("system", system, (N,), torch.int32),
                  ("counts", counts, (N,), torch.int64)] + ([] if ghost is None else
                                                            [("ghost_counts", ghost, (N,), torch.int64)])
        for name, t, shape, dt in checks:
            if not (isinstance(t, torch.Tensor) and t.device == dev and t.dtype == dt and t.is_contiguous()
                    and t.shape == shape):
                raise ValueError(f"{name} must be a contiguous {dt} tensor of shape {shape} on {dev}")
        if int(version) < 0:
            raise ValueError("prepare_graph_counts needs a non-negative graph version")
        self._order_positions(positions, N, dev)
        stream = torch.cuda.current_stream(dev).cuda_stream
        try:
            self.engine.prepare_graph_counts(N, E, S, species.data_ptr(), system.data_ptr(), counts.data_ptr(),
                                             int(version), stream, 0 if ghost is None else ghost.data_ptr())
            self._prepared = (int(version), N, E, S)
            self.set_cell_list(cells)
        except BaseException as exc:
            # The previous graph can already have been overwritten before the check failed.
            self._prepared = None
            self._prepared_counts = False
            if isinstance(exc, RuntimeError) and _is_oom(exc):
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory in the TurboMACE engine ({exc})") from exc
            raise
        self._prepared_counts = True  # (beyond 2^31 edges allowed: the tiles regenerate theirs)

    def _order_positions(self, positions, n_atoms: int, dev):
        """Hand the next graph build its positions for the spatial node order; ``None`` leaves the input order.
        (A float64 copy, when needed, is freed in stream order, after the build that reads it.)"""
        if positions is None or not hasattr(self.engine, "set_order_positions"):
            return
        import torch

        if not (isinstance(positions, torch.Tensor) and positions.device == dev and positions.shape == (n_atoms, 3)):
            raise ValueError(f"positions must be a tensor of shape ({n_atoms}, 3) on {dev}")
        pos = positions.to(torch.float64).contiguous()
        self.engine.set_order_positions(pos.data_ptr())

    def _counts_graph(self, n_atoms: int, regen: bool):
        """Whether the next large ``compute()`` builds a counts-only graph (``prepare_graph_counts``): ``True``, ``False``
        or a callable of the search's edge count that decides after the count pass.

        With ``regen`` (``regen_edges`` 1, or automatic from ``_COUNTS_GRAPH_ATOMS`` atoms, :func:`_driver_graph._regen_cells`)
        it does from ``_COUNTS_GRAPH_ATOMS`` atoms. A plan in tiles may regenerate each tile's edges, any other makes them
        all once, 5 bytes per edge. With fewer atoms it does when the last call here was tiled and about this size, or
        when the list and graph build of the stored path (36 bytes per edge) would not fit beside the engine's workspace.
        With the host offload too, unless ``TM_COUNTS_OFFLOAD=0``. ``TM_COUNTS_GRAPH=1`` always, ``0`` never (A/B).
        """
        mode = env_str("TM_COUNTS_GRAPH")
        if mode == "0" or not regen or not self.is_cuda or n_atoms <= 0:
            return False
        if mode == "1":
            return True
        import torch

        dev = torch.device(self.device)
        # Also with the host offload (TM_COUNTS_OFFLOAD=0: not there). The counts-only graph saves the stored list
        # and graph build, with the same tiles and results.
        # A call that then runs out of device memory is repeated with the stored rule, and the model keeps to it
        # (_compute_chunk_cuda): at the very limit the stored path needs a little less (25.89M atoms).
        offload = bool(getattr(self.engine, "host_offload_active", False))
        offload_ok = (os.environ.get("TM_COUNTS_OFFLOAD", "") != "0"
                      and not getattr(self, "_counts_offload_failed", False))
        if offload_ok or not offload:
            wanted = n_atoms >= _COUNTS_GRAPH_ATOMS
            if not wanted:
                try:
                    rep = self.engine.memory_report()
                    wanted = (int(rep.get("tile_rows_active", 0)) > 0
                              and n_atoms // 2 <= int(rep.get("n_nodes", 0)) <= 2 * n_atoms)
                except Exception:  # noqa: BLE001 - no history
                    pass
            if wanted:
                self._counts_after_offload = offload
                return True

        def no_room(n_edges):
            if n_edges > _INT32_MAX:  # stored graphs use int32 edge ids
                return True
            return _free_bytes(dev) < _STORED_GRAPH_BYTES_PER_EDGE * n_edges + (2 << 30)

        return no_room

    @_hip_serialized
    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems: int,
                      version: int = -1, forces: bool = True, virial: bool = True,
                      features=None, node_energy: bool = False, *, check_geometry: bool = False,
                      cells=None, pbc=None, atomic_numbers=None, total_charges=None, total_spins=None,
                      external_fields=None, out=None, atom_virial: bool = False, host_cells=None,
                      start_cells=None):
        """Evaluate the model on torch tensors without copying (CPU or CUDA, the model's device).

        Index tensors must be int32, float tensors float64 and contiguous; outputs
        are freshly allocated torch tensors on the same device. On a Metal model, tensors on the
        ``mps`` device are used in place (zero copy) and must be float32 (Apple GPUs have no
        float64); geometry, forces and the virial are then computed in float32 on the GPU, and the
        outputs are float32 MPS tensors. CPU tensors (float64) go through unified memory. Tensor metadata
        is checked without copying or synchronizing device data. CPU and Metal validate geometry
        during evaluation. CUDA calls are asynchronous by default: pass ``check_geometry=True``
        to synchronize and reject invalid geometry before returning. Callers must update
        ``version`` when graph metadata changes.

        Parameters
        ----------
        positions : torch.Tensor
            Atom positions, float64, shape ``(N, 3)``, in Angstrom.
        species : torch.Tensor
            Model element index of each atom, int32, shape ``(N,)``.
        system : torch.Tensor
            System index of each atom, int32, shape ``(N,)``.
        sender : torch.Tensor
            Edge sender atoms, int32, shape ``(E,)``.
        receiver : torch.Tensor
            Edge receiver atoms, int32, shape ``(E,)``.
        shifts : torch.Tensor
            Cartesian edge shift vectors, float64, shape ``(E, 3)``, in Angstrom. On a CUDA or CPU model also
            int32 integer image indices ``(E, 3)``: the shift is then ``shifts @ cells[system]`` of the
            receiver's system, formed inside the engine (12 instead of 24 bytes per edge, and no
            per-step shift update when the cell changes); ``cells`` is then required.
        n_systems : int
            Number of systems; a host integer (not a tensor), nonnegative and positive if there
            are atoms.
        version : int, optional
            Neighbour-list version, with the meaning given in :class:`Graph` (default ``-1``
            rebuilds the cached graph metadata on every call).
        forces : bool, optional
            Return the forces (default ``True``).
        virial : bool, optional
            Return the virial ``dE_dstrain`` (default ``True``).
        features : dict of str to array_like, optional
            Per-system or per-atom input features for models with a joint embedding (see
            :func:`turbomace.embedding.joint_embedding`). Tensors are converted to numpy.
        node_energy : bool, optional
            Return per-atom energies (default ``False``).
        check_geometry : bool, keyword-only, optional
            On CUDA, synchronize the evaluation and reject nonfinite positions or shifts, zero
            edge displacements and squared distances that underflow or overflow. Default ``False``
            preserves asynchronous execution and requires valid geometry from the caller.
            CPU and Metal always validate geometry, independently of this option.
        cells, pbc : array_like, optional
            Required with integer ``shifts`` or an engine-owned graph: ``cells`` as a contiguous float64
            tensor ``(S, 3, 3)`` on the model's device (CUDA, HIP or CPU; on Metal float64 on the CPU or float32 on
            ``mps``). Required with dispersion:
            row-vector cells in Angstrom, shape ``(S, 3, 3)``, and boolean periodic flags ``(S, 3)`` or ``(3,)``. Host arrays avoid an extra
            device-to-host transfer. D4 takes slabs and wires in a cell of non-zero volume (its charge model sums
            images in three dimensions for any periodic system). Metal computes the correction
            on the host in float64 and adds it to float32 outputs for MPS tensors. HIP resident
            tensors require ``TM_HIP_DISPERSION=1`` at load time. The neighbour reuse decision and
            charge solve can synchronize the caller stream.
        atomic_numbers : array_like, optional
            Atomic numbers in input atom order. If omitted, reconstructed from the model's
            species table on graph rebuild. Explicit values must agree with that table.
        total_charges : array_like, optional
            Total charge per system: of the D4 correction (defaults to the configured charge or zero) and of a
            polar model (default zero).
        total_spins, external_fields : array_like, optional
            Polar models: spin multiplicity ``2S + 1`` per system (default 1) and uniform external field
            ``(S, 3)`` in V/Angstrom (default zero). Polar models also need ``cells`` and ``pbc``
            (see :mod:`turbomace.polar`).
        out : tuple of torch.Tensor, keyword-only, optional
            CUDA/ROCm: ``(energy, forces, virial)`` float64 tensors to write the results into instead of fresh ones
            (``forces`` and ``virial`` are ``None`` for outputs not asked for), returned in the result dict. The
            MD step graphs pass buffers that keep their addresses, together with the same ``positions`` and
            ``cells`` tensors every call: the engine's captured graph then uses them directly (no staging copies).
            Experimental ROCm additionally accepts a fourth reusable ``node_energy`` buffer when requested;
            dispersion runs outside graph capture and may synchronize the stream.
        atom_virial : bool, keyword-only, optional
            Also return per-atom virials (default ``False``; CPU, CUDA and Metal models without polar terms or
            dispersion). Not together with ``out``.
        host_cells : numpy.ndarray, keyword-only, optional
            A float64 host copy of ``cells``, shape ``(S, 3, 3)``, with the same values. The dispersion correction
            and the inputs of a polar model then read it instead of copying ``cells`` from the device on every call
            (a host sync on CUDA). The caller keeps the two equal; the MD driver passes it while the cell is fixed.
        start_cells : numpy.ndarray, keyword-only, optional
            For ``dispersion=FourierD3(...)`` with its default mesh: the float64 host cells ``(S, 3, 3)`` that a
            run started from. The mesh is chosen for these, so that the energy has no jumps as ``cells`` changes
            (see :class:`turbomace.FourierD3`). Without it, the mesh follows ``cells`` on every call. The MD and
            relaxation drivers pass it when the cell can change. Other corrections ignore it.


        Returns
        -------
        dict of str to torch.Tensor
            Float64 on CPU/CUDA and Metal's CPU-tensor path; float32 on resident MPS:

            ``"energy"``
                Shape ``(n_systems,)``, eV.
            ``"forces"``
                Shape ``(N, 3)``, eV/Angstrom (only if ``forces``).
            ``"dE_dstrain"``
                Shape ``(n_systems, 3, 3)``, eV (only if ``virial``). Divide by the cell volume
                to obtain the stress.
            ``"node_energy"``
                Shape ``(N,)``, eV, in input atom order, summing to ``"energy"`` per system
                (only if ``node_energy``). Resident MPS node values round separately, so their
                sum can differ from the compensated system total.
            ``"atom_virial"``
                Shape ``(N, 3, 3)``, eV, in input atom order (only if ``atom_virial``; float32 on resident MPS, as
                the other outputs there): each atom's share of
                ``"dE_dstrain"``, half of every edge's symmetrised ``vec_e (x) dE/dvec_e`` at each of its two atoms
                (LAMMPS ``compute stress/atom`` and mace-torch's atomic stresses, times the volume). The atoms of a
                system sum to its ``"dE_dstrain"``.
            ``"charges"``, ``"dipoles"``, ``"dipole"``
                Polar models only: atomic charges ``(N,)`` in e, atomic dipoles ``(N, 3)`` and the total
                dipole ``sum_i (q_i r_i + p_i)`` of each system ``(n_systems, 3)`` in e Angstrom, with the
                positions as given (mace-torch's ``charges``, ``density_coefficients`` and ``dipole``).
            ``"spins"``, ``"spin_charge_density"``
                Polar models only: the atomic spin (up minus down charge, ``(N,)``, e) and each spin
                channel's multipoles ``(N, 2, w)`` (``[q, p_y, p_z, p_x]`` per channel), mace-torch's ``spins`` and
                ``spin_charge_density``.

        Raises
        ------
        TypeError
            If ``n_systems`` is not a host integer, or an argument is not a torch tensor or has
            the wrong dtype.
        ValueError
            If a tensor is on the wrong device, is not contiguous and strided, has unresolved
            negative or conjugate bits or the wrong shape; if ``n_systems`` is negative, too
            large, or zero for a nonempty system; or if the atom or edge count exceeds the int32
            range. Invalid embedding features also raise ``ValueError``. With ``atom_virial``: a polar model, a
            dispersion correction or ``out``.
        NotImplementedError
            ``atom_virial`` on a HIP model.
        RuntimeError
            If checked geometry is invalid. Positive distances whose squared norm underflows
            or whose consumed radius/inverse radius cannot be represented in the backend's
            precision are reported as too small, separately from exact coincidence. These
            representability limits depend on the backend and requested outputs.
        """
        _check_pending_result(self)
        import torch

        if atom_virial:  # opt-in: the same call with the engine's per-atom virial output set
            if out is not None:
                raise ValueError("atom_virial cannot be combined with out=")
            if not isinstance(positions, torch.Tensor):
                raise TypeError("positions must be a torch.Tensor")
            return self._with_atom_virial(
                lambda: self.compute_torch(positions, species, system, sender, receiver, shifts, n_systems, version,
                                           forces, True, features, node_energy, check_geometry=check_geometry,
                                           cells=cells, pbc=pbc, atomic_numbers=atomic_numbers,
                                           total_charges=total_charges, total_spins=total_spins,
                                           external_fields=external_fields, host_cells=host_cells,
                                           start_cells=start_cells),
                positions.shape[0] if positions.ndim == 2 else 0, virial,
                on_mps=self.is_metal and positions.device.type == "mps")
        if self.is_cuda and getattr(torch.version, "hip", None):
            raise RuntimeError("ROCm tensors cannot enter the NVIDIA backend; load with device='hip'")
        if self.is_hip and isinstance(positions, torch.Tensor) and positions.device.type == "cuda":
            from ._hip_torch import compute

            return compute(self, positions, species, system, sender, receiver, shifts, n_systems, version,
                           forces, virial, features, node_energy, check_geometry, cells, out, pbc=pbc,
                           host_cells=host_cells, total_charges=total_charges, total_spins=total_spins,
                           external_fields=external_fields, atomic_numbers=atomic_numbers)
        if self.is_hip:
            if any(isinstance(t, torch.Tensor) and t.device.type != "cpu"
                   for t in (positions, species, system, sender, receiver, shifts, cells)):
                raise NotImplementedError("HIP resident tensor execution is not implemented; pass CPU tensors "
                                          "or use compute_graph with host arrays")
            if sender is None or receiver is None or shifts is None or out is not None:
                raise NotImplementedError("HIP compute_torch needs explicit host edge arrays and allocates "
                                          "its outputs; prepared graphs and out= are not implemented")
            if isinstance(shifts, torch.Tensor) and shifts.dtype == torch.int32:
                raise NotImplementedError("HIP compute_torch requires float64 Cartesian shifts; integer image "
                                          "shifts are not implemented")
        if isinstance(n_systems, torch.Tensor):
            raise TypeError("n_systems must be a host integer, not a tensor")
        try:
            S = operator.index(n_systems)
        except TypeError:
            raise TypeError("n_systems must be an integer") from None
        big = _INT32_MAX
        if isinstance(n_systems, (bool, np.bool_)) or S < 0 or S > big:
            raise ValueError("n_systems must be a nonnegative int32-sized integer")
        on_mps = (self.is_metal and isinstance(positions, torch.Tensor)
                  and positions.device.type == "mps")
        if self.is_cuda:
            device_index = int(self.device.split(":")[1]) if ":" in self.device else 0
            expected_device = torch.device("cuda", device_index)
        elif on_mps:
            expected_device = positions.device  # zero-copy path: float32 tensors in Metal buffers
        else:
            expected_device = torch.device("cpu")
        real = torch.float32 if on_mps else torch.float64  # Apple GPUs have no float64
        # a graph the engine owns (prepare_graph): no edge arrays, the cells form the shifts
        owned = (sender is None and receiver is None and shifts is None)
        if owned and not (self._prepared is not None and self._prepared[0] == int(version)
                          and self._prepared[1] == int(positions.shape[0]) and self._prepared[3] == S):
            raise ValueError("sender, receiver and shifts may be None only for the version, atom count and "
                             "system count of the last prepare_graph call")
        image_shifts = owned or (not self.is_metal and isinstance(shifts, torch.Tensor)
                                 and shifts.dtype == torch.int32)
        tensors = (("positions", positions, real), ("species", species, torch.int32),
                   ("system", system, torch.int32))
        if not owned:
            tensors += (("sender", sender, torch.int32), ("receiver", receiver, torch.int32),
                        ("shifts", shifts, torch.int32 if image_shifts else real))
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
        if not owned and sender.ndim != 1:
            raise ValueError("sender must have shape (E,)")
        N, E = positions.shape[0], (self._prepared[2] if owned else sender.shape[0])
        if not owned:
            self._prepared = None  # these edge arrays replace the graph the engine owned
            self._prepared_counts = False
        if N > big or (E > big and not (owned and getattr(self, "_prepared_counts", False))):
            raise ValueError("atom and edge counts must fit int32 indices (more edges: an engine-owned counts-only graph, "
                             "as large compute() and md/relax batches build)")
        if N and S == 0:
            raise ValueError("n_systems must be positive for nonempty positions")
        shapes = (("species", species, (N,)), ("system", system, (N,)))
        if not owned:
            shapes += (("receiver", receiver, (E,)), ("shifts", shifts, (E, 3)))
        for name, tensor, shape in shapes:
            if tensor.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
        if image_shifts and self.is_metal:  # owned graph: the engine forms the shifts from the cells
            if not (isinstance(cells, torch.Tensor) and cells.is_contiguous() and cells.shape == (S, 3, 3)
                    and ((cells.device.type == "cpu" and cells.dtype == torch.float64)
                         or (cells.device.type == "mps" and cells.dtype == torch.float32))):
                raise ValueError("an engine-owned Metal graph needs cells as a contiguous (n_systems, 3, 3) tensor: "
                                 "float64 on the CPU or float32 on mps")
        elif image_shifts:  # integer image indices: the engine forms the vectors from the cells
            if not (isinstance(cells, torch.Tensor) and cells.device == expected_device
                    and cells.dtype == torch.float64 and cells.is_contiguous() and cells.shape == (S, 3, 3)):
                raise ValueError("int32 image shifts need cells as a contiguous float64 (n_systems, 3, 3) tensor "
                                 f"on {expected_device}")
        dev = positions.device
        _keep = self._set_features(system, S, features)  # noqa: F841
        hcells = cells if host_cells is None else host_cells  # the host-side readers' cells
        if self.takes_system_inputs:
            from .polar import set_inputs

            set_inputs(self.engine, S, hcells, pbc, total_charges, total_spins, external_fields)
        if out is not None:
            energy, F, W = out
            if not (self.is_cuda and energy.shape == (S,) and (F is None) == (not forces) and (W is None) == (not virial)
                    and (F is None or F.shape == (N, 3)) and (W is None or W.shape == (S, 3, 3))
                    and all(t.dtype == torch.float64 and t.device == dev and t.is_contiguous()
                            for t in (energy, F, W) if t is not None)):
                raise ValueError("out must be CUDA float64 contiguous tensors (energy (S,), forces (N, 3), virial "
                                 "(S, 3, 3), None for outputs not asked for) on the positions' device")
        else:
            energy = torch.empty(S, dtype=real, device=dev)
            F = torch.empty((N, 3), dtype=real, device=dev) if forces else None
            W = torch.empty((S, 3, 3), dtype=real, device=dev) if virial else None
        NE = torch.empty(N, dtype=real, device=dev) if node_energy else None
        if self.is_metal and owned:  # the cells that form the shifts of the owned graph
            if cells.device.type == "mps":
                torch.mps.synchronize()
                self.engine.set_cells_f32(S, _metal_ref(cells))
            else:
                self.engine.set_cells(S, cells.numpy())
        if on_mps:
            torch.mps.synchronize()  # the producers of the inputs must have finished before the engine reads them
            disp = None
            if self.dispersion is not None:
                # host float64 D3/D4 from the (float32) positions as given, validated before the engine runs, then
                # added to the float32 MPS outputs below (one host copy of the positions)
                disp = (np.zeros(S), np.zeros((N, 3)) if forces else None,
                        np.zeros((S, 3, 3)) if virial else None, np.zeros(N) if node_energy else None)
                self._add_host_dispersion(positions.detach().cpu().numpy().astype(np.float64), species, system, S,
                                          int(version), hcells, pbc, atomic_numbers, total_charges, *disp,
                                          start_cells=start_cells)
            ref = lambda t: (0, 0) if t is None else (t.untyped_storage().data_ptr(),  # noqa: E731
                                                    t.storage_offset() * t.element_size())
            self.engine.compute_device(N, E, S, ref(positions), ref(species), ref(system), ref(sender),
                                       ref(receiver), ref(shifts), int(version), forces, virial,
                                       ref(energy), ref(F), ref(W), ref(NE))
            if disp is not None:
                for t, d in zip((energy, F, W, NE), disp):
                    if t is not None:
                        t.add_(torch.from_numpy(d).to(device=dev, dtype=real))
        elif self.is_cuda:  # the engine on the GPU, and its dispersion
            ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
            stream = torch.cuda.current_stream(dev).cuda_stream
            args = (N, E, S, ptr(positions), ptr(species), ptr(system), ptr(sender),
                    ptr(receiver), ptr(shifts), int(version), forces, virial,
                    ptr(energy), ptr(F), ptr(W), ptr(NE), stream)
            run = None
            static = out is not None and os.environ.get("TM_STATIC_IO", "").strip() != "0"
            if self.dispersion is not None:
                def engine():
                    self.engine.set_static_io(static)  # the batch evaluator adds to its outputs in place
                    self.engine.compute_ptr(*args)
                    self.engine.set_static_io(False)

                def run():
                    state = self._dispersion_state
                    copied = state.read_ahead(int(version), N, S, hcells, pbc)
                    if copied is not None:  # cells that move: the engine computes while the host waits for them
                        engine()
                    contexts, host_cells, host_pbc = state.prepare(
                        species, system, S, int(version), hcells if copied is None else copied(), pbc, atomic_numbers,
                        total_charges, start_cells)
                    batch = state.batch
                    if batch is not None:  # the engine, then all systems in one set of kernels on the same stream
                        begun = {}
                        if copied is None:
                            if hasattr(batch, "prepare"):  # (its kernels run beside the engine's)
                                begun = batch.prepare(ptr(positions), stream)
                            engine()
                        batch.compute_ptr(ptr(positions), ptr(energy), ptr(F), ptr(W), ptr(NE), stream, **begun)
                    elif self.dispersion.model == "fourier_d3":  # the engine, then each system on the same stream
                        self.engine.compute_ptr(*args)
                        for s, context in enumerate(contexts):
                            context.compute_ptr(ptr(positions), host_cells[s], [bool(v) for v in host_pbc[s]],
                                                ptr(energy) + 8 * s, ptr(F), 0 if W is None else ptr(W) + 72 * s,
                                                ptr(NE), 0, stream, True)
                    else:
                        self.engine.compute_dispersion_ptr(*args, contexts, host_cells, host_pbc)
            self._cuda_launch(args, cells.data_ptr() if image_shifts else 0,
                              static and self.dispersion is None, run)
            if check_geometry:
                self.engine.check_geometry()
                if self._dispersion_state is not None:
                    self._dispersion_state.check()
        else:
            np_ = lambda t: None if t is None else t.numpy()  # noqa: E731
            if self.is_metal and owned:  # the engine-owned graph: no edge arrays
                self.engine.compute_owned(positions.numpy(), species.numpy(), system.numpy(), E, S, int(version),
                                          forces, virial, energy.numpy(), np_(F), np_(W), np_(NE))
            elif self.is_metal or self.is_hip:
                self.engine.compute(positions.numpy(), species.numpy(), system.numpy(),
                                    sender.numpy(), receiver.numpy(), shifts.numpy(), S, int(version),
                                    forces, virial, energy.numpy(), np_(F), np_(W), np_(NE))
            else:  # CPU: Cartesian shifts, int32 image indices with cells, or the engine-owned graph
                self.engine.compute(positions.numpy(), species.numpy(), system.numpy(), np_(sender),
                                    np_(receiver), np_(shifts), S, int(version), forces, virial,
                                    energy.numpy(), np_(F), np_(W), np_(NE),
                                    cells=cells.numpy() if image_shifts else None)
            if self.dispersion is not None:
                self._add_host_dispersion(positions.numpy(), species, system, S, int(version), hcells, pbc,
                                          atomic_numbers, total_charges, energy.numpy(),
                                          None if F is None else F.numpy(), None if W is None else W.numpy(),
                                          None if NE is None else NE.numpy(), start_cells=start_cells)
        self._flush_notices()
        out = {"energy": energy}
        if forces:
            out["forces"] = F
        if virial:
            out["dE_dstrain"] = W
        if node_energy:
            out["node_energy"] = NE
        if self.is_polar:
            out.update(self._polar_outputs_torch(positions, system, N, S))
        elif self.is_field and (forces or virial):  # the dipole -dE/dfield (CUDA and Metal)
            d = torch.from_numpy(self._field_dipole(S))
            # Metal resident (MPS) tensors: float64 on the host, returned like the other outputs (float32 on MPS)
            out["dipole"] = (d.to(device=positions.device, dtype=positions.dtype) if positions.device.type == "mps"
                             else d.to(positions.device))
        if self.is_les:
            out.update(self._les_outputs_torch(system, N, S, node_energy))
        return out

    def _discard_cuda_graph(self):
        # A failed dispatch can roll back the native graph. A null-edge
        # launch is safe again only after a successful prepare_graph.
        self._prepared = None
        self._prepared_counts = False
        self._skin_rec = None

    def _cuda_launch(self, args, image_cells: int, static_io: bool, run=None):
        """The CUDA engine call of :meth:`compute_torch`: ``engine.compute_ptr(*args)`` (or ``run()``) with the image
        cells and static IO set for the call and reset after it, and the engine's out-of-memory errors raised as
        torch's."""
        import torch

        self.engine.set_image_cells(image_cells)
        self.engine.set_static_io(static_io)
        try:
            if run is None:
                self.engine.compute_ptr(*args)
            else:
                run()
        except Exception as exc:
            self._discard_cuda_graph()
            # Raise torch's own type so callers that back off on OOM (torch-sim's autobatchers,
            # turbomace.relax) recognise it; the engine reallocates on the next call.
            if isinstance(exc, RuntimeError) and _is_oom(exc) and not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory in the TurboMACE engine ({exc})") from exc
            raise
        finally:
            self.engine.set_image_cells(0)
            self.engine.set_static_io(False)

    def _les_outputs(self, system, N, S, node_energy):
        """CPU engines, MACELES: ``latent_charges`` ``(N,)``, ``les_energy`` ``(S,)`` and, with ``node_energy``,
        ``les_node_energy`` ``(N,)`` of the last call (NumPy, user atom order)."""
        q, e = np.empty((N, 1)), np.empty((N, 1))
        self.engine.node_output(self._les_q_id, q, [0])
        self.engine.node_output(self._les_e_id, e, [0])
        out = {"latent_charges": q[:, 0], "les_energy": _system_sums(e, np.asarray(system), S)[:, 0]}
        if node_energy:
            out["les_node_energy"] = e[:, 0]
        return out

    def _les_outputs_torch(self, system, N, S, node_energy):
        """MACELES: :meth:`_les_outputs` as float64 torch tensors on the model's device."""
        import torch

        if not self.is_cuda:
            return {k: torch.from_numpy(v) for k, v in self._les_outputs(system.cpu().numpy(), N, S,
                                                                         node_energy).items()}
        dev = torch.device(self.device)
        f64 = dict(dtype=torch.float64, device=dev)
        stream = torch.cuda.current_stream(dev).cuda_stream
        q, e, E =torch.empty(N, **f64), torch.empty(N, **f64), torch.empty((S, 1), **f64)
        self.engine.node_output_ptr(self._les_q_id, q.data_ptr(), stream, [0])
        self.engine.node_output_ptr(self._les_e_id, e.data_ptr(), stream, [0])
        self.engine.system_sums_ptr(e.data_ptr(), 1, E.data_ptr(), stream)  # deterministic, unlike index_add_
        out = {"latent_charges": q, "les_energy": E[:, 0]}
        if node_energy:
            out["les_node_energy"] = e
        return out

    def _field_dipole(self, S):
        """A MACEField's total dipole ``-dE/dfield`` ``(S, 3)`` (e Angstrom) of the last call, which ran a backward
        pass: the sum over each system's atoms of the gradient of the field input."""
        g = np.empty((int(S), 3))
        self.engine.grad_system_sums(self._field_id, int(S), g)
        return -g

    def _polar_outputs_torch(self, positions, system, N, S):
        """Charges, atomic dipoles and per-system total dipoles of the last call as torch tensors."""
        import torch

        if not (self.is_cuda or (self.is_hip and positions.device.type == "cuda")):
            q, p = self._polar_multipoles(N)
            # Metal resident (MPS) tensors: float64 on the host, returned like the other outputs (float32 on MPS)
            pos, sys_ = (positions.detach().cpu().double(), system.cpu()) if positions.device.type == "mps" \
                else (positions, system)
            q, p = torch.from_numpy(q), torch.from_numpy(p)
            out = {"charges": q, "dipoles": p, "dipole": torch.from_numpy(
                _system_sums((p + q[:, None] * pos).numpy(), sys_.numpy(), S))}
            out.update({k: torch.from_numpy(v) for k, v in self._spin_outputs(N).items()})
            if positions.device.type == "mps":
                out = {k: v.to(device=positions.device, dtype=positions.dtype) for k, v in out.items()}
            return out
        f64 = dict(dtype=torch.float64, device=positions.device)
        stream = torch.cuda.current_stream(positions.device).cuda_stream
        q, D = torch.empty(N, **f64), torch.empty((S, 3), **f64)
        self.engine.node_output_ptr(self._rho_id, q.data_ptr(), stream, _CHARGE_COLS)
        if self._rho_dipoles:
            p = torch.empty((N, 3), **f64)
            self.engine.node_output_ptr(self._rho_id, p.data_ptr(), stream, _DIPOLE_COLS)
        else:
            p = torch.zeros((N, 3), **f64)
        moments = p + q[:, None] * positions
        self.engine.system_sums_ptr(moments.data_ptr(), 3, D.data_ptr(), stream)  # deterministic, unlike index_add_
        out = {"charges": q, "dipoles": p, "dipole": D}
        if self._spin_id is not None:  #
            scd = torch.empty((N, 2, self._spin_width // 2), **f64)
            self.engine.node_output_ptr(self._spin_id, scd.data_ptr(), stream, list(range(self._spin_width)))
            out.update(spins=scd[:, 0, 0] - scd[:, 1, 0], spin_charge_density=scd)
        return out

    def _polar_multipoles(self, N):
        """CPU engines: charges ``(N,)`` and Cartesian atomic dipoles ``(N, 3)`` of the last call (NumPy)."""
        q = np.empty(N)
        self.engine.node_output(self._rho_id, q.reshape(N, 1), _CHARGE_COLS)
        p = np.zeros((N, 3))
        if self._rho_dipoles:
            self.engine.node_output(self._rho_id, p, _DIPOLE_COLS)
        return q, p

    def _spin_outputs(self, N):
        """CPU engines: ``spins`` ``(N,)`` (up minus down charge) and ``spin_charge_density`` ``(N, 2, w)`` (each spin
        channel's multipoles ``[q, p_y, p_z, p_x]``, mace-torch's layout) of the last call; empty without them."""
        if self._spin_id is None:
            return {}
        scd = np.empty((N, self._spin_width))
        self.engine.node_output(self._spin_id, scd, list(range(self._spin_width)))
        scd = scd.reshape(N, 2, self._spin_width // 2)
        return {"spins": scd[:, 0, 0] - scd[:, 1, 0], "spin_charge_density": scd}

    def _check_atom_virial(self):
        """Raise unless this model can return per-atom virials (``atom_virial=True``)."""
        if self.is_hip:
            raise NotImplementedError("per-atom virials are not implemented on the HIP backend; use a CPU, CUDA or "
                                      "Metal model")
        if self.is_polar:  # the engines' own refusal, raised before any state is set
            raise ValueError("per-atom virials are not available for polar models: the long-range strain terms "
                             "belong to no atom")
        if self.is_les:
            raise ValueError("per-atom virials are not available for MACELES models: the latent Ewald strain terms "
                             "belong to no atom")
        if self.dispersion is not None:
            raise ValueError("per-atom virials are not available with a dispersion correction: the D3/D4 code "
                             "returns no per-atom virials, so the atoms would not sum to the virial")

    def _with_atom_virial(self, run, n_atoms, virial, numpy=False, on_mps=False):
        """``run()`` (an evaluation with the virial on) with the engine's per-atom virial output set to a fresh
        ``(n_atoms, 3, 3)`` float64 buffer on the model's device, unset afterwards also on error. The result gains
        ``"atom_virial"`` (NumPy if ``numpy``) and keeps ``"dE_dstrain"`` only if ``virial``. The engine fills the
        buffer in its backward pass, which the forced virial makes it run. ``on_mps``: a Metal call on resident
        ``mps`` tensors, whose per-atom virials are float32 on ``mps``, as its other outputs."""
        import torch

        self._check_atom_virial()
        if on_mps:
            buf = torch.zeros((n_atoms, 3, 3), dtype=torch.float32, device="mps")
            torch.mps.synchronize()  # the zeros exist before the engine's command buffer writes over them
            set_out = lambda b: self.engine.set_atom_virial_output_device(  # noqa: E731
                None if b is None or not n_atoms else _metal_ref(b))
        else:
            dev = torch.device(self.device) if self.is_cuda else torch.device("cpu")
            buf = torch.zeros((n_atoms, 3, 3), dtype=torch.float64, device=dev)
            set_out = lambda b: self.engine.set_atom_virial_output(  # noqa: E731
                0 if b is None or not n_atoms else b.data_ptr())
        set_out(buf)
        try:
            res = run()
        finally:
            set_out(None)
        if not virial:
            res.pop("dE_dstrain", None)
        res["atom_virial"] = buf.cpu().numpy() if numpy else buf
        return res

    @_hip_serialized
    def compute_graph(self, g: Graph, forces: bool = True, virial: bool = True,
                      node_energy: bool = False, features=None, *, cells=None, pbc=None,
                      atomic_numbers=None, total_charges=None, total_spins=None,
                      external_fields=None, atom_virial: bool = False) -> Dict[str, np.ndarray]:
        """Evaluate the model on a prebuilt neighbour graph.

        Parameters
        ----------
        g : Graph
            Batched graph; arrays are converted to the required dtypes if necessary. On a CUDA model they may also
            be torch tensors on the model's device, read in place (:meth:`device_graph` makes such a copy for
            repeated calls on one topology); host arrays are copied to the device every call, except that the
            index arrays of a non-negative ``version`` are kept on the device after its first call.
        forces : bool, optional
            Return the forces (default ``True``).
        virial : bool, optional
            Return the virial ``dE_dstrain`` (default ``True``).
        node_energy : bool, optional
            Return per-atom energies (default ``False``).
        features : dict of str to array_like, optional
            Input features for models with a joint embedding, as in :meth:`compute_torch`.
        cells, pbc, atomic_numbers, total_charges : optional
            Dispersion geometry and charge metadata, as in :meth:`compute_torch`.
            ``cells`` and ``pbc`` are required when dispersion is configured and for polar models.
        total_spins, external_fields : array_like, optional
            Polar models' spin multiplicities and external fields, as in :meth:`compute_torch`.
        atom_virial : bool, keyword-only, optional
            Also return per-atom virials (default ``False``), as in :meth:`compute_torch`.

        Returns
        -------
        dict of str to numpy.ndarray
            All float64:

            ``"energy"``
                Shape ``(n_systems,)``, eV.
            ``"forces"``
                Shape ``(N, 3)``, eV/Angstrom (only if ``forces``).
            ``"dE_dstrain"``
                Shape ``(n_systems, 3, 3)``, eV (only if ``virial``): the symmetrised
                ``sum_e vec_e (x) dE/dvec_e`` of each system, where ``vec_e`` is the vector of
                edge ``e``.
            ``"node_energy"``
                Shape ``(N,)``, eV (only if ``node_energy``).
            ``"atom_virial"``
                Shape ``(N, 3, 3)``, eV (only if ``atom_virial``): each atom's share of ``"dE_dstrain"``, as in
                :meth:`compute_torch`.
            ``"charges"``, ``"dipoles"``, ``"dipole"``, ``"spins"``, ``"spin_charge_density"``
                Polar models: atomic charges, atomic dipoles, total dipoles and the spin outputs, as in
                :meth:`compute_torch`.

        Raises
        ------
        ValueError
            If the input arrays are invalid; on CUDA, see :meth:`compute_torch`. ``atom_virial`` with a polar model
            or a dispersion correction.
        NotImplementedError
            ``atom_virial`` on a HIP model.
        RuntimeError
            If positions or shifts are nonfinite, atoms coincide along an edge, or the squared
            edge distance underflows or overflows. CUDA geometry is checked after the existing
            output transfer to the host.
        """
        _check_pending_result(self)
        if atom_virial and atom_virial is not _ATOM_VIRIAL_SET:
            # opt-in: the same call with the engine's per-atom virial output set (the marker keeps that call
            # off the packed CUDA transfers, as node_energy does)
            return self._with_atom_virial(
                lambda: self.compute_graph(g, forces, True, node_energy, features, cells=cells, pbc=pbc,
                                           atomic_numbers=atomic_numbers, total_charges=total_charges,
                                           total_spins=total_spins, external_fields=external_fields,
                                           atom_virial=_ATOM_VIRIAL_SET),
                len(g.positions), virial, numpy=True)
        if self.is_cuda:
            repeated = getattr(g, "_repeated", None)
            if repeated is not None and not atom_virial and features is None:
                result = repeated.evaluate(self, g, forces, virial, node_energy)
                if result is not None:
                    return result
            return self._compute_graph_cuda(g, forces, virial, node_energy, features, cells, pbc, atomic_numbers,
                                            total_charges, total_spins, external_fields, atom_virial)
        if self.is_hip:
            self._prepared = None  # host topology replaces any resident-owned graph
        N, S = len(g.positions), int(g.n_systems)
        self._set_features(g.system, S, features)
        if self.takes_system_inputs:
            from .polar import set_inputs

            set_inputs(self.engine, S, cells, pbc, total_charges, total_spins, external_fields)
        out = {"energy": np.empty(S)}
        F = np.empty((N, 3)) if forces else None
        W = np.empty((S, 3, 3)) if virial else None
        NE = np.empty(N) if node_energy else None
        sh = np.asarray(g.shifts)
        if sh.dtype.kind in "iu":
            # integer image indices (``build_graph(..., images=True)``): the engine forms ``n . cell``
            if cells is None:
                raise ValueError("a graph with integer image shifts needs cells=")
            self.engine.compute(
                _f64(g.positions), np.ascontiguousarray(g.species, dtype=np.int32),
                np.ascontiguousarray(g.system, dtype=np.int32),
                np.ascontiguousarray(g.sender, dtype=np.int32),
                np.ascontiguousarray(g.receiver, dtype=np.int32),
                np.ascontiguousarray(sh, dtype=np.int32).reshape(-1, 3),
                S, g.version, forces, virial, out["energy"], F, W, NE,
                cells=np.ascontiguousarray(np.asarray(cells, dtype=np.float64).reshape(-1, 3, 3)))
        else:
            self.engine.compute(
                _f64(g.positions), np.ascontiguousarray(g.species, dtype=np.int32),
                np.ascontiguousarray(g.system, dtype=np.int32),
                np.ascontiguousarray(g.sender, dtype=np.int32),
                np.ascontiguousarray(g.receiver, dtype=np.int32), _f64(g.shifts).reshape(-1, 3),
                S, g.version, forces, virial, out["energy"], F, W, NE)
        if self.dispersion is not None:
            self._add_host_dispersion(_f64(g.positions), g.species, g.system, S, int(g.version), cells, pbc,
                                      atomic_numbers, total_charges, out["energy"], F, W, NE)
        self._flush_notices()
        if forces:
            out["forces"] = F
        if virial:
            out["dE_dstrain"] = W  # sym(sum_e vec_e (x) dE/dvec_e) per system
        if node_energy:
            out["node_energy"] = NE
        if self.is_polar:
            q, p = self._polar_multipoles(N)
            out.update(charges=q, dipoles=p,
                       dipole=_system_sums(q[:, None] * _f64(g.positions).reshape(-1, 3) + p, g.system, S),
                       **self._spin_outputs(N))
        elif self.is_field and (forces or virial):  # the dipole -dE/dfield
            out["dipole"] = self._field_dipole(S)
        if self.is_les:
            out.update(self._les_outputs(g.system, N, S, node_energy))
        return out

    def _compute_graph_cuda(self, g, forces, virial, node_energy, features, cells, pbc, atomic_numbers,
                            total_charges, total_spins, external_fields, atom_virial):
        """:meth:`compute_graph` on a CUDA model."""
        packed = (_cuda_io.enabled() and self.dispersion is None and not node_energy and not self.takes_system_inputs
                  and not atom_virial)
        if packed:
            out = self._compute_device_graph(g, forces, virial, features)
            if out is not None:
                return out
        import torch

        dev = torch.device(self.device)
        if packed:
            # packed transfers: one host-to-device copy of every input, one device-to-host copy of the outputs
            io = self._io()
            pos, sp, sy, sn, rc, sh = self._cuda_graph_inputs(g, io)
            views = io.outputs(len(g.positions), int(g.n_systems), forces, virial)
            producer = torch.cuda.current_stream(pos.device)
            try:
                if not self._lean_graph_launch(pos, sp, sy, sn, rc, sh, g.n_systems, g.version, forces, virial,
                                               features, views, producer):
                    self.compute_torch(pos, sp, sy, sn, rc, sh, g.n_systems, g.version, forces, virial, features,
                                       out=(views["e"], views.get("f"), views.get("w")))
            except BaseException:
                getattr(self, "_graph_cache", _cuda_io.GraphIndexCache()).clear()  # (out of memory: free it)
                producer.synchronize()  # a warning handler may have left another stream current
                raise
            return self._fetch_io(producer)

        def t(a, dt):  # device tensors of the graph are used in place (converted only when needed)
            if isinstance(a, torch.Tensor):
                return torch.as_tensor(a, dtype=dt, device=dev).contiguous()
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

        res = self.compute_torch(
            t(g.positions, torch.float64), t(g.species, torch.int32),
            t(g.system, torch.int32), t(g.sender, torch.int32), t(g.receiver, torch.int32),
            t(g.shifts, torch.float64).reshape(-1, 3), g.n_systems, g.version,
            forces, virial, features, node_energy=node_energy, cells=cells, pbc=pbc,
            atomic_numbers=atomic_numbers, total_charges=total_charges, total_spins=total_spins,
            external_fields=external_fields)
        out = {k: v.cpu().numpy() for k, v in res.items()}
        self.engine.check_geometry()
        if self._dispersion_state is not None:
            self._dispersion_state.check()
        return out

    def _compute_device_graph(self, g, forces, virial, features):
        """:meth:`compute_graph` on a graph whose index arrays and shifts are this model's device tensors (as from
        :meth:`device_graph`), with float64 positions on the host or the device: one engine call that copies the host
        positions in, runs the model and copies energy, forces and virial back into pinned memory, then synchronizes
        and checks the geometry (``compute_io``, #765). Cached addresses also require unchanged tensor layouts.
        ``None`` when the call does not qualify (the packed path takes it), and with
        ``TM_CG_LEAN=0`` (A/B)."""
        import torch

        engine = self.engine
        lean = env_get("TM_CG_LEAN")  # (the per-call switches by env_get: a tenth of os.environ.get's host time, #746)
        if (lean is not None and lean.strip() == "0") or not hasattr(engine, "compute_io"):
            return None
        sp, sy, sn, rc, sh = g.species, g.system, g.sender, g.receiver, g.shifts
        pos = g.positions
        rec = getattr(self, "_dg_rec", None)
        try:
            S = operator.index(g.n_systems)
            version = operator.index(g.version)
        except TypeError:
            return None
        key = (S, version, bool(forces), bool(virial))
        io = getattr(self, "_cuda_io", None)
        hit = (rec is not None and rec["key"] == key and io is not None and io._in_host is rec["in_host"]
               and io._out_host is rec["out_host"])
        if hit:  # Check both object identity and storage. A tensor can be resized in place.
            a, b, c, d, e = rec["arrays"]
            ptrs = rec["ptrs"]
            hit = (sp is a() and sy is b() and sn is c() and rc is d() and sh is e()
                   and sp.data_ptr() == ptrs[0] and sy.data_ptr() == ptrs[1] and sn.data_ptr() == ptrs[2]
                   and rc.data_ptr() == ptrs[3] and sh.data_ptr() == ptrs[4]
                   and _device_layout((sp, sy, sn, rc, sh), rec["dev"], rec["N"], rec["E"]))
        if not hit:
            rec = self._device_graph_record((sp, sy, sn, rc, sh), S, version, forces, virial)
            if rec is None:
                return None
        N = rec["N"]
        if isinstance(pos, torch.Tensor):
            if (pos.device != rec["dev"] or pos.dtype != torch.float64 or pos.shape != (N, 3)
                    or not pos.is_contiguous() or pos.is_neg()):
                return None
            pos_ptr, in_bytes = pos.data_ptr(), 0
            head = (N, rec["E"], S, pos_ptr, *rec["ptrs"], version, forces, virial, *rec["outs"])
        else:
            if getattr(pos, "shape", None) != (N, 3):  # (no broadcasting; lists take the packed path)
                return None
            try:
                np.copyto(rec["h_pos"], pos)  # float64, or a type that casts to it
            except (TypeError, ValueError):
                return None
            pos_ptr, in_bytes = rec["d_pos"], rec["in_bytes"]
            head = rec["head"]  # (the arguments before the stream, made once per record, #746)
        self._prepared = None  # these edge arrays replace the graph the engine owned
        self._prepared_counts = False
        cache = getattr(self, "_graph_cache", None)
        if cache is not None and cache.key is not None:  # (as _cuda_graph_inputs with device index arrays)
            cache.clear()
        _keep = self._set_features(sy, S, features)  # noqa: F841 (alive until the call returns)
        try:
            stream = _raw_stream(torch, rec["index"])
            static = (env_get("TM_STATIC_IO") or "").strip() != "0"
            if in_bytes and stream == rec["stream"] and static == rec["static"]:
                engine.compute_io(*rec["args"])
            else:
                args = (*head, stream, rec["in_ptr"], rec["d_pos"], in_bytes, rec["out_ptr"], rec["d_out"],
                        rec["out_bytes"], static, 0, True)
                if in_bytes:
                    rec.update(stream=stream, static=static, args=args)
                engine.compute_io(*args)
        except RuntimeError as exc:
            self._dg_rec = None
            if _is_oom(exc) and not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory in the TurboMACE engine ({exc})") from exc
            raise
        self._flush_notices()
        hv = rec["h_out"]
        out = {"energy": hv["e"].copy()}
        if forces:
            out["forces"] = hv["f"].copy()
        if virial:
            out["dE_dstrain"] = hv["w"].copy()
        return out

    def _device_graph_record(self, arrays, S, version, forces, virial):
        """:meth:`_compute_device_graph`'s checks of a graph's device arrays and its pinned buffers, or ``None``."""
        import torch

        if (getattr(torch.version, "hip", None) or self.is_polar or self.is_field or self.is_les
                or not all(isinstance(a, torch.Tensor) for a in arrays)):
            return None
        index = self._cuda_index()
        dev = torch.device("cuda", index)
        sp, sy, sn, rc, sh = arrays
        N, E = sp.shape[0] if sp.ndim == 1 else -1, sn.shape[0] if sn.ndim == 1 else -1
        if (not 0 < S <= N <= _INT32_MAX or not 0 <= E <= _INT32_MAX
                or not _device_layout(arrays, dev, N, E)):
            return None
        io = self._io()
        views = io.outputs(N, S, forces, virial)
        h_out, out_ptr, d_out, out_bytes = io.out_slots()
        # Only the host slots are consumed here. New engines can write them directly on a static graph.
        if getattr(_core, "_packed_host_output", False) and views["e"].data_ptr() == d_out:
            d_out = 0
        (h_pos,), (d_pos,), in_ptr, _, in_bytes = io.slots([((N, 3), np.float64)])
        # (weak references: the record must not keep a dropped graph's device memory alive)
        rec = dict(stream=None, key=(S, version, bool(forces), bool(virial)), arrays=[weakref.ref(a) for a in arrays],
                   ptrs=[a.data_ptr() for a in arrays],
                   N=N, E=E, dev=dev, index=index, h_pos=h_pos, d_pos=d_pos.data_ptr(), in_ptr=in_ptr,
                   in_bytes=in_bytes, h_out=h_out, out_ptr=out_ptr, d_out=d_out, out_bytes=out_bytes,
                   outs=[views["e"].data_ptr(), views["f"].data_ptr() if forces else 0,
                         views["w"].data_ptr() if virial else 0],
                   in_host=io._in_host, out_host=io._out_host)
        rec["head"] = (N, E, S, rec["d_pos"], *rec["ptrs"], version, forces, virial, *rec["outs"])
        self._dg_rec = rec
        return rec

    def _lean_graph_launch(self, pos, sp, sy, sn, rc, sh, n_systems, version, forces, virial, features, views,
                           producer=None):
        """:meth:`compute_torch`'s CUDA launch for the packed :meth:`compute_graph` path without its argument checks,
        which cost about as much host time as the rest of a small call (#765). Every tensor here comes from
        :meth:`_cuda_graph_inputs` (float64/int32, contiguous, on the engine's device), so only the shapes and counts are
        checked; returns ``False`` (nothing done) where :meth:`compute_torch` must take the call: a ROCm torch, integer
        image shifts, empty graphs, models with system inputs or extra outputs, or ``TM_CG_LEAN=0`` (A/B)."""
        import torch

        if (os.environ.get("TM_CG_LEAN", "").strip() == "0" or getattr(torch.version, "hip", None)
                or self.is_polar or self.is_field or self.is_les or sh.dtype != torch.float64
                or isinstance(n_systems, (bool, np.bool_, torch.Tensor))):
            return False
        try:
            S = operator.index(n_systems)
        except TypeError:
            return False
        N, E = pos.shape[0], sn.shape[0]
        if (not 0 < S <= N <= _INT32_MAX or E > _INT32_MAX or pos.shape != (N, 3) or sp.shape != (N,)
                or sy.shape != (N,) or rc.shape != (E,) or sh.shape != (E, 3) or sn.ndim != 1
                or any(t.is_neg() for t in (pos, sp, sy, sn, rc, sh))):
            return False
        e, f, w = views["e"], views.get("f"), views.get("w")
        self._prepared = None  # these edge arrays replace the graph the engine owned
        self._prepared_counts = False
        _keep = self._set_features(sy, S, features)  # noqa: F841 (alive until the launch is queued)
        if producer is None:
            producer = torch.cuda.current_stream(pos.device)
        self._cuda_launch((N, E, S, pos.data_ptr(), sp.data_ptr(), sy.data_ptr(), sn.data_ptr(), rc.data_ptr(),
                           sh.data_ptr(), int(version), forces, virial, e.data_ptr(), 0 if f is None else f.data_ptr(),
                           0 if w is None else w.data_ptr(), 0, producer.cuda_stream),
                          0, os.environ.get("TM_STATIC_IO", "").strip() != "0")
        self._flush_notices()
        return True

    def prepare_local_updates(self, atoms, mobile, *, max_displacement=0.16):
        """Prepare repeated CUDA evaluations with a fixed background and cell.

        ``mobile`` is a nonempty sequence of distinct zero-based atom indices.
        The returned callable takes their current Cartesian positions, a host
        array of shape ``(len(mobile), 3)`` in the same order. Each atom must
        remain within ``max_displacement`` Angstrom of its original position.
        Supply unwrapped coordinates. The bound must be positive and at most the cutoff.
        Later changes to ``atoms`` are ignored.

        Results have the one-system :meth:`compute_graph` form with energy,
        forces on every atom and ``dE_dstrain``. The two-interaction MP-0 and
        MPA-0 paths use a weighted local energy difference or a full graph
        if the affected region is large. Reprepare after changing the model,
        cell, frozen sites, species or mobile set.
        """
        _check_pending_result(self)
        if not self.is_cuda:
            raise ValueError("prepare_local_updates requires CUDA")
        from ._local_updates import prepare

        return _guarded_evaluator(self, prepare(self, atoms, mobile, max_displacement))

    def prepare_crystal_strain(self, atoms, *, max_strain=0.02):
        """Prepare homogeneous deformations of one periodic CUDA crystal.

        The returned callable accepts a real host matrix ``F`` of shape (3, 3)
        and the keyword flags ``forces=True``, ``virial=True``, ``node_energy=False``.
        Every call applies ``positions @ F`` and ``cell @ F`` to the original
        structure and returns :meth:`compute_graph` outputs in the deformed
        frame. Later edits to the input atoms are ignored.

        ``max_strain`` bounds the largest singular value of ``F - I`` and
        must be between 0 and 0.1 inclusive. Preparation expands the
        neighbour cutoff to cover this range. Eligible SM100 repeats
        use the periodic basis. Other inputs require a groupable CUDA
        graph as for ``device_graph(..., repeated=True)``. Raises ValueError
        for unsupported crystals or deformations. Use :meth:`compute` for
        independent atomic motion.
        """
        _check_pending_result(self)
        if not self.is_cuda:
            raise ValueError("prepare_crystal_strain requires CUDA")
        from ._repeated import prepare_strain

        return _guarded_evaluator(self, prepare_strain(self, atoms, max_strain))

    def device_graph(self, g: Graph, *, repeated: bool | None = None) -> Graph:
        """A copy of ``g`` for repeated :meth:`compute_graph` calls on one topology (an MD loop without ASE).

        On a CUDA model the copy's arrays are torch tensors on the model's device (float64 positions and Cartesian
        shifts, int32 indices), which :meth:`compute_graph` reads in place: a call copies only the host arrays
        assigned to the copy since (typically the positions), using the full or grouped path described below. On the other
        engines the arrays are contiguous host copies in the engine's dtypes. A negative ``g.version`` (as from
        :func:`~turbomace.neighbors.build_graph`) is replaced by :func:`~turbomace.next_graph_version`, so the
        engine keeps its graph metadata between calls instead of rebuilding it every call.

        By default (``repeated=None``) SM100 tries to group repeated environments.
        From 4,096 atoms a regular lattice with a short species motif can group
        on the first call. Other graphs wait for several unchanged calls.
        Automatic grouping needs 512–1,048,576 atoms, 16–128 edges per atom
        on average and at least fourfold compression of both rows and edges.
        A failed classification or movement disables it for this graph.
        Deterministic mode skips automatic grouping. Use ``repeated=False`` for
        the full graph or ``repeated=True`` to try immediately on CUDA.
        MP-0 and MPA-0 two-interaction programs support fp64, fp32 and mixed.
        Eligible symmetric graphs have at most 511 nonzero magnitudes per axis.
        A regular lattice must reproduce the supplied coordinates and image
        shifts exactly. Its representative vectors can differ by roundoff
        from direct subtraction. Other graphs use exact float64 edge vectors.
        Only the classification is cached. All outputs are recomputed and
        floating-point reductions can differ from full evaluation.

        Typical loop::

            graph, cells, pbc = build_graph([atoms], model.r_max, model.species_of)
            dg = model.device_graph(graph)
            for step in range(n_steps):
                dg.positions = new_positions  # (N, 3) host array (one copy per call), or a CUDA tensor
                out = model.compute_graph(dg, forces=True, virial=True)

        Assign new ``positions`` (and new ``shifts``, after a cell change) to the copy, or overwrite its tensors in
        place; build a new graph and call this again when the neighbour list changes.
        """
        version = int(g.version)
        if version < 0:
            version = next_graph_version()
        dtypes = (np.float64, np.int32, np.int32, np.int32, np.int32)
        fields = (g.positions, g.species, g.system, g.sender, g.receiver)
        if self.is_cuda:
            arrays = self._device_graph_cuda(fields + (g.shifts,), dtypes + (np.float64,))
        else:
            sh = np.asarray(g.shifts.cpu() if hasattr(g.shifts, "cpu") else g.shifts)
            arrays = [np.array(a.cpu() if hasattr(a, "cpu") else a, dtype=dt, order="C", copy=True)
                      for a, dt in zip(fields, dtypes)]
            # integer image indices stay integers (the CPU engine forms n . cell with cells=)
            arrays.append(np.array(sh, dtype=np.int32 if sh.dtype.kind in "iu" else np.float64, order="C",
                                   copy=True).reshape(-1, 3))
        graph = Graph(arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], int(g.n_systems), version)
        auto = (repeated is None and self.is_cuda and graph.n_systems == 1
                and 512 <= len(graph.positions) <= 2**20
                and 16 * len(graph.positions) <= len(graph.sender) <= 128 * len(graph.positions)
                and env_get("TM_DETERMINISTIC") in (None, "", "0")
                and self.engine._repeated_allowed and self._sm100_repeated())
        if (auto or repeated) and self.is_cuda:
            from ._repeated import Repeated

            graph._repeated = Repeated(automatic=auto, species=g.species)
        return graph

    def _sm100_repeated(self):
        # The capability belongs to the engine device, independent of
        # the caller's current device and stream. Query it once per model.
        capability = getattr(self, "_sm100_device", None)
        index = self._cuda_index()
        if capability is None or capability[0] != index:
            import torch

            self._sm100_device = capability = (index, torch.cuda.get_device_capability(index) == (10, 0))
        return capability[1]

    def _device_graph_cuda(self, fields, dtypes):
        """:meth:`device_graph`'s arrays on a CUDA model: new contiguous allocations on the model's device (never views
        of the caller's memory), the last one the ``(E, 3)`` shifts."""
        import torch

        dev = torch.device("cuda", self._cuda_index())
        tdt = {np.float64: torch.float64, np.int32: torch.int32}

        def own(a, dt):
            if isinstance(a, torch.Tensor):
                return a.detach().to(device=dev, dtype=tdt[dt], copy=True).contiguous()
            return torch.as_tensor(np.ascontiguousarray(a, dtype=dt), device=dev).clone()

        arrays = [own(a, dt) for a, dt in zip(fields, dtypes)]
        arrays[-1] = arrays[-1].reshape(-1, 3)
        return arrays

    def _cuda_graph_inputs(self, g, io):
        """The CUDA inputs of a packed :meth:`compute_graph` call (positions, species, system, sender, receiver, shifts)
        as device tensors: the graph's torch tensors in place (converted only when needed), its host arrays staged in
        one copy, except the index arrays of a non-negative version after its first call, which come from the
        model's :class:`._cuda_io.GraphIndexCache` (that version promises they are unchanged)."""
        import torch

        dev = torch.device("cuda", self._cuda_index())
        arrays = [g.positions, g.species, g.system, g.sender, g.receiver, g.shifts]
        types = ((np.float64, torch.float64),) + ((np.int32, torch.int32),) * 4 + ((np.float64, torch.float64),)
        on_dev = [isinstance(a, torch.Tensor) for a in arrays]
        cache = getattr(self, "_graph_cache", None)
        if cache is None:
            cache = self._graph_cache = _cuda_io.GraphIndexCache()
        key = None if any(on_dev[1:5]) else cache.make_key(g.version, len(g.positions), len(g.sender), g.n_systems)
        held = cache.get(key)  # (a miss drops the old entry before this call stages its arrays)
        stage = [None if on_dev[i] or (held is not None and 1 <= i <= 4) else np.ascontiguousarray(a, dtype=nt)
                 for i, (a, (nt, _)) in enumerate(zip(arrays, types))]
        if stage[5] is not None:
            stage[5] = stage[5].reshape(-1, 3)
        out = io.stage(stage) if any(a is not None for a in stage) else [None] * 6
        for i, (a, (_, tt)) in enumerate(zip(arrays, types)):
            if on_dev[i]:
                x = torch.as_tensor(a, dtype=tt, device=dev)
                out[i] = (x.reshape(-1, 3) if i == 5 else x).contiguous()
            elif held is not None and 1 <= i <= 4:
                out[i] = held[i - 1]
        if held is None and key is not None:  # own copies: the next call's staging overwrites these views
            cache.put(key, [t.clone() for t in out[1:5]])
        return out

    def _io(self):
        """The model's packed-transfer helper (:mod:`._cuda_io`), made on first use."""
        io = getattr(self, "_cuda_io", None)
        if io is None:
            io = self._cuda_io = _cuda_io.CudaIO(self.device)
        return io

    def _cuda_index(self) -> int:
        """The index of the CUDA device this model's engine runs on (``"cuda"`` is device 0, as in compute_torch)."""
        idx = getattr(self, "_cuda_device_index", None)
        if idx is None:
            idx = self._cuda_device_index = int(self.device.split(":")[1]) if ":" in self.device else 0
        return idx

    def _list_radius(self, version, ref):
        """Name the radius of the next list: the CUDA engine keeps the order of a thin one without counting its edges
        inside the cutoff (``TM_SKIN_ROWS``)."""
        if not self.is_hip:
            self.engine.set_list_cutoff(version, ref.get("radius", 0.0))

    def _compute_skin_cuda(self, atoms, ref, cell, pbc, pos, stress, node_energy, features=None, volume=None):
        """:meth:`_launch_skin_cuda` then :meth:`_collect_skin_cuda`: the result dict, or ``None`` when the fast path
        does not apply."""
        pending = self._launch_skin_cuda(atoms, ref, cell, pbc, pos, stress, node_energy, features, volume)
        return None if pending is None else self._collect_skin_cuda(pending)

    def _launch_skin_cuda(self, atoms, ref, cell, pbc, pos, stress, node_energy, features=None, volume=None):
        """ASE calculator fast path on CUDA: one structure on a Verlet-skin list kept by the engine.

        ``ref`` is :meth:`SkinGraphBuilder.topology`'s record. The list (species, system, edges, int32 image shifts) is
        copied to the device and handed to ``prepare_graph`` once per version; every call then stages only the
        positions and the cell (one copy), passes ``sender=receiver=shifts=None`` (the engine forms the shifts from the
        cell, so no per-call shift update or Cartesian-shift copy) with persistent buffers so that the engine's
        captured graph reads and writes them directly (static IO), and reads energy, forces and virial back in one
        copy. Returns, without waiting for the device, what :meth:`_collect_skin_cuda` takes to read the results back
        (the dict of :meth:`_finish`), or ``None`` when the fast path does not apply. ``volume``:
        ``stress_volume(cell, pbc, self.is_polar)`` when the caller has it already.
        """
        import torch

        N, E, ver = len(atoms), ref.n_edges(), int(ref["version"])
        if (not _cuda_io.enabled() or E == 0 or ver < 0 or self.dispersion is not None or node_energy
                or self.takes_system_inputs or N > _PACKED_IO_MAX_ATOMS):
            return None
        io = self._io()
        # On a hit we only need the current stream address. The staging path
        # also needs a torch stream object for event recording and copies.
        st = cached = None
        td = getattr(self, "_topo_dev", None)
        restaged = td is None or td[0] != ver or self._prepared != (ver, N, E, 1)
        if restaged:
            cached = _cuda_io._views_cached()
            st = torch.cuda.current_stream(io.device)
            edges = ref.engine_edges(self._cuda_index())  # the GPU search's device arrays as they are (#762)
            host = [e for e in edges if isinstance(e, np.ndarray)]  # or host arrays: staged with the species
            sp, sy, *staged = io.stage([ref["species"], ref["system"]] + host, st, cached)
            sn, rc, sh = staged or edges
            sp, sy = sp.clone(), sy.clone()
            self._list_radius(ver, ref)
            self.prepare_graph(sp, sy, sn, rc, sh, 1, ver)
            self._topo_dev = td = (ver, sp, sy)
        if features is None:
            from .embedding import features_from_atoms

            features = features_from_atoms(self.program, [atoms])
        index = io.device.index if io.device.index is not None else torch.cuda.current_device()
        rec = self._skin_io_record(io, N, stress, index)
        if rec is not None:
            # (#765) the positions and the cell go into the pinned staging buffer here and the engine copies them in,
            # runs, and copies the outputs back in one call; _collect_skin_cuda synchronizes (finish_io)
            stream = st.cuda_stream if restaged else _raw_stream(torch, index)
            if restaged:
                io._ev.synchronize()  # (the topology's copy out of the staging buffer)
            np.copyto(rec["h_pos"], pos)
            np.copyto(rec["h_cell"], cell)
            _keep = self._set_features(ref["system"], 1, features)  # (td[2]'s host copy: no device read)
            # Only the current stream and the per-call static-I/O switch
            # can change while this record and topology are both current.
            before = (N, E, 1, rec["d_pos"], td[1].data_ptr(), td[2].data_ptr(),
                      0, 0, 0, ver, True, stress, *rec["outs"])
            copies = (rec["in_ptr"], rec["d_pos"], rec["in_bytes"], rec["out_ptr"],
                      0 if (N <= 1280 and stress and rec["outs"][0] == rec["d_out"]
                            and getattr(_core, "_packed_host_output", False)) else rec["d_out"],
                      rec["out_bytes"])
            # The native compute path binds a different callable to "fixed".
            # Keep its plan independent even when both APIs share the same IO.
            if stress and not features and index == io.device.index:
                rec["ase_fixed"] = (self._prepared, td, before, copies)
            self._submit_skin_io(io, rec, before, copies, stream)
            return (stream, cached, cell, pbc, stress, volume, _keep, rec)
        if st is None:
            cached = _cuda_io._views_cached()
            st = torch.cuda.current_stream(io.device)
        pos_t, cell_t = io.stage([np.ascontiguousarray(pos), np.ascontiguousarray(cell).reshape(1, 3, 3)], st, cached)
        views = io.outputs(N, 1, True, stress, cached=cached)
        if features is None:
            from .embedding import features_from_atoms

            features = features_from_atoms(self.program, [atoms])
        e, f, w = views["e"], views["f"], views.get("w")
        _keep = None  # the joint embedding's device rows, kept alive until the results are read
        if pos_t.device.index != self._cuda_index() or getattr(torch.version, "hip", None):
            # buffers on another device than the engine's (or ROCm torch): compute_torch's checks report it
            self.compute_torch(pos_t, td[1], td[2], None, None, None, 1, ver, forces=True, virial=stress,
                               features=features, cells=cell_t, out=(e, f, w))
        else:
            # compute_torch's CUDA path for the engine-owned graph without its argument checks, which cost about as
            # much host time as the rest of this call: every tensor here was made above (float64/int32, contiguous,
            # on the engine's device, of the prepared shapes), the graph is the one prepared for (ver, N, E, 1) and
            # the model has no dispersion or per-system inputs (checked above)
            _keep = self._set_features(ref["system"], 1, features)  # (td[2]'s host copy: no device read)
            if st.device_index != pos_t.device.index:
                st = torch.cuda.current_stream(pos_t.device)
            self._cuda_launch((N, E, 1, pos_t.data_ptr(), td[1].data_ptr(), td[2].data_ptr(), 0, 0, 0, ver, True,
                               stress, e.data_ptr(), f.data_ptr(), 0 if w is None else w.data_ptr(), 0, st.cuda_stream),
                              cell_t.data_ptr(), os.environ.get("TM_STATIC_IO", "").strip() != "0")
            try:
                self._flush_notices()
            except BaseException:
                # No pending record reaches _collect_skin_cuda on a warning error.
                # Finish reading the shared inputs before another stream can reuse them.
                st.synchronize()
                raise
        return (st, cached, cell, pbc, stress, volume, _keep, None)

    def _launch_fixed_ase(self, ref, cell, pbc, pos, volume):
        """Submit a previously staged list after the calculator has checked its geometry."""
        rec = getattr(self, "_skin_rec", None)
        plan = rec.get("ase_fixed") if rec is not None else None
        if plan is None:
            return None
        prepared, td, before, copies = plan
        io = self._cuda_io
        if (prepared is not self._prepared or td is not self._topo_dev or ref["version"] != td[0]
                or rec["key"] != (len(pos), True) or io._in_host is not rec["in_host"]
                or io._out_host is not rec["out_host"] or io.device.index != rec["index"]
                or self._cuda_device_index != rec["index"] or self._head_id is not None or self._hx_id is not None
                or not _cuda_io.enabled() or (env_get("TM_CG_LEAN") or "").strip() == "0"):
            return None
        stream = _raw_stream(io.torch, rec["index"])
        np.copyto(rec["h_pos"], pos)
        np.copyto(rec["h_cell"], cell)
        self._submit_skin_io(io, rec, before, copies, stream)
        return stream, None, cell, pbc, True, volume, None, rec

    def _submit_skin_io(self, io, rec, before, copies, stream):
        try:
            self.engine.compute_io(*before, stream, *copies,
                                   (env_get("TM_STATIC_IO") or "").strip() != "0", rec["d_cell"], False)
        except Exception as exc:
            self._discard_cuda_graph()
            if isinstance(exc, RuntimeError) and _is_oom(exc) and not isinstance(exc, io.torch.cuda.OutOfMemoryError):
                raise io.torch.cuda.OutOfMemoryError(f"CUDA out of memory in the TurboMACE engine ({exc})") from exc
            raise
        try:
            self._flush_notices()
        except BaseException:
            # Warnings can raise after submission, before the caller gets
            # a pending record. Drain the stream before reusing its slots.
            self._finish_skin_io(stream)
            raise

    def _finish_skin_io(self, stream):
        try:
            self.engine.finish_io(stream)
        except Exception:
            self._discard_cuda_graph()
            raise

    def _skin_io_record(self, io, N, stress, stream_index):
        """The pinned slots of :meth:`_launch_skin_cuda`'s ``compute_io`` call for ``N`` atoms, kept between calls while
        the staging buffers are the same; ``None`` where the call stages through :meth:`._cuda_io.CudaIO.stage`
        (``TM_CG_LEAN=0``, a ROCm torch, an engine without ``compute_io``, or buffers on another device)."""
        import torch

        if (env_get("TM_CG_LEAN") or "").strip() == "0":
            self._skin_rec = None
            return None
        rec = getattr(self, "_skin_rec", None)
        if (rec is not None and rec["key"] == (N, bool(stress)) and io._in_host is rec["in_host"]
                and io._out_host is rec["out_host"] and stream_index == rec["index"] == self._cuda_index()):
            return rec
        self._skin_rec = None
        if getattr(torch.version, "hip", None) or not hasattr(self.engine, "compute_io"):
            return None
        views = io.outputs(N, 1, True, stress)
        (h_pos, h_cell), (d_pos, d_cell), in_ptr, _, in_bytes = io.slots([((N, 3), np.float64),
                                                                          ((3, 3), np.float64)])
        index = self._cuda_index()
        if d_pos.device.index != index or stream_index != index:
            return None
        h_out, out_ptr, d_out, out_bytes = io.out_slots()
        rec = dict(key=(N, bool(stress)), index=index, h_pos=h_pos, h_cell=h_cell, d_pos=d_pos.data_ptr(),
                   d_cell=d_cell.data_ptr(), in_ptr=in_ptr, in_bytes=in_bytes, h_out=h_out, out_ptr=out_ptr,
                   d_out=d_out, out_bytes=out_bytes,
                   outs=[views["e"].data_ptr(), views["f"].data_ptr(), views["w"].data_ptr() if stress else 0],
                   in_host=io._in_host, out_host=io._out_host)
        self._skin_rec = rec
        return rec

    def _collect_skin_cuda(self, pending):
        """The results of a :meth:`_launch_skin_cuda` call: one copy back, the geometry check, and the dict of
        :meth:`_finish` (one structure; formed here directly, the same bits)."""
        st, cached, cell, pbc, stress, volume, _, rec = pending
        if rec is not None:  # compute_io: the outputs are in the pinned buffer once the stream is done
            self._finish_skin_io(st)
            hv = rec["h_out"]
            out = {"energy": hv["e"][0], "forces": hv["f"].copy()}
            if stress:
                vol = stress_volume(cell, pbc, self.is_polar) if volume is None else volume
                out["stress"] = hv["w"][0] / vol if vol else np.zeros((3, 3))
            return out
        res = self._fetch_io(st, cached)
        out = {"energy": res["energy"][0], "forces": res["forces"]}
        if stress:
            vol = stress_volume(cell, pbc, self.is_polar) if volume is None else volume
            out["stress"] = res["dE_dstrain"][0] / vol if vol else np.zeros((3, 3))
        return out

    def _fetch_io(self, stream=None, cached=None):
        """Outputs of the last packed call as the dict of :meth:`compute_graph` (one copy, geometry checked)."""
        res = self._io().fetch(stream, cached)
        # (fetch synchronized the stream: the flag's host copy, written by the call's last node, is current; #765)
        getattr(self.engine, "check_geometry_synced", self.engine.check_geometry)()
        names = {"e": "energy", "f": "forces", "w": "dE_dstrain"}
        return {names[k]: v for k, v in res.items()}

    def _set_dispersion(self, dispersion):
        """Evaluate the correction ``dispersion`` (``None``: none) with this model."""
        self.dispersion, self._dispersion_state = dispersion, None
        if dispersion is not None:
            from .dispersion import _DispersionState

            index = int(self.device.split(":")[1]) if self.is_cuda else None
            self._dispersion_state = _DispersionState(
                dispersion, self.atomic_numbers, self.device if self._hip_dispersion else "cpu" if index is None else index,
                single=self.is_cuda and self.precision != "fp64")
            if self.device == "cpu" and (dispersion.atm or dispersion.model == "d4"):
                self.engine.auto_threads = False  # the last bits of these sums depend on the thread count

    def _with_dispersion(self, dispersion):
        """This model and ``dispersion`` on the same engine, for :meth:`_add_correction` beside the calls of the model."""
        from copy import copy

        both = copy(self)
        both._set_dispersion(dispersion)
        return both

    def _add_host_dispersion(self, positions, species, system, S, version, cells, pbc, atomic_numbers,
                             total_charges, energy, F, W, NE, start_cells=None):
        """CPU/HIP/Metal host-array models: add each system's correction to NumPy outputs in place."""
        state = self._dispersion_state
        contexts, host_cells, host_pbc = state.prepare(species, system, S, version, cells, pbc,
                                                       atomic_numbers, total_charges, start_cells)
        add_call_ms = getattr(self.engine, "add_call_ms", None)  # CPU: counts in the engine's choice of threads
        start = time.perf_counter()
        with omp_threads(self):  # the model's threads
            state.add_host(contexts, host_cells, host_pbc, np.ascontiguousarray(positions, dtype=np.float64),
                           energy, F, W, NE)
        if add_call_ms is not None:
            add_call_ms(1e3 * (time.perf_counter() - start))

    def _add_correction(self, positions, species, system, n_systems, version, cells, pbc, total_charges, energy, forces=None,
                        virial=None, node_energy=None):
        """Add the D2, D3 or D4 correction alone to the float64 outputs of :meth:`compute_torch` on the CPU or CUDA.
        ``cells`` and ``pbc`` are host arrays and the other arguments those of :meth:`compute_torch`."""
        if not self.is_cuda:
            outputs = (None if t is None else np.asarray(t) for t in (energy, forces, virial, node_energy))
            self._add_host_dispersion(np.asarray(positions), species, system, n_systems, version, cells, pbc, None, total_charges,
                                      *outputs)
            return
        import torch

        stream = torch.cuda.current_stream(positions.device).cuda_stream
        at, e, f, w, ne = (0 if t is None else t.data_ptr() for t in (positions, energy, forces, virial, node_energy))

        def run():
            state = self._dispersion_state
            contexts, host_cells, host_pbc = state.prepare(species, system, n_systems, version, cells, pbc, None, total_charges)
            if state.batch is not None:
                state.batch.compute_ptr(at, e, f, w, ne, stream)
            # All evaluations are queued before the host waits for any (D4 checks its charges at the end).
            geometry = [(host_cells[s], host_pbc[s].tolist()) for s in range(len(contexts))]
            for context, (cell, periodic) in zip(contexts, geometry):
                context.prepare_ptr(at, cell, periodic, stream)
            for s, (context, (cell, periodic)) in enumerate(zip(contexts, geometry)):
                context.compute_ptr(at, cell, periodic, e + 8 * s, f, w and w + 72 * s, ne, 0, stream, True, prepared=True,
                                    deferred=True)
            for context in contexts:
                context.check()

        self._cuda_launch((), 0, False, run)

    def _compute_correction(self, atoms_list, forces, stress, node_energy, single):
        """:meth:`compute` of the D2, D3 or D4 correction alone, for a list of structures on the CPU or CUDA."""
        if self.is_cuda:
            return self._compute_cuda(atoms_list, forces, stress, node_energy, single, None, chunk=self._correction_chunk)
        cells = [np.asarray(a.cell.array, dtype=np.float64) for a in atoms_list]
        pbcs = [np.asarray(a.pbc, dtype=bool) for a in atoms_list]
        return self._finish(self._correction_chunk(atoms_list, forces, stress, node_energy), cells, pbcs, forces, stress,
                            node_energy, single)

    def _correction_chunk(self, atoms_list, forces, stress, node_energy, atom_virial=False):
        """The correction alone in the layout of :meth:`_compute_chunk_cuda`."""
        counts, S = [len(a) for a in atoms_list], len(atoms_list)
        positions = np.ascontiguousarray(np.concatenate([a.positions for a in atoms_list]), dtype=np.float64)
        shapes = dict(energy=(S,), forces=(len(positions), 3) if forces else None, dE_dstrain=(S, 3, 3) if stress else None,
                      node_energy=(len(positions),) if node_energy else None)
        if self.is_cuda:
            import torch

            positions = torch.as_tensor(positions, device=self.device)
            out = {k: torch.zeros(v, dtype=torch.float64, device=self.device) for k, v in shapes.items() if v is not None}
        else:
            out = {k: np.zeros(v) for k, v in shapes.items() if v is not None}
        self._add_correction(positions, self.species_of(np.concatenate([a.numbers for a in atoms_list])),
                             np.repeat(np.arange(S, dtype=np.int32), counts), S, -1, np.stack([a.cell.array for a in atoms_list]),
                             np.stack([a.pbc for a in atoms_list]).astype(bool), self.dispersion.charges_from_atoms(atoms_list),
                             *(out.get(k) for k in shapes))
        if self.is_cuda:
            out = {k: v.cpu().numpy() for k, v in out.items()}
            self._dispersion_state.check()
        return out

    def autotune(self, atoms, *, cache_dir=None, refresh=False):
        """Choose a short-cell CUDA schedule for repeated native force and stress calls.

        Call once with a representative periodic ASE structure on a CUDA fp32
        or mixed spline model. The search uses this model's automatic list,
        validates against exact fp64 and times complete calls. Its result is a
        dictionary with the schedule, cache status, measurements and elapsed
        seconds. A matching graph then uses the choice automatically. Other
        graphs keep normal dispatch. Pass ``refresh=True`` to repeat the timings.
        See the compute guide for eligibility, cache keys and accuracy limits.
        """
        _check_pending_result(self)
        from ._cuda_tune import tune_native

        if self.is_cuda:
            import torch

            # Building the exact reference and switching schedules select
            # this GPU even when the caller is working on another one.
            with torch.cuda.device(self._cuda_index()):
                return tune_native(self, atoms, cache_dir=cache_dir, refresh=refresh)
        return tune_native(self, atoms, cache_dir=cache_dir, refresh=refresh)

    @_hip_serialized
    def compute(self, atoms_list, forces: bool = True, stress: bool = True,
                node_energy: bool = False, max_atoms: Optional[int] = None, skin: Optional[float] = None,
                atom_virial: bool = False, response: bool = False):
        """Evaluate energies, forces and stresses of one or several ``ase.Atoms``.

        Neighbours within ``r_max`` contribute for each structure (honouring its cell and
        pbc). The structures are evaluated as one batch. On a CUDA model, from 128 atoms per
        call (the atoms of a structure with a non-periodic axis count half: 256 atoms of
        molecules, clusters or slabs), the
        neighbour list is built on the GPU (by the engine itself up to 4096 atoms; on SM100 at any size, from
        64 atoms with a non-periodic axis) and the batch is split into consecutive
        chunks of at most ``max_atoms`` atoms, one engine call each; on out-of-memory the chunk
        size is halved and the chunk retried. HIP uses the same ordered batch contract with
        host-built neighbour lists at every size and typed native OOM recovery. Models with a joint embedding read
        ``total_charge`` and ``total_spin`` (or ``charge``, ``spin``) from ``atoms.info``.
        On SM100 a single regular periodic ASE repeat can be evaluated on
        its basis after checking every coordinate and atomic number. The
        prepared basis can be reused after the same checks on each call.
        This can change the last bits. Set ``TM_CRYSTAL_AUTO=0`` to disable it.
        Optional ``node_energy`` is a flat array in input atom order, including
        for batches, whose per-system sums equal the total energies.

        Parameters
        ----------
        atoms_list : ase.Atoms or sequence of ase.Atoms
            One structure, or a list, tuple or other iterable of structures. With the
            default neighbour search, an empty iterable returns the requested arrays
            with zero systems and zero atoms. A single empty structure is one system.
        forces : bool, optional
            Return the forces (default ``True``).
        stress : bool, optional
            Return the stress (default ``True``).
        node_energy : bool, optional
            Return per-atom energies (default ``False``).
        max_atoms : int, optional
            Atoms per engine call on a CUDA or HIP model (default: estimated from free GPU memory).
            HIP initially uses a conservative untiled estimate, capped at 131072 atoms; allocation
            failures shrink the batch further and group remaining structures by their species sets,
            restoring the original system and atom order in the returned outputs.
            A structure larger than the budget is evaluated on its
            own. Ignored on the CPU and Metal, which evaluate the batch in one call, and for the
            CUDA calls that use the host neighbour list (under 128 atoms, the atoms of
            structures with a non-periodic axis counting half).
        skin : float, optional
            Verlet skin in Angstrom. The default (``None``) can automatically reuse a checked list
            for repeated single-structure force calls on SM100 with a 6 Angstrom MP-0 or MPA-0
            layout and 64 to 131072 atoms, whether passed directly or in a sequence
            of one. CUDA fp32 spline MP-0 and MPA-0 layouts
            (including OMAT-0 medium) with 8 to 32768
            atoms also accept a single structure or a sequence of one on any GPU.
            On SM80, fp32 can reuse the list through 65536 atoms for a fully
            periodic structure passed directly, subject to the previous graph
            size and available device memory.
            On SM80 the same spline layouts in mixed precision can reuse a list for
            64 to 32768 atoms in either form. Zero disables list reuse. With
            ``skin > 0`` (one structure on CPU or CUDA) the model keeps the list of the last call, built out to
            ``r_max + skin``, and reuses it while no pair can have entered the cutoff
            (:class:`~turbomace.neighbors.SkinGraphBuilder`, the rule of the ASE calculator): the same atomic numbers
            and periodic flags, and ``2u + eps (r_max + skin) < skin`` for the displacement ``u`` and strain
            ``eps`` since that list was built. This saves the list and the engine's graph build on the reused calls
            (MACE-MP-0 small, skin 0.5, 16 threads: 4-20% of a call for 2-40 atoms, 1-8% for 216-4096 atoms).
            Pairs beyond ``r_max`` contribute zero, but the list's edges can be in another order than a fresh list's,
            so results can differ from ``skin=0`` at rounding level (a 2-atom cell: 3.6e-15 eV in fp64). Calls on
            unrelated structures rebuild the wider list every time, which is slower than ``skin=0``.
        atom_virial : bool, optional
            Also return per-atom virials (default ``False``). Available on CPU, CUDA and Metal for
            compatible models without dispersion. Polar models and MACELES are excluded.
        response : bool, optional
            Polar and MACEField models only (default ``False``): also return the field response, by central
            finite differences in the external field (six extra evaluations of the batch): ``"becs"``,
            ``"polarizability"``, ``"polarization"`` and ``"susceptibility"`` (see :mod:`turbomace.response` for
            definitions, units and the polarisation branch).

        Returns
        -------
        dict of str to numpy.ndarray or float
            For a single ``Atoms`` object the batch axis is dropped from ``"energy"`` and
            ``"stress"``. For a list or tuple of ``B`` structures with ``N`` atoms in total:

            ``"becs"``, ``"polarizability"``, ``"polarization"``, ``"susceptibility"``
                Only with ``response=True``: Born effective charges ``(N, 3, 3)``, ``Z[i, a, b] = dF_{i,b}/dE_a``
                (e), polarisability ``(B, 3, 3)`` (``(3, 3)`` for a single structure), ``dmu_a/dE_b``
                (e Angstrom^2/V), the polarisation ``(B, 3)`` (e/Angstrom^2; ``nan`` unless periodic in all
                three directions) and the dimensionless susceptibility ``alpha / (V eps0)`` ``(B, 3, 3)`` (``nan``
                likewise).

            ``"energy"``
                Shape ``(B,)`` (scalar for a single structure), eV.
            ``"forces"``
                Shape ``(N, 3)``, eV/Angstrom, in the order of the concatenated atoms (only if
                ``forces``).
            ``"stress"``
                Shape ``(B, 3, 3)`` (``(3, 3)`` for a single structure), eV/Angstrom^3 (only if
                ``stress``): the virial over the cell volume for any cell whose vectors span a positive
                volume, including vacuum-padded slabs, wires and molecules in a box (components along an open
                axis are virial terms; mace-torch divides by another volume there). Zero when the cell
                volume is below ``1e-10`` Angstrom^3, and for polar models not periodic in all three directions.
            ``"node_energy"``
                Shape ``(N,)``, eV (only if ``node_energy``).
            ``"atom_virial"``
                Shape ``(N, 3, 3)``, eV (only if ``atom_virial``), in the order of the concatenated atoms: each
                atom's share of its structure's ``dE/dstrain``, half of every bond's symmetrised
                ``vec (x) dE/dvec`` at each of its two atoms (the convention of LAMMPS ``compute stress/atom`` and of
                mace-torch's atomic stresses, times the volume). The atoms of a structure sum to its ``"stress"``
                times the cell volume when it is periodic in all three directions; for other structures they are
                still returned and sum to ``dE/dstrain``.
            ``"dipole"`` (MACEField models)
                ``-dE/dE`` for the external field ``E`` of each structure ``(B, 3)`` (``(3,)`` for a single
                structure), e Angstrom, from the backward pass (so only when ``forces`` or ``stress`` is asked).
            ``"charges"``, ``"dipoles"``, ``"dipole"``
                Polar models only: atomic charges ``(N,)`` in e, atomic dipoles ``(N, 3)`` and the total dipole
                ``sum_i (q_i r_i + p_i)`` of each structure ``(B, 3)`` (``(3,)`` for a single structure) in
                e Angstrom, from the positions as given.
            ``"spins"``, ``"spin_charge_density"``
                Polar models only: the atomic spin ``(N,)`` (up minus down charge, e) and each spin channel's
                multipoles ``(N, 2, w)`` (``[q, p_y, p_z, p_x]`` per channel; mace-torch's ``spins`` and
                ``spin_charge_density``).

        Polar models read ``total_charge`` (or ``charge``), ``total_spin`` (or ``spin``, the multiplicity) and
        ``external_field`` from ``atoms.info`` (see :mod:`turbomace.polar`).

        Raises
        ------
        ValueError
            If a structure contains an element the model does not support, or the model needs an
            input feature that is missing or invalid. ``atom_virial`` with a polar model, MACELES or a
            dispersion correction.
        NotImplementedError
            ``atom_virial`` on a HIP model.
        torch.cuda.OutOfMemoryError
            On a CUDA model, if a single structure does not fit in GPU memory and cannot run in bricks
            (:attr:`bricks`).
        RuntimeError
            On HIP, ``turbomace._hip.OutOfMemoryError`` if a single structure cannot fit after
            workspace cleanup. Other native runtime errors propagate without retry.
        """
        return self._compute(atoms_list, forces, stress, node_energy, max_atoms, skin, atom_virial, response)

    def _compute(self, atoms_list, forces, stress, node_energy, max_atoms=None, skin=None, atom_virial=False,
                 response=False, host_graph=None):
        """:meth:`compute`. ``host_graph`` (:class:`~turbomace.Committee`): called for the graph of a call whose list comes
        from the host, as :func:`~turbomace.neighbors.build_graph` returns it."""
        _check_pending_result(self)
        nl = self._skin_nl
        if (nl is not None and nl._kept is not None and skin == nl.skin and skin is not True and forces
                and not (node_energy or atom_virial or response)
                and type(atoms_list) is getattr(sys.modules.get("ase"), "Atoms", None)):
            out = self._compute_kept(nl, atoms_list, stress)
            if out is not None:
                return out
        atoms_list, single = (atoms_list.copy(), False) if type(atoms_list) is list else _atoms_sequence(atoms_list)
        if response:
            from .response import compute_with_response

            return compute_with_response(self, atoms_list, single, forces=forces, stress=stress,
                                         node_energy=node_energy, max_atoms=max_atoms, skin=skin,
                                         atom_virial=atom_virial)
        if atom_virial:
            self._check_atom_virial()  # before any neighbour list is built
        if skin:
            if self.is_cuda:
                from ._batching import _validate_batch_limits

                _validate_batch_limits(max_atoms=max_atoms)
            return self._compute_skin(atoms_list, single, skin, forces, stress, node_energy, atom_virial)
        if not atoms_list:
            if self.is_cuda or self.is_hip:
                from ._batching import _validate_batch_limits

                _validate_batch_limits(max_atoms=max_atoms)
            return self._empty_batch(forces, stress, node_energy, atom_virial)
        if self._bricks not in ("auto", 0) and not atom_virial and all(len(a) for a in atoms_list):
            return self._compute_bricks(atoms_list, forces, stress, node_energy, single)
        if self.is_hip:
            return self._compute_hip(atoms_list, forces, stress, node_energy, single, max_atoms)
        if self.is_cuda:
            if (len(atoms_list) == 1 and max_atoms is None and not atom_virial
                    and env_get("TM_DETERMINISTIC") in (None, "", "0")):
                atoms = atoms_list[0]
                n = len(atoms)
                if single and 4096 <= n <= 131072 and env_get("TM_CRYSTAL_AUTO") != "0" and self._sm100_repeated():
                    from ._crystal import try_crystal

                    result = try_crystal(self, atoms, forces, stress, node_energy)
                    if result is None and skin is None and n >= 24576:
                        from ._crystal import try_subset

                        result = try_subset(self, atoms, forces, stress, node_energy)
                    if result is not None:
                        return result
                if (skin is None and 8 <= n <= 131072 and forces and not node_energy and self.r_max == 6.
                        and self.dispersion is None and not self.takes_system_inputs
                        and self._hx_id is None and self._head_id is None and self.engine._repeated_allowed
                        and getattr(self.engine, "regen_edges", 0) != 1 and _cuda_io.enabled()):
                    if self._auto_compute is None:
                        from ._auto_skin import evaluate

                        self._auto_compute = evaluate
                    result = self._auto_compute(self, atoms, stress, single)
                    if result is not None:
                        return _skin_result(result, single)
            gpu_list = _cuda_gpu_list(atoms_list)
            if gpu_list or self._engine_search_small(atoms_list, node_energy, atom_virial):
                return self._compute_cuda(atoms_list, forces, stress, node_energy, single,
                                          max_atoms if gpu_list else 1 << 62, atom_virial=atom_virial)
        from .neighbors import build_graph

        # CPU: keep the list's int32 indices and image indices, the engine forms the shifts (TM_NL_IMAGES=0: old path)
        images = not (self.is_cuda or self.is_metal) and os.environ.get("TM_NL_IMAGES", "") != "0"
        with omp_threads(self):  # the model's num_threads
            g, cells, pbcs = (build_graph(atoms_list, self.r_max, self.species_of, images=images)
                              if host_graph is None else host_graph())
        return self._compute_built(atoms_list, g, cells, pbcs, forces, stress, node_energy, single,
                                   atom_virial=atom_virial)

    def _compute_bricks(self, atoms_list, forces, stress, node_energy, single):
        """:meth:`compute` with every structure cut into bricks (:attr:`bricks`)."""
        from ._bricks import compute

        parts = [compute(self, a, forces, stress, node_energy) for a in atoms_list]
        res = parts[0] if len(parts) == 1 else {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        return self._finish(res, [np.asarray(a.cell.array, dtype=np.float64) for a in atoms_list],
                            [np.asarray(a.pbc, dtype=bool) for a in atoms_list], forces, stress, node_energy, single)

    def _compute_skin(self, atoms_list, single, skin, forces, stress, node_energy, atom_virial=False):
        """:meth:`compute` with ``skin > 0``: one structure on CPU or CUDA, on a Verlet-skin list kept by the model."""
        from .neighbors import SkinGraphBuilder, check_skin

        if isinstance(skin, str) or isinstance(skin, bool):
            raise ValueError("compute(skin=...) takes a finite non-negative number of Angstrom")
        skin = float(check_skin(float(skin)))
        if self.is_metal or self.is_hip:
            raise NotImplementedError("compute(skin=...) runs on CPU and CUDA models")
        if len(atoms_list) != 1:
            raise ValueError("compute(skin=...) takes one structure (a list of one is fine); batches build a fresh "
                             "list per call")
        atoms = atoms_list[0]
        if self.is_cuda:
            from ._driver_graph import _regen_cells  # (imports torch, which a CPU installation may not have)

            if (not 0 < len(atoms) <= _PACKED_IO_MAX_ATOMS or self.dispersion is not None
                    or self.takes_system_inputs or not _cuda_io.enabled()
                    or len(atoms) > _REGEN_CHECK_ATOMS and _regen_cells(self, len(atoms), gate=False)):
                # In particular, never force a full outer list on a counts-only workload.
                return self.compute(atoms if single else atoms_list, forces=forces, stress=stress, skin=0.,
                                    node_energy=node_energy, atom_virial=atom_virial)
        nl = self._skin_nl
        if nl is None or nl.skin != skin:
            nl = self._skin_nl = SkinGraphBuilder(self.r_max, _skin_species(self), skin=skin,
                                                  backend="cuda" if self.is_cuda else "native")
            if self.is_cuda:
                nl.device_lists = _PACKED_IO_MAX_ATOMS
        if self.is_cuda:
            import torch

            # Use the ASE fast path's ownership and integer images. Recompute
            # shifts from the current cell even when the version stays fixed.
            with torch.cuda.device(self._cuda_index()):
                if forces and not node_energy and not atom_virial:
                    out = self._compute_skin_cuda(atoms, *nl.topology(atoms), stress, False)
                    if out is not None:
                        return _skin_result(out, single)
                g, cells, pbcs = nl(atoms)
                return self._compute_built(atoms_list, g, cells, pbcs, forces, stress, node_energy, single,
                                           atom_virial=atom_virial)
        with omp_threads(self):  # the model's num_threads
            g, cells, pbcs = nl(atoms_list[0])
        self._keep_list(nl, atoms_list[0], g)
        return self._compute_built(atoms_list, g, cells, pbcs, forces, stress, node_energy, single,
                                   atom_virial=atom_virial)

    def _keep_list(self, nl, atoms, g):
        """Set ``nl._kept`` for :meth:`_compute_kept` when ``nl`` has used its list again, for ``atoms`` and graph ``g``."""
        if (nl._kept is not None or not nl._reused or self.device != "cpu" or self.takes_system_inputs
                or self._hx_id is not None or self._head_id is not None or self.dispersion is not None):
            return
        bound = nl._fixed_cell_bound(atoms)
        if bound is not None:
            ref = nl._ref
            nl._kept = self.engine, self.engine.keep_list(
                ref["numbers"], ref["cell"], ref["pbc"], ref["pos"], bound, g.species, g.system, g.sender, g.receiver,
                g.shifts, g.version, stress_volume(ref["cell"], ref["pbc"]))

    def _compute_kept(self, nl, atoms, stress):
        """:meth:`compute` of forces for one more frame on the list of ``nl``, with one call into the engine, or
        ``None`` where the list may not hold."""
        engine, kept = nl._kept
        if engine is not self.engine or self.dispersion is not None:
            return None
        F, W = np.empty((len(atoms), 3)), np.empty((3, 3)) if stress else None
        energy = engine.compute_kept(kept, atoms.numbers, atoms.cell.array, atoms.pbc, atoms.positions, F, W)
        if energy is None:
            return None
        self._flush_notices()
        out = {"energy": np.float64(energy), "forces": F}
        if stress:
            out["stress"] = W
        return out

    def _empty_batch(self, forces, stress, node_energy, atom_virial):
        """No structures to dispatch. Match the output layout of a regular batch."""
        result = {"energy": np.empty(0)}
        if forces:
            result["forces"] = np.empty((0, 3))
        if stress:
            result["stress"] = np.empty((0, 3, 3))
        if node_energy:
            result["node_energy"] = np.empty(0)
        if atom_virial:
            result["atom_virial"] = np.empty((0, 3, 3))
        if self.is_polar:
            result.update(charges=np.empty(0), dipoles=np.empty((0, 3)), dipole=np.empty((0, 3)))
            if self._spin_id is not None:
                result.update(spins=np.empty(0), spin_charge_density=np.empty((0, 2, self._spin_width // 2)))
        elif self.is_field and (forces or stress or atom_virial):
            result["dipole"] = np.empty((0, 3))
        if self.is_les:
            result.update(latent_charges=np.empty(0), les_energy=np.empty(0))
            if node_energy:
                result["les_node_energy"] = np.empty(0)
        return result

    def _compute_hip(self, atoms_list, forces, stress, node_energy, single, max_atoms):
        """Host-neighbour HIP batches, with typed OOM backoff and reactive species groups."""
        from ._batching import (_atom_budget, _halved_budget, _is_device_oom,
                                _release_device_workspace, _validate_batch_limits)
        from .neighbors import build_graph

        _validate_batch_limits(max_atoms=max_atoms)
        # A single structure cannot be split, so it needs no synchronising free-memory query.
        budget = ((1 << 62) if max_atoms is None and len(atoms_list) == 1 else
                  _atom_budget(max_atoms, self.device, "hip", self))
        parts, start = [], 0
        systems_limit = len(atoms_list)
        retry_elements = False
        order = group_limits = None
        while start < len(atoms_list):
            stop, count = start + 1, len(atoms_list[start])
            group_stop = len(atoms_list) if group_limits is None else group_limits[start]
            while (stop < group_stop and stop - start < systems_limit
                   and count + len(atoms_list[stop]) <= budget):
                count += len(atoms_list[stop])
                stop += 1
            chunk = atoms_list[start:stop]
            try:
                graph, cells, pbcs = build_graph(chunk, self.r_max, self.species_of)
                if retry_elements:
                    # A smaller batch must also be allowed to drop tables for
                    # species retained from earlier calls or larger chunks.
                    self.engine.set_present_elements(np.unique(graph.species).tolist())
                result = self._compute_built(chunk, graph, cells, pbcs, forces, stress, node_energy, single)
            except RuntimeError as exc:
                if not _is_device_oom("hip", exc):
                    raise
                _release_device_workspace("hip", self)
                first_failure = not retry_elements
                retry_elements = True
                if first_failure:
                    # Only allocation failures pay for species grouping and
                    # result reordering. Keep any completed prefix, then visit
                    # each remaining exact element set in first-seen order.
                    original_atoms = atoms_list
                    groups = {}
                    for index in range(start, len(atoms_list)):
                        species = tuple(int(z) for z in np.unique(atoms_list[index].numbers))
                        groups.setdefault(species, []).append(index)
                    order = list(range(start))
                    group_limits = [start] * start
                    for indices in groups.values():
                        order.extend(indices)
                        group_limits.extend([len(order)] * len(indices))
                    atoms_list = [original_atoms[index] for index in order]
                if stop - start == 1:
                    if first_failure:
                        # One retry can discard unused species tables even when
                        # the structure itself cannot be divided.
                        continue
                    raise
                budget = _halved_budget(count)
                # Empty systems still own metadata/embedding rows. Atom-only
                # halving cannot split a chunk with zero or one total atoms.
                systems_limit = max(1, (stop - start) // 2)
                continue
            parts.append(result)
            start = stop
        if len(parts) == 1:
            return parts[0]
        result = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        if order is not None and any(index != position for position, index in enumerate(order)):
            inverse = np.argsort(order)
            for key in ("energy", "stress", "dipole", "les_energy"):  # per system (dipole: polar; les_energy:)
                if key in result:
                    result[key] = result[key][inverse]
            # Per-atom arrays need variable-length row slices, not the inverse
            # system permutation. Empty structures own an empty slice.
            offsets = np.zeros(len(original_atoms) + 1, dtype=np.int64)
            np.cumsum([len(atoms) for atoms in original_atoms], out=offsets[1:])
            for key in _PER_ATOM_OUTPUTS:
                if key not in result:
                    continue
                grouped, restored, cursor = result[key], np.empty_like(result[key]), 0
                for index in order:
                    lo, hi = offsets[index:index + 2]
                    restored[lo:hi] = grouped[cursor:cursor + hi - lo]
                    cursor += hi - lo
                result[key] = restored
        return result

    def _compute_cuda(self, atoms_list, forces, stress, node_energy, single, max_atoms, atom_virial=False, chunk=None):
        """:meth:`compute` on a CUDA model: GPU neighbour list, chunks under an atom budget.

        Consecutive structures are grouped into chunks of at most ``max_atoms`` atoms (a structure
        larger than the budget is a chunk on its own). On out-of-memory the budget is halved and the
        chunk retried; a single structure that does not fit runs in bricks (:attr:`bricks`) or raises
        ``torch.cuda.OutOfMemoryError``. ``chunk`` evaluates one chunk, by default :meth:`_compute_chunk_cuda`, and then
        without bricks.
        """
        import torch

        from . import _bricks
        from ._batching import _atom_budget, _halved_budget, _is_device_oom, _release_device_workspace

        dev = torch.device(self.device)
        # one structure is one chunk whatever the budget: skip the (synchronising) query. Unlike the HIP path and the
        # drivers, max_atoms is not validated here (_validate_batch_limits), as before.
        budget = ((1 << 62) if not max_atoms and len(atoms_list) == 1 else
                  _atom_budget(max_atoms, dev, "cuda", self))
        parts, start, cut = [], 0, False
        while start < len(atoms_list):
            stop, n = start + 1, len(atoms_list[start])
            while stop < len(atoms_list) and n + len(atoms_list[stop]) <= budget:
                n += len(atoms_list[stop])
                stop += 1
            may_cut = stop - start == 1 and not atom_virial and chunk is None and _bricks.may_cut(self, n)
            cut = may_cut and _bricks.starts_cut(self, n)
            if not cut:
                try:
                    parts.append((chunk or self._compute_chunk_cuda)(atoms_list[start:stop], forces, stress, node_energy,
                                                                     atom_virial))
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    if not _is_device_oom("cuda", exc) or stop - start == 1 and not may_cut:
                        raise
                    # torch's cache only: the engine keeps its arena
                    _release_device_workspace("cuda", self, workspace=False)
                    if may_cut:
                        cut, self._brick_atoms = True, n
                    else:
                        budget = _halved_budget(n)
                        continue
            if cut:  # outside the handler, so the failed call's tensors are gone
                parts.append(_bricks.compute(self, atoms_list[start], forces, stress, node_energy))
            start = stop
        res = (parts[0] if cut and len(parts) == 1 else
               {k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
        cells = [np.asarray(a.cell.array, dtype=np.float64) for a in atoms_list]
        pbcs = [np.asarray(a.pbc, dtype=bool) for a in atoms_list]
        return self._finish(res, cells, pbcs, forces, stress, node_energy, single)

    def _engine_search_small(self, atoms_list, node_energy, atom_virial) -> bool:
        """Whether a call below the GPU list's threshold (:func:`_cuda_gpu_list`) takes the engine's own search instead
        of the host list: on SM100, for a plain model and the outputs of the packed transfer."""
        if (node_energy or atom_virial or self.dispersion is not None or self.takes_system_inputs
                or not _cuda_io.enabled() or env_get("TM_NL_ENGINE") == "0"
                or getattr(self.engine, "regen_edges", 0) == 1):
            return False
        ok = getattr(self, "_engine_search_sm100", None)
        if ok is None:
            import torch

            ok = self._engine_search_sm100 = (hasattr(self.engine, "prepare_graph_search") and
                                              torch.cuda.get_device_capability(self._cuda_index()) == (10, 0))
        n_atoms = sum(len(a) for a in atoms_list)
        return ok and n_atoms > 0 and (n_atoms >= _ENGINE_SEARCH_OPEN_ATOMS or
                                       all(np.asarray(a.pbc).all() for a in atoms_list))

    def _compute_chunk_cuda(self, atoms_list, forces, stress, node_energy, atom_virial=False):
        """One engine call for ``atoms_list`` with the neighbour list built on the GPU; NumPy outputs.

        A call that took the counts-only graph because the last call used the host offload (``_counts_graph``,
        round 2) and runs out of device memory is repeated once with the stored list and graph build, and later calls
        of this model keep to that rule: at the very capacity limit the stored path needs a little less device
        memory.
        """
        self._counts_after_offload = False
        try:
            return self._compute_chunk_cuda_once(atoms_list, forces, stress, node_energy, atom_virial)
        except RuntimeError as exc:
            if not (self._counts_after_offload and _is_oom(exc)):
                raise
        # outside the handler, so the failed call's tensors are gone before the repeat
        import torch

        self._counts_after_offload = False
        self._counts_offload_failed = True
        self.engine.release_workspace()
        torch.cuda.empty_cache()
        if env_set("TM_DEBUG"):
            print("compute: out of device memory with the counts-only graph after a host-offload call; repeating with "
                  "the stored list (and from now on)", file=sys.stderr)
        return self._compute_chunk_cuda_once(atoms_list, forces, stress, node_energy, atom_virial)

    def _compute_chunk_cuda_once(self, atoms_list, forces, stress, node_energy, atom_virial=False):
        """One engine call for ``atoms_list`` with the neighbour list built on the GPU; NumPy outputs."""
        import torch

        from .embedding import features_from_atoms
        from .neighbors import batched_neighbor_list

        dev = torch.device(self.device)
        marks = _StageMarks(dev)
        S = len(atoms_list)
        counts = np.fromiter((len(a) for a in atoms_list), dtype=np.int64, count=S)
        species = self.species_of(np.concatenate([a.numbers for a in atoms_list]))
        pos_np = np.ascontiguousarray(np.concatenate([a.positions for a in atoms_list]), dtype=np.float64)
        if len(pos_np) >= _CUDA_RELEASE_CACHE_ATOMS:
            # The last call's outputs sit in torch's cache. This call's inputs would be carved out of those blocks,
            # and a block partly in use stays reserved through the empty_cache() below (0.57 GiB at 25.4M atoms,
            # enough for the second call at the capacity limit to run out of memory). Return them first.
            torch.cuda.empty_cache()
        cell_np = np.ascontiguousarray(np.stack([a.cell.array for a in atoms_list]), dtype=np.float64)
        pbc_np = np.stack([a.pbc for a in atoms_list]).astype(bool)
        sys_np = np.repeat(np.arange(S, dtype=np.int64), counts)
        packed = _cuda_io.enabled() and len(pos_np) <= _PACKED_IO_MAX_ATOMS
        table = None  # the bin table of the engine's own search
        if packed:  # one host-to-device copy; the search takes the cells and flags from the host arrays
            io = self._io()
            sys32_np = sys_np.astype(np.int32)
            if (0 < len(pos_np) <= _ENGINE_SEARCH_MAX_ATOMS and env_get("TM_NL_ENGINE") != "0"
                    and hasattr(self.engine, "prepare_graph_search")
                    and getattr(self.engine, "regen_edges", 0) != 1):
                table = self._search_table(cell_np, pbc_np, counts, pos_np)
            pos, cell, species_t, system32, system, *tab_t = io.stage(
                [pos_np, cell_np, species, sys32_np, sys_np] + ([] if table is None else [table[0]]))
            pbc = pbc_np
        else:
            f64 = dict(dtype=torch.float64, device=dev)
            pos = torch.as_tensor(pos_np, **f64).contiguous()
            cell = torch.as_tensor(cell_np, **f64)
            pbc = torch.as_tensor(pbc_np, dtype=torch.bool, device=dev)
            system = torch.repeat_interleave(torch.arange(S, device=dev), torch.as_tensor(counts, device=dev))
            # Staged with the other inputs, as on the packed path. Made after the search, they were carved out of
            # its freed blocks and kept those segments in torch's cache through the empty_cache() before the engine
            # call (18 MiB more cached on every call after the first at 2.1M atoms).
            species_t, system32 = torch.as_tensor(species, device=dev), system.to(torch.int32)
        marks("setup")
        version = next_graph_version()
        searched = table is not None and self._prepare_search(pos, system, tab_t[0], table[1], species, sys32_np, S,
                                                              version)
        if searched:
            marks("engine search")
        else:
            from ._driver_graph import _regen_cells

            regen = _regen_cells(self, len(pos), gate=False)  # the plan's regen_edges (1, or automatic from 2^17 atoms)
            # a large call needs no edge arrays at all: the search counts each atom's degree, the engine takes row_ptr
            # from it and makes the edges from the cell list, all once or every tile's (no 20 B/edge list, no graph build)
            counts_only = self._counts_graph(len(pos), regen)  # True, False or a callable of the edge count
            # the new list must fit next to the engine's graph; a counts-only search needs little
            _release_for_list(self.engine, len(pos), dev, _COUNTS_SEARCH_BYTES_PER_ATOM if counts_only is True else 0)
            marks("release")
            cells = {} if regen else None  # the search's cell list, for edges regenerated per tile
            prep = None
            # same cells, flags and counts as the last call: keep the host-side search preparation
            if packed and cells is None and not counts_only:
                key = (cell_np.tobytes(), pbc_np.tobytes(), counts.tobytes(), float(self.r_max))
                held = getattr(self, "_nl_prep", None)
                if held is None or held[0] != key:
                    held = self._nl_prep = (key, {})
                prep = held[1]
            snd, rcv, _, sh = batched_neighbor_list(pos, cell_np if packed else cell, pbc, self.r_max, system, S,
                                                   compact=True, cells=cells, prep=prep, trusted_system=True,
                                                   with_system=False,  # the engine forms the shifts from the int32 image
                                                   counts_only=counts_only,  # indices and the cells
                                                   host_extent=(pos_np, counts))  # molecules, clusters, slabs
            marks("neighbour list")
            counts_only = bool(cells) and cells.get("counts") is not None  # the search may have decided itself
            if counts_only:
                self.prepare_graph_counts(species_t, system32, cells, S, version, positions=pos)
            else:
                # the engine keeps its own copy of the graph and image indices: free the list before the
                # engine sizes its buffers
                self._list_radius(version, {"radius": self.r_max})
                self.prepare_graph(species_t, system32, snd, rcv, sh, S, version, positions=pos)
            del snd, rcv, sh
            marks("prepare graph")
            if cells and not counts_only:
                self.set_cell_list(cells)
            del cells
            if len(pos) >= _CUDA_RELEASE_CACHE_ATOMS:
                # The engine allocates with cudaMalloc, which cannot reuse blocks torch's caching allocator keeps
                # from building the neighbour list; give them back first on large systems.
                torch.cuda.empty_cache()
        marks("cell list, cache")
        extra = dict(cells=cell.contiguous())
        if self.dispersion is not None or self.takes_system_inputs:
            from .polar import system_inputs

            if packed:
                pbc = torch.as_tensor(pbc_np, dtype=torch.bool, device=dev)
            # D4 and polar charges reconciled as on the other paths (DR3: the polar charges used to replace the D4
            # ones here without the check)
            extra.update(pbc=pbc, **system_inputs(atoms_list, self.dispersion, self.takes_system_inputs))
        if packed and not node_energy and not atom_virial and self.dispersion is None and not self.takes_system_inputs:
            views = io.outputs(len(pos_np), S, forces, stress)
            features = features_from_atoms(self.program, atoms_list)
            producer = torch.cuda.current_stream(pos.device)
            try:
                if searched and producer.device_index == self._cuda_index():
                    # compute_torch without its argument checks, as in _launch_skin_cuda: every tensor was made above
                    e, f, w = views["e"], views.get("f"), views.get("w")
                    _keep = self._set_features(sys32_np, S, features)  # noqa: F841 (alive until the fetch below)
                    self._cuda_launch((*self._prepared[1:], pos.data_ptr(), species_t.data_ptr(), system32.data_ptr(),
                                       0, 0, 0, version, forces, stress, e.data_ptr(), 0 if f is None else f.data_ptr(),
                                       0 if w is None else w.data_ptr(), 0, producer.cuda_stream), cell.data_ptr(),
                                      (env_get("TM_STATIC_IO") or "").strip() != "0")
                    self._flush_notices()
                else:
                    self.compute_torch(pos, species_t, system32, None, None, None, S, version, forces=forces,
                                       virial=stress, features=features,
                                       out=(views["e"], views.get("f"), views.get("w")), **extra)
                marks("engine")
            except BaseException:
                producer.synchronize()
                raise
            out = io.fetch(producer)
            out = {"energy": out["e"], **({"forces": out["f"]} if forces else {}),
                   **({"dE_dstrain": out["w"]} if stress else {})}
            marks("results")
            marks.report()
            return out
        res = self.compute_torch(pos, species_t, system32, None, None, None, S, version, forces=forces, virial=stress,
                                 features=features_from_atoms(self.program, atoms_list),
                                 node_energy=node_energy, atom_virial=atom_virial, **extra)
        marks("engine")
        out = {k: v.cpu().numpy() for k, v in res.items()}
        marks("results")
        marks.report()
        return out

    def _search_table(self, cell_np, pbc_np, counts, pos_np):
        """The host bin table of the engine's own search (:func:`~turbomace.neighbors._host_search_table`), kept while
        the cells, flags and atom counts of consecutive fully periodic calls stay the same."""
        from .neighbors import _host_search_table

        key = (cell_np.tobytes(), pbc_np.tobytes(), counts.tobytes())
        held = getattr(self, "_search_tab", None)
        if held is not None and held[0] == key:
            return held[1]
        table = _host_search_table(cell_np, pbc_np, float(self.r_max), len(pos_np), (pos_np, counts))
        self._search_tab = (key, table) if pbc_np.all() else None
        return table

    def _prepare_search(self, pos, system, tab, total_bins, species_np, system_np, S, version, cutoff=None) -> bool:
        """Search (within ``cutoff``, default the model's ``r_max``) and build the graph of ``version`` in the engine;
        ``False`` when it needs the ordinary search and :meth:`prepare_graph` (which also report any error in the
        input)."""
        import torch

        _check_pending_result(self)
        self._prepared = None
        self._prepared_counts = False
        N = len(species_np)
        try:
            E = self.engine.prepare_graph_search(
                N, S, pos.data_ptr(), system.data_ptr(), tab.data_ptr(), total_bins,
                float(self.r_max if cutoff is None else cutoff), species_np, system_np, version,
                torch.cuda.current_stream(pos.device).cuda_stream)
        except RuntimeError as exc:
            if _is_oom(exc) and not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory in the TurboMACE engine ({exc})") from exc
            raise
        if E < 0:
            return False
        self._prepared = (version, N, E, S)
        return True

    def _compute_built(self, atoms_list, g, cells, pbcs, forces, stress, node_energy, single, features=None,
                       atom_virial=False):
        """Evaluate a graph built for ``atoms_list`` and convert the result like :meth:`compute` (``features``: those
        of ``atoms_list`` when the caller has read them already)."""
        from .embedding import features_from_atoms
        from .polar import system_inputs

        inputs = system_inputs(atoms_list, self.dispersion, self.takes_system_inputs)  # D4, polar charges reconciled
        if features is None:
            features = features_from_atoms(self.program, atoms_list)
        res = self.compute_graph(g, forces=forces, virial=stress, features=features,
                                 node_energy=node_energy, cells=cells, pbc=pbcs, atom_virial=atom_virial, **inputs)
        return self._finish(res, cells, pbcs, forces, stress, node_energy, single)

    def _finish(self, res, cells, pbcs, forces, stress, node_energy, single, volumes=None):
        """Turn engine outputs (NumPy) into the result of :meth:`compute` (stress from the virial). ``volumes``: the
        ``stress_volume`` of each system, when the caller has them already."""
        out = {"energy": res["energy"]}
        if node_energy:
            out["node_energy"] = res["node_energy"]
        if forces:
            out["forces"] = res["forces"]
        if stress:
            # any cell with a positive volume
            virial, out["stress"] = np.asarray(res["dE_dstrain"]), np.zeros((len(cells), 3, 3))
            if len(cells) == 1:  # the array operations below take longer than one structure
                vol = stress_volume(cells[0], pbcs[0], self.is_polar) if volumes is None else volumes[0]
                if vol:
                    out["stress"][0] = virial[0] / vol
            else:
                vol = stress_volumes(cells, pbcs, self.is_polar) if volumes is None else np.asarray(volumes)
                vol = vol.reshape(-1, 1, 1)
                np.divide(virial, vol.astype(virial.dtype), out=out["stress"], where=vol != 0)
        for k in ("charges", "dipoles", "dipole", "spins", "spin_charge_density", "atom_virial",  # polar;
                  "latent_charges", "les_energy", "les_node_energy"):  # MACELES
            if k in res:
                out[k] = res[k]
        if single:
            out = {k: (v[0] if k in ("energy", "stress", "dipole", "les_energy") else v) for k, v in out.items()}
        return out


def _metal_ref(t):
    """A tensor as the Metal binding reads it: ``(MTLBuffer handle, byte offset)`` of an ``mps`` tensor, or the
    numpy view of a CPU tensor (both host-visible on Apple silicon)."""
    if t.device.type == "mps":
        return (t.untyped_storage().data_ptr(), t.storage_offset() * t.element_size())
    return t.numpy()


def _system_sums(x, system, S):
    """Per-system sums ``(S, k)`` of the rows of ``x`` ``(N, k)``, in atom order (deterministic)."""
    system = np.asarray(system, dtype=np.int64)
    return np.stack([np.bincount(system, weights=x[:, k], minlength=S) for k in range(x.shape[1])], axis=1)


def _skin_result(out, single):
    """Restore the batch axis for a one-structure sequence on the CUDA skin path."""
    if not single:
        out["energy"] = np.asarray([out["energy"]])
        if "stress" in out:
            out["stress"] = out["stress"][None]
    return out


def _atoms_sequence(atoms_list):
    """``(structures as a list, single)`` for :meth:`TurboMACE.compute`: one ``ase.Atoms`` (or any
    object that is not iterable) is a single structure, any other iterable a batch."""
    # Avoid import machinery on every step for a plain ASE structure.
    # Keep the lazy import and the subclass check for other inputs.
    if type(atoms_list) is getattr(sys.modules.get("ase"), "Atoms", None):
        return [atoms_list], True
    try:
        from ase import Atoms
    except ImportError:  # ase is optional; duck-typed structures are then never iterable
        Atoms = ()
    if isinstance(atoms_list, Atoms) or not hasattr(atoms_list, "__iter__"):
        return [atoms_list], True
    return list(atoms_list), False


#: Where the composite potentials run, named in the error of a front end that takes only engine models.
_COMPOSITES_RUN_IN = ("SumModel and Electrostatics run in their own compute and in turbomace.md.MD and "
                      "turbomace.relax.Relaxation; MultiGPU in compute, MD and Relaxation")


def _not_a_potential(model, frontend: str, needs=()) -> TypeError:
    """The ``TypeError`` of a front end given an object it cannot run."""
    accepted = "a loaded TurboMACE model or the path of a .tmace file"
    if needs:
        accepted += " (or a potential with " + " or ".join(
            " and ".join(f"{n!r}" for n in _all_of(need)) for need in needs) + ")"
    kind = type(model)
    msg = f"{frontend} takes {accepted}, not a {kind.__module__}.{kind.__qualname__}"
    if kind.__name__ in ("SumModel", "Electrostatics", "MultiGPU"):
        msg += f" ({_COMPOSITES_RUN_IN})"
    return TypeError(msg)


def _all_of(need):
    """The attribute names one entry of ``resolve_potential``'s ``needs`` requires together."""
    return (need,) if isinstance(need, str) else tuple(need)


#: The options of :func:`load` that every front end taking a model path accepts and passes to :func:`as_model`.
LOAD_OPTIONS = ("device", "precision", "radial", "spline_tol", "dispersion", "elements", "spline_mem_budget",
                "num_threads", "head")


def load_options(options) -> dict:
    """The load options a front end was given: the entries of ``options`` named in :data:`LOAD_OPTIONS` that are
    not ``None``."""
    return {k: options[k] for k in LOAD_OPTIONS if options.get(k) is not None}


def resolve_potential(model, frontend: str, needs=(), **load_options):
    """The potential a front end runs, by one rule for every front end.

    A ``str`` or ``os.PathLike`` (the path of a ``.tmace`` file) or a :class:`~turbomace.program.Program` is loaded,
    and a loaded :class:`TurboMACE` is checked, by :func:`as_model` with ``load_options``. Any other object is
    returned unchanged when it has one of the attributes ``needs`` names (front ends that run other potentials, such
    as ``SumModel`` in the drivers), and otherwise rejected.

    Parameters
    ----------
    model : TurboMACE or str or path-like or Program or object
        The front end's ``model`` argument.
    frontend : str
        The front end's name, for the error message.
    needs : tuple of str or tuple of tuple of str, optional
        Alternatives that make another object a potential this front end runs: an attribute name, or a tuple of names
        the object must all have (default: none, only TurboMACE models and paths).
    **load_options
        Passed to :func:`as_model`. With another potential (``needs``) any option that is not ``None`` raises
        ``ValueError``: it could only configure a TurboMACE model.

    Returns
    -------
    TurboMACE or object
        The loaded or given model.

    Raises
    ------
    TypeError
        If ``model`` is neither a path, a program, a TurboMACE model nor (with ``needs``) a potential this front end
        runs. The message names the front end and the accepted types.
    ValueError
        If a load option conflicts with a loaded model (:func:`as_model`) or is given with another potential.
    """
    # a loaded Gaudi2 model (turbomace.gaudi.GaudiModel, device "hpu") is checked by as_model as a TurboMACE model is
    if isinstance(model, (TurboMACE, Program, str, os.PathLike)) or getattr(model, "device", None) == "hpu":
        return as_model(model, **load_options)
    if any(all(hasattr(model, name) for name in _all_of(need)) for need in needs):
        given = sorted(k for k, v in load_options.items() if v is not None)
        if given:
            kind = type(model).__name__
            raise ValueError(f"{frontend}: {', '.join(given)} configure a TurboMACE model loaded from a path; a {kind} "
                             "was given, so set them when building it")
        return model
    raise _not_a_potential(model, frontend, needs)


def _load_device(device) -> str:
    """A front end's ``device`` as :func:`load` names it: torch's ``"mps"`` is the ``"metal"`` device."""
    name = str(device)
    return "metal" if name == "mps" or name.startswith("mps:") else name


def default_precision(device) -> str:
    """The precision of a model a front end loads from a path on ``device`` when none is given: ``"fp32"`` on
    Metal (``"metal"`` or torch's ``"mps"``; the Apple GPU has no float64), ``"fp64"`` everywhere else."""
    return "fp32" if _load_device(device) == "metal" else "fp64"


def _same_device(requested, have: str) -> bool:
    """Whether a front end's ``device`` names the device of a loaded model: a device type without an index (``"cuda"``)
    matches every device of that type, an indexed one only itself; ``"mps"`` is ``"metal"``."""
    from ._hip_backend import canonical_device

    req = canonical_device(_load_device(requested))
    kind, _, index = req.partition(":")
    return req == have if index else kind == str(have).partition(":")[0]


def as_model(model, radial: Optional[str] = None, spline_tol: Optional[float] = None,
             device: Optional[str] = None, dispersion=None, precision: Optional[str] = None, elements=None,
             spline_mem_budget: Optional[int] = None, num_threads: Optional[int] = None,
             polar_open_cell: Optional[str] = None, head=None) -> TurboMACE:
    """Return a ``TurboMACE`` for an adapter argument that is either a loaded model or a path.

    Every option of :func:`load` configures a model loaded from a path (the defaults are those of :func:`load`, except
    that ``precision`` defaults to ``"fp32"`` on Metal: :func:`default_precision`). A loaded model cannot be
    reconfigured: an option that differs from its configuration raises ``ValueError`` (``None`` means "not
    specified"). ``device`` matches when it names the model's device (``"cuda"`` matches any CUDA device, an index only
    that one, ``"mps"`` a Metal model); ``elements`` only prepares a model while loading, so any value raises.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        A loaded model (returned unchanged) or the path of a ``.tmace`` file.
    radial : str, optional
        ``"spline"`` or ``"exact"``.
    spline_tol : float, optional
        Spline tolerance.
    device : str, optional
        Device: ``"cpu"``, ``"cuda"``, ``"cuda:<index>"``, ``"metal"`` (or torch's ``"mps"``), ``"hip"``, ...
    dispersion : Dispersion, optional
        Dispersion correction.
    precision : str, optional
        ``"fp64"``, ``"fp32"`` or ``"mixed"`` (CUDA).
    elements : sequence of int, optional
        Atomic numbers to prepare a model loaded from a path for.
    spline_mem_budget : int, optional
        Spline-table memory budget in bytes.
    num_threads : int, optional
        OpenMP threads of a CPU model's engine calls.
    polar_open_cell : str, optional
        ``"box"`` or ``"given"``; for a loaded model, compared with its choice where it applies (a polar
        model exported with ``pbc_handling`` ``"pbc"`` or ``"slab"``).
    head : str or int, optional
        Head of a multi-head file to evaluate (:func:`load`). A loaded model matches only if it evaluates
        exactly that head.

    Returns
    -------
    TurboMACE
        The given model, or the model loaded from the path.

    Raises
    ------
    ValueError
        If an option differs from an already loaded model, or ``elements`` is given with one.
    TypeError
        If ``model`` is neither a TurboMACE model, a path nor a program (for example a ``SumModel``), instead of
        trying to open it as a file.
    """
    if isinstance(model, TurboMACE) or getattr(model, "device", None) == "hpu":
        if device is not None and not _same_device(device, model.device):
            raise ValueError(f"device={device!r} was passed with an already loaded model on {model.device!r}; "
                             "set it when calling turbomace.load()")
        for name, value, have in (("radial", radial, model.radial),
                                  ("spline_tol", spline_tol, 1e-7 if model.spline_tol is None else model.spline_tol),
                                  ("dispersion", dispersion, model.dispersion),
                                  ("precision", precision, model.precision),
                                  # a Gaudi2 model has neither option (load refuses spline_mem_budget for "hpu")
                                  ("spline_mem_budget", spline_mem_budget,
                                   getattr(model, "_spline_budget_option", None)),
                                  ("num_threads", num_threads, getattr(model, "num_threads", None))):
            if value is not None and value != have:
                raise ValueError(
                    f"{name}={value!r} was passed with an already loaded model that uses "
                    f"{have!r}; set it when calling turbomace.load()")
        if elements is not None:
            raise ValueError(f"elements={elements!r} was passed with an already loaded model; it prepares a model "
                             "while loading: set it when calling turbomace.load()")
        if polar_open_cell is not None:
            from .polar import open_cell, open_cell_applies

            if open_cell_applies(model.program) and open_cell(model.program) != polar_open_cell:
                raise ValueError(f"polar_open_cell={polar_open_cell!r} was passed with an already loaded model that "
                                 f"uses {open_cell(model.program)!r}; set it when calling turbomace.load()")
        if head is not None:
            from .embedding import available_heads

            heads = model.available_heads if isinstance(model, TurboMACE) else available_heads(model.program)
            if heads != [head]:
                raise ValueError(f"head={head!r} was passed with an already loaded model that evaluates "
                                 f"{heads}; set it when calling turbomace.load()")
        return model
    if not isinstance(model, (Program, str, os.PathLike)):
        raise _not_a_potential(model, "as_model")
    device = "cpu" if device is None else _load_device(device)
    return load(model, device=device, radial="spline" if radial is None else radial,
                spline_tol=1e-7 if spline_tol is None else spline_tol,
                precision=default_precision(device) if precision is None else precision, dispersion=dispersion,
                elements=elements, spline_mem_budget=spline_mem_budget, num_threads=num_threads,
                polar_open_cell=polar_open_cell, head=head)


_cuda_prefetched = set()


@_contextmanager
def _preload_cuda(path_or_program, device, precision):
    """Overlap first-use SM100 code loading with a file read and lowering."""
    # Only an explicit CUDA request can initialise a device here. A failed
    # hint leaves normal load and launch error handling in charge.
    if (isinstance(path_or_program, Program) or not hasattr(_core, "_cuda_preload") or
            not isinstance(device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", device) or
            precision not in ("fp32", "mixed", "fp64") or env_is("TM_CUDA_PRELOAD", "0")):
        yield
        return
    key = (int(device.partition(":")[2] or 0), precision != "fp64")
    if key[0] > 2**31 - 1 or key in _cuda_prefetched:
        yield
        return
    import threading

    # A concurrent load may query the same code twice. Nothing shares a
    # model, stream or tensor, and each load joins its own worker even if
    # the file read fails. CUDA tracks the loaded modules per context.
    thread = threading.Thread(target=_core._cuda_preload, args=key)
    try:
        thread.start()
    except RuntimeError:
        yield
        return
    try:
        yield
    finally:
        thread.join()
    _cuda_prefetched.add(key)


def load(path_or_program, device: str = "cpu", radial: str = "spline",
         spline_tol: float = 1e-7, elements=None, precision: str = "fp64", dispersion=None,
         spline_mem_budget: Optional[int] = None, num_threads: Optional[int] = None,
         polar_open_cell: Optional[str] = None, head=None) -> TurboMACE:
    """Load a ``.tmace`` file or a program into a :class:`TurboMACE`.

    Parameters
    ----------
    path_or_program : str or path-like or Program
        Path of a ``.tmace`` file (see :meth:`Program.save`), or a program in memory.
    device : str, optional
        ``"cpu"`` (default), ``"cuda"``, ``"cuda:<index>"`` or ``"metal"`` (Apple GPU; needs
        ``precision="fp32"``; NumPy arrays and CPU tensors are used directly through unified memory).
        ``"hip"`` / ``"hip:<index>"`` selects experimental AMD inference. Host arrays
        are supported directly. With ROCm PyTorch and a resident-capable HIP extension,
        :meth:`TurboMACE.compute_torch` also accepts tensors on the selected GPU.
        ``"hpu"`` / ``"hpu:<index>"`` selects Intel Gaudi2 (in development) and returns a
        :class:`turbomace.gaudi.GaudiModel` with the same ``compute`` results; it needs
        ``precision="fp32"``, the default spline options, a supported program and the Gaudi
        runtime (see docs/guide/gaudi.md).
    radial : str, optional
        ``"spline"`` (default) or ``"exact"``.
    spline_tol : float, optional
        Spline accuracy relative to the column maximum (default ``1e-7``).
    elements : sequence of int, optional
        Atomic numbers to prepare the engine for in advance (ignored for ``"hpu"``).
    spline_mem_budget : int, optional
        Spline-table memory budget in bytes (default: per device, see :class:`TurboMACE`).
    precision : str, optional
        ``"fp64"`` (default), ``"fp32"`` (float32 features and spline tables) or ``"mixed"`` (CUDA:
        ``"fp32"`` with tensor-core linears and the first layer's radial basis at fp32 accuracy, opt-in).
        Geometry and outputs stay float64 except for resident MPS tensors, which are float32.
    dispersion : Dispersion, optional
        Add native D2, D3 or D4 energy, forces and strain derivatives. For example,
        ``Dispersion(model="d3", method="pbe", atm=False)``. On the GPU with CUDA; on the host (float64)
        with CPU, Metal and HIP models. With ``"hpu"``, D3(BJ) without ATM runs on the card and D4 or ATM on the
        host (float64).
    num_threads : int, optional
        CPU models: OpenMP threads of this model's engine calls (default ``None``: up to ``OMP_NUM_THREADS``,
        whatever is fastest); see :attr:`TurboMACE.num_threads`.
    polar_open_cell : str, optional
        Polar models under ``pbc_handling`` ``"pbc"`` or ``"slab"``: the cell of an open structure's k-space sum,
        ``"box"`` (mace-torch's box around the atoms, the default) or ``"given"`` (the structure's cell);
        ``None`` keeps the program's choice. See :class:`TurboMACE`.
    head : str or int, optional
        Evaluate this head of a multi-head file (a name or an index into
        :func:`~turbomace.embedding.available_heads`): the model keeps the shared backbone and that head's readouts
        only (:func:`~turbomace.embedding.select_head`), on any device. ``None`` (default) keeps every head of the file:
        on CPU each structure can pick its head (``atoms.info["head"]``). A GPU uses the saved default head for
        every structure and emits a warning. Pass ``head`` to select one explicitly.
        For a single-head file ``head`` must name its head.

    Returns
    -------
    TurboMACE
        The loaded model.

    Raises
    ------
    ValueError
        If the file uses a newer format version, or the options are invalid (see
        :class:`TurboMACE`).
    RuntimeError
        If CUDA is requested but not available in this build, or the optional HIP extension
        is missing or cannot be loaded.
    NotImplementedError
        If HIP is requested with an older development-only extension without inference support.
    """
    with _preload_cuda(path_or_program, device, precision):
        prog = path_or_program if isinstance(path_or_program, Program) else Program.load(
            str(path_or_program))
        if head is not None:
            from .embedding import select_head

            prog = select_head(prog, head)
        if isinstance(device, str) and re.fullmatch(r"hpu(?::[0-9]+)?", device):
            if precision != "fp32":
                raise ValueError("device='hpu' runs float32 on the Gaudi card; pass precision='fp32'")
            if radial != "spline" or spline_tol != 1e-7:
                raise ValueError("device='hpu' supports radial='spline' with the default spline_tol only")
            if spline_mem_budget is not None:
                raise ValueError("device='hpu' does not support spline_mem_budget")
            if dispersion is not None:
                from .dispersion import Dispersion
                if not isinstance(dispersion, Dispersion):
                    raise TypeError("dispersion must be a turbomace.Dispersion configuration or None")
            from .gaudi import GaudiModel

            # D3/D4 dispersion runs on the host in float64 and is added to the card's results (#191)
            return GaudiModel(prog, card=int(device.split(":")[1]) if ":" in device else None, dispersion=dispersion)
        return TurboMACE(prog, device=device, radial=radial, spline_tol=spline_tol, precision=precision,
                         elements=elements, dispersion=dispersion, spline_mem_budget=spline_mem_budget,
                         num_threads=num_threads, polar_open_cell=polar_open_cell)
