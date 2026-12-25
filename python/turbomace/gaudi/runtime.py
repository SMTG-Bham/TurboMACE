"""ctypes front end of the Gaudi2 runtime (cpp/src/gaudi/runtime.cpp, built by bench/gaudi/build.sh).

One device per process. Kernels are TPC-C sources compiled with tpc-clang into a cache directory and
registered with the glue library; a node is one kernel with fixed tensor shapes (one compiled recipe).
Library directory: ``TM_GAUDI_LIB_DIR`` (default ``<repo>/build/gaudi``), which holds
``libtm_gaudi_rt.so`` and the glue ``libtm_bench.so``.
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
import hashlib
import json
import os
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_RT = None


def lib_dir() -> str:
    """Directory of ``libtm_gaudi_rt.so`` and the glue ``libtm_bench.so``: ``TM_GAUDI_LIB_DIR``, else the
    most recently built of the installed package's ``turbomace/gaudi/lib`` (``TURBOMACE_GAUDI=ON``) and the
    checkout's ``build/gaudi`` (``bench/gaudi/build.sh``)."""
    env = os.environ.get("TM_GAUDI_LIB_DIR")
    if env:
        return env
    dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")]
    try:  # editable installs keep compiled files next to the extension module, not the sources
        from .. import _core

        dirs.insert(0, os.path.join(os.path.dirname(os.path.abspath(_core.__file__)), "gaudi", "lib"))
    except ImportError:
        pass
    dirs.append(os.path.join(_ROOT, "build", "gaudi"))
    # the most recently built copy wins, so a checkout rebuilt with bench/gaudi/build.sh (the development loop)
    # and a package rebuilt with pip both take effect
    found = [d for d in dirs if os.path.exists(os.path.join(d, "libtm_gaudi_rt.so"))]
    if not found:
        return dirs[-1]
    return max(found, key=lambda d: os.path.getmtime(os.path.join(d, "libtm_gaudi_rt.so")))


def cache_dir() -> str:
    """Default parent of the kernel and recipe caches: next to the libraries for a checkout build
    (``build/gaudi``), else ``$XDG_CACHE_HOME/turbomace/gaudi`` (``~/.cache/turbomace/gaudi``)."""
    d = lib_dir()
    if os.path.abspath(d).startswith(os.path.join(_ROOT, "build") + os.sep):
        return d
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "turbomace", "gaudi")


def tpc_clang() -> str:
    """The TPC compiler (``TM_TPC_CLANG`` or ``tpc-clang`` on PATH, from the habanalabs-tools package)."""
    import shutil

    exe = os.environ.get("TM_TPC_CLANG") or shutil.which("tpc-clang")
    if not exe:
        raise GaudiError("tpc-clang not found: the Gaudi backend compiles the model's kernels with it (package "
                         "habanalabs-tools); put it on PATH or set TM_TPC_CLANG")
    return exe


# TM_GAUDI_POISON=<float> (debugging, e.g. nan): fill every new device buffer with that value, to find
# kernels that read memory nothing wrote (TurboMACE issue #164)
_POISON = float(os.environ["TM_GAUDI_POISON"]) if os.environ.get("TM_GAUDI_POISON") else None
# TM_GAUDI_POISON_ONLY=name1,name2: poison only the named Buffers (exact names), nothing else
_POISON_ONLY = set(os.environ["TM_GAUDI_POISON_ONLY"].split(",")) if os.environ.get("TM_GAUDI_POISON_ONLY") else None


class GaudiError(RuntimeError):
    """A call of the Gaudi runtime failed."""


class GaudiOutOfMemory(GaudiError, MemoryError):
    """A device allocation failed (the card's memory is full). The model stays usable: GaudiModel syncs the card
    and drops its graph state; the batched drivers back off to smaller batches."""

    device_oom = True  # the batched drivers back off from it (turbomace._batching._is_cuda_oom)

    def __init__(self, msg: str):
        super().__init__(f"Gaudi device out of memory: {msg}")


class Runtime:
    """The process's Gaudi device (see :func:`runtime`)."""

    def __init__(self):
        d = lib_dir()
        path = os.path.join(d, "libtm_gaudi_rt.so")
        if not os.path.exists(path):
            raise GaudiError(f"{path} not found: build it with bench/gaudi/build.sh on a Gaudi node")
        L = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        u64, u32, vp, cp = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_char_p
        L.tmg_error.restype = cp
        L.tmg_init.argtypes = [cp]
        L.tmg_module.restype = u32
        L.tmg_register.argtypes = [u64, cp]
        L.tmg_malloc.argtypes, L.tmg_malloc.restype = [u64], u64
        L.tmg_free.argtypes = [u64]
        L.tmg_h2d.argtypes = [vp, u64, u64]
        L.tmg_d2h.argtypes = [u64, vp, u64]
        L.tmg_h2d_const.argtypes = [vp, u64, u64]
        P64, P32 = ctypes.POINTER(u64), ctypes.POINTER(u32)
        L.tmg_node.argtypes = [u64, u32, P64, u32, P32, u32, u32, P64, P32, P32]
        L.tmg_node.restype = vp
        L.tmg_launch.argtypes = [vp, P64]
        L.tmg_launch_on.argtypes = [vp, P64, u32]
        L.tmg_record.argtypes = [u32, u32]
        L.tmg_h2d_on.argtypes = [vp, u64, u64, u32]
        L.tmg_wait.argtypes = [u32, u32]
        L.tmg_gemm.argtypes = [u64, u64, u64, u32, u32]
        L.tmg_group.argtypes = [u64, u32, P64, u32, P32, u32, u32, P64, P32, P32, u32, P64]
        L.tmg_group.restype = vp
        L.tmg_gemm.restype = vp
        L.tmg_pinned.argtypes, L.tmg_pinned.restype = [u64], vp
        L.tmg_pinned_free.argtypes = [vp]
        L.tmg_d2h_pinned.argtypes = [u64, vp, u64]
        L.tmg_node_free.argtypes = [vp]
        L.tmg_transpose.argtypes, L.tmg_transpose.restype = [u64, u64], vp
        L.tmg_h2d_pinned.argtypes = [vp, u64, u64]
        i64, i32 = ctypes.c_int64, ctypes.c_int32
        L.tmg_graph_prep.argtypes = [i64, i64, vp, vp, vp, vp, vp, ctypes.c_double, i32, i32,
                                     vp, vp, vp, vp, vp, vp, vp]
        L.tmg_neighbors.argtypes = [i64, vp, vp, vp, ctypes.c_double, i32, ctypes.POINTER(i64)]
        L.tmg_graph_prep_edges.argtypes = [i64, i64, vp, vp, vp, vp, ctypes.c_double, i32, i32,
                                           vp, vp, vp, vp, vp, vp, vp, vp, i64, vp, vp]
        L.tmg_strided_slots.argtypes = [i64, vp, vp, vp, vp, i32]
        L.tmg_graph_vec.argtypes = [i64, vp, vp, vp, vp, vp, ctypes.c_double, i32, i32, vp, vp, vp, i64]
        L.tmg_graph_live.argtypes = [i32, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_double, i32, ctypes.c_double,
                                     i32, vp, vp, vp, vp, vp, vp, vp, i64, vp, vp, vp, ctypes.POINTER(i64)]
        L.tmg_graph_prep_last.argtypes = [i64, vp, vp, ctypes.c_double, i32, i32, vp, vp, vp, vp, vp, vp, vp, i32, i64,
                                          vp, vp]
        L.tmg_sender_sort.argtypes = [i64, i64, vp, vp, vp, i32]
        L.tmg_h2d_async.argtypes = [vp, u64, u64]
        L.tmg_d2h_async.argtypes = [u64, vp, u64]
        L.tmg_rec_stop.restype = vp
        L.tmg_replay.argtypes = [vp]
        L.tmg_replay_ex.argtypes = [vp, u32]
        L.tmg_plan_size.argtypes, L.tmg_plan_size.restype = [vp], u64
        L.tmg_plan_free.argtypes = [vp]
        L.tmg_plan_fuse.argtypes, L.tmg_plan_fuse.restype = [vp, ctypes.POINTER(u64)], vp
        L.tmg_plan_slice.argtypes, L.tmg_plan_slice.restype = [vp, u64, u64], vp
        L.tmg_plan_concat.argtypes, L.tmg_plan_concat.restype = [ctypes.POINTER(vp), u64], vp
        L.tmg_plan_kind.argtypes, L.tmg_plan_kind.restype = [vp, u64], ctypes.c_int
        L.tmg_plan_hash.argtypes, L.tmg_plan_hash.restype = [vp], u64
        if hasattr(L, "tmg_rcache_prefetch"):  # recipe prefetch (#166)
            L.tmg_rcache_prefetch.argtypes = [cp]
            L.tmg_last_rcache_path.restype = cp
        if hasattr(L, "tmg_rcache_pending"):
            L.tmg_rcache_pending.restype = u64
        if hasattr(L, "tmg_set_thread_pool"):  # persistent par_for workers (#168)
            L.tmg_set_thread_pool.argtypes = [i32]
        L.tmg_rec_bad.restype = u64
        self.L = L
        self._closed = False
        self.bg_threads: List[threading.Thread] = []  # background work that uses the device (joined at close)
        self._tl = threading.local()  # dry mode is per thread (pipelined models, GaudiModel.compute_pipelined)
        self._lock = threading.RLock()  # node creation and the allocation generation
        self.gen = 0  # allocation generation of the whole runtime (see malloc; plans key on Buffers.gen, #179)
        # device bytes allocated through malloc (``held``) and an optional cap (``mem_limit``, or TM_GAUDI_MEM_LIMIT in
        # GiB): an allocation past the cap raises GaudiOutOfMemory as a full card does, so the out-of-memory paths can be
        # tested on small systems (#403)
        self._sizes: dict[int, int] = {}
        self.held = 0
        lim = os.environ.get("TM_GAUDI_MEM_LIMIT")
        self.mem_limit: int | None = int(float(lim) * 2**30) if lim else None
        # recipe disk cache (tmg_init reads it): compiled recipes are stored by a hash of their creation
        # parameters and read back by later processes; TM_GAUDI_RCACHE=0 turns it off
        rc = os.environ.get("TM_GAUDI_RCACHE")
        if rc is None:
            rc = os.environ["TM_GAUDI_RCACHE"] = os.path.join(cache_dir(), "rcache")
        if rc and rc != "0":
            os.makedirs(rc, exist_ok=True)
        L.tmg_rcache_stats.argtypes = [ctypes.POINTER(u64), ctypes.POINTER(u64), ctypes.POINTER(ctypes.c_double),
                                       ctypes.POINTER(ctypes.c_double)]
        self._check(L.tmg_init(os.path.join(d, "libtm_bench.so").encode()))
        self.module = int(L.tmg_module())
        self.card = int(os.environ.get("TM_GAUDI_CARD") or 0)
        self.cache = os.environ.get("TM_GAUDI_KCACHE", os.path.join(cache_dir(), "kcache"))
        self.tpc_clang = tpc_clang()
        os.makedirs(self.cache, exist_ok=True)
        self._kernels: Dict[str, int] = {}
        self._nodes: Dict[tuple, int] = {}

    def _check(self, rc):
        if rc:
            raise GaudiError(self.L.tmg_error().decode())

    # dry mode: queued device commands (launches, asynchronous copies, events, synchronisations) are
    # dropped while host work, allocations and synchronous staged copies still happen; GaudiModel runs
    # its host path this way before replaying a plan
    @property
    def is_dry(self) -> bool:
        return getattr(self._tl, "dry", False)

    @contextlib.contextmanager
    def dry(self):
        was, self._tl.dry = self.is_dry, True
        try:
            yield
        finally:
            self._tl.dry = was

    # memory; every allocation or free advances ``gen`` (recorded plans hold addresses)
    def malloc(self, nbytes: int) -> int:
        if self.mem_limit is not None and self.held + int(nbytes) > self.mem_limit:
            raise GaudiOutOfMemory(f"{int(nbytes) / 2**30:.2f} GiB requested ({self.held / 2**30:.2f} GiB held, "
                                   f"mem_limit {self.mem_limit / 2**30:.2f} GiB)")
        a = self.L.tmg_malloc(int(nbytes))
        if not a:
            msg = self.L.tmg_error().decode()
            if "synDeviceMalloc" in msg:
                raise GaudiOutOfMemory(f"{int(nbytes) / 2**30:.2f} GiB requested ({msg})")
            raise GaudiError(msg)
        with self._lock:
            self.gen += 1
            self._sizes[int(a)] = int(nbytes)
            self.held += int(nbytes)
        if _POISON is not None and nbytes >= 4 and _POISON_ONLY is None:  # debugging: see _POISON
            self.h2d(np.full(int(nbytes) // 4, _POISON, np.float32), a)
        return a

    def free(self, addr: int) -> None:
        with self._lock:
            self.gen += 1
            self.held -= self._sizes.pop(int(addr), 0)
        self._check(self.L.tmg_free(addr))

    def h2d(self, arr: np.ndarray, addr: int) -> None:
        # synchronous staged copies run even in dry mode: they fill constant buffers on first use (an
        # identity matrix, selection matrices, element tables) that later steps rely on
        a = np.ascontiguousarray(arr)
        self._check(self.L.tmg_h2d(a.ctypes.data, addr, a.nbytes))

    def h2d_const(self, arr: np.ndarray, addr: int) -> None:
        """:meth:`h2d` for a constant buffer filled on first use: not part of a recorded plan and does not
        spoil one, because replays reuse the uploaded contents (callers repeat the upload, even in dry mode,
        whenever the contents change, and the plan key holds what decides them)."""
        a = np.ascontiguousarray(arr)
        self._check(self.L.tmg_h2d_const(a.ctypes.data, addr, a.nbytes))

    def d2h(self, addr: int, out: np.ndarray) -> np.ndarray:
        assert out.flags.c_contiguous
        self._check(self.L.tmg_d2h(addr, out.ctypes.data, out.nbytes))
        return out

    # kernels and nodes
    def _kernel_impl(self, src: str, cflags: str = "-O2") -> int:
        """Compile (cached by source hash) and register a TPC-C kernel; returns its key."""
        h = hashlib.sha1((cflags + "\n" + src).encode()).hexdigest()
        if h in self._kernels:
            return self._kernels[h]
        obj = os.path.join(self.cache, h + ".o")
        if not os.path.exists(obj):
            c = os.path.join(self.cache, h + ".c")
            with open(c, "w") as f:
                f.write(src)
            subprocess.run([self.tpc_clang, "-march=gaudi2", *cflags.split(), "-c", c, "-o", obj + ".tmp"], check=True)
            os.replace(obj + ".tmp", obj)
        key = int(h[:15], 16)
        self._check(self.L.tmg_register(key, obj.encode()))
        self._kernels[h] = key
        return key

    def _node_impl(self, key: int, space: Sequence[int], scalars: Sequence[int], tensors: Sequence[Tuple[Sequence[int], str]],
             n_in: int) -> int:
        """Compiled recipe for kernel ``key`` with the given index space, int32 scalars and tensors
        ((dims fastest first, "f32"|"i32"), inputs first)."""
        sig = (key, tuple(space), tuple(scalars), tuple((tuple(d), t) for d, t in tensors), n_in)
        if sig in self._nodes:
            return self._nodes[sig]
        dims: List[int] = []
        for d, _ in tensors:
            dims += list(d) + [1] * (5 - len(d))
        A64 = ctypes.c_uint64 * len(dims)
        sp = (ctypes.c_uint64 * len(space))(*space)
        sc = (ctypes.c_uint32 * max(1, len(scalars)))(*[s & 0xFFFFFFFF for s in scalars])
        ranks = (ctypes.c_uint32 * len(tensors))(*[len(d) for d, _ in tensors])
        dts = (ctypes.c_uint32 * len(tensors))(*[1 if t == "i32" else 0 for _, t in tensors])
        h = self.L.tmg_node(key, len(space), sp, len(scalars), sc, n_in, len(tensors) - n_in, A64(*dims), ranks, dts)
        if not h:
            raise GaudiError(self.L.tmg_error().decode())
        self._nodes[sig] = h
        return h

    def _group_impl(self, key: int, space: Sequence[int], scalars: Sequence[int], tensors, n_in: int,
              gemms: Sequence[Tuple[int, int, int, bool, bool]]) -> int:
        """One recipe holding the custom node of :meth:`node` and independent GEMMs (M, K, Nc, ta, tb),
        which the graph compiler overlaps with the kernel. Launch with the kernel's addresses followed
        by (A, B, C) of each GEMM."""
        sig = ("group", key, tuple(space), tuple(scalars), tuple((tuple(d), t) for d, t in tensors), n_in,
               tuple(tuple(int(x) for x in g_) for g_ in gemms))
        if sig in self._nodes:
            return self._nodes[sig]
        dims: List[int] = []
        for d, _ in tensors:
            dims += list(d) + [1] * (5 - len(d))
        A64 = ctypes.c_uint64 * len(dims)
        sp = (ctypes.c_uint64 * len(space))(*space)
        sc = (ctypes.c_uint32 * max(1, len(scalars)))(*[s_ & 0xFFFFFFFF for s_ in scalars])
        ranks = (ctypes.c_uint32 * len(tensors))(*[len(d) for d, _ in tensors])
        dts = (ctypes.c_uint32 * len(tensors))(*[1 if t == "i32" else 0 for _, t in tensors])
        gl = [int(x) for g_ in gemms for x in g_]
        h = self.L.tmg_group(key, len(space), sp, len(scalars), sc, n_in, len(tensors) - n_in, A64(*dims), ranks, dts,
                             len(gemms), (ctypes.c_uint64 * max(1, len(gl)))(*gl))
        if not h:
            raise GaudiError(self.L.tmg_error().decode())
        self._nodes[sig] = h
        return h

    def pinned(self, shape, dtype=np.float32) -> np.ndarray:
        """A numpy array in pinned host memory (DMA target of d2h_pinned, no staging copy)."""
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        p = self.L.tmg_pinned(n)
        if not p:
            raise GaudiError(self.L.tmg_error().decode())
        buf = (ctypes.c_char * n).from_address(p)
        arr = np.frombuffer(buf, dtype=dtype).reshape(shape)
        with self._lock:
            self._pinned = getattr(self, "_pinned", []) + [p]
            self.gen += 1
        return arr

    def d2h_pinned(self, addr: int, out: np.ndarray) -> np.ndarray:
        self._check(self.L.tmg_d2h_pinned(addr, out.ctypes.data, out.nbytes))
        return out

    def h2d_pinned(self, arr: np.ndarray, addr: int) -> None:
        """Upload from pinned memory (an array from :meth:`pinned`), no staging copy."""
        self._check(self.L.tmg_h2d_pinned(arr.ctypes.data, addr, arr.nbytes))

    def _transpose_impl(self, d0: int, d1: int) -> int:
        """Compiled fp32 transpose [d0, d1] -> [d1, d0] (dims fastest first); launch (in, out)."""
        sig = ("transpose", int(d0), int(d1))
        if sig not in self._nodes:
            h = self.L.tmg_transpose(int(d0), int(d1))
            if not h:
                raise GaudiError(self.L.tmg_error().decode())
            self._nodes[sig] = h
        return self._nodes[sig]

    def graph_prep(self, pos, cell, i, j, S, h: float, n_int: int, out: dict, threads: int = 0) -> None:
        """Host graph arrays from the native full list (i ascending): see tmg_graph_prep. ``out``
        holds preallocated arrays vec [3, E] f32, erow [E] i32, et [E] f32, snd [E] i32,
        rptr [N+1] i32, sedge [E] i32, sptr [N+1] i32 (pinned or not)."""
        pos = np.ascontiguousarray(pos, np.float64)
        cell = np.ascontiguousarray(cell, np.float64)
        i = np.ascontiguousarray(i, np.int32)
        j = np.ascontiguousarray(j, np.int32)
        S = np.ascontiguousarray(S, np.int32)
        N, E = len(pos), len(i)
        threads = self._threads(threads)
        p = lambda a: a.ctypes.data
        self._check(self.L.tmg_graph_prep(N, E, p(pos), p(cell), p(i), p(j), p(S), float(h), int(n_int),
                                          int(threads), p(out["vec"]), p(out["erow"]), p(out["et"]),
                                          p(out["snd"]), p(out["rptr"]), p(out["sedge"]), p(out["sptr"])))

    @staticmethod
    def _threads(threads: int, work: int = 1 << 30, grain: int = 32768) -> int:
        """Thread count: ``threads`` if given, else the CPUs available but at most one thread per
        ``grain`` work items (every parallel phase used to start fresh threads, about 20 us each, which
        dominated small systems: 2 ms of neighbour list at 864 atoms; the workers persist since #168,
        see :meth:`thread_pool`, but splitting small work still does not pay)."""
        if threads:
            return threads
        return max(1, min(64, len(os.sched_getaffinity(0)), work // grain))

    def thread_pool(self, on: bool) -> bool:
        """Threaded host phases (neighbour list, graph prep, live edges) on persistent workers, one set per
        calling thread (``True``, the default unless ``TM_GAUDI_POOL=0``), or on new threads every call
        (``False``, as before #168). Returns the previous setting. Process-wide; for A/B measurements."""
        if not hasattr(self.L, "tmg_set_thread_pool"):
            raise GaudiError("the Gaudi runtime library predates the thread pool (#168): rebuild it")
        return bool(self.L.tmg_set_thread_pool(int(bool(on))))

    def neighbors(self, pos, cell, pbc, cutoff: float, threads: int = 0) -> int:
        """Threaded full neighbour list (tmg_neighbors), kept for :meth:`graph_prep_last`; returns E."""
        pos = np.ascontiguousarray(pos, np.float64)
        cell = np.ascontiguousarray(cell, np.float64)
        pb = np.ascontiguousarray([int(bool(b)) for b in pbc], np.int32)
        E = ctypes.c_int64(0)
        self._check(self.L.tmg_neighbors(len(pos), pos.ctypes.data, cell.ctypes.data, pb.ctypes.data,
                                         float(cutoff), self._threads(threads, len(pos), 128), ctypes.byref(E)))
        return int(E.value)

    def graph_prep_last(self, pos, cell, h: float, n_int: int, out: dict, threads: int = 0,
                        sender: bool = True, elem: np.ndarray = None) -> None:
        """:meth:`graph_prep` from the edges of the last :meth:`neighbors` call; ``sender=False`` skips
        sedge/sptr (see :meth:`sender_sort`). With ``elem`` (int32 per atom) also out["esp"][e] =
        elem[snd[e]]."""
        pos = np.ascontiguousarray(pos, np.float64)
        cell = np.ascontiguousarray(cell, np.float64)
        p = lambda a: a.ctypes.data
        el, esp = self._elem_args(elem, out)
        self._check(self.L.tmg_graph_prep_last(len(pos), p(pos), p(cell), float(h), int(n_int),
                                               self._threads(threads, out["vec"].shape[1], 16384),
                                               p(out["vec"]), p(out["erow"]), p(out["et"]), p(out["snd"]),
                                               p(out["rptr"]), p(out["sedge"]), p(out["sptr"]), int(sender),
                                               out["vec"].shape[1], el, esp))

    @staticmethod
    def _elem_args(elem, out):
        if elem is None:
            return None, None
        elem = np.ascontiguousarray(elem, np.int32)
        out["_elem"] = elem  # alive for the call
        return elem.ctypes.data, out["esp"].ctypes.data

    def sender_sort(self, snd: np.ndarray, sedge: np.ndarray, sptr: np.ndarray, threads: int = 0) -> None:
        """sedge, sptr: the edges grouped by sender (stable counting sort of ``snd``)."""
        self._check(self.L.tmg_sender_sort(len(sptr) - 1, len(snd), snd.ctypes.data, sedge.ctypes.data,
                                           sptr.ctypes.data, self._threads(threads, len(snd), 65536)))

    def h2d_async(self, arr: np.ndarray, addr: int) -> None:
        """Queue an upload from pinned memory without waiting (the array must stay valid)."""
        if self.is_dry:
            return
        self._check(self.L.tmg_h2d_async(arr.ctypes.data, addr, arr.nbytes))

    def d2h_async(self, addr: int, out: np.ndarray) -> np.ndarray:
        """Queue a download into pinned memory without waiting; valid after :meth:`sync`."""
        if self.is_dry:
            return out
        self._check(self.L.tmg_d2h_async(addr, out.ctypes.data, out.nbytes))
        return out

    def graph_prep_edges(self, pos, rcv, snd, shift, h: float, n_int: int, out: dict, threads: int = 0,
                         elem: np.ndarray = None) -> None:
        """Graph arrays from arbitrary edges (vector pos[rcv] - pos[snd] + shift), grouped by receiver
        with a stable counting sort; ``out`` as for :meth:`graph_prep` plus ``order`` [E] int32 (input
        edge of each output edge). ``out["vec"]`` may have more columns than edges (padding). ``elem``
        as for :meth:`graph_prep_last`."""
        pos = np.ascontiguousarray(pos, np.float64)
        rcv = np.ascontiguousarray(rcv, np.int32)
        snd = np.ascontiguousarray(snd, np.int32)
        shift = np.ascontiguousarray(shift, np.float64).reshape(-1, 3)
        p = lambda a: a.ctypes.data
        el, esp = self._elem_args(elem, out)
        self._check(self.L.tmg_graph_prep_edges(len(pos), len(rcv), p(pos), p(rcv), p(snd), p(shift), float(h),
                                                int(n_int), self._threads(threads, len(rcv)), p(out["vec"]), p(out["erow"]),
                                                p(out["et"]), p(out["snd"]), p(out["rptr"]), p(out["sedge"]),
                                                p(out["sptr"]), p(out["order"]), out["vec"].shape[1], el, esp))

    def graph_vec(self, pos, rcv, snd, shift, order, h: float, n_int: int, out: dict, threads: int = 0) -> None:
        """Edge vectors and spline locations of a topology grouped earlier by :meth:`graph_prep_edges`
        (``order`` from that call, or None when rcv, snd and shift are already in that order); writes
        out["vec"], out["erow"], out["et"]."""
        pos = np.ascontiguousarray(pos, np.float64)
        shift = np.ascontiguousarray(shift, np.float64).reshape(-1, 3)
        p = lambda a: a.ctypes.data if a is not None else None
        n = len(rcv)
        self._check(self.L.tmg_graph_vec(n, p(pos), p(rcv), p(snd), p(shift), p(order), float(h), int(n_int),
                                         self._threads(threads, n), p(out["vec"]), p(out["erow"]),
                                         p(out["et"]), out["vec"].shape[1]))

    def graph_live(self, phase: int, topo: dict, pos, shift, h: float, n_int: int, r_cut: float, out: dict,
                   threads: int = 0) -> int:
        """Live edges (r < r_cut) of a stored skin-list topology (``topo``: receivers ``rs`` and senders ``ss``
        in stored order, rptr_f, sedge_f, sptr_f, live scratch, elem; ``shift`` in stored order) into
        ``out`` (tmg_graph_live). Phase 1 marks them and writes
        out["rptr"], returning the live count; phase 2 (``out`` laid out for that count) writes the rest."""
        pos = np.ascontiguousarray(pos, np.float64)
        shift = np.ascontiguousarray(shift, np.float64).reshape(-1, 3)
        p = lambda a: a.ctypes.data if a is not None else None
        n = ctypes.c_int64(0)
        if phase == 1:
            vec = erow = et = snd = sedge = sptr = esp = None
            stride = 0
        else:
            vec, erow, et, snd, sedge, sptr = (out[k] for k in ("vec", "erow", "et", "snd", "sedge", "sptr"))
            esp, stride = out.get("esp"), out["vec"].shape[1]
        el = topo["elem"] if esp is not None else None
        self._check(self.L.tmg_graph_live(phase, len(topo["rptr_f"]) - 1, len(topo["order"]), p(pos), p(topo["rs"]),
                                          p(topo["ss"]), p(shift), None, p(topo["rptr_f"]),
                                          p(topo["sedge_f"]), p(topo["sptr_f"]), float(h), int(n_int), float(r_cut),
                                          self._threads(threads, len(topo["order"])), p(vec), p(erow), p(et), p(snd),
                                          p(out["rptr"]), p(sedge), p(sptr), stride, p(el), p(esp), p(topo["live"]),
                                          ctypes.byref(n)))
        return int(n.value)

    def strided_slots(self, si: np.ndarray, sf: np.ndarray, di: np.ndarray, df: np.ndarray, threads: int = 0) -> None:
        """di, df = si, sf in the strided R1 backward's slot order (gen_conv.strided_slots), threaded."""
        nb = len(si) // 16
        self._check(self.L.tmg_strided_slots(nb, si.ctypes.data, sf.ctypes.data, di.ctypes.data, df.ctypes.data,
                                             self._threads(threads, len(si))))

    def _gemm_impl(self, M: int, K: int, Nc: int, ta: bool = False, tb: bool = False) -> int:
        """Compiled fp32 GEMM C[M, Nc] = op(A) op(B) on the matrix engine (see tmg_gemm); launch (A, B, C)."""
        sig = ("gemm", M, K, Nc, bool(ta), bool(tb))
        if sig not in self._nodes:
            h = self.L.tmg_gemm(M, K, Nc, int(ta), int(tb))
            if not h:
                raise GaudiError(self.L.tmg_error().decode())
            self._nodes[sig] = h
        return self._nodes[sig]

    def launch(self, node: int, addrs: Sequence[int], stream: int = 0) -> None:
        if self.is_dry:
            return
        self._check(self.L.tmg_launch_on(node, (ctypes.c_uint64 * len(addrs))(*addrs), stream))

    def h2d_on(self, arr: np.ndarray, addr: int, stream: int) -> None:
        """Queue an upload from pinned memory on ``stream`` without waiting."""
        if self.is_dry:
            return
        self._check(self.L.tmg_h2d_on(arr.ctypes.data, addr, arr.nbytes, stream))

    def record(self, event: int, stream: int) -> None:
        """Record ``event`` on ``stream`` (events are small integers, created on first use)."""
        if self.is_dry:
            return
        self._check(self.L.tmg_record(event, stream))

    def wait(self, stream: int, event: int) -> None:
        """Make ``stream`` wait for the last recording of ``event``."""
        if self.is_dry:
            return
        self._check(self.L.tmg_wait(stream, event))

    def sync(self) -> None:
        """Wait for every stream."""
        if self.is_dry:
            return
        self._check(self.L.tmg_sync_all())

    def rcache_prefetch(self, paths) -> None:
        """Read these recipe cache files on a background thread, so the recipes are ready when asked for (#166)."""
        if paths and hasattr(self.L, "tmg_rcache_prefetch"):
            self._check(self.L.tmg_rcache_prefetch("\n".join(paths).encode()))

    def _plan_memo(self, plan: int, min_run: int = 2):
        """The file remembering how a plan with this fingerprint was fused (None without a recipe cache)."""
        rc = os.environ.get("TM_GAUDI_RCACHE", "")
        if not rc or rc == "0":
            return None
        return os.path.join(rc, "plan-%016x-%d.json" % (int(self.L.tmg_plan_hash(plan)), min_run))

    def _read_memo(self, memo):
        """(runs, recipe paths) from a plan memo; (None, []) if missing. Older memos hold only the runs. Memos read
        or written by this process are kept in memory (the prefetch thread reads them first; reading the file
        again at fusion cost about 1 ms on a busy scratch file system, #166)."""
        cache = self.__dict__.setdefault("_memo_cache", {})
        hit = cache.get(memo)
        if hit is not None:
            return hit[0], list(hit[1])
        try:
            with open(memo) as fh:
                d = json.load(fh)
        except (OSError, ValueError, TypeError):
            return None, []
        out = (d.get("runs"), list(d.get("paths") or [])) if isinstance(d, dict) else (d, [])
        cache[memo] = out
        return out[0], list(out[1])

    def _write_memo(self, memo, runs, paths) -> None:
        self.__dict__.setdefault("_memo_cache", {})[memo] = (runs, list(paths))
        try:
            tmp = memo + ".tmp%d" % os.getpid()
            with open(tmp, "w") as fh:
                json.dump({"runs": runs, "paths": paths}, fh)
            os.replace(tmp, memo)
        except OSError:
            pass

    def plan_prefetch(self, *plans: int, min_run: int = 2):
        """Start reading the fused recipes that plans with these fingerprints used in an earlier process (from their
        memos), so that fusing them later (plan_fuse_greedy) does not wait for the file system. The memos are read
        on a Python thread and the recipes on a runtime thread: the caller does not wait for either. Returns a
        handle for :meth:`prefetch_ready`, or None when there is nothing to prefetch."""
        memos = [m for m in (self._plan_memo(p, min_run) for p in plans) if m]
        if not memos or not hasattr(self.L, "tmg_rcache_prefetch"):
            return None
        listed = threading.Event()  # set once the recipe files are queued (or there are none)

        def work():
            try:
                paths = [q for m in memos for q in self._read_memo(m)[1]]
                if paths:
                    self.L.tmg_rcache_prefetch("\n".join(paths).encode())  # errors only skip the prefetch
            finally:
                listed.set()

        threading.Thread(target=work, daemon=True).start()
        return listed

    def prefetch_ready(self, handle) -> bool:
        """True when a prefetch started by :meth:`plan_prefetch` has landed: its memos were read and no recipe file
        is still being read (any prefetch counts, so a busy file system delays the answer, never the step)."""
        if handle is None:
            return True
        if not handle.is_set():
            return False
        return not hasattr(self.L, "tmg_rcache_pending") or int(self.L.tmg_rcache_pending()) == 0

    def rcache_stats(self) -> dict:
        """Recipe disk cache counters: hits, misses, seconds reading recipes, seconds compiling them."""
        h, m = ctypes.c_uint64(), ctypes.c_uint64()
        ls, cs = ctypes.c_double(), ctypes.c_double()
        self.L.tmg_rcache_stats(ctypes.byref(h), ctypes.byref(m), ctypes.byref(ls), ctypes.byref(cs))
        return {"hits": h.value, "misses": m.value, "load_s": ls.value, "compile_s": cs.value}

    # command recording (experiment; Gaudi ideas list linked from docs/guide/gaudi.md, H1)
    def record_start(self) -> None:
        """Record every queued launch, copy, event and synchronisation from now on (they still run)."""
        self._rec_bad0 = int(self.L.tmg_rec_bad())
        self._tl.rec = True
        self.L.tmg_rec_start()

    @property
    def recording(self) -> bool:
        """True between :meth:`record_start` and :meth:`record_stop` on this thread."""
        return getattr(self._tl, "rec", False)

    def defer_free(self, addr: int) -> None:
        """Keep a buffer that would be freed while recording (a buffer that grows mid-step: launches recorded
        before the growth hold its address, and a replay repeats them). The recording's owner takes these with
        :meth:`take_deferred` and frees them with :meth:`free_deferred` once its plans are freed (#166)."""
        if not hasattr(self._tl, "deferred"):
            self._tl.deferred = []
        self._tl.deferred.append(int(addr))

    def take_deferred(self) -> list:
        """The buffers :meth:`defer_free` kept on this thread since the last call."""
        d, self._tl.deferred = getattr(self._tl, "deferred", []), []
        return d

    def free_deferred(self, addrs) -> None:
        """Free buffers kept by :meth:`defer_free` once no plan holds them. The allocation generation is not
        advanced: only the freed plans held these addresses, so the other plans stay valid."""
        if self._closed:
            return
        for a in addrs:
            with self._lock:
                self.held -= self._sizes.pop(int(a), 0)
            self._check(self.L.tmg_free(a))

    def record_stop(self, strict: bool = True) -> int:
        """Stop recording and return a plan handle (0 if nothing was recorded). A staged copy (``h2d`` /
        ``d2h``, but not ``h2d_const``) or a ``free`` made while recording cannot be replayed: then this
        raises, or returns 0 when not ``strict``."""
        self._tl.rec = False
        plan = self.L.tmg_rec_stop() or 0
        if int(self.L.tmg_rec_bad()) != getattr(self, "_rec_bad0", 0):
            if plan:
                self.L.tmg_plan_free(plan)
            if strict:
                raise GaudiError("staged copies or frees were made while recording; the plan would be incomplete")
            return 0
        return plan

    def replay(self, plan: int, skip_sync: bool = False) -> None:
        """Issue a recorded plan again: same recipes, tensor addresses and host pointers, so every buffer
        must still be allocated and every pinned input already written. ``skip_sync`` drops the recorded
        synchronisations (timing only)."""
        self._check(self.L.tmg_replay_ex(plan, 1 if skip_sync else 0))

    def plan_fuse(self, plan: int):
        """One recipe for a recorded plan (tmg_plan_fuse): returns (fused plan, launches fused), or (0, reason)
        when the plan cannot be fused (events, or a copy that cannot move before or after the recipe)."""
        n = ctypes.c_uint64(0)
        f = self.L.tmg_plan_fuse(plan, ctypes.byref(n))
        if not f:
            return 0, self.L.tmg_error().decode()
        return f, int(n.value)

    def plan_fuse_greedy(self, plan: int, min_run: int = 2):
        """Fuse a plan by runs: from each launch, the longest run of commands that tmg_plan_fuse accepts
        (binary search on the run's end) becomes one recipe; commands of runs shorter than ``min_run``
        launches stay as they are. Returns (new plan, recipes, launches fused) or (0, 0, 0) if nothing fused."""
        L = self.L
        n = int(L.tmg_plan_size(plan))
        kinds = [L.tmg_plan_kind(plan, i) for i in range(n)]
        launches = [i for i, k in enumerate(kinds) if k == 0]
        parts, i, n_rec, n_fused = [], 0, 0, 0

        def try_fuse(i0, i1):
            sub = L.tmg_plan_slice(plan, i0, i1)
            f, m = self.plan_fuse(sub)
            L.tmg_plan_free(sub)
            return f, m

        # the runs chosen for a plan with this fingerprint in an earlier process (recipe cache directory):
        # reusing them loads only the final recipes instead of every probe of the search below
        memo = self._plan_memo(plan, min_run)
        if memo:
            runs, paths = self._read_memo(memo)
            if runs:
                self._fuse_paths = []
                out = self._plan_from_runs(plan, runs, try_fuse)
                if out is not None:
                    if self._fuse_paths and self._fuse_paths != paths:  # the recipe files, for plan_prefetch
                        self._write_memo(memo, runs, self._fuse_paths)
                    return out
        out, runs = self._plan_fuse_search(plan, n, launches, min_run, try_fuse)
        if memo and runs is not None:
            self._write_memo(memo, runs, [])  # the next process records the recipe files (_plan_from_runs)
        return out

    def _plan_from_runs(self, plan: int, runs, try_fuse):
        """The plan rebuilt from remembered runs [[i0, i1, fused], ...]; None if a fused run fails now."""
        L = self.L
        parts, n_rec, n_fused = [], 0, 0
        for i0, i1, fused in runs:
            if fused:
                f, m = try_fuse(i0, i1)
                if not f:
                    for p in parts:
                        L.tmg_plan_free(p)
                    return None
                if hasattr(L, "tmg_last_rcache_path") and hasattr(self, "_fuse_paths"):
                    self._fuse_paths.append(L.tmg_last_rcache_path().decode())
                parts.append(f)
                n_rec += 1
                n_fused += m
            else:
                parts.append(L.tmg_plan_slice(plan, i0, i1))
        if not n_rec:
            for p in parts:
                L.tmg_plan_free(p)
            return 0, 0, 0
        arr = (ctypes.c_void_p * len(parts))(*parts)
        out = L.tmg_plan_concat(arr, len(parts))
        for p in parts:
            L.tmg_plan_free(p)
        return out, n_rec, n_fused

    def _plan_fuse_search(self, plan: int, n: int, launches, min_run: int, try_fuse):
        """plan_fuse_greedy's search: ((new plan, recipes, launches fused), runs)."""
        L = self.L
        parts, i, n_rec, n_fused, runs = [], 0, 0, 0, []

        start = 0
        while start < len(launches):
            i0 = launches[start] if start else 0  # commands before the first launch join the first run
            lo, hi, best = start + min_run - 1, len(launches) - 1, None
            while lo <= hi:  # the largest end launch j with [i0, launches[j] + 1) fusible
                mid = (lo + hi) // 2
                end = launches[mid + 1] if mid + 1 < len(launches) else n
                f, m = try_fuse(i0, end)
                if f:
                    if best:
                        L.tmg_plan_free(best[0])
                    best, lo = (f, mid, end, m), mid + 1
                else:
                    hi = mid - 1
            if best:
                parts.append(best[0])
                runs.append([i0, best[2], 1])
                n_rec += 1
                n_fused += best[3]
                start = best[1] + 1
                i = best[2]
            else:
                end = launches[start + 1] if start + 1 < len(launches) else n
                parts.append(L.tmg_plan_slice(plan, i0, end))
                runs.append([i0, end, 0])
                start += 1
                i = end
        if not n_rec:
            for p in parts:
                L.tmg_plan_free(p)
            return (0, 0, 0), runs
        arr = (ctypes.c_void_p * len(parts))(*parts)
        out = L.tmg_plan_concat(arr, len(parts))
        for p in parts:
            L.tmg_plan_free(p)
        return (out, n_rec, n_fused), runs

    def plan_free(self, plan: int) -> None:
        self.L.tmg_plan_free(plan)

    # creation is serialised (pipelined models may compile from two threads; the C registries and the
    # Python node cache must not see two creations of one signature)
    def kernel(self, *a, **k):
        with self._lock:
            return self._kernel_impl(*a, **k)

    def node(self, *a, **k):
        with self._lock:
            return self._node_impl(*a, **k)

    def group(self, *a, **k):
        with self._lock:
            return self._group_impl(*a, **k)

    def transpose(self, *a, **k):
        with self._lock:
            return self._transpose_impl(*a, **k)

    def gemm(self, *a, **k):
        with self._lock:
            return self._gemm_impl(*a, **k)

    def close(self) -> None:
        """Destroy the recipes and release the device (registered with atexit)."""
        if not self._closed:
            for t in self.bg_threads:  # background plan fusions (GaudiModel._fuse) use the device
                t.join()
            self._closed = True
            self._nodes.clear()
            self.L.tmg_shutdown()


_MALLOC_ENV = ("MALLOC_MMAP_MAX_", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_", "MALLOC_TOP_PAD_")
_MALLOC_TUNED: Optional[bool] = None


def tune_host_malloc() -> bool:
    """Keep the host's per-call temporaries in the process heap (#404): glibc ``mallopt(M_MMAP_MAX, 0)`` and
    ``mallopt(M_TRIM_THRESHOLD, INT_MAX)``, once per process. By default glibc maps every large array (neighbour
    lists, graph arrays) with a fresh ``mmap`` and returns freed heap memory to the system, so every call
    page-faults its temporaries in again: 4 KB pages, as transparent huge pages are off on Sol. Batches of 864-atom
    cells then cost 8.1-8.4 ms per cell from 16 cells on, against 6.5 at 8; with the heap kept, 6.4 ms per cell from
    8 to 64 cells (64 cells 536 -> 415 ms), for about 0.5 GiB more resident host memory. GaudiModel applies it at
    its first step with GaudiModel.MALLOC_MIN_EDGES (2^18) edges: from the start, a process computing a 32-atom
    molecule ran 0.60 -> 1.26 ms per call under bench.suite.

    Skipped (returns False) with ``TM_GAUDI_MALLOC=0``, when the user set any glibc malloc variable
    (``MALLOC_MMAP_MAX_``, ``MALLOC_MMAP_THRESHOLD_``, ``MALLOC_TRIM_THRESHOLD_``, ``MALLOC_TOP_PAD_``, or
    ``glibc.malloc`` tunables in ``GLIBC_TUNABLES``), or without glibc's ``mallopt``. It is process-wide: the
    calling process keeps the memory it frees for reuse (allocations larger than a thread arena's heap still fall
    back to ``mmap``)."""
    global _MALLOC_TUNED
    if _MALLOC_TUNED is None:
        _MALLOC_TUNED = False
        if (os.environ.get("TM_GAUDI_MALLOC", "1").strip() != "0" and not any(k in os.environ for k in _MALLOC_ENV)
                and "glibc.malloc" not in os.environ.get("GLIBC_TUNABLES", "")):
            try:
                mallopt = ctypes.CDLL(None).mallopt
            except (OSError, AttributeError):
                return False
            mallopt.argtypes, mallopt.restype = (ctypes.c_int, ctypes.c_int), ctypes.c_int
            # M_MMAP_MAX = -4, M_TRIM_THRESHOLD = -1 (malloc.h)
            _MALLOC_TUNED = bool(mallopt(-4, 0)) and bool(mallopt(-1, 2**31 - 1))
    return _MALLOC_TUNED


def runtime(card: Optional[int] = None) -> Runtime:
    """The process's Gaudi runtime (created on first use) on the job's card ``card`` (an index into the
    cards assigned to the job, ``HABANA_VISIBLE_MODULES`` or ``SLURM_JOB_GPUS``; default 0). Synapse
    serves one card per process, so a later request for another card raises."""
    global _RT
    if _RT is not None and card is not None and card != _RT.card:
        raise GaudiError(f"this process already uses Gaudi card {_RT.card} (module {_RT.module}); one card per "
                         f"process (use one process per card)")
    if _RT is None:
        if card is not None:
            os.environ["TM_GAUDI_CARD"] = str(int(card))
        import atexit

        _RT = Runtime()
        atexit.register(_RT.close)
    return _RT


class Buffers:
    """Named device buffers that grow on demand (never shrink)."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self.bufs: Dict[str, Tuple[int, int]] = {}
        self.const: set = set()  # names uploaded with put (weights, tables): kept by release()
        # allocation generation of these buffers: advanced by every allocation and free made here. A model's
        # launch plans hold the addresses of its own buffers only, so its plan key uses its buffers' generations
        # instead of the runtime's ``gen``, and another model's allocations no longer drop its plans (#179)
        self.gen = 0

    def get(self, name: str, nbytes: int) -> int:
        a, n = self.bufs.get(name, (0, 0))
        if nbytes > n:
            if a and not self.rt._closed and self.rt.recording:
                # launches recorded before the growth hold the old address: keep the buffer while the plan
                # lives (Runtime.defer_free; a free would spoil the recording, and the first call of a new
                # shape grows buffers mid-step)
                self.rt.defer_free(a)
            elif a and not self.rt._closed:
                # queued copies or kernels may still use the old buffer: freeing it under them let the
                # allocator hand its address to the next buffer while a copy was in flight, after which
                # later copies on stream 1 were silently dropped (the 97k-atom segment sum then read
                # garbage sender arrays and never finished). Growth is rare, so wait for the card first.
                self.rt.sync()
                self.rt.free(a)
            self.bufs.pop(name, None)  # freed: a failed allocation below must not leave its address behind
            self.gen += 1
            a, n = self.rt.malloc(nbytes), nbytes
            self.gen += 1
            self.bufs[name] = (a, n)
            if _POISON is not None and _POISON_ONLY is not None and name in _POISON_ONLY and nbytes >= 4:
                self.rt.h2d(np.full(int(nbytes) // 4, _POISON, np.float32), a)
        return a

    def release(self) -> int:
        """Free every buffer not uploaded with :meth:`put` (workspaces and per-graph arrays, which the next
        call allocates again); the caller has synchronised the card. Returns the bytes freed."""
        freed = 0
        for name in [n for n in self.bufs if n not in self.const]:
            a, n = self.bufs.pop(name)
            self.gen += 1
            if a and not self.rt._closed:
                self.rt.free(a)
            freed += int(n)
        return freed

    def put(self, name: str, arr: np.ndarray) -> int:
        self.const.add(name)
        a = self.get(name, arr.nbytes)
        self.rt.h2d_const(arr, a)
        return a
