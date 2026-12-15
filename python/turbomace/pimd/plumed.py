"""External PLUMED biases on classical coordinates or ring-polymer centroids.

The default managed mode uses the input subset and checkpoint procedure below. In passthrough
mode, PLUMED parses the original trusted file and the caller owns external recovery. A PIMD
restart in this mode uses the cached force and skips the managed bootstrap.

:class:`PlumedBias` gives every walker its own PLUMED context (never shared, never called concurrently) fed with
the walker's centroids, isotope masses, cell and physical ``kB T``. It returns PLUMED's bias and forces; the driver
puts the full force on every bead (:mod:`turbomace.pimd.bias`). Tested against PLUMED 2.10.2 with the input subset
below; another kernel version warns, since the restart protocol depends on the release.

Units. The MD-side setters describe the exchanged arrays: lengths in Angstrom (``setMDLengthUnits(0.1)``), energies
in eV (``setMDEnergyUnits``), time in fs (``setMDTimeUnits(0.001)``), masses in amu. The input file's own ``UNITS``
line (``UNITS LENGTH=A ENERGY=eV TIME=fs`` is typical) only sets the units of the input and the output files. The
energy setter gets PLUMED's own eV, 96.48530749925792 kJ/mol (:data:`PLUMED_EV_KJMOL`), so an energy written in eV
in the input is exactly that many eV of ours; ASE's eV (:data:`turbomace.units.eV_to_kJmol`, CODATA 2014) is
2.6e-7 larger, which only matters for inputs written in kJ/mol. The bias is the physical one, at the physical
temperature: a window's reduced bias is ``beta B``.

Managed input subset. Only these actions and keywords are accepted, everything else raises before PLUMED starts:

* ``UNITS`` (LENGTH, ENERGY, TIME);
* ``DISTANCE`` (two ATOMS, NOPBC);
* ``COMBINE`` (ARG, COEFFICIENTS, POWERS, PARAMETERS, PERIODIC=NO);
* ``RESTRAINT`` (ARG, AT, KAPPA, SLOPE), a fixed restraint;
* ``PRINT`` (ARG, STRIDE, FILE, FMT);
* ``METAD`` (ARG, SIGMA, HEIGHT, PACE, BIASFACTOR, TEMP, FILE, FMT): fixed-width, fixed-PACE well-tempered
  metadynamics; adaptive hills, grids, multiple walkers, acceleration and work accumulators are rejected;
* ``ENDPLUMED``.

In managed mode every ``FILE`` must be an absolute path and no file may be shared by two walkers (a relative path would resolve
against the process directory, which is the same for every walker). Energy-dependent actions are also caught at run
time (``isEnergyNeeded``).

Lifecycle per step (PLUMED's ``performCalcNoUpdate``/``update`` split): ``evaluate`` sets the step, the centroids,
masses, box, force and virial buffers, then ``prepareCalc``, ``isEnergyNeeded``, ``performCalcNoUpdate`` and
``getBias``; ``commit`` calls ``update`` exactly once. On checkpoint steps ``doCheckPoint`` precedes the calculation,
so PLUMED flushes its files and the checkpoint records their sizes and copies each METAD history (HILLS).

Restart (PLUMED 2.10.2). Output files are cut back to their sizes at the checkpoint and each HILLS file replaced by
its snapshot. The contexts then start with ``setRestart`` (METAD reads its hills back). A non-propagating
evaluate/update follows at the checkpoint step and coordinates: the restricted METAD deposits nothing on its first
update, and the run checks that no hill was added. The bootstrap's forces are discarded (the checkpoint's cached
force is used), and its PRINT records are listed in ``<file>.continuation.json`` so that
:func:`turbomace.pimd.analysis.read_colvar` drops them.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np

from .._plumed import PLUMED_EV_KJMOL, PLUMED_TESTED, PythonBatch, _binding_version, _kernel_version, plumed_kernel
from .._warn import TurboMACEWarning
from .bias import CentroidBias, original_walkers

__all__ = ["PLUMED_EV_KJMOL", "PLUMED_TESTED", "PlumedBias", "parse_input", "plumed_kernel", "validate_input"]

_ALLOWED = {
    "UNITS": {"LENGTH", "ENERGY", "TIME"},
    "DISTANCE": {"ATOMS", "NOPBC", "LABEL"},
    "COMBINE": {"ARG", "COEFFICIENTS", "POWERS", "PARAMETERS", "PERIODIC", "LABEL"},
    "RESTRAINT": {"ARG", "AT", "KAPPA", "SLOPE", "LABEL"},
    "PRINT": {"ARG", "STRIDE", "FILE", "FMT", "LABEL"},
    "METAD": {"ARG", "SIGMA", "HEIGHT", "PACE", "BIASFACTOR", "TEMP", "FILE", "FMT", "LABEL"},
    "ENDPLUMED": set(),
}
_FLAGS = {"NOPBC"}
_REQUIRED = {"METAD": {"ARG", "SIGMA", "HEIGHT", "PACE", "BIASFACTOR", "FILE"}, "RESTRAINT": {"ARG", "AT", "KAPPA"},
             "DISTANCE": {"ATOMS"}, "COMBINE": {"ARG", "PERIODIC"}, "PRINT": {"ARG", "FILE"}}


def _tokens(line):
    """Whitespace tokens of one logical line, keeping ``{...}`` groups together."""
    out, cur, depth = [], "", 0
    for ch in line:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch.isspace() and depth == 0:
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def parse_input(text: str):
    """Actions of a PLUMED input: a list of ``(action, label, {KEY: value}, {FLAG}, line number)``.

    Handles ``#`` comments, ``...`` continuation blocks, ``label:`` prefixes and ``LABEL=``; stops at ``ENDPLUMED``.
    """
    logical, block, start = [], None, 0
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if block is not None:
            if line.startswith("..."):
                logical.append((start, " ".join(block)))
                block = None
            elif line:
                block.append(line)
            continue
        if not line:
            continue
        if line.endswith("..."):
            block, start = [line[:-3].strip()], n
            continue
        logical.append((n, line))
    if block is not None:
        raise ValueError(f"PLUMED input: the continuation block starting on line {start} is not closed")
    actions = []
    for n, line in logical:
        toks = _tokens(line)
        label = None
        if toks[0].endswith(":"):
            label, toks = toks[0][:-1], toks[1:]
        if not toks:
            raise ValueError(f"PLUMED input line {n}: a label without an action")
        name = toks[0].upper()
        keys, flags = {}, set()
        for t in toks[1:]:
            if "=" in t:
                k, v = t.split("=", 1)
                keys[k.upper()] = v.strip("{}")
            else:
                flags.add(t.upper())
        if "LABEL" in keys:
            label = keys["LABEL"]
        actions.append((name, label, keys, flags, n))
        if name == "ENDPLUMED":
            break
    return actions


def validate_input(text: str, allow_metad: bool = False, temperature=None):
    """Check a PLUMED input against the tested subset; returns ``{"files": [...], "metad": [...], "prints": [...]}``
    (absolute paths of the files it writes; METAD history files; PRINT files)."""
    files, metad, prints = [], [], []
    for name, label, keys, flags, n in parse_input(text):
        where = f"PLUMED input line {n} ({name})"
        if name not in _ALLOWED or (name == "METAD" and not allow_metad):
            raise ValueError(f"{where}: action {name} is not in the tested subset of turbomace.pimd "
                             f"({', '.join(a for a in _ALLOWED if allow_metad or a != 'METAD')})")
        bad = (set(keys) - _ALLOWED[name]) | (flags - (_FLAGS & _ALLOWED[name]))
        if bad:
            raise ValueError(f"{where}: keyword(s) {', '.join(sorted(bad))} are not in the tested subset")
        missing = _REQUIRED.get(name, set()) - set(keys)
        if missing:
            raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")
        if name == "DISTANCE" and len(keys["ATOMS"].split(",")) != 2:
            raise ValueError(f"{where}: DISTANCE needs exactly two ATOMS")
        if name == "COMBINE" and keys["PERIODIC"].upper() != "NO":
            raise ValueError(f"{where}: only PERIODIC=NO is supported")
        if name == "METAD":
            if float(keys["BIASFACTOR"]) <= 1:
                raise ValueError(f"{where}: BIASFACTOR must be above 1 (well-tempered metadynamics)")
            if int(keys["PACE"]) < 1:
                raise ValueError(f"{where}: PACE must be a positive integer")
            if "TEMP" in keys and temperature is not None and abs(float(keys["TEMP"]) - temperature) > 1e-6:
                raise ValueError(f"{where}: TEMP={keys['TEMP']} differs from the physical temperature "
                                 f"{temperature} K")
        if "FILE" in keys:
            path = keys["FILE"]
            if not os.path.isabs(path):
                raise ValueError(f"{where}: FILE={path} must be an absolute path (walkers share the process "
                                 "directory)")
            files.append(path)
            (metad if name == "METAD" else prints).append(path)
    return {"files": files, "metad": metad, "prints": prints}


def _default_log(path: Path) -> Path:
    """The default PLUMED log of input ``path``: the same name with the suffix ``.log``."""
    return path.with_name(path.name + ".log") if path.suffix == ".log" else path.with_suffix(".log")


class PlumedBias(CentroidBias):
    """PLUMED on the centroids of every walker, one context each.

    Parameters
    ----------
    inputs : sequence of str or os.PathLike
        One PLUMED input file per walker. Managed files require absolute output paths. A single path
        is used only for a single walker.
    logs : sequence of str or os.PathLike, optional
        PLUMED log files. The default is the input's path with the suffix ``.log`` (``plumed.dat`` ->
        ``plumed.log``, ``w0.dat`` -> ``w0.log``; an input ending in ``.log`` gets ``.log`` appended), so inputs that
        share a directory get distinct logs.
    kernel : str or os.PathLike, optional
        The PLUMED kernel library (default :func:`plumed_kernel`).
    mode : {"managed", "passthrough"}
        Managed inputs use the tested restart protocol. Passthrough gives a trusted
        file directly to PLUMED. Its actions own their output and restart files.
    restart_step : int, optional
        In passthrough mode, confirm that external files match this PIMD checkpoint.
        Omit on a fresh run. PLUMED resumes without replaying the saved step.
    backend : {"python", "native", "auto"}
        Use the reference binding, the optional C++ wrapper, or prefer the wrapper if installed.
    threads : int
        Maximum native batch threads. Use more than one only with independent,
        thread-safe contexts and a compatible OpenMP runtime.
    charges : array or sequence of arrays, optional
        Fixed charges in elementary-charge units, one vector in atom order per walker.
        A single structure can pass a flat vector.
    overlap : bool, optional
        With CUDA and the native backend, let a host worker evaluate the current
        geometry during inference. Only use with actions safe to evaluate before
        accepting the step. The caller still commits updates synchronously.
    """

    accepts_model_strain = True

    def __init__(self, inputs, logs=None, kernel=None, *, mode="managed", restart_step=None,
                 backend="python", threads=1, charges=None, overlap=False):
        if mode not in ("managed", "passthrough"):
            raise ValueError("mode must be managed or passthrough")
        if restart_step is not None and (mode != "passthrough" or int(restart_step) != restart_step or restart_step < 0):
            raise ValueError("restart_step requires passthrough mode and a nonnegative integer")
        self.mode, self.restart_step = mode, restart_step
        if backend not in ("python", "native", "auto"):
            raise ValueError("backend must be python, native or auto")
        if int(threads) != threads or threads < 1:
            raise ValueError("threads must be a positive integer")
        self.backend, self.threads = backend, int(threads)
        self.overlap = bool(overlap)
        self._transfer = None
        self._replicas = None
        self.stop_requested = False
        if isinstance(inputs, (str, os.PathLike)):
            inputs = [inputs]
        self.inputs = [Path(p).absolute() for p in inputs]
        if charges is not None:
            if len(self.inputs) == 1 and np.ndim(charges) == 1:
                charges = [charges]
            charges = [np.array(q, dtype=np.float64, order="C", copy=True) for q in charges]
            if len(charges) != len(self.inputs) or any(q.ndim != 1 or not np.isfinite(q).all() for q in charges):
                raise ValueError("charges needs a finite, fixed per-atom vector for each walker")
        self.charges = charges
        self.logs = [_default_log(p) for p in self.inputs] if logs is None else [Path(p).absolute() for p in logs]
        if len(self.logs) != len(self.inputs):
            raise ValueError("logs must have one entry per input")
        self.kernel_path = os.fsdecode(kernel) if kernel is not None else plumed_kernel()
        self._batch = None
        self.files = []
        self.pending = None
        self.bad = []
        self.last_update = None
        self.versions = None
        self._validated = None

    def subset(self, indices):
        """Independent contexts for the selected walkers, in the requested order."""
        return PlumedBias([self.inputs[i] for i in indices], [self.logs[i] for i in indices], self.kernel_path,
                          mode=self.mode, restart_step=self.restart_step, backend=self.backend, threads=self.threads,
                          charges=None if self.charges is None else [self.charges[i] for i in indices],
                          overlap=self.overlap)

    def check_restart(self, step):
        if self.mode == "passthrough" and step != self.restart_step:
            raise ValueError(f"passthrough requires restart_step={step} and matching external PLUMED state")

    # ------------------------------------------------------------------ description and checks
    def _validate(self, temperatures=None, walkers=None):
        """Check every input (``temperatures``: of the original walkers ``walkers``, default all)."""
        walkers = range(len(self.inputs)) if walkers is None else walkers
        temp = {} if temperatures is None else {int(w): float(t) for w, t in zip(walkers, temperatures)}
        texts = [p.read_text() for p in self.inputs]
        if self.mode == "managed":
            info = [validate_input(t, allow_metad=True, temperature=temp.get(w)) for w, t in enumerate(texts)]
        else:
            # The kernel owns the grammar and any output inventory, including INCLUDE and LOAD.
            info = [dict(files=[], metad=[], prints=[], flush=False) for _ in texts]
        seen = {}

        def reserve(path, owner):
            p = Path(path).resolve()
            keys = [p]
            if p.exists():
                stat = p.stat()
                keys.append((stat.st_dev, stat.st_ino))
            for key in keys:
                if key in seen:
                    raise ValueError(f"{seen[key]} and {owner} would both write or alias {p}")
                seen[key] = owner

        for p in set(self.inputs):
            reserve(p, f"input {p}")
        for w, d in enumerate(info):
            for f in [self.logs[w], *d["files"], *(p + ".continuation.json" for p in d["prints"])]:
                reserve(f, f"walker {w}")
            if self.mode == "passthrough":
                # Best effort for simple literal targets. Never use these hints to truncate or restore files.
                for line in texts[w].splitlines():
                    line = line.split("#", 1)[0]
                    if self._replicas is None and "WALKERS_MPI" in line.split():
                        raise ValueError("WALKERS_MPI requires PlumedReplicas.run with a real MPI communicator")
                    if re.match(r"^\s*(?:\S+:\s*)?(?:PRINT|METAD|OPES_METAD)\s", line, re.I):
                        for target in re.findall(r"\sFILE=([^\s{}]+)", line, re.I):
                            # File-based METAD appends the walker ID. Its base
                            # name is intentionally shared between walkers.
                            fields = dict(re.findall(r"\s(WALKERS_\w+)=([^\s{}]+)", line))
                            if "WALKERS_ID" in fields and int(fields.get("WALKERS_N", 1)) > 1:
                                target = Path(fields.get("WALKERS_DIR", ".")) / (target + "." + fields["WALKERS_ID"])
                            reserve(target, f"walker {w}")
                continue
            # PLUMED skips update (and its checkpoint flush) if no pilot is
            # active. Flush sparse analysis-only files on each active step.
            actions = parse_input(texts[w])
            d["flush"] = bool(d["prints"]) and not any(
                name in ("RESTRAINT", "METAD") or (name == "PRINT" and int(keys.get("STRIDE", 1)) == 1)
                for name, _, keys, _, _ in actions)
        self._validated = info
        return texts, info

    def _new_batch(self):
        if self.backend != "python":
            try:
                from .._plumed_native import Batch
            except ImportError as exc:
                if self.backend == "native":
                    raise ImportError("build with TURBOMACE_PLUMED_ROOT to use backend='native'") from exc
                self.backend = "python"
            else:
                if not self.kernel_path:
                    raise ValueError("the native backend needs kernel= or PLUMED_KERNEL")
                self.backend = "native"
                return Batch(self.kernel_path, self.threads)
        if self.threads != 1:
            raise ValueError("threads > 1 needs the native PLUMED backend")
        if self.overlap:
            raise ValueError("CUDA overlap needs the native PLUMED backend")
        return PythonBatch(self.kernel_path)

    def _probe_version(self):
        """Probe the actual backend without opening a user input or output."""
        with tempfile.TemporaryDirectory() as tmp:
            dat, log = Path(tmp) / "plumed.dat", Path(tmp) / "plumed.log"
            dat.write_text("")
            batch = self._new_batch()
            try:
                api = batch.add(0, str(dat), str(log), np.ones(1), False, 0.025, 1., False, False)
            finally:
                batch.close()
            return dict(kernel=_kernel_version(log), api=api, backend=self.backend, kernel_path=self.kernel_path,
                        binding=_binding_version() if self.backend == "python" else None)

    def describe(self) -> dict:
        import hashlib

        texts, info = self._validate()
        if self.versions is None:
            self.versions = self._probe_version()
            if self.versions["kernel"] != PLUMED_TESTED:
                warnings.warn(f"PLUMED kernel {self.versions['kernel']} is not the tested release {PLUMED_TESTED}; "
                              "the lifecycle and restart tests should be repeated for it", TurboMACEWarning,
                              stacklevel=3)
        return {"type": "PlumedBias", "inputs": [str(p) for p in self.inputs],
                "input_sha256": [hashlib.sha256(t.encode()).hexdigest() for t in texts],
                "metad": any(d["metad"] for d in info), "kernel_version": self.versions["kernel"],
                "binding_version": self.versions["binding"], "backend": self.backend,
                "api": self.versions["api"], "mode": self.mode,
                **({"replicas": [self._replicas.size, self._replicas.rank, self._replicas.interval]}
                   if self._replicas is not None else {}),
                **({"charge_sha256": [hashlib.sha256(q).hexdigest() for q in self.charges]}
                   if self.charges is not None else {})}

    # ------------------------------------------------------------------ lifecycle
    def _walkers(self, state, alive):
        total = state.W if alive is None else len(alive)
        if len(self.inputs) != total:
            raise ValueError(f"PlumedBias has {len(self.inputs)} inputs for {total} walkers")
        return original_walkers(len(self.inputs), state, alive, "inputs")[1]

    def setup(self, state, timestep_fs, restart=False, alive=None):
        if self.overlap and state.device.type != "cuda":
            raise ValueError("overlap=True requires CUDA")
        walkers = self._walkers(state, alive)
        _, info = self._validate(state.temperature.cpu().numpy(), walkers)
        self._open(walkers, state.walker_ids, state.offsets, state.masses.cpu().numpy(), state.pbc,
                   state.kt().cpu().numpy(), timestep_fs, restart, info)

    def _open(self, walkers, ids, offsets, masses, pbc, kts, dt, restart, info):
        self.close()
        if self.charges is not None and any(len(self.charges[w]) != n for w, n in zip(walkers, np.diff(offsets))):
            raise ValueError("charges must match each walker's atom count and order")
        self.files = [info[w] for w in walkers]
        self.pending, self.bad, self.last_update, self.stop_requested = None, [], None, False
        self._periodic = any(pbc)
        self._batch = self._new_batch()
        try:
            if self._replicas is not None:
                group = self._replicas
                group._gather("context setup")
                self._batch.set_replicas(group.intra.py2f(), group.comm.py2f())
            for i, w in enumerate(walkers):
                a, b = offsets[i:i+2]
                self._batch.add(int(ids[i]), str(self.inputs[w]), str(self.logs[w]),
                                np.ascontiguousarray(masses[a:b], dtype=np.float64), bool(pbc[i]),
                                float(kts[i]), float(dt), restart, self.files[i]["flush"])
                if self.charges is not None:
                    self._batch.set_charges(i, self.charges[w])
                if not restart:
                    for path in self.files[i]["prints"]:
                        Path(path + ".continuation.json").unlink(missing_ok=True)
        except Exception:
            self.close()
            raise

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        return self._evaluate(step, state.centroid() if centroids is None else centroids,
                              state.cells, state.offsets, state.device, checkpoint)

    def evaluate_with_model(self, step, state, energy, forces, checkpoint=False, centroids=None, strain=None):
        model = None if energy.shape[0] != 1 else (energy[0], forces[0], None if strain is None else strain[0])
        if centroids is None and (self._transfer is None or self._transfer.future is None):
            centroids = state.centroid()
        return self._evaluate(step, centroids,
                              state.cells, state.offsets, state.device, checkpoint, model)

    def begin(self, step, positions, cells, checkpoint=False, moving=False):
        from .._plumed import CudaTransfer

        if self.pending is not None or positions.device.type != "cuda":
            raise RuntimeError("overlap requires CUDA positions and a committed previous PLUMED step")
        if self._transfer is None:
            self._transfer = CudaTransfer(positions, len(self.files), self._periodic)
        self._transfer.start(self._batch, int(step), positions, cells, bool(checkpoint), moving)

    def drain(self):
        if self._transfer is not None:
            transfer, self._transfer = self._transfer, None
            transfer.close()

    def _evaluate(self, step, positions, cells, offsets, device, checkpoint=False, model=None):
        import torch

        if self.pending is not None:
            raise RuntimeError(f"PLUMED step {self.pending} was evaluated but not committed")
        staged = self._transfer is not None and self._transfer.future is not None
        if staged:
            deferred = self._transfer.wait(step)
            energy, forces, strain = self._transfer.output
        else:
            if isinstance(positions, torch.Tensor):
                positions = positions.detach().cpu().numpy()
            box = cells.detach().cpu().numpy() if self._periodic else np.empty((0, 3, 3))
            pos = np.ascontiguousarray(positions, dtype=np.float64)
            box = np.ascontiguousarray(box, dtype=np.float64)
            n = len(self.files)
            energy, forces, strain = np.empty(n), np.empty_like(pos), np.empty((n, 3, 3))
            deferred = self._batch.calculate(int(step), pos, box, bool(checkpoint), energy, forces, strain)
        if deferred:
            self._complete(model, energy, forces, strain)
        self.pending = int(step)
        ok = np.isfinite(energy) & np.isfinite(strain).all(axis=(1, 2))
        ok &= np.logical_and.reduceat(np.isfinite(forces).all(axis=1), offsets[:-1])
        self.bad = np.flatnonzero(~ok).tolist()
        if staged:
            return self._transfer.send()
        return tuple(torch.as_tensor(x, device=device) for x in (energy, forces, strain))

    def _complete(self, model, energy, forces, strain):
        """ENERGY acts on *input* forces and virial. Return increments to the driver."""
        if model is None:
            raise ValueError("PLUMED ENERGY requires classical MD or one-bead PIMD and the physical model results")
        data = [np.zeros_like(strain) if x is None else np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float64)
                for x in model]
        self._batch.complete(*data, energy, forces, strain)

    def commit(self, step):
        if self.pending != int(step):
            raise RuntimeError(f"PLUMED commit for step {step}, but step {self.pending} is pending")
        if self._replicas is not None:
            self._replicas._gather(f"commit {step}")
        self.stop_requested = self._batch.commit()
        if self._replicas is not None:
            self.stop_requested = any(self._replicas._gather(f"stop {step}", self.stop_requested))
        self.pending = None
        self.last_update = int(step)

    def outputs(self):
        out = {}
        for d in self.files:
            for f in d["files"]:
                out[f] = os.path.getsize(f) if os.path.exists(f) else 0
        return out

    def snapshots(self):
        out = {}
        for w, d in enumerate(self.files):
            for j, f in enumerate(d["metad"]):
                if os.path.exists(f):
                    out[f"walker{w}_metad{j}"] = f
        return out

    def restore(self, files, sizes, step, state, timestep_fs=None, alive=None):
        """Restore the output files of checkpoint ``step`` and restart PLUMED from them (module docstring)."""
        import shutil

        from .checkpoint import truncate_outputs

        if self.mode == "passthrough":
            self.check_restart(step)
            self.setup(state, timestep_fs, restart=True, alive=alive)
            self.last_update = int(step)
            return
        walkers = self._walkers(state, alive)
        _, info = self._validate(state.temperature.cpu().numpy(), walkers)
        info = [info[w] for w in walkers]  # positions as in the checkpoint's snapshot names
        hills = {}
        for w, d in enumerate(info):
            for j, f in enumerate(d["metad"]):
                key = f"walker{w}_metad{j}"
                if key in files:
                    shutil.copyfile(files[key], f)
                elif sizes.get(f, 0):
                    raise FileNotFoundError(f"the checkpoint has no snapshot of {f}")
                hills[f] = os.path.getsize(f) if os.path.exists(f) else 0
        truncate_outputs({f: s for f, s in sizes.items() if f not in hills})
        self.setup(state, timestep_fs, restart=True, alive=alive)
        before = {f: (os.path.getsize(f) if os.path.exists(f) else 0) for d in info for f in d["prints"]}
        self.evaluate(step, state, checkpoint=True)  # bootstrap: forces discarded
        self.commit(step)
        for f, size in hills.items():
            now = os.path.getsize(f) if os.path.exists(f) else 0
            if now != size:
                raise RuntimeError(f"the restart bootstrap at step {step} changed {f} ({size} -> {now} bytes): "
                                   "PLUMED deposited a hill on its first update, which the tested release does not")
        for f, size in before.items():
            now = os.path.getsize(f) if os.path.exists(f) else 0
            _add_continuation(f, step, size, now)

    def drop(self, walkers):
        if self._replicas is not None:
            raise ValueError("cannot drop a walker from a coordinated PLUMED history")
        self.drain()
        drop = set(int(w) for w in walkers)
        self._batch.drop(sorted(drop))
        self.files = [d for w, d in enumerate(self.files) if w not in drop]

    def close(self):
        try:
            self.drain()
        finally:
            if self._batch is not None:
                self._batch.close()
                self._batch = None


def _add_continuation(path, step, start, end):
    """Record that bytes ``[start, end)`` of ``path`` are the restart bootstrap's records at ``step``."""
    meta = Path(str(path) + ".continuation.json")
    data = json.loads(meta.read_text()) if meta.exists() else {"bootstrap": []}
    data["bootstrap"] = [b for b in data["bootstrap"] if b["end"] <= start]
    if end > start:
        data["bootstrap"].append({"step": int(step), "start": int(start), "end": int(end)})
    with tempfile.NamedTemporaryFile(mode="w", dir=meta.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=1)
    os.replace(tmp.name, meta)
