"""PLUMED biases on the ring-polymer centroid (well-tempered metadynamics).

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

Input subset. Only these actions and keywords are accepted, everything else raises before PLUMED starts:

* ``UNITS`` (LENGTH, ENERGY, TIME);
* ``DISTANCE`` (two ATOMS, NOPBC);
* ``COMBINE`` (ARG, COEFFICIENTS, POWERS, PARAMETERS, PERIODIC=NO);
* ``RESTRAINT`` (ARG, AT, KAPPA, SLOPE), a fixed restraint;
* ``PRINT`` (ARG, STRIDE, FILE, FMT);
* ``METAD`` (ARG, SIGMA, HEIGHT, PACE, BIASFACTOR, TEMP, FILE, FMT): fixed-width, fixed-PACE well-tempered
  metadynamics; adaptive hills, grids, multiple walkers, acceleration and work accumulators are rejected;
* ``ENDPLUMED``.

Every ``FILE`` must be an absolute path and no file may be shared by two walkers (a relative path would resolve
against the process directory, which is the same for every walker). Energy-dependent actions are also caught at run
time (``isEnergyNeeded``).

Lifecycle per step (PLUMED's ``performCalcNoUpdate``/``update`` split): ``evaluate`` sets the step, the centroids,
masses, box, force and virial buffers, then ``prepareCalc``, ``isEnergyNeeded``, ``performCalcNoUpdate`` and
``getBias``; ``commit`` calls ``update`` exactly once. On checkpoint steps ``doCheckPoint`` precedes the calculation,
so PLUMED flushes its files and the checkpoint records their sizes and copies each METAD history (HILLS). PLUMED
flushes only on a step where one of its actions runs, so a checkpoint step adds a ``FLUSH`` whose stride is that
step (unless an earlier one's stride divides it): rows buffered by a PRINT that is off stride at the checkpoint
would otherwise be cut away on restart (#848).

Restart (PLUMED 2.10.2). Output files are cut back to their sizes at the checkpoint and each HILLS file replaced by
its snapshot. The contexts then start with ``setRestart`` (METAD reads its hills back). A non-propagating
evaluate/update follows at the checkpoint step and coordinates: the restricted METAD deposits nothing on its first
update, and the run checks that no hill was added. The bootstrap's forces are discarded (the checkpoint's cached
force is used), but its bias energy must equal the one the checkpoint saved to 1e-10 relative, or the driver raises
before the run continues: a history lost, repeated or taken from another walker shows up there (#735). Walkers
whose METAD deposits at the checkpoint step are not compared, since the saved energy predates that hill and the
restored history holds it, nor are walkers whose METAD sets ``FMT=``: PLUMED reads the hills back at that precision
(its default writes them in full). Its PRINT records are listed in ``<file>.continuation.json`` so that
:func:`turbomace.pimd.analysis.read_colvar` drops them. A fresh start moves a PRINT file's ``.continuation.json``
with the file to the backup PLUMED makes of it (``bck.<n>.<file>``), so the new file starts without one.

Every file a run writes (outputs, logs and continuation records) must have its own resolved path, within a walker and
across walkers, and none may be an input.

Passthrough inputs (``PlumedBias(..., policy="passthrough")``, #850). The input files go to PLUMED unchanged
(``setPlumedDat``): the installed kernel resolves ``INCLUDE``, optional modules, custom actions and every keyword,
so any action the kernel knows runs. **These inputs are trusted: PLUMED may load code (``LOAD``) and write any
file.** TurboMACE checks only what it can see in each top-level file: the inputs and logs are distinct, and no two
walkers name the same written file (or one relative path from several walkers, since every walker shares the process
directory). A written file is the ``FILE=`` of any action except the readers ``INCLUDE``, ``LOAD``, ``READ`` and
``EXTERNAL`` (``HILLS`` for a ``METAD`` without one), or a ``STATE_WFILE=``. METAD's file-based multiple walkers
(``WALKERS_N``, ``WALKERS_ID``, ``WALKERS_DIR``) name one ``FILE=`` and write ``WALKERS_DIR/FILE.WALKERS_ID``, which
is what is checked for them. Files named in included inputs or by other keywords are not checked. PLUMED owns its
state files and its restart behaviour: TurboMACE takes no snapshot, cuts no file back and runs no bootstrap step. A
checkpointed run therefore resumes only with ``continuation=True``, which starts PLUMED with ``setRestart`` (its
``RESTART`` behaviour) and takes the forces of the checkpoint step from the checkpoint. Before resuming, make
PLUMED's files match the checkpoint step: files written after it are not cut back, so a METAD history or PRINT rows
from steps past the checkpoint would be read or kept.

Stop requests (#850): every context registers PLUMED's stop flag (``setStopFlag``), and :meth:`PlumedBias.commit`
reads it after each walker's ``update``. A walker whose input asks to stop (``COMMITTOR`` reaching a basin, without
``NOSTOP``) ends at that step as a finished walker (``PIMDResult.stopped``); the others go on, and the run ends when
none is left. PLUMED decides at its calculation and latches the request, so a calculation that is discarded
(:meth:`PlumedBias.discard_evaluation`) or at a trial geometry still counts. Shared OPES groups and replica exchange
cannot lose a walker and raise. ``turbomace.md`` ends a stopped structure the same way (``MDResult.stopped``).

The potential energy (``ENERGY``, #854): when PLUMED asks for it at a step (``isEnergyNeeded``), a one-bead run passes
the model's energy and gives PLUMED the model's forces and, when the run computes it (a barostat), its dE/dstrain
in the force and virial buffers. PLUMED scales them by ``1 + dB/dE`` and adds its position-dependent terms; the
model's own part is taken off again, so the driver adds the bias once. Without the model's dE/dstrain the bias's
strain derivative is NaN, which nothing reads unless a barostat runs. Several beads raise: a bias on the
bead-averaged potential needs per-bead forces, and the potential at the centroid is a different observable. The
model is not evaluated again for PLUMED, and steps where no ENERGY action is active transfer nothing.

Atomic charges (``charges=``, #854): fixed partial charges in elementary charges, one per atom of the walker in the
walker's atom order, passed to PLUMED at every step (``setCharges``) for actions that read them (``DIPOLE``, for
example, in passthrough inputs). They are inputs, not a model output: a net system charge, non-finite values, a
length other than the walker's atom count, or a tensor that requires gradients (a model's charges) is refused. Their
SHA-256 is part of the bias record, so a restart with different charges is refused. Without them, an input that
reads charges fails at its first step with PLUMED's error and a pointer to ``charges=``; no zeros are substituted.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from .._warn import TurboMACEWarning
from .bias import CentroidBias, original_walkers

__all__ = ["PLUMED_EV_KJMOL", "PLUMED_TESTED", "PlumedBias", "parse_input", "plumed_kernel", "validate_input"]

PLUMED_TESTED = "2.10.2"
PLUMED_EV_KJMOL = 96.48530749925792  # kJ/mol per eV in PLUMED's UNITS ENERGY=eV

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
    """Check a PLUMED input against the tested subset; returns ``{"files": [...], "metad": [...], "prints": [...],
    "paces": [...], "hills_fmt": bool}`` (absolute paths of the files it writes; METAD history files; PRINT files;
    METAD PACEs; whether a METAD sets the HILLS format)."""
    files, metad, prints, paces, hills_fmt = [], [], [], [], False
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
            paces.append(int(keys["PACE"]))
            hills_fmt = hills_fmt or "FMT" in keys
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
    return {"files": files, "metad": metad, "prints": prints, "paces": paces, "hills_fmt": hills_fmt}


def plumed_kernel():
    """Path of the PLUMED kernel library: ``PLUMED_KERNEL``, else ``<sys.prefix>/lib/libplumedKernel.*``."""
    env = os.environ.get("PLUMED_KERNEL")
    if env:
        return env
    for ext in ("so", "dylib"):
        p = Path(sys.prefix) / "lib" / f"libplumedKernel.{ext}"
        if p.exists():
            return str(p)
    return None


_PASSTHROUGH_READERS = {"INCLUDE", "LOAD", "READ", "EXTERNAL"}  # actions whose FILE= is read, and may be shared


def _last_line(exc):
    lines = [line.strip() for line in str(exc).splitlines() if line.strip() and not set(line.strip()) <= {"#"}]
    return lines[-1] if lines else type(exc).__name__


def _kernel_version(log_path):
    text = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
    m = re.search(r"Version:\s*([0-9][0-9A-Za-z.\-]*)", text)
    return m.group(1) if m else None


def _binding_version():
    try:
        from importlib.metadata import version

        return version("plumed")
    except Exception:  # noqa: BLE001 - only recorded
        return None


class ReplicaError(RuntimeError):
    """A coordinated run failed at a rendezvous on all participating ranks."""


class _Context:
    """One walker's PLUMED kernel and its persistent host buffers (C-contiguous float64)."""

    def __init__(self, natoms, masses, cell, kt, timestep_fs, input_path, log_path, restart, kernel_path,
                 charges=None, backend="python", replicas=None):
        self._native = None
        native = _native_context(backend)
        if native is not None:  # the C++ context (#852): same buffers and calls, one Python call per step
            self._native = native(os.fspath(kernel_path) if kernel_path else "",
                                  np.ascontiguousarray(masses, dtype=np.float64),
                                  None if cell is None else np.ascontiguousarray(cell, dtype=np.float64),
                                  float(kt), float(timestep_fs), str(input_path), str(log_path), bool(restart),
                                  None if charges is None else np.ascontiguousarray(charges, dtype=np.float64))
            self.natoms, self.kernel, self.charges = int(natoms), None, charges
            self.cell, self.forces, self.virial = self._native.cell, self._native.forces, self._native.virial
            self.strain_ok, self.model, self.flush_strides, self.closed = True, None, [], False
            return
        from plumed import Plumed

        self.natoms = int(natoms)
        self.charges = None if charges is None else np.ascontiguousarray(charges, dtype=np.float64)
        self.positions = np.zeros((self.natoms, 3))
        self.masses = np.ascontiguousarray(masses, dtype=np.float64)
        self.cell = None if cell is None else np.ascontiguousarray(cell, dtype=np.float64)
        self.forces = np.zeros((self.natoms, 3))
        self.virial = np.zeros((3, 3))
        self.bias = np.zeros(1)
        self.energy = np.zeros(1)
        self.need = np.zeros(1, dtype=np.intc)
        self.strain_ok = True
        self.model = None  # callback for the model energy, forces and virial (calc)
        self.kernel = Plumed(kernel=kernel_path) if kernel_path else Plumed()
        self.flush_strides = []  # FLUSH actions added for checkpoint steps
        try:
            api = np.zeros(1, dtype=np.intc)
            self.kernel.cmd("getApiVersion", api)
            if api[0] < 4:
                raise RuntimeError(f"PLUMED API {api[0]} is too old (4 or later is needed)")
            self.kernel.cmd("setMDEngine", "turbomace")
            if replicas is not None:
                replicas._connect(self.kernel)
            self.kernel.cmd("setMDLengthUnits", 0.1)
            self.kernel.cmd("setMDEnergyUnits", PLUMED_EV_KJMOL)
            self.kernel.cmd("setMDTimeUnits", 0.001)
            self.kernel.cmd("setMDMassUnits", 1.0)
            if self.charges is not None:
                self.kernel.cmd("setMDChargeUnits", 1.0)  # elementary charges
            self.kernel.cmd("setNatoms", self.natoms)
            self.kernel.cmd("setTimestep", float(timestep_fs))
            self.kernel.cmd("setKbT", float(kt))
            self.kernel.cmd("setRestart", int(bool(restart)))
            self.kernel.cmd("setLogFile", str(log_path))
            self.kernel.cmd("setPlumedDat", str(input_path))
            self.kernel.cmd("init")
            self.stop = np.zeros(1, dtype=np.intc)  # raised by update when an action asks to stop (COMMITTOR)
            self.kernel.cmd("setStopFlag", self.stop)  # (only after init)
        except Exception:
            self.kernel.finalize()
            raise
        self.closed = False

    def calc(self, step, positions, checkpoint):
        """The bias at ``positions``. :attr:`model` (optional, set by the caller) returns the walker's model energy
        (eV), forces ``[natoms, 3]`` (eV/A) and dE/dstrain ``[3, 3]`` (eV, or None), and is called only when PLUMED
        needs the energy (an ``ENERGY`` action active at this step). PLUMED then rescales the model forces and virial by
        ``1 + dB/dE``; the difference is returned in the buffers, so the bias is added once. Without a model
        virial the strain is NaN (:attr:`strain_ok` False)."""
        if self._native is not None:
            return self._calc_native(step, positions, checkpoint)
        self.positions[...] = positions
        self.forces.fill(0.0)
        self.virial.fill(0.0)
        k = self.kernel
        k.cmd("setStep", int(step))
        k.cmd("setPositions", self.positions)
        k.cmd("setMasses", self.masses)
        if self.charges is not None:
            k.cmd("setCharges", self.charges)
        if self.cell is not None:
            k.cmd("setBox", self.cell)
        k.cmd("setForces", self.forces)
        k.cmd("setVirial", self.virial)
        if checkpoint:
            self._flush_at(int(step))
            k.cmd("doCheckPoint", 1)
        k.cmd("prepareCalc")
        k.cmd("isEnergyNeeded", self.need)
        self.strain_ok = True
        if not self.need[0]:
            k.cmd("performCalcNoUpdate")
            k.cmd("getBias", self.bias)
            return float(self.bias[0])
        model = self.model
        if model is None:
            raise NotImplementedError("the PLUMED input needs the potential energy (ENERGY), which turbomace.pimd "
                                      "passes only to one-bead runs through the driver (evaluate_with_model)")
        u, f, w = model()
        self.forces[...] = f
        if w is not None:
            self.virial[...] = w
        self.energy[0] = u
        k.cmd("setEnergy", self.energy)
        k.cmd("performCalcNoUpdate")
        k.cmd("getBias", self.bias)
        self.forces -= f  # PLUMED returned (1 + dB/dE) times the model's: keep the bias's own part
        if w is None:
            self.virial.fill(np.nan)
            self.strain_ok = False
        else:
            self.virial -= w
        return float(self.bias[0])

    def _calc_native(self, step, positions, checkpoint):
        n = self._native
        if checkpoint:
            self._flush_at(int(step))
        self.strain_ok = True
        if not n.calc(int(step), np.ascontiguousarray(positions, dtype=np.float64), bool(checkpoint)):
            return n.bias
        if self.model is None:
            raise NotImplementedError("the PLUMED input needs the potential energy (ENERGY), which turbomace.pimd "
                                      "passes only to one-bead runs through the driver (evaluate_with_model)")
        u, f, w = self.model()
        n.finish(float(u), np.ascontiguousarray(f, dtype=np.float64),
                 None if w is None else np.ascontiguousarray(w, dtype=np.float64))
        if w is None:
            self.virial.fill(np.nan)
            self.strain_ok = False
        return n.bias

    def _flush_at(self, step):
        """Make PLUMED run (and so flush its files) at checkpoint ``step``: its ``update`` returns early on a step
        where no action runs, without honouring ``doCheckPoint``."""
        if step > 0 and not any(step % s == 0 for s in self.flush_strides):
            if self._native is not None:
                self._native.read_input_line(f"FLUSH STRIDE={step}")
            else:
                self.kernel.cmd("readInputLine", f"FLUSH STRIDE={step}")
            self.flush_strides.append(step)

    def update(self):
        """PLUMED's update of the last calculation; True when an action asked the MD code to stop (#850). The request
        is latched: an action that met its condition at any calculation since the last update (a trial or discarded
        evaluation too) raises it here, and it stays raised."""
        if self._native is not None:
            return bool(self._native.update())
        self.kernel.cmd("update")
        return bool(self.stop[0])

    def close(self):
        if not self.closed:
            if self._native is not None:
                self._native.close()
            else:
                self.kernel.finalize()
            self.closed = True


def _native_context(backend):
    """The native context class for ``backend`` (None for the Python binding); see :class:`PlumedBias`."""
    if backend == "python":
        return None
    try:
        from .._plumed_native import Context
    except ImportError as exc:
        if backend == "native":
            raise ImportError("backend='native' needs turbomace._plumed_native: build with "
                              "-DTURBOMACE_PLUMED_ROOT=<PLUMED prefix> (build_tools/README.md)") from exc
        return None
    return Context


def _continuation(path) -> Path:
    return Path(str(path) + ".continuation.json")


def _rotate_continuation(path):
    """On a fresh start, move the continuation record of PRINT file ``path`` to the backup PLUMED is about to make of
    the file (``bck.<n>.<name>``, the first free ``n``), or drop it if the file is gone."""
    meta = _continuation(path)
    if not meta.exists():
        return
    p = Path(path)
    if p.exists():
        n = 0
        while (p.parent / f"bck.{n}.{p.name}").exists():
            n += 1
        os.replace(meta, _continuation(p.parent / f"bck.{n}.{p.name}"))
    else:
        meta.unlink()


def _default_log(path: Path) -> Path:
    """The default PLUMED log of input ``path``: the same name with the suffix ``.log``."""
    return path.with_name(path.name + ".log") if path.suffix == ".log" else path.with_suffix(".log")


def _atomic_charges(charges, n_inputs):
    """``charges`` as one C-contiguous float64 array per input (None stays None); see the module docstring."""
    if charges is None:
        return None
    many = isinstance(charges, (list, tuple)) and any(np.ndim(c) > 0 or callable(c) for c in charges)
    if not many:
        if n_inputs != 1:
            raise ValueError(f"charges must have one array per input ({n_inputs}), got a single array")
        charges = [charges]
    if len(charges) != n_inputs:
        raise ValueError(f"charges must have one array per input ({n_inputs}), got {len(charges)}")
    out = []
    for w, c in enumerate(charges):
        if callable(c) or getattr(c, "requires_grad", False):
            raise TypeError(f"the charges of input {w} must be fixed values: charges that depend on the model "
                            "(a callable, or a tensor that requires gradients) are not supported")
        if hasattr(c, "detach"):
            c = c.detach().cpu().numpy()
        a = np.asarray(c, dtype=np.float64)
        if a.ndim != 1:
            hint = ": a net system charge is not an atomic charge" if a.ndim == 0 else ""
            raise ValueError(f"the charges of input {w} must be one value per atom (shape (natoms,)), got shape "
                             f"{a.shape}{hint}")
        if not np.isfinite(a).all():
            raise ValueError(f"the charges of input {w} are not all finite")
        out.append(np.ascontiguousarray(a))
    return out


def _needs_charges(log_path):
    """Whether PLUMED's log says an action needed charges that were not passed."""
    try:
        return "charges were not passed" in Path(log_path).read_text(errors="replace")
    except OSError:
        return False


class PlumedBias(CentroidBias):
    """PLUMED on the centroids of every walker, one context each.

    Parameters
    ----------
    inputs : sequence of str or os.PathLike
        One PLUMED input file per walker (absolute paths written inside; see the module docstring). A single path
        is used only for a single walker.
    logs : sequence of str or os.PathLike, optional
        PLUMED log files. The default is the input's path with the suffix ``.log`` (``plumed.dat`` ->
        ``plumed.log``, ``w0.dat`` -> ``w0.log``; an input ending in ``.log`` gets ``.log`` appended), so inputs that
        share a directory get distinct logs.
    kernel : str or os.PathLike, optional
        The PLUMED kernel library (default :func:`plumed_kernel`).
    policy : {"managed", "passthrough"}
        ``managed`` (default): the tested input subset, with TurboMACE's checkpoint snapshots and restart bootstrap.
        ``passthrough``: any input the kernel accepts, given to PLUMED unchanged; trusted, and PLUMED owns its files
        and restart (module docstring).
    continuation : bool
        Passthrough only: resume from a checkpoint with PLUMED's ``RESTART`` behaviour. Without it, resuming a
        passthrough run raises, since TurboMACE cannot bring PLUMED's files back to the checkpoint step.
    charges : sequence of array_like, optional
        Fixed atomic partial charges in elementary charges, one array per input with one value per atom of that
        walker, in its atom order (a single array for a single input). PLUMED gets them at every step for actions
        that read charges; they enter the restart identity (module docstring).
    backend : {"python", "native", "auto"}
        ``python`` (default): PLUMED's Python binding. ``native``: the C++ context of ``turbomace._plumed_native``
        (built with ``-DTURBOMACE_PLUMED_ROOT``, #852), which makes each step's PLUMED calls in one Python call;
        the same kernel, files and results. ``auto``: native when the module is installed.
    """

    def __init__(self, inputs, logs=None, kernel=None, *, policy: str = "managed", continuation: bool = False,
                 charges=None, backend: str = "python"):
        if backend not in ("python", "native", "auto"):
            raise ValueError(f"backend must be 'python', 'native' or 'auto', got {backend!r}")
        _native_context(backend)  # backend='native' without the module raises here, before any file is opened
        self.backend = backend
        if isinstance(inputs, (str, os.PathLike)):
            inputs = [inputs]
        if policy not in ("managed", "passthrough"):
            raise ValueError(f"policy must be 'managed' or 'passthrough', got {policy!r}")
        if continuation and policy != "passthrough":
            raise ValueError("continuation is for passthrough inputs; managed inputs resume from their checkpoint "
                             "snapshots")
        self.policy, self.continuation = policy, bool(continuation)
        self.inputs = [Path(p).absolute() for p in inputs]
        self.logs = [_default_log(p) for p in self.inputs] if logs is None else [Path(p).absolute() for p in logs]
        if len(self.logs) != len(self.inputs):
            raise ValueError("logs must have one entry per input")
        self.charges = _atomic_charges(charges, len(self.inputs))
        kernel = kernel or plumed_kernel()
        self.kernel_path = None if kernel is None else os.fspath(kernel)
        self.contexts = []
        self.files = []
        self._inputs, self._logs = [], []  # this run's walkers; drop() leaves inputs and logs as given
        self.pending = None
        self.bad, self.bad_strain = [], []
        self.last_update = None
        self.versions = None
        self._validated = None

    # ------------------------------------------------------------------ description and checks
    def _validate(self, temperatures=None, walkers=None):
        """Check every input (``temperatures``: of the original walkers ``walkers``, default all)."""
        walkers = range(len(self.inputs)) if walkers is None else walkers
        temp = {} if temperatures is None else {int(w): float(t) for w, t in zip(walkers, temperatures)}
        if self.policy == "passthrough":
            return self._validate_passthrough()
        texts = [p.read_text() for p in self.inputs]
        info = [validate_input(t, allow_metad=True, temperature=temp.get(w)) for w, t in enumerate(texts)]
        written = {}  # resolved path -> (walker, what, path as given)
        for w, d in enumerate(info):
            own = [("its log", str(self.logs[w]))] + [("an output", f) for f in d["files"]] \
                + [("a continuation record", str(_continuation(f))) for f in d["prints"]]
            for what, f in own:
                key = os.path.realpath(f)
                if key in written:
                    w0, what0, f0 = written[key]
                    if w0 == w:
                        raise ValueError(f"walker {w} would write {key} twice ({what0} {f0}, {what} {f})")
                    raise ValueError(f"walkers {w0} and {w} would both write {key} ({what0} {f0}, {what} {f})")
                written[key] = (w, what, f)
        for w, p in enumerate(self.inputs):
            key = os.path.realpath(p)
            if key in written:
                w0, what0, f0 = written[key]
                raise ValueError(f"the input {p} of walker {w} is also {what0} of walker {w0} ({f0})")
        self._validated = info
        return texts, info

    def _validate_passthrough(self):
        """What TurboMACE can check of trusted inputs it does not interpret (module docstring)."""
        for w, p in enumerate(self.inputs):
            if not p.is_file():
                raise FileNotFoundError(f"walker {w}: PLUMED input {p} does not exist")
        texts = [p.read_text() for p in self.inputs]
        seen = {}
        for w, (p, log) in enumerate(zip(self.inputs, self.logs)):
            for kind, f in (("input", p), ("log", log)):
                key = os.path.realpath(f)
                if key in seen:
                    raise ValueError(f"walker {w}'s {kind} {f} is also walker {seen[key][0]}'s {seen[key][1]}")
                seen[key] = (w, kind)
        written = {}
        for w, t in enumerate(texts):
            try:
                actions = parse_input(t)
            except ValueError:
                continue  # PLUMED reports its own syntax errors
            for name, label, keys, flags, n in actions:
                if ("WALKERS_MPI" in flags or "WALKERS_MPI" in keys) and not hasattr(self, "_replicas"):
                    raise ValueError("WALKERS_MPI needs an MPI communicator. Use PlumedReplicas.run for OPES_METAD")
                outs = [("STATE_WFILE", keys["STATE_WFILE"])] if "STATE_WFILE" in keys else []
                f = keys.get("FILE", "HILLS" if name == "METAD" else None)  # METAD writes HILLS by default
                if f is not None and name not in _PASSTHROUGH_READERS:
                    if name == "METAD" and "WALKERS_ID" in keys:  # file-based walkers: DIR/FILE.ID, ID-distinct
                        outs.append(("WALKERS_ID", os.path.join(keys.get("WALKERS_DIR", "."),
                                                                f"{f}.{keys['WALKERS_ID']}")))
                    else:
                        outs.append(("FILE", f))
                for kw, f in outs:
                    if kw != "WALKERS_ID" and not os.path.isabs(f) and len(self.inputs) > 1:
                        raise ValueError(f"walker {w}: {self.inputs[w]} line {n} ({name}) names the relative "
                                         f"{kw}={f}, which every walker would resolve against the same process "
                                         "directory; use an absolute path")
                    key = os.path.realpath(f)
                    if key in written and written[key] != w:
                        raise ValueError(f"walkers {written[key]} and {w} would both write {f}")
                    written[key] = w
        info = [{"files": [], "metad": [], "prints": []} for _ in texts]
        self._validated = info
        return texts, info

    def _probe_version(self):
        """Kernel release from the log of a throwaway context (the API query gives the command set only)."""
        from plumed import Plumed

        with tempfile.TemporaryDirectory() as tmp:
            dat, log = Path(tmp) / "plumed.dat", Path(tmp) / "plumed.log"
            dat.write_text("")
            k = Plumed(kernel=self.kernel_path) if self.kernel_path else Plumed()
            try:
                k.cmd("setMDEngine", "turbomace")
                k.cmd("setNatoms", 1)
                k.cmd("setLogFile", str(log))
                k.cmd("setPlumedDat", str(dat))
                k.cmd("init")
            finally:
                k.finalize()
            return _kernel_version(log)

    def describe(self) -> dict:
        import hashlib

        try:
            import plumed  # noqa: F401
        except ImportError as exc:
            raise ImportError("PlumedBias needs PLUMED's Python binding (pip install plumed) and a kernel "
                              "(PLUMED_KERNEL); see build_tools/install_plumed.sh") from exc
        texts, info = self._validate()
        if self.versions is None:
            self.versions = {"kernel": self._probe_version(), "binding": _binding_version(),
                             "kernel_path": self.kernel_path}
            if self.versions["kernel"] != PLUMED_TESTED:
                warnings.warn(f"PLUMED kernel {self.versions['kernel']} is not the tested release {PLUMED_TESTED}; "
                              "the lifecycle and restart tests should be repeated for it", TurboMACEWarning,
                              stacklevel=3)
        record = {"type": "PlumedBias", "inputs": [str(p) for p in self.inputs],
                  "input_sha256": [hashlib.sha256(t.encode()).hexdigest() for t in texts],
                  "metad": any(d["metad"] for d in info), "kernel_version": self.versions["kernel"],
                  "binding_version": self.versions["binding"]}
        if self.policy != "managed":  # managed records keep their old form, so old checkpoints still resume
            record.update(policy=self.policy, metad=None)
        if self.charges is not None:
            record["charges_sha256"] = [hashlib.sha256(c.tobytes()).hexdigest() for c in self.charges]
        return record

    # ------------------------------------------------------------------ lifecycle
    def _walkers(self, state, alive):
        total = state.W if alive is None else len(alive)
        if len(self.inputs) != total:
            raise ValueError(f"PlumedBias has {len(self.inputs)} inputs for {total} walkers")
        return original_walkers(len(self.inputs), state, alive, "inputs")[1]

    def setup(self, state, timestep_fs, restart=False, alive=None):
        walkers = self._walkers(state, alive)
        _, info = self._validate(state.temperature.cpu().numpy(), walkers)
        self.files = [info[w] for w in walkers]
        self._ids = [int(w) for w in walkers]  # original walker indices, for messages
        self._inputs = [self.inputs[w] for w in walkers]
        self._logs = [self.logs[w] for w in walkers]
        self._charges = [None] * len(walkers) if self.charges is None else [self.charges[w] for w in walkers]
        for w, c in enumerate(self._charges):
            n = state.offsets[w + 1] - state.offsets[w]
            if c is not None and len(c) != n:
                raise ValueError(f"the charges of walker {self._ids[w]} have {len(c)} values for its {n} atoms")
        self.pending, self.bad, self.bad_strain, self._stopped = None, [], [], []
        if not restart:
            for d in self.files:
                for f in d["prints"]:
                    _rotate_continuation(f)
        masses = state.masses.cpu().numpy()
        cells = state.cells.cpu().numpy()
        kts = state.kt().cpu().numpy()
        self.offsets = state.offsets.copy()
        self.contexts = []
        try:
            for w in range(state.W):
                a0, a1 = state.offsets[w], state.offsets[w + 1]
                try:
                    self.contexts.append(_Context(a1 - a0, masses[a0:a1], cells[w] if state.pbc[w] else None,
                                                  kts[w], timestep_fs, self._inputs[w], self._logs[w], restart,
                                                  self.kernel_path, self._charges[w], self.backend,
                                                  replicas=getattr(self, "_replicas", None)))
                except ReplicaError:
                    raise  # peers have already received this failure
                except Exception as exc:
                    if self.policy != "passthrough":
                        raise
                    raise RuntimeError(f"PLUMED rejected walker {int(walkers[w])}'s input {self._inputs[w]}: "
                                       f"{_last_line(exc)} (log: {self._logs[w]})") from exc
        except Exception:
            self.close()
            raise

    def evaluate_with_model(self, step, state, energy, forces, checkpoint=False, centroids=None, virial=None):
        """As :meth:`evaluate`, with the model's energies ``[P, W]``, forces ``[P, A, 3]`` and, when the run computes
        them, dE/dstrain ``[P, W, 3, 3]`` for inputs that bias the potential energy (``ENERGY``). Only one-bead
        runs pass the energy: with several beads an ENERGY input raises (see the module docstring)."""
        self._model = (energy, forces, virial)
        try:
            return self.evaluate(step, state, checkpoint, centroids=centroids)
        finally:
            self._model = None

    def _model_of(self, state, w, a0, a1):
        """The callback :meth:`_Context.calc` calls when PLUMED needs walker ``w``'s energy (None without a model)."""
        if getattr(self, "_model", None) is None:
            return None

        def model():
            energy, forces, virial = self._model
            if forces.shape[0] != 1:
                raise NotImplementedError(
                    f"the PLUMED input of walker {self._ids[w]} biases the potential energy (ENERGY), which "
                    f"turbomace.pimd supports only with one bead, not {forces.shape[0]}: the bead-averaged "
                    "potential and the potential at the centroid are different observables, and a bias on the "
                    "first needs per-bead forces")
            return (float(energy[0, w]), forces[0, a0:a1].detach().cpu().numpy(),
                    None if virial is None else virial[0, w].detach().cpu().numpy())
        return model

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        import torch

        if self.pending is not None:
            raise RuntimeError(f"PLUMED step {self.pending} was evaluated but not committed")
        cent = state.centroid().detach().cpu().numpy() if centroids is None else centroids
        if any(ctx.cell is not None for ctx in self.contexts):  # a barostat moves the cells
            cells = state.cells.detach().cpu().numpy()
            for w, ctx in enumerate(self.contexts):
                if ctx.cell is not None:
                    ctx.cell[...] = cells[w]
        energy = np.zeros(state.W)
        forces = np.zeros((state.A, 3))
        strain = np.zeros((state.W, 3, 3))
        for w, ctx in enumerate(self.contexts):
            a0, a1 = state.offsets[w], state.offsets[w + 1]
            try:
                ctx.model = self._model_of(state, w, a0, a1)
                energy[w] = ctx.calc(step, cent[a0:a1], checkpoint)
            except Exception as exc:
                if self.policy != "passthrough" or isinstance(exc, NotImplementedError):
                    raise
                hint = ""
                if ctx.charges is None and _needs_charges(self._logs[w]):
                    hint = "; the input reads atomic charges, which PlumedBias(..., charges=...) passes"
                raise RuntimeError(f"PLUMED failed at step {step} on walker {self._ids[w]} ({self._inputs[w]}): "
                                   f"{_last_line(exc)} (log: {self._logs[w]}){hint}") from exc
            forces[a0:a1] = ctx.forces
            strain[w] = ctx.virial  # PLUMED's virial is +dB/dstrain, the engine's convention
        self.pending = int(step)
        self.bad = [w for w in range(state.W) if not (np.isfinite(energy[w]) and np.isfinite(
            forces[state.offsets[w]:state.offsets[w + 1]]).all())]  # walkers whose bias is not finite
        self.bad_strain = [w for w in range(state.W) if not np.isfinite(strain[w]).all()]  # (a barostat's concern)
        dev = state.device
        return (torch.as_tensor(energy, device=dev), torch.as_tensor(forces, device=dev),
                torch.as_tensor(strain, device=dev))

    def discard_evaluation(self, step):
        """Forget the evaluation of ``step`` before its update, to evaluate the step again (other coordinates, or the
        step taken again): ``performCalcNoUpdate`` changes no PLUMED state, so nothing is written twice."""
        if self.pending != step:
            raise RuntimeError(f"expected a provisional PLUMED evaluation at step {step}, found {self.pending}")
        self.pending = None

    def commit(self, step):
        if self.pending != int(step):
            raise RuntimeError(f"PLUMED commit for step {step}, but step {self.pending} is pending")
        self._stopped = [w for w, ctx in enumerate(self.contexts) if ctx.update()]
        self.pending = None
        self.last_update = int(step)

    def stopped(self):
        """Positions in the current run of the walkers whose PLUMED asked to stop at the last :meth:`commit`
        (``COMMITTOR``, #850). The driver ends them there, as finished rather than failed, and drops them."""
        return list(getattr(self, "_stopped", ()))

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
        """Restore the output files of checkpoint ``step`` and restart PLUMED from them (module docstring).

        Returns the bootstrap's bias energy per walker, for the driver to compare with the checkpoint's. It is NaN
        (not compared) for a walker whose METAD deposited at ``step`` (the checkpoint's energy is from before that
        hill, the restored history has it), or whose METAD sets ``FMT=`` (the hills are read back at that
        precision; PLUMED's default keeps them in full)."""
        import shutil

        import torch

        if self.policy == "passthrough":
            if not self.continuation:
                raise ValueError(f"resuming at step {step} with passthrough PLUMED inputs needs "
                                 "PlumedBias(..., continuation=True): TurboMACE does not cut PLUMED's files back to "
                                 "the checkpoint, so make them match it and opt in")
            self.setup(state, timestep_fs, restart=True, alive=alive)
            return
        from .checkpoint import truncate_outputs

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
        energy, _, _ = self.evaluate(step, state, checkpoint=True)  # bootstrap: forces discarded, energy checked
        self.commit(step)
        for f, size in hills.items():
            now = os.path.getsize(f) if os.path.exists(f) else 0
            if now != size:
                raise RuntimeError(f"the restart bootstrap at step {step} changed {f} ({size} -> {now} bytes): "
                                   "PLUMED deposited a hill on its first update, which the tested release does not")
        for f, size in before.items():
            now = os.path.getsize(f) if os.path.exists(f) else 0
            _add_continuation(f, step, size, now)
        skip = [d.get("hills_fmt", False) or any(step % p == 0 for p in d.get("paces", ())) for d in info]
        return torch.where(torch.as_tensor(skip, device=energy.device), torch.nan, energy)

    def drop(self, walkers):
        drop = set(int(w) for w in walkers)
        for w in sorted(drop):
            self.contexts[w].close()
        self.contexts = [c for w, c in enumerate(self.contexts) if w not in drop]
        self._inputs = [p for w, p in enumerate(self._inputs) if w not in drop]
        self._logs = [p for w, p in enumerate(self._logs) if w not in drop]
        if hasattr(self, "_charges"):
            self._charges = [c for w, c in enumerate(self._charges) if w not in drop]
        if hasattr(self, "_ids"):
            self._ids = [i for w, i in enumerate(self._ids) if w not in drop]
        self.files = [d for w, d in enumerate(self.files) if w not in drop]
        self._stopped = []

    def close(self):
        for ctx in self.contexts:
            ctx.close()


def _add_continuation(path, step, start, end):
    """Record that bytes ``[start, end)`` of ``path`` are the restart bootstrap's records at ``step``."""
    meta = _continuation(path)
    data = json.loads(meta.read_text()) if meta.exists() else {"bootstrap": []}
    data["bootstrap"] = [b for b in data["bootstrap"] if b["start"] < start]  # records past the restart point
    data["bootstrap"].append({"step": int(step), "start": int(start), "end": int(end)})
    tmp = meta.with_name(meta.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, meta)  # atomic: a crash leaves the old record or the new one
