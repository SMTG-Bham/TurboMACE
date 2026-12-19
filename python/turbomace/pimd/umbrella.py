"""Umbrella sampling with independent path-integral windows.

:class:`UmbrellaWindows` writes one PLUMED input per window from a template, each with absolute paths into its own
directory; :func:`umbrella` runs every window as a walker of one batched :func:`turbomace.pimd.pimd` call (one GPU,
one force call per step for all windows and beads) with checkpoints, so an interrupted run resumes; and
:func:`umbrella_pmf` reads the windows' COLVAR files (dropping restart bootstrap records) and reconstructs the
centroid PMF with MBAR or WHAM, its bootstrap uncertainty and the windows' overlap.

Template placeholders: ``{AT}`` (the window's centre), ``{KAPPA}`` (force constant), ``{DIR}`` (the window's absolute
directory) and ``{STRIDE}``. The restraint must be ``RESTRAINT ARG=<cv> AT={AT} KAPPA={KAPPA}`` on the CV that
``PRINT`` writes to ``{DIR}/COLVAR``, with ``UNITS LENGTH=A ENERGY=eV`` so that ``KAPPA`` is in eV per CV unit
squared (and ``TIME=fs`` for the isotope analysis), and no other bias: :func:`umbrella_pmf` and the isotope analysis rebuild every window's bias as
``KAPPA/2 (cv - AT)^2`` and refuse a template that applies anything else (#849). A template that samples with another
bias runs, and its PMF needs an explicit ``bias`` function. All windows share one physical temperature.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC
from pathlib import Path

import numpy as np

from .analysis import free_energy_profile, harmonic_bias, read_colvar
from .bias import CentroidBias, original_walkers
from .plumed import PlumedBias, parse_input, validate_input

__all__ = ["PROTON_TRANSFER_TEMPLATE", "UmbrellaWindows", "umbrella", "umbrella_pmf"]

PROTON_TRANSFER_TEMPLATE = """UNITS LENGTH=A ENERGY=eV TIME=fs
dh: DISTANCE ATOMS={DONOR},{HYDROGEN} NOPBC
ah: DISTANCE ATOMS={ACCEPTOR},{HYDROGEN} NOPBC
pt: COMBINE ARG=dh,ah COEFFICIENTS=1,-1 PERIODIC=NO
umbrella: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}
PRINT ARG=pt,umbrella.bias STRIDE={STRIDE} FILE={DIR}/COLVAR
"""
"""Template of a proton-transfer coordinate ``d(donor-H) - d(acceptor-H)`` (one-based atoms ``{DONOR}``,
``{HYDROGEN}``, ``{ACCEPTOR}`` filled by :meth:`UmbrellaWindows.proton_transfer`)."""

_WINDOWS_FILE = "windows.json"


_NOT_BIASES = {"UNITS", "DISTANCE", "COMBINE", "PRINT", "ENDPLUMED"}  # the tested actions that apply no bias


def harmonic_window_problem(template, cv, time=False):
    """Why the windows' bias is not the one harmonic restraint ``KAPPA/2 (cv - AT)^2`` in eV that the analysis
    rebuilds (``None`` when it is): one ``RESTRAINT ARG=<cv> AT={AT} KAPPA={KAPPA}`` without ``SLOPE``, no other
    biasing action, the same CV in every window (no placeholder in its definition), and ``UNITS LENGTH=A
    ENERGY=eV`` (with ``time``, also ``TIME=fs``)."""
    if template is None:
        return "the run directory records no template"
    actions = parse_input(template)
    others = sorted({name for name, *_ in actions if name not in _NOT_BIASES and name != "RESTRAINT"})
    if others:
        return f"it also applies {', '.join(others)}"

    def definitions(token):  # the CV's actions with every placeholder set to one value (the parser strips braces)
        text = template
        for name in ("{AT}", "{KAPPA}", "{DIR}", "{STRIDE}"):
            text = text.replace(name, token)
        return [a for a in parse_input(text) if a[0] not in ("RESTRAINT", "PRINT")]

    if definitions("1") != definitions("2"):
        return "its CV definition changes between windows (a placeholder outside the RESTRAINT and PRINT)"
    restraints = [keys for name, _, keys, _, _ in actions if name == "RESTRAINT"]
    if len(restraints) != 1:
        return f"it has {len(restraints)} RESTRAINT actions"
    r = restraints[0]
    if r.get("ARG") != cv:
        return f"its RESTRAINT acts on ARG={r.get('ARG')}, not on the printed CV {cv}"
    if r.get("AT") != "AT" or r.get("KAPPA") != "KAPPA":
        return f"its RESTRAINT has AT={r.get('AT')} KAPPA={r.get('KAPPA')} instead of AT={{AT}} KAPPA={{KAPPA}}"
    if "SLOPE" in r:
        try:
            slope = float(r["SLOPE"])
        except ValueError:
            slope = None
        if slope != 0.0:
            return f"its RESTRAINT has SLOPE={r['SLOPE']}"
    want = (("LENGTH", "a"), ("ENERGY", "ev")) + ((("TIME", "fs"),) if time else ())
    units = [keys for name, _, keys, _, _ in actions if name == "UNITS"]
    if len(units) != 1 or any(units[0].get(k, "").lower() != v for k, v in want):
        return "it does not set " + _units_text(time)
    return None


def _units_text(time):
    return "UNITS LENGTH=A ENERGY=eV" + (" TIME=fs" if time else "")


def require_harmonic_windows(windows, what, time=False):
    """``ValueError`` naming ``what`` unless the windows' template is the harmonic restraint the analysis rebuilds
    (``time``: in PLUMED units of fs too)."""
    problem = harmonic_window_problem(windows.template, windows.cv, time)
    if problem is not None:
        raise ValueError(f"{what} requires exactly one harmonic restraint on the printed CV {windows.cv!r} "
                         f"(RESTRAINT ARG={windows.cv} AT={{AT}} KAPPA={{KAPPA}}, {_units_text(time)}, "
                         f"no other bias), but {problem}")


def _proton_template(donor, hydrogen, acceptor):
    return (PROTON_TRANSFER_TEMPLATE.replace("{DONOR}", str(donor)).replace("{HYDROGEN}", str(hydrogen))
            .replace("{ACCEPTOR}", str(acceptor)))


class _PlumedWindowBias(PlumedBias, ABC):
    """The generated stateless proton-transfer restraint, with analytic cross-window energies."""

    def __init__(self, windows, indices=None):
        self.cv = windows._proton_transfer_cv()
        self._windows = windows
        self._indices = np.arange(len(windows)) if indices is None else np.asarray(indices)
        self.at, self.kappa = windows.centres[self._indices], windows.kappa[self._indices]
        paths = windows.inputs
        super().__init__([paths[i] for i in self._indices])

    def subset(self, indices):
        """Fresh CV and PLUMED contexts for the windows assigned to one device."""
        return _PlumedWindowBias(self._windows, self._indices[indices])

    def setup(self, state, timestep_fs, restart=False, alive=None):
        import torch

        if min(state.counts()) <= max(self.cv.atoms()):
            raise ValueError("a walker has fewer atoms than the proton-transfer restraint requires")
        idx = self._walkers(state, alive)
        self._at = torch.as_tensor(self.at[idx], device=state.device)
        self._kappa = torch.as_tensor(self.kappa[idx], device=state.device)
        super().setup(state, timestep_fs, restart, alive)

    def window_terms(self, state):
        import torch

        base = torch.as_tensor(state.offsets[:-1], device=state.device)
        value, _ = self.cv.torch_terms(state.centroid(), base)
        return value, self._at, self._kappa

    def drop(self, walkers):
        keep = np.setdiff1d(np.arange(len(self._at)), walkers).tolist()
        self._at, self._kappa = self._at[keep], self._kappa[keep]
        super().drop(walkers)


# The exchange planner checks _PlumedWindowBias for the generated window
# interface (at and window_terms). Keep PLUMED lifecycle methods separate.
@_PlumedWindowBias.register
class _NativeWindowBias(CentroidBias):
    """Harmonic distance windows with checkpoint-buffered PRINT output."""

    on_device = True
    chunk_safe = True

    def __init__(self, windows, cv, fields):
        self.cv, self.fields = cv, fields
        self.at, self.kappa = windows.centres, windows.kappa
        self.paths = [windows.colvar(i) for i in range(len(windows))]
        self.stride = windows.stride

    def describe(self):
        return dict(type="NativeWindowBias", cv=self.cv.to_dict(), fields=self.fields,
                    at=self.at.tolist(), kappa=self.kappa.tolist(), stride=self.stride,
                    outputs=list(map(str, self.paths)))

    def setup(self, state, timestep_fs, restart=False, alive=None):
        import torch

        _, idx = original_walkers(len(self.paths), state, alive, "windows")
        if state.W and min(state.counts()) <= max(self.cv.atoms()):
            raise ValueError("a walker has fewer atoms than the umbrella restraint requires")
        self._at = torch.as_tensor(self.at[idx], device=state.device)
        self._kappa = torch.as_tensor(self.kappa[idx], device=state.device)
        self._counts = torch.as_tensor(state.counts(), device=state.device)
        self._base = torch.as_tensor(state.offsets[:-1], device=state.device)
        self._active = [self.paths[i] for i in idx]
        self._dt = timestep_fs
        self._pending = []
        self._written = -1
        if not restart:
            from .plumed import _rotate_continuation

            for path in self.paths:
                _rotate_continuation(path)
                if path.exists():
                    n = 0
                    while path.with_name(f"bck.{n}.{path.name}").exists():
                        n += 1
                    path.rename(path.with_name(f"bck.{n}.{path.name}"))
                path.write_text(f"#! FIELDS time {self.fields}\n")

    def window_terms(self, state):
        value, _ = self.cv.torch_terms(state.centroid(), self._base)
        return value, self._at, self._kappa

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        q = state.centroid()
        value, grad = self.cv.torch_terms(q, self._base)
        delta = value - self._at
        slope = self._kappa * delta
        energy = 0.5 * slope * delta
        force = -slope[state.walker, None] * grad
        strain = -state.walker_sum(q[:, :, None] * force[:, None, :])
        # Rollback re-evaluates the chunk start, exchange re-evaluates the
        # accepted geometry at the same step. Neither may duplicate a row.
        while self._pending and self._pending[-1][0] >= step:
            self._pending.pop()
        if step > self._written and step % self.stride == 0:
            self._pending.append((step, value, energy))
        self._step = step
        return energy, force, 0.5 * (strain + strain.transpose(1, 2))

    def _flush(self):
        import torch

        if not self._pending:
            return
        data = torch.stack([item for _, *pair in self._pending for item in pair]).view(
            len(self._pending), 2, -1).cpu().numpy()
        for i, path in enumerate(self._active):
            with path.open("a") as stream:
                for (step, *_), (value, energy) in zip(self._pending, data[:, :, i]):
                    stream.write(f" {step * self._dt:.6f} {value:.6f} {energy:.6f}\n")
        self._written = self._pending[-1][0]
        self._pending.clear()

    def outputs(self):
        self._flush()
        return {str(path): path.stat().st_size for path in self.paths}

    def restore(self, files, sizes, step, state, timestep_fs=None, alive=None):
        from .checkpoint import truncate_outputs

        truncate_outputs(sizes)
        self.setup(state, timestep_fs, restart=True, alive=alive)
        self._written = step

    def drop(self, walkers):
        keep = np.setdiff1d(np.arange(len(self._active)), walkers).tolist()
        # Earlier samples still belong to every walker. Omit the failed
        # step for dropped walkers and retain it for any exchange retry.
        last = self._pending.pop() if self._pending and self._pending[-1][0] == self._step else None
        self._flush()
        if last and keep:
            self._pending.append((last[0], last[1][keep], last[2][keep]))
        self._active = [self._active[i] for i in keep]
        self._at, self._kappa = self._at[keep], self._kappa[keep]
        self._counts = self._counts[keep]
        self._base = self._counts.cumsum(0) - self._counts


def _window_bias(windows, checkpoint_dir, exchange, model):
    from ..multi_gpu import MultiGPU
    from .checkpoint import latest, read_meta
    from .cv import DistanceCV

    # Keep the backend in existing checkpoint identities. Parallel dispatch
    # currently splits only the PLUMED window class across devices.
    path = latest(checkpoint_dir)
    legacy = path and (read_meta(path)["config"].get("bias") or {}).get("type") == "PlumedBias"
    if not legacy and not isinstance(model, MultiGPU):
        try:
            cv = windows._proton_transfer_cv()
        except ValueError:
            cv = None
        if cv is not None:
            return _NativeWindowBias(windows, cv, "pt umbrella.bias")

        # Match the entire template: any other units, flags, actions or
        # output format must retain PLUMED semantics.
        match = re.fullmatch(
            r"UNITS LENGTH=A ENERGY=eV TIME=fs\n"
            r"(?P<cv>\w+): DISTANCE ATOMS=([1-9]\d*),([1-9]\d*) NOPBC\n"
            r"(?P<b>\w+): RESTRAINT ARG=(?P=cv) AT={AT} KAPPA={KAPPA}\n"
            r"PRINT ARG=(?P=cv),(?P=b)\.bias STRIDE={STRIDE} FILE={DIR}/COLVAR\n?",
            windows.template)
        if match and match["cv"] == windows.cv and match["b"] != windows.cv:
            cv = DistanceCV([(int(match[2]) - 1, int(match[3]) - 1)])
            return _NativeWindowBias(windows, cv, f"{windows.cv} {match['b']}.bias")
    return _PlumedWindowBias(windows) if exchange is not None else PlumedBias(windows.inputs)


class UmbrellaWindows:
    """Window inputs under ``run_dir`` (``window_000/plumed.dat`` and so on, plus ``windows.json``).

    Parameters
    ----------
    template : str
        PLUMED input with ``{AT}``, ``{KAPPA}``, ``{DIR}`` (and optionally ``{STRIDE}``) placeholders.
    centres : sequence of float
        Restraint centre of every window (CV units).
    kappa : float or sequence of float
        Force constant(s), eV per CV unit squared.
    run_dir : str or os.PathLike
        Directory of the windows (made absolute).
    cv : str
        Name of the restrained CV column in the COLVAR files.
    stride : int
        PRINT stride (steps).
    """

    def __init__(self, template: str, centres, kappa, run_dir, cv: str = "pt", stride: int = 10):
        self.template = template
        self.centres = np.asarray(centres, dtype=np.float64)
        self.kappa = np.broadcast_to(np.asarray(kappa, dtype=np.float64), self.centres.shape).copy()
        if self.centres.ndim != 1 or len(self.centres) == 0:
            raise ValueError("centres must be a non-empty sequence")
        if not np.isfinite(self.centres).all():
            raise ValueError("centres must be finite")
        if not (np.isfinite(self.kappa).all() and (self.kappa > 0).all()):
            raise ValueError("kappa must be positive and finite")
        from .._validation import count

        self.run_dir = Path(run_dir).absolute()
        self.cv = cv
        self.stride = count("stride", stride)
        for key in ("{AT}", "{KAPPA}", "{DIR}"):
            if key not in template:
                raise ValueError(f"the template has no {key} placeholder")

    @classmethod
    def proton_transfer(cls, donor: int, hydrogen: int, acceptor: int, centres, kappa, run_dir, stride: int = 10):
        """Windows on ``d(donor-H) - d(acceptor-H)`` (0-based atom indices) of an isolated molecule."""
        t = _proton_template(donor + 1, hydrogen + 1, acceptor + 1)
        return cls(t, centres, kappa, run_dir, cv="pt", stride=stride)

    def _proton_transfer_cv(self):
        from .cv import DistanceCV

        match = re.search(r"^dh: DISTANCE ATOMS=([1-9]\d*),([1-9]\d*) NOPBC\nah: DISTANCE ATOMS=([1-9]\d*),",
                          self.template, re.MULTILINE)
        if not match or self.cv != "pt" or self.template != _proton_template(*match.groups()):
            raise ValueError("expected the generated UmbrellaWindows.proton_transfer restraint")
        d, h, a = (int(i) - 1 for i in match.groups())
        return DistanceCV([(d, h), (a, h)], [1, -1])

    def __len__(self):
        return len(self.centres)

    def directory(self, k: int) -> Path:
        return self.run_dir / f"window_{k:03d}"

    @property
    def inputs(self):
        return [self.directory(k) / "plumed.dat" for k in range(len(self))]

    def colvar(self, k: int) -> Path:
        return self.directory(k) / "COLVAR"

    def write(self):
        """Write (or check, if present) every window's input and ``windows.json``; returns the input paths."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        meta = {"centres": self.centres.tolist(), "kappa": self.kappa.tolist(), "cv": self.cv, "stride": self.stride,
                "template_sha256": hashlib.sha256(self.template.encode()).hexdigest(), "template": self.template}
        mfile = self.run_dir / _WINDOWS_FILE
        old = json.loads(mfile.read_text()) if mfile.exists() else None
        if old is not None and {k: v for k, v in old.items() if k != "run"} != meta:
            raise ValueError(f"{self.run_dir} holds other windows ({mfile}); use a new run_dir")
        if old is not None and "run" in old:
            meta["run"] = old["run"]
        for k in range(len(self)):
            d = self.directory(k)
            d.mkdir(exist_ok=True)
            text = (self.template.replace("{AT}", repr(float(self.centres[k])))
                    .replace("{KAPPA}", repr(float(self.kappa[k]))).replace("{DIR}", str(d))
                    .replace("{STRIDE}", str(self.stride)))
            info = validate_input(text)
            if str(self.colvar(k)) not in info["prints"]:
                raise ValueError("the template must PRINT the CV to {DIR}/COLVAR")
            args = [a for name, _, keys, _, _ in parse_input(text)
                    if name == "PRINT" and keys.get("FILE") == str(self.colvar(k)) for a in keys["ARG"].split(",")]
            if self.cv not in args:
                raise ValueError(f"cv={self.cv!r} is not among the ARG of the template's PRINT to {{DIR}}/COLVAR "
                                 f"({', '.join(args)})")
            p = d / "plumed.dat"
            if p.exists() and p.read_text() != text:
                raise ValueError(f"{p} differs from the template's window; use a new run_dir")
            p.write_text(text)
        mfile.write_text(json.dumps(meta, indent=1))
        return self.inputs

    @classmethod
    def load(cls, run_dir):
        """The windows described by ``run_dir/windows.json``, template included, so that :func:`umbrella` can
        resume them and :func:`umbrella_pmf` analyse them from the run directory alone."""
        run_dir = Path(run_dir).absolute()
        meta = json.loads((run_dir / _WINDOWS_FILE).read_text())
        obj = cls.__new__(cls)
        obj.template, obj.run_dir = meta.get("template"), run_dir
        obj.centres = np.asarray(meta["centres"], dtype=np.float64)
        obj.kappa = np.asarray(meta["kappa"], dtype=np.float64)
        obj.cv, obj.stride = meta["cv"], meta["stride"]
        return obj

    @property
    def run(self):
        """What :func:`umbrella` recorded about the run (temperature, beads, timestep, checkpoint directory), or
        ``None`` before the first run."""
        mfile = self.run_dir / _WINDOWS_FILE
        return json.loads(mfile.read_text()).get("run") if mfile.exists() else None

    def _record_run(self, record):
        """Record the run in ``windows.json``; ``ValueError`` if an earlier call recorded other values."""
        mfile = self.run_dir / _WINDOWS_FILE
        meta = json.loads(mfile.read_text())
        old = meta.get("run")
        if old is not None:
            bad = [k for k in record if old.get(k) != record[k]]
            if bad:
                raise ValueError(f"{self.run_dir} was run with " + ", ".join(f"{k}={old.get(k)!r}" for k in bad)
                                 + "; resume with the same values or use a new run_dir")
            return
        meta["run"] = record
        mfile.write_text(json.dumps(meta, indent=1))


def umbrella(structures, model, windows: UmbrellaWindows, beads: int, temperature: float = 300.0, steps: int = 10000,
             checkpoint_interval: int = 1000, checkpoint_dir=None, *, isotope_masses=None, isotope_cv=None, **kwargs):
    """Run every window as a walker of one batched path-integral run.

    ``structures``: one ``ase.Atoms`` (used for every window) or one per window. The run checkpoints under
    ``checkpoint_dir`` (default ``<run_dir>/checkpoint``) and resumes from it when called again, also with
    ``UmbrellaWindows.load(run_dir)``; other keyword arguments go to :func:`turbomace.pimd.pimd`. The first call
    records the temperature, beads, timestep and checkpoint directory in ``windows.json``, and a later call with
    other values raises. Returns the per-window results.

    Generated proton-transfer and standard NOPBC distance windows run on the device and flush COLVAR at
    checkpoints. Other templates, MultiGPU runs and existing PLUMED checkpoints retain PLUMED.

    With ``isotope_masses`` (target masses as for ``isotope_fep``), retain full bead frames and save the
    scaled-coordinate mass perturbations and centroid flux metrics for ``umbrella_isotope_effect``.
    The frame interval defaults to the COLVAR stride. For a custom template pass the corresponding
    ``CartesianCV`` or ``DistanceCV`` as ``isotope_cv``; the generated proton-transfer CV is inferred."""
    import inspect

    from ase import Atoms

    from .driver import pimd
    from .umbrella_isotopes import _begin_update

    windows.write()
    W = len(windows)
    if isinstance(structures, Atoms):
        structures = [structures] * W
    if len(structures) != W:
        raise ValueError(f"{len(structures)} structures for {W} windows")
    if np.ndim(temperature) != 0:
        raise ValueError("umbrella windows share one physical temperature")
    isotope = None
    if isotope_masses is not None:
        from .umbrella_isotopes import _prepare_isotopes

        isotope = _prepare_isotopes(windows, structures, model, beads, isotope_masses, isotope_cv, kwargs)
    elif isotope_cv is not None:
        raise ValueError("isotope_cv requires isotope_masses")
    ck = windows.run_dir / "checkpoint" if checkpoint_dir is None else checkpoint_dir
    timestep = kwargs.get("timestep", inspect.signature(pimd).parameters["timestep"].default)
    bias = _window_bias(windows, ck, kwargs.get("exchange"), model)
    windows._record_run({"temperature": float(temperature), "beads": int(beads), "timestep": float(timestep),
                         "checkpoint_dir": str(Path(ck).absolute())})
    _begin_update(windows, steps, isotope)
    out = pimd(list(structures), model, beads=beads, temperature=temperature, steps=steps,
               bias=bias, checkpoint_dir=ck, checkpoint_interval=checkpoint_interval, **kwargs)
    if steps == 0 and isinstance(bias, _NativeWindowBias):
        bias.outputs()  # step zero alone does not trigger a driver checkpoint
    if isotope_masses is not None:
        from .umbrella_isotopes import _save_isotopes

        results = out[0] if kwargs.get("return_stats") else out
        _save_isotopes(windows, results, *isotope, temperature=float(temperature), timestep=float(timestep))
    return out


def umbrella_pmf(windows, temperature=None, method: str = "mbar", bins=50, discard: float = 0.0,
                 n_bootstrap: int = 100, seed: int = 0, decorrelate: bool = True, bias=None):
    """Centroid PMF along the windows' CV (:class:`~turbomace.pimd.analysis.PMF`, eV).

    ``windows``: an :class:`UmbrellaWindows` or its ``run_dir``; ``temperature`` (K): by default the one
    :func:`umbrella` recorded, and a different value raises; ``discard``: equilibration time to drop from each
    window (in the COLVAR's time unit, fs with ``UNITS TIME=fs``); the other arguments go to
    :func:`~turbomace.pimd.analysis.free_energy_profile`.

    ``bias``: every window's bias as a function of the CV, ``bias(x) -> [windows, len(x)]`` in eV. By default the
    windows' harmonic restraints (:func:`~turbomace.pimd.analysis.harmonic_bias` of their centres and stiffness),
    which requires the template to apply exactly that and nothing else (module docstring); a template that biases
    otherwise raises unless its bias is passed here."""
    if not isinstance(windows, UmbrellaWindows):
        windows = UmbrellaWindows.load(windows)
    if bias is None:
        require_harmonic_windows(windows, "umbrella_pmf without an explicit bias")
        bias = harmonic_bias(windows.centres, windows.kappa)
    elif not callable(bias):
        raise TypeError(f"bias must be a function of the CV values, got {bias!r}")
    run = windows.run
    if temperature is None:
        if run is None:
            raise ValueError(f"{windows.run_dir} records no run; pass the temperature")
        temperature = run["temperature"]
    elif run is not None and abs(float(temperature) - run["temperature"]) > 1e-9:
        raise ValueError(f"temperature {temperature} K differs from the run's {run['temperature']} K")
    x_k = []
    for k in range(len(windows)):
        col = read_colvar(windows.colvar(k))
        x_k.append(col[windows.cv][col["time"] >= discard])
    probe = np.asarray(bias(np.concatenate(x_k)))
    if probe.shape != (len(windows), sum(len(x) for x in x_k)) or not np.isfinite(probe).all():
        raise ValueError(f"bias(x) must give finite values of shape (windows, samples) = "
                         f"({len(windows)}, {sum(len(x) for x in x_k)}), got shape {probe.shape}")
    return free_energy_profile(x_k, bias, temperature, bins=bins,
                               method=method, n_bootstrap=n_bootstrap, seed=seed, decorrelate=decorrelate,
                               label=f"centroid PMF of {windows.cv}")
