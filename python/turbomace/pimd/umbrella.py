"""Umbrella sampling with independent path-integral windows.

:class:`UmbrellaWindows` writes one PLUMED input per window from a template, each with absolute paths into its own
directory; :func:`umbrella` runs every window as a walker of one batched :func:`turbomace.pimd.pimd` call (one GPU,
one force call per step for all windows and beads) with checkpoints, so an interrupted run resumes; and
:func:`umbrella_pmf` reads the windows' COLVAR files (dropping restart bootstrap records) and reconstructs the
centroid PMF with MBAR or WHAM, its bootstrap uncertainty and the windows' overlap.

Template placeholders: ``{AT}`` (the window's centre), ``{KAPPA}`` (force constant), ``{DIR}`` (the window's absolute
directory) and ``{STRIDE}``. The restraint must be ``RESTRAINT ARG=<cv> AT={AT} KAPPA={KAPPA}`` on the CV that
``PRINT`` writes to ``{DIR}/COLVAR``, with ``UNITS LENGTH=A ENERGY=eV`` so that ``KAPPA`` is in eV per CV unit
squared. All windows share one physical temperature.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .analysis import free_energy_profile, harmonic_bias, read_colvar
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


def _proton_template(donor, hydrogen, acceptor):
    return (PROTON_TRANSFER_TEMPLATE.replace("{DONOR}", str(donor)).replace("{HYDROGEN}", str(hydrogen))
            .replace("{ACCEPTOR}", str(acceptor)))


class _PlumedWindowBias(PlumedBias):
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

    def discard_evaluation(self, step):
        """Replace this step's calcNoUpdate with one at the accepted coordinates before its single update."""
        if self.pending != step:
            raise RuntimeError(f"expected a provisional PLUMED evaluation at step {step}, found {self.pending}")
        self.pending = None

    def drop(self, walkers):
        keep = np.setdiff1d(np.arange(len(self._at)), walkers).tolist()
        self._at, self._kappa = self._at[keep], self._kappa[keep]
        super().drop(walkers)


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

    def _check_harmonic(self, *, isotope=False):
        """Require a common, nonperiodic CV and the harmonic family used by MBAR and WHAM."""
        if not self.template:
            raise ValueError("cannot verify the harmonic bias without the window template")
        # Compare the actual CV definitions after substitution. Braces are
        # otherwise stripped by the input parser, including in COMBINE values.
        def definitions(token):
            text = self.template
            for name in ("{AT}", "{KAPPA}", "{DIR}"):
                text = text.replace(name, token)
            return [a for a in parse_input(text) if a[0] in ("DISTANCE", "COMBINE")]

        if definitions("1") != definitions("2"):
            raise ValueError("the umbrella CV definition must be the same in every window")
        actions = parse_input(self.template)
        restraints = [keys for name, _, keys, _, _ in actions if name == "RESTRAINT"]
        if (len(restraints) != 1 or restraints[0].get("ARG") != self.cv
                or restraints[0].get("AT") != "AT" or restraints[0].get("KAPPA") != "KAPPA"
                or float(restraints[0].get("SLOPE", 0)) != 0):
            raise ValueError(f"expected exactly one harmonic restraint on the printed cv={self.cv!r} "
                             "with AT={AT} KAPPA={KAPPA} and zero slope")
        units = [keys for name, _, keys, _, _ in actions if name == "UNITS"]
        if len(units) != 1 or units[0].get("LENGTH", "").lower() != "a" or units[0].get("ENERGY", "").lower() != "ev":
            raise ValueError("umbrella PMFs require PLUMED units LENGTH=A ENERGY=eV")
        if isotope and units[0].get("TIME", "").lower() != "fs":
            raise ValueError("isotope MBAR requires PLUMED units LENGTH=A ENERGY=eV TIME=fs")
        if any(name == "DISTANCE" and "NOPBC" not in flags for name, _, _, flags, _ in actions):
            raise ValueError("the umbrella distance convention requires DISTANCE ... NOPBC")
        if sum(label == self.cv and name in ("DISTANCE", "COMBINE") for name, label, *_ in actions) != 1:
            raise ValueError(f"expected one definition of cv={self.cv!r} in the umbrella template")

    def _render(self, k):
        text = (self.template.replace("{AT}", repr(float(self.centres[k])))
                .replace("{KAPPA}", repr(float(self.kappa[k]))).replace("{DIR}", str(self.directory(k)))
                .replace("{STRIDE}", str(self.stride)))
        validate_input(text)
        actions = parse_input(text)
        output = [keys for name, _, keys, _, _ in actions if name == "PRINT" and keys["FILE"] == str(self.colvar(k))]
        if len(output) != 1 or self.cv not in output[0]["ARG"].split(","):
            raise ValueError(f"the template must PRINT cv={self.cv!r} to {{DIR}}/COLVAR exactly once")
        actual = next(keys for name, _, keys, _, _ in actions if name == "RESTRAINT")
        if float(actual["AT"]) != self.centres[k] or float(actual["KAPPA"]) != self.kappa[k]:
            raise ValueError("the rendered restraint differs from the declared centre or stiffness")
        return text

    def _verify_inputs(self):
        self._check_harmonic()
        for k, path in enumerate(self.inputs):
            if not path.is_file() or path.read_text() != self._render(k):
                raise ValueError(f"cannot verify the harmonic bias in {path} against the saved windows")

    def write(self):
        """Write (or check, if present) every window's input and ``windows.json``; returns the input paths."""
        self._check_harmonic()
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
            text = self._render(k)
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
        template = meta.get("template")
        if not template or hashlib.sha256(template.encode()).hexdigest() != meta.get("template_sha256"):
            raise ValueError("missing or altered umbrella template in windows.json")
        return cls(template, meta["centres"], meta["kappa"], run_dir, meta["cv"], meta["stride"])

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
    bias = _PlumedWindowBias(windows) if kwargs.get("exchange") is not None else PlumedBias(windows.inputs)
    windows._record_run({"temperature": float(temperature), "beads": int(beads), "timestep": float(timestep),
                         "checkpoint_dir": str(Path(ck).absolute())})
    _begin_update(windows, steps, isotope)
    out = pimd(list(structures), model, beads=beads, temperature=temperature, steps=steps,
               bias=bias, checkpoint_dir=ck, checkpoint_interval=checkpoint_interval, **kwargs)
    if isotope_masses is not None:
        from .umbrella_isotopes import _save_isotopes

        results = out[0] if kwargs.get("return_stats") else out
        _save_isotopes(windows, results, *isotope, temperature=float(temperature), timestep=float(timestep))
    return out


def umbrella_pmf(windows, temperature=None, method: str = "mbar", bins=50, discard: float = 0.0,
                 n_bootstrap: int = 100, seed: int = 0, decorrelate: bool = True):
    """Centroid PMF along the windows' CV (:class:`~turbomace.pimd.analysis.PMF`, eV).

    ``windows``: an :class:`UmbrellaWindows` or its ``run_dir``; ``temperature`` (K): by default the one
    :func:`umbrella` recorded, and a different value raises; ``discard``: equilibration time to drop from each
    window (in the COLVAR's time unit, fs with ``UNITS TIME=fs``); the other arguments go to
    :func:`~turbomace.pimd.analysis.free_energy_profile`."""
    if not isinstance(windows, UmbrellaWindows):
        windows = UmbrellaWindows.load(windows)
    run = windows.run
    if temperature is None:
        if run is None:
            raise ValueError(f"{windows.run_dir} records no run; pass the temperature")
        temperature = run["temperature"]
    elif run is not None and abs(float(temperature) - run["temperature"]) > 1e-9:
        raise ValueError(f"temperature {temperature} K differs from the run's {run['temperature']} K")
    windows._verify_inputs()
    x_k = []
    for k in range(len(windows)):
        col = read_colvar(windows.colvar(k))
        x_k.append(col[windows.cv][col["time"] >= discard])
    return free_energy_profile(x_k, harmonic_bias(windows.centres, windows.kappa), temperature, bins=bins,
                               method=method, n_bootstrap=n_bootstrap, seed=seed, decorrelate=decorrelate,
                               label=f"centroid PMF of {windows.cv}")
