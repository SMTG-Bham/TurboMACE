"""Umbrella sampling with independent path-integral windows (#61).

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
    run_dir : path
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
        t = PROTON_TRANSFER_TEMPLATE.replace("{DONOR}", str(donor + 1)).replace("{HYDROGEN}", str(hydrogen + 1)) \
            .replace("{ACCEPTOR}", str(acceptor + 1))
        return cls(t, centres, kappa, run_dir, cv="pt", stride=stride)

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
                "template_sha256": hashlib.sha256(self.template.encode()).hexdigest()}
        mfile = self.run_dir / _WINDOWS_FILE
        if mfile.exists() and json.loads(mfile.read_text()) != meta:
            raise ValueError(f"{self.run_dir} holds other windows ({mfile}); use a new run_dir")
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
        """The windows described by ``run_dir/windows.json`` (template not needed for analysis)."""
        run_dir = Path(run_dir).absolute()
        meta = json.loads((run_dir / _WINDOWS_FILE).read_text())
        obj = cls.__new__(cls)
        obj.template, obj.run_dir = None, run_dir
        obj.centres = np.asarray(meta["centres"])
        obj.kappa = np.asarray(meta["kappa"])
        obj.cv, obj.stride = meta["cv"], meta["stride"]
        return obj


def umbrella(structures, model, windows: UmbrellaWindows, beads: int, temperature: float = 300.0, steps: int = 10000,
             checkpoint_interval: int = 1000, checkpoint_dir=None, **kwargs):
    """Run every window as a walker of one batched path-integral run.

    ``structures``: one ``ase.Atoms`` (used for every window) or one per window. The run checkpoints under
    ``checkpoint_dir`` (default ``<run_dir>/checkpoint``) and resumes from it when called again; other keyword
    arguments go to :func:`turbomace.pimd.pimd`. Returns the per-window results."""
    from ase import Atoms

    from .driver import pimd

    windows.write()
    W = len(windows)
    if isinstance(structures, Atoms):
        structures = [structures] * W
    if len(structures) != W:
        raise ValueError(f"{len(structures)} structures for {W} windows")
    if np.ndim(temperature) != 0:
        raise ValueError("umbrella windows share one physical temperature")
    ck = windows.run_dir / "checkpoint" if checkpoint_dir is None else checkpoint_dir
    return pimd(list(structures), model, beads=beads, temperature=temperature, steps=steps,
                bias=PlumedBias(windows.inputs), checkpoint_dir=ck, checkpoint_interval=checkpoint_interval, **kwargs)


def umbrella_pmf(windows, temperature: float, method: str = "mbar", bins=50, discard: float = 0.0,
                 n_bootstrap: int = 100, seed: int = 0):
    """Centroid PMF along the windows' CV (:class:`~turbomace.pimd.analysis.PMF`, eV).

    ``windows``: an :class:`UmbrellaWindows` or its ``run_dir``; ``discard``: equilibration time to drop from each
    window (in the COLVAR's time unit, fs with ``UNITS TIME=fs``)."""
    if not isinstance(windows, UmbrellaWindows):
        windows = UmbrellaWindows.load(windows)
    x_k = []
    for k in range(len(windows)):
        col = read_colvar(windows.colvar(k))
        x_k.append(col[windows.cv][col["time"] >= discard])
    return free_energy_profile(x_k, harmonic_bias(windows.centres, windows.kappa), temperature, bins=bins,
                               method=method, n_bootstrap=n_bootstrap, seed=seed,
                               label=f"centroid PMF of {windows.cv}")
