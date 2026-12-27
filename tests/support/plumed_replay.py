"""Replay a run's PLUMED metadynamics through ``plumed driver --noatoms`` (#735).

A well-tempered METAD bias is a function of the CVs it was fed. A run's COLVAR records them, so PLUMED's own driver,
given only those numbers, rebuilds the bias from step 0 without atoms, a trajectory or the run's checkpoints.
:func:`replay_metad` does that for one PLUMED input of a finished run, and :func:`assert_replays` compares every hill
(times exactly; centres, widths and heights to a relative tolerance) and the bias at every COLVAR row. Restart
bootstrap records are dropped first (``read_colvar``), so a hill repeated, lost or taken from another walker when a
run resumed shows up as a different hill list or bias, without a reference run.

The run must PRINT every METAD's ARG and its ``.bias`` to one COLVAR at full precision (for example
``FMT=%24.17g``), with a STRIDE that divides PACE, and write HILLS at full precision (METAD's ``FMT``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from turbomace.pimd.analysis import read_colvar
from turbomace.pimd.plumed import PLUMED_EV_KJMOL, parse_input, plumed_kernel

FULL = "%24.17g"


def plumed_binary():
    """The ``plumed`` executable next to ``PLUMED_KERNEL`` (``<prefix>/lib/libplumedKernel.so`` ->
    ``<prefix>/bin/plumed``), else the one on ``PATH``; ``None`` if there is neither."""
    kernel = plumed_kernel()
    if kernel:
        exe = Path(kernel).resolve().parent.parent / "bin" / "plumed"
        if exe.exists():
            return str(exe)
    return shutil.which("plumed")


def driver_env():
    """The environment for ``plumed driver``: ``PLUMED_KERNEL`` set, and the kernel's directory on the library path
    (the executable from ``install_plumed.sh`` links ``libplumedKernel.so`` without a run path)."""
    env = dict(os.environ)
    kernel = plumed_kernel()
    if kernel:
        env["PLUMED_KERNEL"] = kernel
        lib = str(Path(kernel).resolve().parent)
        env["LD_LIBRARY_PATH"] = lib + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def replay_workspace(parent):
    """Keep generated inputs and driver outputs apart from the run, even if parent is the run directory."""
    root = Path(parent).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix="replay-", dir=root))


def read_hills(path):
    """Rows of a HILLS file (``#!`` header and comment lines skipped) as a float array."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]
    if not rows:
        return np.empty((0, 0))
    data = np.array([[float(x) for x in r] for r in rows])
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: non-finite deposition")
    return data


def read_trace(path):
    """Require a usable clock and finite data on both sides of the replay comparison."""
    part = read_colvar(path)
    if not len(part) or "time" not in part.dtype.names:
        raise ValueError(f"{path}: need COLVAR rows with a time field")
    if not all(np.isfinite(part[k]).all() for k in part.dtype.names):
        raise ValueError(f"{path}: non-finite COLVAR value")
    if np.any(np.diff(part["time"]) <= 0):
        raise ValueError(f"{path}: COLVAR times must increase strictly")
    return part


def _metad_and_print(text):
    actions = parse_input(text)
    units = [line for line in text.splitlines() if line.split("#", 1)[0].strip().upper().startswith("UNITS")]
    metads = [(label, keys) for name, label, keys, _, _ in actions if name == "METAD"]
    for name, label, keys, flags, _ in actions:
        if name == "METAD" and any(key.startswith("WALKERS_") for key in keys.keys() | flags):
            raise ValueError(f"{label}: a shared walker history cannot be replayed from one COLVAR")
    if not metads:
        raise ValueError("the input has no METAD action to replay")
    need = {a for _, keys in metads for a in keys["ARG"].split(",")} | {f"{label}.bias" for label, _ in metads}
    prints = [keys for name, _, keys, _, _ in actions if name == "PRINT" and need <= set(keys["ARG"].split(","))]
    if not prints:
        raise ValueError(f"no PRINT writes all of {sorted(need)} to one file")
    return units, metads, prints[0]


def replay_metad(input_path, kt_ev: float, timestep_fs: float, workdir):
    """Rebuild every METAD of the run input ``input_path`` from its COLVAR with ``plumed driver --noatoms``.

    ``kt_ev``: the kT (eV) the run gave PLUMED (``state.kt()``, the physical temperature's); ``timestep_fs``: the
    MD timestep. Driver files stay in a fresh subdirectory of ``workdir`` for inspection.
    Returns ``{label: {"run": hills, "replay": hills, "bias_run": ..., "bias_replay": ...,
    "time": ...}}`` with the HILLS rows of the run and of the replay and the bias at every COLVAR row."""
    if not np.isfinite(kt_ev) or kt_ev <= 0:
        raise ValueError("kt_ev must be positive and finite")
    if not np.isfinite(timestep_fs) or timestep_fs <= 0:
        raise ValueError("timestep_fs must be positive and finite")
    text = Path(input_path).read_text()
    units, metads, pr = _metad_and_print(text)
    stride = int(pr.get("STRIDE", 1))
    if stride <= 0:
        raise ValueError("COLVAR STRIDE must be positive")
    for label, keys in metads:
        if int(keys["PACE"]) <= 0:
            raise ValueError(f"{label}: PACE must be positive")
        if int(keys["PACE"]) % stride:
            raise ValueError(f"{label}: PACE={keys['PACE']} is not a multiple of the COLVAR STRIDE={stride}")
    col = read_trace(pr["FILE"])
    t = col["time"]
    if len(t) > 1 and not np.allclose(np.diff(t), stride * timestep_fs, rtol=1e-9, atol=0):
        raise ValueError(f"{pr['FILE']}: rows are not every {stride} steps of {timestep_fs} fs after dropping the "
                         "restart bootstrap records")
    if t[0] != 0:
        raise ValueError(f"{pr['FILE']} does not start at time 0 (the replay starts from an empty bias)")
    exe = plumed_binary()
    if exe is None:
        raise FileNotFoundError("no plumed executable (PLUMED_KERNEL's bin/plumed or PATH)")
    work = replay_workspace(workdir)
    args = sorted({a for _, keys in metads for a in keys["ARG"].split(",")})
    with open(work / "CV", "w") as f:
        f.write("#! FIELDS time " + " ".join(args) + "\n")
        for i in range(len(t)):
            f.write(" ".join(repr(float(col[k][i])) for k in ["time"] + args) + "\n")
    lines = units + [f"{a}: READ FILE=CV VALUES={a} IGNORE_TIME IGNORE_FORCES" for a in args]
    # A passthrough input can also request snapshots of the bias grid.
    # The replay needs its binning parameters, but must leave those snapshots alone.
    outputs = {"FILE", "FMT", "LABEL", "GRID_WFILE", "GRID_WSTRIDE"}
    for label, keys in metads:
        opts = " ".join(f"{k}={v}" for k, v in keys.items() if k not in outputs)
        lines.append(f"{label}: METAD {opts} FILE=HILLS.{label} FMT={FULL}")
    lines.append(f"PRINT ARG={','.join(f'{label}.bias' for label, _ in metads)} FILE=COLVAR FMT={FULL}")
    (work / "plumed.dat").write_text("\n".join(lines) + "\n")
    env = driver_env()
    cmd = [exe, "driver", "--noatoms", "--plumed", "plumed.dat", "--timestep", repr(float(timestep_fs) / 1000),
           "--trajectory-stride", str(stride), "--kt", repr(float(kt_ev) * PLUMED_EV_KJMOL)]
    out = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=300)
    if out.returncode:
        raise RuntimeError(f"plumed driver failed ({out.returncode}):\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    rep = read_trace(work / "COLVAR")
    result = {}
    for label, keys in metads:
        result[label] = {"run": read_hills(keys["FILE"]), "replay": read_hills(work / f"HILLS.{label}"),
                         "bias_run": col[f"{label}.bias"], "bias_replay": rep[f"{label}.bias"], "time": t}
    return result


def assert_replays(input_path, kt_ev, timestep_fs, workdir, rtol=1e-10):
    """``AssertionError`` unless every hill and the bias at every COLVAR row of the run agree with the replay:
    the hill count and times exactly, centres, widths and heights to ``rtol``, and the bias to ``rtol`` of its
    largest value."""
    for label, r in replay_metad(input_path, kt_ev, timestep_fs, workdir).items():
        a, b = r["run"], r["replay"]
        assert a.shape == b.shape, f"{label}: the run has {len(a)} hills and the replay {len(b)}"
        if len(a):
            np.testing.assert_array_equal(a[:, 0], b[:, 0], err_msg=f"{label}: hill times")
        np.testing.assert_allclose(a[:, 1:], b[:, 1:], rtol=rtol, atol=0, err_msg=f"{label}: hills")
        assert len(r["bias_run"]) == len(r["bias_replay"]), f"{label}: COLVAR rows"
        scale = max(1e-300, float(np.abs(r["bias_replay"]).max(initial=0.0)))
        np.testing.assert_allclose(r["bias_run"], r["bias_replay"], rtol=0, atol=rtol * scale,
                                   err_msg=f"{label}: bias at every COLVAR row")


def drive_frames(input_path, frames, cell, masses, charges, workdir, timestep_fs=0.5):
    """Run ``plumed driver`` with atoms on fixed frames of one system, as direct PLUMED's answer for them (#854).

    ``frames`` ``[n, A, 3]`` in A, ``cell`` the 3x3 lattice vectors (rows, A; fixed), ``masses`` in amu and
    ``charges`` in e (or None). The input's own outputs go where it says, so give the driver its own copy of an input
    that writes files. Returns the bias forces ``[n, A, 3]`` (eV/A) and PLUMED's virials ``[n, 3, 3]`` (eV), which
    is the convention of the bias's strain derivative."""
    exe = plumed_binary()
    if exe is None:
        raise FileNotFoundError("no plumed executable (PLUMED_KERNEL's bin/plumed or PATH)")
    frames = np.asarray(frames, dtype=np.float64)
    n, natoms = frames.shape[:2]
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "frames.xyz", "w") as f:
        for x in frames:
            f.write(f"{natoms}\n\n" + "".join("X " + " ".join(repr(float(v)) for v in r) + "\n" for r in x))
    q = np.zeros(natoms) if charges is None else np.asarray(charges, dtype=np.float64)
    (work / "mc.dat").write_text("#! FIELDS index mass charge\n" + "".join(
        f"{i} {float(m)!r} {float(c)!r}\n" for i, (m, c) in enumerate(zip(masses, q))))
    env = driver_env()
    cmd = [exe, "driver", "--plumed", str(input_path), "--ixyz", str(work / "frames.xyz"), "--length-units", "A",
           "--box", ",".join(repr(float(v)) for v in np.asarray(cell, dtype=np.float64).ravel()),
           "--mc", str(work / "mc.dat"), "--timestep", repr(timestep_fs / 1000), "--dump-forces",
           str(work / "forces"), "--dump-forces-fmt", FULL, "--dump-full-virial"]
    out = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"plumed driver failed ({out.returncode}):\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    lines = (work / "forces").read_text().splitlines()
    block = natoms + 2
    if len(lines) != n * block:
        raise RuntimeError(f"plumed driver wrote {len(lines)} force lines for {n} frames of {natoms} atoms")
    forces = np.array([[[float(v) for v in lines[k * block + 2 + i].split()[1:]] for i in range(natoms)]
                       for k in range(n)])
    virials = np.array([[float(v) for v in lines[k * block + 1].split()] for k in range(n)]).reshape(n, 3, 3)
    return forces / PLUMED_EV_KJMOL, virials / PLUMED_EV_KJMOL
