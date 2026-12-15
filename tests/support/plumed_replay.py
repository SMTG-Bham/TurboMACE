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


def read_hills(path):
    """Rows of a HILLS file (``#!`` header and comment lines skipped) as a float array."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]
    return np.array([[float(x) for x in r] for r in rows]).reshape(len(rows), -1)


def _metad_and_print(text):
    actions = parse_input(text)
    units = [line for line in text.splitlines() if line.split("#", 1)[0].strip().upper().startswith("UNITS")]
    metads = [(label, keys) for name, label, keys, _, _ in actions if name == "METAD"]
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
    MD timestep. Returns ``{label: {"run": hills, "replay": hills, "bias_run": ..., "bias_replay": ...,
    "time": ...}}`` with the HILLS rows of the run and of the replay and the bias at every COLVAR row."""
    exe = plumed_binary()
    if exe is None:
        raise FileNotFoundError("no plumed executable (PLUMED_KERNEL's bin/plumed or PATH)")
    text = Path(input_path).read_text()
    units, metads, pr = _metad_and_print(text)
    stride = int(pr.get("STRIDE", 1))
    for label, keys in metads:
        if int(keys["PACE"]) % stride:
            raise ValueError(f"{label}: PACE={keys['PACE']} is not a multiple of the COLVAR STRIDE={stride}")
    col = read_colvar(pr["FILE"])
    t = col["time"]
    if len(t) > 1 and not np.allclose(np.diff(t), stride * timestep_fs, rtol=1e-9, atol=0):
        raise ValueError(f"{pr['FILE']}: rows are not every {stride} steps of {timestep_fs} fs after dropping the "
                         "restart bootstrap records")
    if len(t) and abs(t[0]) > 1e-9 * max(1.0, timestep_fs):
        raise ValueError(f"{pr['FILE']} does not start at time 0 (the replay starts from an empty bias)")
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    args = sorted({a for _, keys in metads for a in keys["ARG"].split(",")})
    with open(work / "CV", "w") as f:
        f.write("#! FIELDS time " + " ".join(args) + "\n")
        for i in range(len(t)):
            f.write(" ".join(repr(float(col[k][i])) for k in ["time"] + args) + "\n")
    lines = units + [f"{a}: READ FILE={work}/CV VALUES={a} IGNORE_TIME IGNORE_FORCES" for a in args]
    for label, keys in metads:
        opts = " ".join(f"{k}={v}" for k, v in keys.items() if k not in ("FILE", "FMT", "LABEL"))
        lines.append(f"{label}: METAD {opts} FILE={work}/HILLS.{label} FMT={FULL}")
    lines.append(f"PRINT ARG={','.join(f'{label}.bias' for label, _ in metads)} FILE={work}/COLVAR FMT={FULL}")
    (work / "plumed.dat").write_text("\n".join(lines) + "\n")
    env = dict(os.environ)
    if plumed_kernel():
        env["PLUMED_KERNEL"] = plumed_kernel()
    cmd = [exe, "driver", "--noatoms", "--plumed", str(work / "plumed.dat"), "--timestep", repr(timestep_fs / 1000),
           "--trajectory-stride", str(stride), "--kt", repr(float(kt_ev) * PLUMED_EV_KJMOL)]
    out = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"plumed driver failed ({out.returncode}):\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    rep = read_colvar(work / "COLVAR")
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
        np.testing.assert_array_equal(a[:, 0], b[:, 0], err_msg=f"{label}: hill times")
        np.testing.assert_allclose(a[:, 1:], b[:, 1:], rtol=rtol, atol=0, err_msg=f"{label}: hills")
        assert len(r["bias_run"]) == len(r["bias_replay"]), f"{label}: COLVAR rows"
        scale = max(1e-300, float(np.abs(r["bias_replay"]).max(initial=0.0)))
        np.testing.assert_allclose(r["bias_run"], r["bias_replay"], rtol=0, atol=rtol * scale,
                                   err_msg=f"{label}: bias at every COLVAR row")
