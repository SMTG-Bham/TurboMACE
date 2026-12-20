"""Replay a finished native sampling run through ``plumed driver --noatoms`` (#735).

A native :class:`~turbomace.md.Metadynamics` or :class:`~turbomace.md.OPES` bias is a function of the CVs it was fed,
and its run writes them: the COLVAR (``colvar=``, every logged step) holds the CVs and the bias's own outputs, and the
HILLS or KERNELS file (``hills=`` / ``kernels=``) every deposition at full precision. :func:`replay_native` writes the
PLUMED action of the bias from its parameters, feeds PLUMED's own METAD or OPES the logged CVs alone (no atoms, no
trajectory, no checkpoint) and returns both histories and both traces; :func:`assert_native_replays` compares them.

So a deposition repeated when a chunk is undone, a kernel lost at a restart or a history restored from another run
shows up as a different deposition list or trace, without a reference run.

Conventions, as in ``tests/md/test_sampling_oracle.py``: energies are given to PLUMED as numbers in eV (kT through
``--kt``, heights and barriers in eV), so PLUMED's internal energy unit stands for the eV; the driver's time step is the
run's in fs, so deposition times match the native records. The run must log every step a deposition can happen on
(``log_interval`` dividing ``pace``), and a continued run's COLVAR files are given in order: rows that a later file
repeats (the restart step) must agree, and are kept once.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

from support.plumed_replay import FULL, driver_env, plumed_binary, read_hills
from turbomace.pimd.analysis import read_colvar


def plumed_action(bias) -> tuple[str, list[str]]:
    """The PLUMED action reproducing ``bias`` (label ``metad`` or ``opes``) and the bias fields it outputs."""
    from turbomace.md import OPES, Metadynamics
    from turbomace.md.hill_grid import GridMetadynamics

    args = ",".join(bias.names)
    if isinstance(bias, OPES):
        cvs, sigma, gamma, barrier, explore, compression, adaptive, minimum, fixed = bias.parameters
        method = "OPES_METAD_EXPLORE" if explore else "OPES_METAD"
        # the native bias keeps OPES_METAD_EXPLORE's widened kernels; PLUMED is given the input width
        width = np.asarray(sigma) / (math.sqrt(gamma) if explore else 1.0)
        opts = (f"ADAPTIVE_SIGMA_STRIDE={adaptive}" if adaptive
                else "SIGMA=" + ",".join(repr(float(s)) for s in width))
        line = (f"opes: {method} ARG={args} PACE={bias.pace} BIASFACTOR={gamma!r} BARRIER={barrier!r} {opts} "
                f"COMPRESSION_THRESHOLD={compression!r} SIGMA_MIN="
                + ",".join(repr(float(minimum)) for _ in bias.names) + (" FIXED_SIGMA" if fixed else ""))
        return line, ["opes." + k for k in ("bias", "rct", "zed", "neff", "nker")]
    if isinstance(bias, Metadynamics):
        if isinstance(bias, GridMetadynamics):
            raise ValueError("GridMetadynamics interpolates its bias: replay the direct sum it approximates with "
                             "test_grid_against_direct_plumed's tolerances instead")
        sigma = ",".join(repr(float(s)) for s in bias.sigma)
        line = (f"metad: METAD ARG={args} SIGMA={sigma} HEIGHT={float(bias.height)!r} PACE={bias.pace} "
                f"BIASFACTOR={float(bias.gamma)!r}")
        if bias.grid is not None:
            raise ValueError("a Metadynamics with a c(t) grid has fields PLUMED's METAD computes differently")
        return line, ["metad.bias"]
    raise TypeError(f"no PLUMED replay for {type(bias).__name__}")


def _rows(colvars):
    """The rows of a run's COLVAR files in order, each step once (a later file's repeat of a step must agree)."""
    out = None
    for path in colvars:
        part = read_colvar(path)
        if out is None:
            out = part
            continue
        if part.dtype.names != out.dtype.names:
            raise ValueError(f"{path}: other fields than the earlier COLVAR files")
        last = out["time"][-1]
        repeat = part[part["time"] <= last]
        for row in repeat:
            k = np.flatnonzero(out["time"] == row["time"])
            if len(k) != 1 or any(out[name][k[0]] != row[name] for name in out.dtype.names):
                raise ValueError(f"{path}: its row at time {row['time']} repeats a time of the earlier files with "
                                 "other values (give a continued run's COLVAR files in order)")
        out = np.concatenate([out, part[part["time"] > last]])
    return out


def replay_native(bias, colvars, history, timestep_fs, workdir):
    """Rebuild ``bias``'s run from its COLVAR files with ``plumed driver --noatoms``.

    ``colvars``: the run's COLVAR path, or its paths in order for a continued run. ``history``: the HILLS or KERNELS
    file the run wrote. Returns ``{"run": records, "replay": records, "fields": names, "trace_run": ...,
    "trace_replay": ..., "time": ...}``: both deposition lists and the bias fields at every logged step."""
    exe = plumed_binary()
    if exe is None:
        raise FileNotFoundError("no plumed executable (PLUMED_KERNEL's bin/plumed or PATH)")
    action, fields = plumed_action(bias)
    col = _rows([colvars] if isinstance(colvars, (str, Path)) else list(colvars))
    t = col["time"]
    steps = np.rint(t / timestep_fs).astype(np.int64)
    if len(t) and steps[0] != 0:
        raise ValueError("the COLVAR does not start at step 0 (the replay starts from an empty history)")
    stride = int(steps[1] - steps[0]) if len(t) > 1 else 1
    if len(t) > 1 and not np.array_equal(np.diff(steps), np.full(len(t) - 1, stride)):
        raise ValueError("the COLVAR rows are not evenly spaced in steps")
    if bias.pace % stride:
        raise ValueError(f"pace {bias.pace} is not a multiple of the logged stride {stride}")
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    header = ["#! FIELDS time " + " ".join(bias.names)]
    for name, cv in zip(bias.names, bias.cvs):
        if cv.periodic:
            header += [f"#! SET min_{name} -pi", f"#! SET max_{name} pi"]
    with open(work / "CV", "w") as f:
        f.write("\n".join(header) + "\n")
        for i in range(len(t)):
            f.write(" ".join(repr(float(col[k][i])) for k in ["time", *bias.names]) + "\n")
    out = "KERNELS" if fields[0].startswith("opes") else "HILLS"
    lines = [f"{name}: READ FILE={work}/CV VALUES={name} IGNORE_TIME IGNORE_FORCES" for name in bias.names]
    lines.append(f"{action} FILE={work}/{out} FMT={FULL}")
    lines.append(f"PRINT ARG={','.join(fields)} FILE={work}/COLVAR FMT={FULL}")
    (work / "plumed.dat").write_text("\n".join(lines) + "\n")
    env = driver_env()
    cmd = [exe, "driver", "--noatoms", "--plumed", str(work / "plumed.dat"), "--timestep", repr(float(timestep_fs)),
           "--trajectory-stride", str(stride), "--kt", repr(float(bias.kt))]
    run = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"plumed driver failed ({run.returncode}):\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}")
    rep = read_colvar(work / "COLVAR")
    return dict(run=read_hills(history), replay=read_hills(work / out), fields=fields, time=t,
                trace_run=np.column_stack([col[f] for f in fields]),
                trace_replay=np.column_stack([rep[f] for f in fields]))


def assert_native_replays(bias, colvars, history, timestep_fs, workdir, rtol=1e-10):
    """``AssertionError`` unless the run's depositions and its bias fields at every logged step agree with PLUMED's
    replay: deposition count and times exactly, the rest to ``rtol`` (``atol`` ``rtol`` times each column's largest
    magnitude); OPES's kernel count exactly."""
    r = replay_native(bias, colvars, history, timestep_fs, workdir)
    a, b = r["run"], r["replay"]
    assert a.shape == b.shape, f"the run deposited {len(a)} times and the replay {len(b)}"
    np.testing.assert_array_equal(a[:, 0], b[:, 0], err_msg="deposition times")
    for j in range(1, a.shape[1]):
        scale = max(1e-300, float(np.abs(b[:, j]).max(initial=0.0)))
        np.testing.assert_allclose(a[:, j], b[:, j], rtol=rtol, atol=rtol * scale, err_msg=f"depositions, column {j}")
    x, y = r["trace_run"], r["trace_replay"]
    assert x.shape == y.shape, f"the run logged {len(x)} rows and the replay {len(y)}"
    for j, name in enumerate(r["fields"]):
        if name == "opes.nker":
            np.testing.assert_array_equal(x[:, j], y[:, j], err_msg=name)
            continue
        scale = max(1e-300, float(np.abs(y[:, j]).max(initial=0.0)))
        np.testing.assert_allclose(x[:, j], y[:, j], rtol=rtol, atol=rtol * scale, err_msg=name)
    return r
