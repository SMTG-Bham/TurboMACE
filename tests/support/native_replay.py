"""Replay a finished native sampling run through ``plumed driver --noatoms`` (#735).

A native :class:`~turbomace.md.Metadynamics`, :class:`~turbomace.md.OPES` or :class:`~turbomace.md.OPESExpanded` bias
is a function of the CVs (for an expanded ensemble the potential energy and the volume) it was fed, and its run writes
them: the COLVAR (``colvar=``, every logged step) holds the CVs and the bias's own outputs, and the HILLS, KERNELS or
DELTAFS file (``hills=`` / ``kernels=`` / ``deltafs=``) every deposition at full precision. :func:`replay_native` writes
the PLUMED action of the bias from its parameters, feeds PLUMED's own METAD, OPES or OPES_EXPANDED the logged CVs alone
(no atoms, no trajectory, no checkpoint) and returns both histories and both traces; :func:`assert_native_replays`
compares them. Walkers that share a history are replayed together, one MPI rank each (``walkers=True``).

So a deposition repeated when a chunk is undone, a kernel lost at a restart or a history restored from another run
shows up as a different deposition list or trace, without a reference run.

Conventions, as in ``tests/md/test_sampling_oracle.py``: energies are given to PLUMED as numbers in eV (kT through
``--kt``, heights and barriers in eV), so PLUMED's internal energy unit stands for the eV; the driver's time step is the
run's in fs, so deposition times match the native records. The run must log every step a deposition can happen on
(``log_interval`` dividing ``pace``, every step for adaptive OPES), and a continued run's files are given in order.
A repeat of the restart step must agree and is kept once.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
from ase.units import GPa, kB

from support.plumed_replay import FULL, driver_env, plumed_binary, read_hills, replay_workspace
from turbomace.pimd.analysis import read_colvar

PLUMED_KB = 0.0083144621  # kJ/mol/K, in PLUMED 2.10


def _expanded_action(bias) -> str:
    """The expansion and OPES_EXPANDED actions of an :class:`~turbomace.md.OPESExpanded`. A range without a step count
    stays one, so PLUMED estimates the number of points itself."""
    e = bias.expansion

    def axis(name, values, unit, automatic):
        values = [repr(float(v) * unit) for v in values]
        return f"{name}_MIN={values[0]} {name}_MAX={values[1]}" if automatic else f"{name}_SET_ALL=" + ",".join(values)

    # temperatures that give PLUMED, with its own k_B, the run's kT in eV
    ecv = ("ECV_MULTITHERMAL{} ARG=" + ",".join(bias.fields) + " "
           + axis("TEMP", e.temperatures, kB / PLUMED_KB, e.auto_t))
    if e.baric:
        ecv += f" PRESSURE={e.pressure * GPa!r} " + axis("PRESSURE", e.pressures, GPa, e.auto_p)
    return (f"ecv: {ecv.format('_MULTIBARIC' if e.baric else '')}\n"
            f"opes: OPES_EXPANDED ARG=ecv.* PACE={bias.pace} OBSERVATION_STEPS={bias.observations} PRINT_STRIDE=1")


def plumed_action(bias) -> tuple[str, dict[str, str]]:
    """The PLUMED input reproducing ``bias`` (label ``metad`` or ``opes``, on the last line) and the outputs to compare:
    PLUMED's name of each and its column in the run's COLVAR."""
    from turbomace.md import OPES, Metadynamics, OPESExpanded

    if isinstance(bias, OPESExpanded):
        return _expanded_action(bias), {"opes.bias": "bias"}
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
        return line, {k: k for k in ("opes.bias", "opes.rct", "opes.zed", "opes.neff", "opes.nker")}
    if isinstance(bias, Metadynamics):
        # For a native grid use the independent direct sum as the oracle.
        # c(t) depends on the choice of quadrature so only compare the bias.
        sigma = ",".join(repr(float(s)) for s in bias.sigma)
        line = (f"metad: METAD ARG={args} SIGMA={sigma} HEIGHT={float(bias.height)!r} PACE={bias.pace} "
                f"BIASFACTOR={float(bias.gamma)!r}")
        return line, {"metad.bias": "metad.bias"}
    raise TypeError(f"no PLUMED replay for {type(bias).__name__}")


def _rows(colvars):
    """The rows of a run's COLVAR files in order, each step once (a later file's repeat of a step must agree)."""
    if not colvars:
        raise ValueError("give at least one COLVAR file")
    out = None
    for path in colvars:
        part = read_colvar(path)
        if not len(part) or "time" not in part.dtype.names:
            raise ValueError(f"{path}: need COLVAR rows with a time field")
        if not all(np.isfinite(part[k]).all() for k in part.dtype.names):
            raise ValueError(f"{path}: non-finite COLVAR value")
        if np.any(np.diff(part["time"]) <= 0):
            raise ValueError(f"{path}: COLVAR times must increase strictly")
        if out is None:
            out = part
            continue
        if part.dtype.names != out.dtype.names:
            raise ValueError(f"{path}: other fields than the earlier COLVAR files")
        last = out["time"][-1]
        if part["time"][0] < last or part["time"][-1] <= last:
            raise ValueError(f"{path}: give a continued run's COLVAR files in order")
        if part["time"][0] == last:
            if part[0] != out[-1]:
                raise ValueError(f"{path}: repeated COLVAR row at time {last} has other values")
            part = part[1:]
        out = np.concatenate([out, part])
    return out


def replay_native(bias, colvars, history, timestep_fs, workdir, *, walkers=False):
    """Rebuild ``bias``'s run from its COLVAR files with ``plumed driver --noatoms``.

    ``colvars``: the run's COLVAR path, or its paths in order for a continued run. ``history``: the HILLS, KERNELS or
    DELTAFS file the run wrote. With ``walkers=True``, ``colvars`` has one such entry for each walker that shares this
    history, in the order of the run, and ``PLUMED_MPI_DRIVER`` runs the replay (see
    ``tests/md/test_walker_oracle.py``). Returns ``{"run": records, "replay": records, "fields": names, "trace_run":
    ..., "trace_replay": ..., "time": ...}``: both deposition lists and the bias fields at every logged step, with
    walkers as the first axis. Driver files stay in a fresh subdirectory of ``workdir`` for inspection."""
    action, fields = plumed_action(bias)
    cols = [_rows([c] if isinstance(c, (str, Path)) else list(c)) for c in (colvars if walkers else [colvars])]
    if not cols:
        raise ValueError("give at least one walker")
    if not np.isfinite(timestep_fs) or timestep_fs <= 0:
        raise ValueError("timestep_fs must be positive and finite")
    t = cols[0]["time"]
    if any(not np.array_equal(col["time"], t) for col in cols):
        raise ValueError("the walkers' COLVAR files hold different steps")
    # The driver reads rows with IGNORE_TIME, so verify the original clock
    # before rounding. A sub-step shift otherwise replays successfully.
    steps = np.rint(t / timestep_fs)
    if t[0] != 0:
        raise ValueError("the COLVAR does not start at step 0 (the replay starts from an empty history)")
    if not np.isfinite(steps).all() or not np.allclose(t, steps * timestep_fs, rtol=4 * np.finfo(float).eps, atol=0):
        raise ValueError("the COLVAR times must lie on integer steps")
    stride = int(steps[1] - steps[0]) if len(t) > 1 else 1
    if stride < 1:
        raise ValueError("the COLVAR rows must be on distinct steps")
    if stride != 1 and getattr(bias, "adaptive", 0):
        raise ValueError("adaptive OPES needs every step of the COLVAR")
    if len(t) > 1 and not np.array_equal(np.diff(steps), np.full(len(t) - 1, stride)):
        raise ValueError("the COLVAR rows are not evenly spaced in steps")
    if bias.pace % stride:
        raise ValueError(f"pace {bias.pace} is not a multiple of the logged stride {stride}")
    work = replay_workspace(workdir)
    inputs = getattr(bias, "names", bias.fields)  # an expanded ensemble reads the energy and volume it logs
    header = ["#! FIELDS time " + " ".join(inputs)]
    for name, cv in zip(inputs, getattr(bias, "cvs", ())):
        if cv.periodic:
            header += [f"#! SET min_{name} -pi", f"#! SET max_{name} pi"]
    suffix = [f".{i}" for i in range(len(cols))] if walkers else [""]  # PLUMED's, for the ranks of --multi
    for col, end in zip(cols, suffix):
        with open(work / f"CV{end}", "w") as f:
            f.write("\n".join(header) + "\n")
            for i in range(len(t)):
                f.write(" ".join(repr(float(col[k][i])) for k in ["time", *inputs]) + "\n")
    files = ("@replicas:" if walkers else "") + ",".join(f"CV{end}" for end in suffix)
    lines = [f"{name}: READ FILE={files} VALUES={name} IGNORE_TIME IGNORE_FORCES" for name in inputs]
    lines.append(f"{action} FILE=HISTORY FMT={FULL}" + (" WALKERS_MPI" if walkers else ""))
    lines.append(f"PRINT ARG={','.join(fields)} FILE=COLVAR FMT={FULL}")
    (work / "plumed.dat").write_text("\n".join(lines) + "\n")
    if walkers:  # the wrapper sets its own library path
        cmd, env = [os.environ["PLUMED_MPI_DRIVER"], "--multi", str(len(cols))], None
    else:
        exe, env = plumed_binary(), driver_env()
        if exe is None:
            raise FileNotFoundError("no plumed executable (PLUMED_KERNEL's bin/plumed or PATH)")
        cmd = [exe, "driver"]
    cmd += ["--noatoms", "--plumed", "plumed.dat", "--timestep", repr(float(timestep_fs)),
            "--trajectory-stride", str(stride), "--kt", repr(float(bias.kt))]
    run = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=300)
    if run.returncode:
        raise RuntimeError(f"plumed driver failed ({run.returncode}):\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}")
    reps = [read_colvar(work / f"COLVAR{end}") for end in suffix]
    traces = (np.stack([np.column_stack([c[f] for f in names]) for c in cs])
              for cs, names in ((cols, fields.values()), (reps, fields)))
    a, b = traces if walkers else (x[0] for x in traces)
    return dict(run=read_hills(history), replay=read_hills(work / "HISTORY"), fields=list(fields), time=t, trace_run=a,
                trace_replay=b)


def assert_native_replays(bias, colvars, history, timestep_fs, workdir, rtol=1e-10, *, walkers=False, grid_atol=0.):
    """``AssertionError`` unless the run's depositions and its bias fields at every logged step agree with PLUMED's
    replay: deposition count and times exactly, the rest to ``rtol`` (``atol`` ``rtol`` times each column's largest
    magnitude, or kT for the free energies of an expanded ensemble); OPES's kernel count exactly.

    For a GridMetadynamics replay against the direct sum, an absolute interpolation tolerance in eV can be
    supplied for the bias and the resulting well-tempered heights only. Choose it for the grid and CV range."""
    if not np.isfinite(grid_atol) or grid_atol < 0 or (grid_atol and not hasattr(bias, "grid_axes")):
        raise ValueError("grid_atol must be nonnegative and is only for GridMetadynamics")
    r = replay_native(bias, colvars, history, timestep_fs, workdir, walkers=walkers)
    floor = 1e-300 if hasattr(bias, "cvs") else bias.kt  # the reference point's free energy is zero but for rounding
    a, b = r["run"], r["replay"]
    assert a.shape == b.shape, f"the run deposited {len(a)} times and the replay {len(b)}"
    if len(a):
        np.testing.assert_array_equal(a[:, 0], b[:, 0], err_msg="deposition times")
    for j in range(1, a.shape[1]):
        scale = max(floor, float(np.abs(b[:, j]).max(initial=0.0)))
        atol = rtol * scale + (grid_atol if j == a.shape[1] - 2 else 0.)
        np.testing.assert_allclose(a[:, j], b[:, j], rtol=rtol, atol=atol, err_msg=f"depositions, column {j}")
    x, y = r["trace_run"], r["trace_replay"]
    assert x.shape == y.shape, f"the run logged {x.shape[-2]} rows and the replay {y.shape[-2]}"
    for j, name in enumerate(r["fields"]):
        if name == "opes.nker":
            np.testing.assert_array_equal(x[..., j], y[..., j], err_msg=name)
            continue
        scale = max(floor, float(np.abs(y[..., j]).max(initial=0.0)))
        np.testing.assert_allclose(x[..., j], y[..., j], rtol=rtol, atol=rtol * scale + grid_atol, err_msg=name)
    return r
