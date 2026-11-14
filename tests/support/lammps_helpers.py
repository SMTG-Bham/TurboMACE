"""LAMMPS plugin runs shared by the LAMMPS tests and the parity suite: variants (plugin, run template, pair_style
keywords), the test structure, the run itself and thermo output parsing. See tests/interfaces/test_lammps.py for the
environment variables."""

import os
import shlex
import subprocess

import numpy as np
import pytest

from turbomace import _core

BAR = 1.6021765e6  # LAMMPS metal units: bar per eV/A^3
_PLAIN = (os.environ.get("TM_LAMMPS_PLUGIN", ""), os.environ.get("TM_LAMMPS_RUN", ""))
_KK = (os.environ.get("TM_LAMMPS_KK_PLUGIN", ""), os.environ.get("TM_LAMMPS_KK_RUN", ""))
# variant: (plugin and run template, extra pair_style keywords, text appended to the run command, needs CUDA,
# environment): GPU-aware runs need OpenMPI's UCX transport (its default single-node path cannot read device memory)
_UCX = {"OMPI_MCA_pml": "ucx"}
VARIANTS = {
    "plain": (_PLAIN, "gpu_aware yes", "", True, _UCX),
    "staged": (_PLAIN, "", "", True, {}),
    "kk": (_KK, "", " gpu/aware on", True, _UCX),
    "kk_staged": (_KK, "", " gpu/aware off", True, {}),
    "cpu": (_PLAIN, "device cpu", "", False, {}),
}
ALL = list(VARIANTS)


def lammps_variant(name):
    """(plugin, run command template, extra pair_style keywords) of a variant, or skip."""
    (plugin, run), extra, suffix, cuda, env = VARIANTS[name]
    if not (plugin and os.path.exists(plugin) and run):
        env = "TM_LAMMPS_KK_PLUGIN and TM_LAMMPS_KK_RUN" if name.startswith("kk") else "TM_LAMMPS_PLUGIN and TM_LAMMPS_RUN"
        pytest.skip(f"set {env} to run LAMMPS ({name})")
    if cuda:
        import torch
        if not (_core.has_cuda and torch.cuda.is_available()):
            pytest.skip("needs CUDA")
    if env:  # environment for the run: an `env` prefix keeps the template a plain command
        run = "env " + " ".join(f"{k}={v}" for k, v in env.items()) + " " + run
    return plugin, run + suffix, extra


def reference_device():
    import torch
    return "cuda" if (_core.has_cuda and torch.cuda.is_available()) else "cpu"


def lammps_structure():
    """A rattled, periodic, orthorhombic H/C/O box (LAMMPS keeps its axes, so forces compare directly)."""
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
    rng = np.random.default_rng(5)
    a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
    a.rattle(0.08, seed=5)
    return a


def run_lammps(case, n, script, run_cmd, stderr=False):
    """Run LAMMPS on `script` in `case` with n ranks; its standard output (and standard error, if `stderr`)."""
    (case / "in.lmp").write_text(script)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("TM_LAMMPS_OMP_THREADS", "4"))
    run = subprocess.run(shlex.split(run_cmd.format(n=n)) + ["-in", "in.lmp"], cwd=case, capture_output=True,
                         text=True, timeout=900, env=env)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    return (run.stdout, run.stderr) if stderr else run.stdout


def thermo_row(out, first):
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[:1] == [first])
    return lines[i + 1].split()
