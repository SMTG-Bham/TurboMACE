"""pair_style turbomace (#40) against turbomace.compute: energy, forces and pressure on 1 and 2 ranks, and
forces after MD with neighbour-list rebuilds and migration, for every way the plugin runs:

- plain: CUDA engine, the per-layer exchange with other ranks from device buffers (gpu_aware yes; OpenMPI
  with OMPI_MCA_pml=ucx, a CUDA-aware transport);
- staged: CUDA engine, the exchange staged through pinned host memory (gpu_aware no, the default);
- kk / kk_staged: pair_style turbomace/kk (KOKKOS, device resident), gpu/aware on (with pml ucx) / off;
- cpu: the CPU engine (device cpu), OpenMP threads per rank.

Needs a LAMMPS with the PLUGIN package and the built plugin; skipped otherwise. Set TM_LAMMPS_PLUGIN (path of
turbomaceplugin.so) and TM_LAMMPS_RUN, a command template run in the case directory with {n} for the rank
count, for example on BlueBEAR
    TM_LAMMPS_RUN="$PWD/scripts/cluster/lammps_env.sh mpirun --oversubscribe -np {n} lmp"
The KOKKOS variants need TM_LAMMPS_KK_PLUGIN (a plugin built with TURBOMACE_KOKKOS=ON) and TM_LAMMPS_KK_RUN (a
KOKKOS LAMMPS without the gpu/aware setting, which the tests add, e.g. "mpirun -np {n} lmp -k on g {n} -sf kk
-pk kokkos newton on neigh half").
"""

import os
import shlex
import subprocess

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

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


def _variant(name):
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


def _reference_device():
    import torch
    return "cuda" if (_core.has_cuda and torch.cuda.is_available()) else "cpu"


def _structure():
    """A rattled, periodic, orthorhombic H/C/O box (LAMMPS keeps its axes, so forces compare directly)."""
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
    rng = np.random.default_rng(5)
    a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
    a.rattle(0.08, seed=5)
    return a


def _lammps(case, n, script, run_cmd):
    (case / "in.lmp").write_text(script)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("TM_LAMMPS_OMP_THREADS", "4"))
    run = subprocess.run(shlex.split(run_cmd.format(n=n)) + ["-in", "in.lmp"], cwd=case, capture_output=True,
                         text=True, timeout=900, env=env)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    return run.stdout


def _thermo(out, first):
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[:1] == [first])
    return lines[i + 1].split()


def _model(tmp_path, kind="residual"):
    from helpers import make_model
    from model_cases import VARIANTS as MODELS
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / f"{kind}.tmace")
    export_model(make_model(**MODELS[kind])).save(path)
    return path


def _check_single_point(tmp_path, variant, precision, model, ranks=(1, 2)):
    PLUGIN, RUN, extra = _variant(variant)
    from ase.io import write
    from turbomace import load

    atoms = _structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref = load(model, device=_reference_device(), precision=precision).compute(atoms)
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    tol_e, tol_f, tol_p = (1e-10, 1e-10, 1e-6) if precision == "fp64" else (1e-6, 1e-5, 2.0)
    for n in ranks:
        out = _lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision {precision} {extra}
pair_coeff * * H C O
compute vir all pressure NULL virial
compute pe all pe/atom
compute pesum all reduce sum c_pe
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] c_pesum
thermo_modify format float %.15g
dump d all custom 1 f.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
""", RUN)
        vals = [float(v) for v in _thermo(out, "Step")]
        fl = np.loadtxt(tmp_path / "f.dump", skiprows=9)
        fl = fl[np.argsort(fl[:, 0]), 1:4]
        se, sf = max(1.0, abs(E) / len(atoms)), max(1.0, np.abs(F).max())  # the synthetic att model is large
        assert abs(vals[1] - E) / len(atoms) < tol_e * se, (n, vals[1], E)
        assert abs(vals[8] - E) / len(atoms) < tol_e * se, (n, "per-atom energies", vals[8], E)
        assert np.abs(fl - F).max() < tol_f * sf, (n, np.abs(fl - F).max())
        assert np.abs(np.array(vals[2:8]) - p_ref).max() < tol_p * max(1.0, np.abs(p_ref).max() * 1e-6), n


@pytest.mark.parametrize("variant", ALL)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_matches_turbomace(tmp_path, precision, variant):
    _check_single_point(tmp_path, variant, precision, _model(tmp_path))


@pytest.mark.parametrize("variant", ["plain", "kk", "cpu"])
def test_lammps_attention_model_matches_turbomace(tmp_path, variant):
    """An attention block reads its sender term (edge_mlp) as well as the conv features at ghosts: both are
    exchanged (two ranks: images on the device and MPI)."""
    _check_single_point(tmp_path, variant, "fp64", _model(tmp_path, "att"))


@pytest.mark.parametrize("variant", ALL)
@pytest.mark.parametrize("ranks", [1, 2])  # one rank: ghost features moved locally; two: through MPI
def test_lammps_md_with_rebuilds_matches_turbomace(tmp_path, ranks, variant):
    """NVE with neighbour-list rebuilds every few steps (atoms migrate, the ghosts and the exchanged rows
    change): the final forces equal turbomace.compute on the final positions."""
    PLUGIN, RUN, extra = _variant(variant)
    from ase import Atoms
    from ase.io import write
    from turbomace import load

    model = _model(tmp_path)
    atoms = _structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    out = _lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 2000.0 7 mom yes rot no
timestep 0.0005
fix nve all nve
thermo 50
run 100
write_dump all custom final.dump id type x y z fx fy fz modify sort id format float %.15g
""", RUN)
    builds = [l for l in out.splitlines() if "Neighbor list builds" in l]
    assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2, builds
    if variant == "plain":
        assert "GPU-aware MPI exchange" in out
    if variant == "staged":
        assert "host-staged MPI exchange" in out
    d = np.loadtxt(tmp_path / "final.dump", skiprows=9)
    numbers = np.array([(1, 6, 8)[int(t) - 1] for t in d[:, 1]])
    final = Atoms(numbers=numbers, positions=d[:, 2:5], cell=atoms.cell, pbc=True)
    ref = load(model, device=_reference_device(), precision="fp64").compute(final)
    assert np.abs(np.asarray(ref["forces"]) - d[:, 5:8]).max() < 1e-9
