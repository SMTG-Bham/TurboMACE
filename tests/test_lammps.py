"""pair_style turbomace (#40) against turbomace.compute: energy, forces and pressure on 1 and 2 ranks, and
forces after MD with neighbour-list rebuilds and migration.

Needs a LAMMPS with the PLUGIN package, the built plugin and a CUDA device; skipped otherwise. Set
TM_LAMMPS_PLUGIN (path of turbomaceplugin.so) and TM_LAMMPS_RUN, a command template run in the case
directory with {n} for the rank count, for example on BlueBEAR
    TM_LAMMPS_RUN="$PWD/scripts/cluster/lammps_env.sh mpirun --oversubscribe -np {n} lmp"
The KOKKOS variant (pair_style turbomace/kk) runs the same tests with TM_LAMMPS_KK_PLUGIN (a plugin built with
TURBOMACE_KOKKOS=ON) and TM_LAMMPS_KK_RUN (a KOKKOS LAMMPS, e.g. "mpirun -np {n} lmp -k on g {n} -sf kk
-pk kokkos newton on neigh half gpu/aware off").
"""

import os
import shlex
import subprocess

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

BAR = 1.6021765e6  # LAMMPS metal units: bar per eV/A^3
VARIANTS = {"plain": (os.environ.get("TM_LAMMPS_PLUGIN", ""), os.environ.get("TM_LAMMPS_RUN", "")),
            "kk": (os.environ.get("TM_LAMMPS_KK_PLUGIN", ""), os.environ.get("TM_LAMMPS_KK_RUN", ""))}


def _variant(name):
    plugin, run = VARIANTS[name]
    if not (plugin and os.path.exists(plugin) and run):
        env = "TM_LAMMPS_PLUGIN and TM_LAMMPS_RUN" if name == "plain" else "TM_LAMMPS_KK_PLUGIN and TM_LAMMPS_KK_RUN"
        pytest.skip(f"set {env} to run LAMMPS ({name})")
    return plugin, run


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
    run = subprocess.run(shlex.split(run_cmd.format(n=n)) + ["-in", "in.lmp"], cwd=case, capture_output=True,
                         text=True, timeout=600)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    return run.stdout


def _thermo(out, first):
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[:1] == [first])
    return lines[i + 1].split()


@pytest.mark.parametrize("variant", ["plain", "kk"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_matches_turbomace(tmp_path, precision, variant):
    PLUGIN, RUN = _variant(variant)
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    from ase.io import write
    from helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    model = str(tmp_path / "model.tmace")
    export_model(make_model()).save(model)
    atoms = _structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref = load(model, device="cuda", precision=precision).compute(atoms)
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    tol_e, tol_f, tol_p = (1e-10, 1e-10, 1e-6) if precision == "fp64" else (1e-6, 1e-5, 2.0)
    for n in (1, 2):
        out = _lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision {precision}
pair_coeff * * H C O
compute vir all pressure NULL virial
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.15g
dump d all custom 1 f.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
""", RUN)
        vals = [float(v) for v in _thermo(out, "Step")]
        fl = np.loadtxt(tmp_path / "f.dump", skiprows=9)
        fl = fl[np.argsort(fl[:, 0]), 1:4]
        assert abs(vals[1] - E) / len(atoms) < tol_e, (n, vals[1], E)
        assert np.abs(fl - F).max() < tol_f, (n, np.abs(fl - F).max())
        assert np.abs(np.array(vals[2:8]) - p_ref).max() < tol_p * max(1.0, np.abs(p_ref).max() * 1e-6), n


@pytest.mark.parametrize("variant", ["plain", "kk"])
@pytest.mark.parametrize("ranks", [1, 2])  # one rank: ghost features moved on the GPU; two: through MPI
def test_lammps_md_with_rebuilds_matches_turbomace(tmp_path, ranks, variant):
    """NVE with neighbour-list rebuilds every few steps (atoms migrate, the ghosts and the exchanged rows
    change): the final forces equal turbomace.compute on the final positions."""
    PLUGIN, RUN = _variant(variant)
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    from ase import Atoms
    from ase.io import write
    from helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    model = str(tmp_path / "model.tmace")
    export_model(make_model()).save(model)
    atoms = _structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    out = _lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64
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
    d = np.loadtxt(tmp_path / "final.dump", skiprows=9)
    numbers = np.array([(1, 6, 8)[int(t) - 1] for t in d[:, 1]])
    final = Atoms(numbers=numbers, positions=d[:, 2:5], cell=atoms.cell, pbc=True)
    ref = load(model, device="cuda", precision="fp64").compute(final)
    assert np.abs(np.asarray(ref["forces"]) - d[:, 5:8]).max() < 1e-9
