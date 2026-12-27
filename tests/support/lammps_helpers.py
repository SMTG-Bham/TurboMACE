"""LAMMPS plugin runs shared by the LAMMPS tests and the parity suite: variants (plugin, run template, pair_style
keywords), the test structure, the run itself and thermo output parsing. See tests/interfaces/test_lammps.py for the
environment variables."""

import os
import shlex
import subprocess

import numpy as np
import pytest

from support.devices import cuda_available, metal_available, skip_unless_cuda

BAR = 1.6021765e6  # LAMMPS metal units: bar per eV/A^3
_PLAIN = (os.environ.get("TM_LAMMPS_PLUGIN", ""), os.environ.get("TM_LAMMPS_RUN", ""))
_KK = (os.environ.get("TM_LAMMPS_KK_PLUGIN", ""), os.environ.get("TM_LAMMPS_KK_RUN", ""))
# variant: (plugin and run template, extra pair_style keywords, text appended to the run command, device it needs
# (cuda, metal or None), environment): GPU-aware runs need OpenMPI's UCX transport (its default single-node path
# cannot read device memory)
_UCX = {"OMPI_MCA_pml": "ucx"}
VARIANTS = {
    "plain": (_PLAIN, "device cuda gpu_aware yes", "", "cuda", _UCX),
    "staged": (_PLAIN, "device cuda gpu_aware no", "", "cuda", {}),
    "kk": (_KK, "device cuda", " gpu/aware on", "cuda", _UCX),
    "kk_staged": (_KK, "device cuda", " gpu/aware off", "cuda", {}),
    "cpu": (_PLAIN, "device cpu", "", None, {}),
    "metal": (_PLAIN, "device metal", "", "metal", {}),  # one rank, fp32 (tests/interfaces/test_lammps_metal.py)
}
ALL = [v for v in VARIANTS if v != "metal"]  # the variants that run every rank count and precision


def lammps_variant(name):
    """(plugin, run command template, extra pair_style keywords) of a variant, or skip."""
    (plugin, run), extra, suffix, device, env = VARIANTS[name]
    if not (plugin and os.path.exists(plugin) and run):
        env = "TM_LAMMPS_KK_PLUGIN and TM_LAMMPS_KK_RUN" if name.startswith("kk") else "TM_LAMMPS_PLUGIN and TM_LAMMPS_RUN"
        pytest.skip(f"set {env} to run LAMMPS ({name})")
    if device == "cuda":
        skip_unless_cuda()
    if device == "metal" and not metal_available():
        pytest.skip("needs a Metal device")
    if env:  # environment for the run: an `env` prefix keeps the template a plain command
        run = "env " + " ".join(f"{k}={v}" for k, v in env.items()) + " " + run
    return plugin, run + suffix, extra


def reference_device(variant=None):
    """The device turbomace.compute runs on as the reference for a LAMMPS `variant`: the CPU engine for the cpu
    variant (CPU and CUDA fp64 sum in different orders and differ at 1e-10 relative), else CUDA when a device is
    visible."""
    if variant == "cpu":
        return "cpu"
    return "cuda" if cuda_available() else "cpu"


def model_exporter(tmp_path_factory):
    """get(kind): the path of an exported test model of that kind, exported once (on first use)."""
    from support.helpers import make_model
    from support.model_cases import VARIANTS as MODELS
    from turbomace.export.mace_export import export_model

    paths = {}

    def get(kind="residual"):
        if kind not in paths:
            paths[kind] = str(tmp_path_factory.mktemp("models") / f"{kind}.tmace")
            export_model(make_model(**MODELS[kind])).save(paths[kind])
        return paths[kind]

    return get


def lammps_structure():
    """A rattled, periodic, orthorhombic H/C/O box (LAMMPS keeps its axes, so forces compare directly)."""
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
    rng = np.random.default_rng(5)
    a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
    a.rattle(0.08, seed=5)
    return a


def run_lammps(case, n, script, run_cmd, stderr=False, check=True):
    """Run LAMMPS on `script` in `case` with n ranks; its standard output (and standard error, if `stderr`).
    check=False returns (return code, standard output + standard error) instead of asserting success."""
    (case / "in.lmp").write_text(script)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("TM_LAMMPS_OMP_THREADS", "4"))
    run = subprocess.run(shlex.split(run_cmd.format(n=n)) + ["-in", "in.lmp"], cwd=case, capture_output=True,
                         text=True, timeout=900, env=env)
    if not check:
        return run.returncode, run.stdout + run.stderr
    from bench.lammps_md import mpi_grids

    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    mpi_grids(run.stdout, n)
    return (run.stdout, run.stderr) if stderr else run.stdout


def thermo_row(out, first):
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[:1] == [first])
    return lines[i + 1].split()


def check_single_point(tmp_path, variant, precision, model, ranks=(1, 2), more="", reference=None, reference_model=None,
                       dispersion=None):
    """pair_style turbomace on lammps_structure() against turbomace.compute (on `reference`, a (device, precision)
    pair; default reference_device(variant) at `precision`): total and per-atom energies, forces and the virial pressure,
    on each rank count."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    extra = f"{extra} {more}".strip()
    from ase.io import write
    from turbomace import load

    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref_device, ref_precision = reference or (reference_device(variant), precision)
    ref = load(reference_model or model, device=ref_device, precision=ref_precision, dispersion=dispersion).compute(atoms)
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    # pressure: an absolute floor (bar) and a relative bound; fp64 1e-11 relative, as the synthetic att model's
    # 7e9 bar virial differs between the CPU pair style and the CPU engine's stress by 1.4e-12 relative (summation
    # order; CPU and CUDA engine stresses differ by 1.5e-10 and both match finite differences)
    tol_e, tol_f, tol_p, rel_p = (1e-10, 1e-10, 1e-6, 1e-11) if precision == "fp64" else (1e-6, 1e-5, 2.0, 2e-6)
    for n in ranks:
        out = run_lammps(tmp_path, n, f"""units metal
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
        vals = [float(v) for v in thermo_row(out, "Step")]
        fl = np.loadtxt(tmp_path / "f.dump", skiprows=9)
        fl = fl[np.argsort(fl[:, 0]), 1:4]
        se, sf = max(1.0, abs(E) / len(atoms)), max(1.0, np.abs(F).max())  # the synthetic att model is large
        assert abs(vals[1] - E) / len(atoms) < tol_e * se, (n, vals[1], E)
        assert abs(vals[8] - E) / len(atoms) < tol_e * se, (n, "per-atom energies", vals[8], E)
        assert np.abs(fl - F).max() < tol_f * sf, (n, np.abs(fl - F).max())
        dp = np.abs(np.array(vals[2:8]) - p_ref).max()
        assert dp < max(tol_p, rel_p * np.abs(p_ref).max()), (n, dp, np.abs(p_ref).max())
    return out
