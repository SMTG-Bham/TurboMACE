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

import numpy as np
import pytest

from support.lammps_helpers import ALL, BAR, lammps_structure, lammps_variant, reference_device, run_lammps, thermo_row

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """Path of the exported model of a kind, exported once per module and only when a test runs."""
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


def _check_single_point(tmp_path, variant, precision, model_path, kind="residual", ranks=(1, 2), more=""):
    PLUGIN, RUN, extra = lammps_variant(variant)
    model = model_path(kind)
    extra = f"{extra} {more}".strip()
    from ase.io import write
    from turbomace import load

    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref = load(model, device=reference_device(), precision=precision).compute(atoms)
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    tol_e, tol_f, tol_p = (1e-10, 1e-10, 1e-6) if precision == "fp64" else (1e-6, 1e-5, 2.0)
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
        assert np.abs(np.array(vals[2:8]) - p_ref).max() < tol_p * max(1.0, np.abs(p_ref).max() * 1e-6), n


@pytest.mark.parametrize("variant,precision", [(v, "fp64") for v in ALL] + [("plain", "fp32"), ("cpu", "fp32")])
def test_lammps_matches_turbomace(tmp_path, model_path, variant, precision):
    _check_single_point(tmp_path, variant, precision, model_path)


@pytest.mark.parametrize("variant,ghbuf", [("staged", "no"), ("staged", "yes"), ("cpu", "yes")])
def test_lammps_ghbuf_keyword(tmp_path, model_path, variant, ghbuf):
    """`ghbuf no|yes` (#121) turns the CUDA engine's per-edge dE/dH rows off or on: the same results either way
    (rounding); the CPU engines accept it and ignore it."""
    _check_single_point(tmp_path, variant, "fp64", model_path, more=f"ghbuf {ghbuf}")


@pytest.mark.parametrize("variant", ["plain", "kk", "cpu"])
def test_lammps_attention_model_matches_turbomace(tmp_path, model_path, variant):
    """An attention block reads its sender term (edge_mlp) as well as the conv features at ghosts: both are
    exchanged (two ranks: images on the device and MPI)."""
    _check_single_point(tmp_path, variant, "fp64", model_path, kind="att")


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cpu_profile_bit_identical(tmp_path, monkeypatch, precision, ranks):
    """#312: TM_LAMMPS_PROFILE=1 prints each rank's engine time record (CPU engines) when the pair style is
    destroyed, and changes no result bit: energies, per-atom energy sums, virial and forces over NVE steps with
    neighbour-list rebuilds are the same text with and without it."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    from ase.io import write

    model = _model(tmp_path)
    write(tmp_path / "data.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)
    script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision {precision} {extra}
pair_coeff * * H C O
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 2000.0 7 mom yes rot no
timestep 0.0005
fix nve all nve
compute vir all pressure NULL virial
compute pe all pe/atom
compute pesum all reduce sum c_pe
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] c_pesum
thermo_modify format float %.17g
thermo 7
dump d all custom 10 f.dump id fx fy fz
dump_modify d sort id format float %.17g
run 40
"""
    rows, dumps, errs = {}, {}, {}
    for prof in ("0", "1"):
        monkeypatch.setenv("TM_LAMMPS_PROFILE", prof)
        out, errs[prof] = run_lammps(tmp_path, ranks, script, RUN, stderr=True)
        lines = out.splitlines()
        i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["Step"])
        rows[prof] = [l for l in lines[i + 1:] if l.split() and l.split()[0].isdigit()]
        dumps[prof] = (tmp_path / "f.dump").read_text()
        builds = [l for l in lines if "Neighbor list builds" in l]
        assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2, builds
    assert len(rows["1"]) >= 6
    assert rows["0"] == rows["1"]
    assert dumps["0"] == dumps["1"]
    assert "turbomace lammps profile" not in errs["0"]
    # one report per rank (mpirun may still interleave the ranks' lines, so count the reports in the text)
    assert errs["1"].count(f"[turbomace lammps profile] {precision} calls ") == ranks, errs["1"][-2000:]
    assert errs["1"].count(" halo ") >= ranks


@pytest.mark.parametrize("variant", ALL)
def test_lammps_md_with_rebuilds_matches_turbomace(tmp_path, model_path, variant):
    """NVE with neighbour-list rebuilds every few steps on two ranks (atoms migrate, the ghosts and the exchanged
    rows, images of own rows and MPI peers, change): the final forces equal turbomace.compute on the final
    positions."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase import Atoms
    from ase.io import write
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    out = run_lammps(tmp_path, 2, f"""units metal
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
    ref = load(model, device=reference_device(), precision="fp64").compute(final)
    assert np.abs(np.asarray(ref["forces"]) - d[:, 5:8]).max() < 1e-9
