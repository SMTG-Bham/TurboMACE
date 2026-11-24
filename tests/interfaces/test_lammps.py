"""pair_style turbomace (#40) against turbomace.compute: energy, forces and pressure on 1 and 2 ranks, and
forces after MD with neighbour-list rebuilds and migration, for every way the plugin runs:

- plain: CUDA engine, the per-layer exchange with other ranks from device buffers (gpu_aware yes; OpenMPI
  with OMPI_MCA_pml=ucx, a CUDA-aware transport);
- staged: CUDA engine, the exchange staged through pinned host memory (gpu_aware no, the default);
- kk / kk_staged: pair_style turbomace/kk (KOKKOS, device resident), gpu/aware on (with pml ucx) / off;
- cpu: the CPU engine (device cpu), OpenMP threads per rank.

The Metal engine (device metal, one rank) is tested in test_lammps_metal.py.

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

from support.lammps_helpers import (ALL, check_single_point, lammps_structure, lammps_variant, model_exporter,
                                   reference_device, run_lammps, thermo_row)

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """Path of the exported model of a kind, exported once per module and only when a test runs."""
    return model_exporter(tmp_path_factory)


def _check_single_point(tmp_path, variant, precision, model_path, kind="residual", ranks=(1, 2), more=""):
    lammps_variant(variant)  # skip before exporting the model
    check_single_point(tmp_path, variant, precision, model_path(kind), ranks=ranks, more=more)


@pytest.mark.parametrize("variant,precision", [(v, "fp64") for v in ALL] + [("plain", "fp32"), ("cpu", "fp32")])
def test_lammps_matches_turbomace(tmp_path, model_path, variant, precision):
    _check_single_point(tmp_path, variant, precision, model_path)


@pytest.mark.parametrize("variant,ghbuf", [("staged", "no"), ("staged", "yes"), ("cpu", "yes")])
def test_lammps_ghbuf_keyword(tmp_path, model_path, variant, ghbuf):
    """`ghbuf no|yes` (#121) turns the CUDA engine's per-edge dE/dH rows off or on: the same results either way
    (rounding); the CPU engines accept it and ignore it."""
    _check_single_point(tmp_path, variant, "fp64", model_path, more=f"ghbuf {ghbuf}")


@pytest.mark.parametrize("variant", ["plain", "cpu"])
def test_lammps_runs_an_embedding_model_with_fixed_charge_and_spin(tmp_path, variant):
    """A joint-embedding model with its charge and spin fixed at export (#429: turbomace.embedding.fix_features,
    turbomace-export --total-charge/--total-spin) has no per-atom input, so the pair style takes it."""
    lammps_variant(variant)
    from support.helpers import make_model
    from turbomace.embedding import fix_features
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "fixed.tmace")
    fix_features(export_model(make_model(embedding=True)), total_charge=1.0, total_spin=3.0).save(path)
    check_single_point(tmp_path, variant, "fp64", path)


@pytest.mark.parametrize("variant", ["plain", "kk", "cpu"])
def test_lammps_attention_model_matches_turbomace(tmp_path, model_path, variant):
    """An attention block reads its sender term (edge_mlp) as well as the conv features at ghosts: both are
    exchanged (two ranks: images on the device and MPI)."""
    _check_single_point(tmp_path, variant, "fp64", model_path, kind="att")


@pytest.mark.parametrize("variant", ["plain", "staged", "cpu"])
def test_lammps_per_atom_virials_match_mace(tmp_path, variant):
    """compute stress/atom (#429): each edge's symmetrised vec (x) dE/dvec half at its sender and half at its
    receiver, ghosts summed back to their owners, on one and two ranks. Against the engine's own per-atom virials
    (set_atom_virial_output, the pair style's spline radial) to rounding, and against mace-torch's atomic_virials
    (compute_atomic_stresses, exact radial) to the spline's accuracy (2e-7 relative here; the exact-radial engines
    match mace-torch to 1e-8 in tests/interfaces/test_atom_virials.py). stress/atom with NULL virial is -nktv2p times
    the per-atom virial; its rows sum to minus the volume times the virial pressure."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    import torch
    from ase.io import write

    from support.helpers import make_model, mace_batch
    from support.lammps_helpers import BAR
    from support.model_cases import VARIANTS as MODELS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = make_model(**MODELS["residual"])
        path = str(tmp_path / "m.tmace")
        export_model(model).save(path)
        atoms = lammps_structure()
        out = model(mace_batch(model, [atoms]).to_dict(), compute_force=True, compute_stress=True,
                    compute_atomic_stresses=True, training=False)
    finally:
        torch.set_default_dtype(old)
    voigt = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])  # xx yy zz xy xz yz
    mace = -BAR * out["atomic_virials"].detach().numpy()[(slice(None),) + voigt]
    dev = reference_device(variant)
    tm = load(path, device=dev, precision="fp64")
    buf = torch.zeros((len(atoms), 9), dtype=torch.float64, device=dev)
    tm.engine.set_atom_virial_output(buf.data_ptr())
    try:
        tm.compute(atoms, forces=True, stress=True)
    finally:
        tm.engine.set_atom_virial_output(0)
    if dev == "cuda":
        torch.cuda.synchronize()
    ref = BAR * buf.cpu().numpy().reshape(-1, 3, 3)[(slice(None),) + voigt]
    scale = np.abs(ref).max()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    for n in (1, 2):
        out = run_lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision fp64 {extra}
pair_coeff * * H C O
compute s all stress/atom NULL virial
compute vir all pressure NULL virial
thermo_style custom step c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.15g
dump d all custom 1 s.dump id c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6]
dump_modify d sort id format float %.15g
run 0
""", RUN)
        s = np.loadtxt(tmp_path / "s.dump", skiprows=9)
        s = s[np.argsort(s[:, 0]), 1:7]
        assert np.abs(s - ref).max() < 1e-9 * scale, (n, np.abs(s - ref).max(), scale)
        assert np.abs(s - mace).max() < 1e-6 * scale, (n, np.abs(s - mace).max(), scale)
        p = np.array([float(v) for v in thermo_row(out, "Step")[1:7]])
        assert np.abs(-s.sum(0) / atoms.get_volume() - p).max() < 1e-9 * max(1.0, np.abs(p).max()), n


def _polar_case(tmp_path):
    """A polar model (fp64 export), a periodic polar crystal with its charge and spin (no field), its LAMMPS data
    file, and the structure as LAMMPS reads it back (rotated to LAMMPS's cell, positions as written)."""
    import torch
    from ase.data import atomic_numbers
    from ase.io import read, write

    try:
        from turbomace._testing import make_polar_model
        from turbomace.export.mace_export import export_model

        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            program = export_model(make_polar_model(num_interactions=2, recursion_steps=2))
        finally:
            torch.set_default_dtype(old)
    except ImportError as exc:  # graph_longrange / PolarMACE are optional
        pytest.skip(f"polar model unavailable ({exc})")
    from support.polar_cases import structures, with_inputs

    base = with_inputs(structures())[3]
    atoms = base * (2, 2, 2)
    path = str(tmp_path / "polar.tmace")
    program.save(path)
    order = sorted(set(atoms.get_chemical_symbols()), key=lambda s: atomic_numbers[s])
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=order, masses=True)
    seen = read(tmp_path / "data.lmp", format="lammps-data", atom_style="atomic",
                Z_of_type={i + 1: atomic_numbers[s] for i, s in enumerate(order)})
    seen.pbc = True
    seen.info.update(total_charge=base.info["total_charge"], total_spin=base.info["total_spin"],
                     external_field=[0.0, 0.0, 0.0])
    return path, order, seen


@pytest.mark.parametrize("variant", ["plain", "staged"])
def test_lammps_polar_model_matches_turbomace(tmp_path, variant):
    """A polar model (#429) in pair_style turbomace on CUDA, with the structure's total charge and spin as keywords:
    energy, per-atom energies, forces and pressure equal turbomace.compute on one and two ranks. The long-range sums
    (structure factors, Fukui totals and their gradients) are each rank's owned atoms all-reduced over the ranks with
    MPI, the per-k-vector strain terms count on rank 0 (as under domains=, #427)."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from support.lammps_helpers import BAR
    from turbomace import load

    path, order, atoms = _polar_case(tmp_path)
    q, spin = atoms.info["total_charge"], atoms.info["total_spin"]
    tm = load(path, device="cuda", precision="fp64")
    ref = tm.compute(atoms)
    neutral = atoms.copy()
    neutral.info.update(total_charge=0.0, total_spin=1.0)
    assert abs(tm.compute(neutral)["energy"] - ref["energy"]) > 1e-4  # the keywords matter
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    for n in (1, 2):
        out = run_lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision fp64 charge {q} spin {spin} {extra}
pair_coeff * * {' '.join(order)}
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
        se, sf = max(1.0, abs(E) / len(atoms)), max(1.0, np.abs(F).max())
        assert abs(vals[1] - E) / len(atoms) < 1e-10 * se, (n, vals[1], E)
        assert abs(vals[8] - E) / len(atoms) < 1e-10 * se, (n, "per-atom energies", vals[8], E)
        assert np.abs(fl - F).max() < 1e-9 * sf, (n, np.abs(fl - F).max(), sf)
        dp = np.abs(np.array(vals[2:8]) - p_ref).max()
        assert dp < max(1e-6, 1e-9 * np.abs(p_ref).max()), (n, dp, np.abs(p_ref).max())


def test_lammps_polar_keywords_on_the_cpu(tmp_path, model_path):
    """What the CPU plugin decides for polar models (#511): a polar model is refused with device cpu (the CPU engine
    has no long-range sums over ranks), charge and spin are refused for a model that is not polar, and a spin
    multiplicity below 1 is refused."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    from ase.io import write

    path, order, atoms = _polar_case(tmp_path)
    write(tmp_path / "plain.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)

    def run(data, model, keywords, elements):
        script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data {data}
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra} {keywords}
pair_coeff * * {elements}
run 0
"""
        rc, log = run_lammps(tmp_path, 1, script, RUN, check=False)
        return rc, [l for l in log.splitlines() if "ERROR" in l], log

    for data, model, keywords, elements, message in (
            ("data.lmp", path, "charge 2.0", " ".join(order), "run on CUDA only"),
            ("plain.lmp", model_path(), "charge 1.0", "H C O", "charge and spin apply to polar models"),
            ("plain.lmp", model_path(), "spin 0.5", "H C O", "spin is a multiplicity, at least 1")):
        rc, errors, log = run(data, model, keywords, elements)
        assert rc != 0 and any(message in l for l in errors), (keywords, errors or log[-3000:])


def test_lammps_polar_model_needs_cuda_and_a_periodic_box(tmp_path):
    """Polar models run on the CUDA engine only (the CPU engine has no long-range sums over ranks; the CPU plugin's
    refusal is test_lammps_polar_keywords_on_the_cpu) and in a box periodic in all three directions (the real-space
    sums of open and slab boxes need every atom on every rank)."""
    PLUGIN, RUN, extra = lammps_variant("staged")
    from ase.io import write

    path, order, atoms = _polar_case(tmp_path)
    box = atoms.copy()  # an orthorhombic box with vacuum, so LAMMPS takes it with a non-periodic boundary
    box.pbc = False
    box.set_cell([0.0, 0.0, 0.0])
    box.center(vacuum=8.0)
    write(tmp_path / "box.lmp", box, format="lammps-data", specorder=order, masses=True)

    def script(boundary, data, more):
        return f"""units metal
atom_style atomic
boundary {boundary}
atom_modify map array
read_data {data}
plugin load {PLUGIN}
pair_style turbomace {path} precision fp64 charge 2.0 {more}
pair_coeff * * {' '.join(order)}
run 0
"""

    rc, log = run_lammps(tmp_path, 1, script("p p f", "box.lmp", extra), RUN, check=False)
    errors = [l for l in log.splitlines() if "ERROR" in l]
    assert rc != 0 and any("periodic in all three directions" in l for l in errors), errors or log[-3000:]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cpu_profile_bit_identical(tmp_path, monkeypatch, model_path, precision, ranks):
    """#312: TM_LAMMPS_PROFILE=1 prints each rank's engine time record (CPU engines) when the pair style is
    destroyed, and changes no result bit: energies, per-atom energy sums, virial and forces over NVE steps with
    neighbour-list rebuilds are the same text with and without it."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    from ase.io import write

    model = model_path()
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
    ref = load(model, device=reference_device(variant), precision="fp64").compute(final)
    assert np.abs(np.asarray(ref["forces"]) - d[:, 5:8]).max() < 1e-9
