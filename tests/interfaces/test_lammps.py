"""pair_style turbomace against turbomace.compute: energy, forces and pressure on 1 and 2 ranks, and
forces after MD with neighbour-list rebuilds and migration, for every way the plugin runs:

- plain: CUDA engine, the per-layer exchange with other ranks from device buffers (gpu_aware yes; OpenMPI
  with OMPI_MCA_pml=ucx, a CUDA-aware transport);
- staged: CUDA engine without a GPU-aware MPI (gpu_aware no, the default): the exchange from GPU to GPU between the
  ranks of one machine, else through pinned host memory (TM_LAMMPS_PEER=0);
- kk / kk_staged: pair_style turbomace/kk (KOKKOS, device resident), gpu/aware on (with pml ucx) / off;
- cpu: the CPU engine (device cpu), OpenMP threads per rank.

The Metal engine (device metal, one rank) is tested in test_lammps_metal.py.

Needs a LAMMPS with the PLUGIN package and the built plugin; skipped otherwise. Set TM_LAMMPS_PLUGIN (path of
turbomaceplugin.so) and TM_LAMMPS_RUN, a command template run in the case directory with {n} for the rank
count, for example
    TM_LAMMPS_RUN="$PWD/scripts/cluster/lammps_env.sh mpirun --oversubscribe -np {n} lmp"
The KOKKOS variants need TM_LAMMPS_KK_PLUGIN (a plugin built with TURBOMACE_KOKKOS=ON) and TM_LAMMPS_KK_RUN (a
KOKKOS LAMMPS without the gpu/aware setting, which the tests add). `-k on g N` asks Kokkos for N GPUs and it aborts
at start-up when fewer are visible, so the 2-rank cases need `g 1` on a one-GPU machine (both ranks share it):
    TM_LAMMPS_KK_RUN="mpirun --oversubscribe -np {n} lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"
and `g {n}` (one GPU per rank) only with at least two GPUs.
"""

import re

import numpy as np
import pytest

from support.lammps_helpers import (ALL, VARIANTS, check_single_point, lammps_structure, lammps_variant,
                                   model_exporter, reference_device, run_lammps, thermo_row)


def _variants(names, cases, *, ids=None):
    """Mark each plugin variant for its actual device. Keep CPU cases in the regular selection."""
    params = []
    for case in cases:
        args = case if isinstance(case, tuple) else (case,)
        device = VARIANTS[args[0]][3]
        marks = () if device is None else getattr(pytest.mark, device)
        params.append(pytest.param(*args, marks=marks))
    return pytest.mark.parametrize(names, params, ids=ids)


def _refusals(cases):
    """Keep the original case IDs while making the selected variant explicit."""
    return _variants("variant,case", [(variant, name) for name, variant in cases.items()], ids=list(cases))


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """Path of the exported model of a kind, exported once per module and only when a test runs."""
    return model_exporter(tmp_path_factory)


def _check_single_point(tmp_path, variant, precision, model_path, kind="residual", ranks=(1, 2), more=""):
    lammps_variant(variant)  # skip before exporting the model
    check_single_point(tmp_path, variant, precision, model_path(kind), ranks=ranks, more=more)


@_variants("variant,precision", [(v, "fp64") for v in ALL] + [("plain", "fp32"), ("cpu", "fp32")])
def test_lammps_matches_turbomace(tmp_path, model_path, variant, precision):
    _check_single_point(tmp_path, variant, precision, model_path)


def test_lammps_selects_head(tmp_path):
    """A named non-default head through the pair style equals its independent single-head export."""
    lammps_variant("cpu")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    model = make_model(heads=["a", "b"])
    multi = str(tmp_path / "multi.tmace")
    export_model(model).save(multi)
    check_single_point(tmp_path, "cpu", "fp64", multi, ranks=(1,), more="head b",
                       reference_model=export_model(model, head="b"))


@_variants("variant", ["staged", "cpu"])
def test_lammps_fourier_d3_keyword_matches_the_model_correction(tmp_path, model_path, variant):
    """`fourier_d3 S6 S8 A1 A2` adds the native FourierD3 of the whole box, gathered on rank 0: energies,
    per-atom energies, forces and pressure equal `load(..., dispersion=FourierD3(...))` on 1 and 2 ranks."""
    lammps_variant(variant)
    from turbomace import FourierD3

    fd3 = FourierD3(parameters={"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}, mesh=(16, 18, 20))
    check_single_point(tmp_path, variant, "fp64", model_path(),
                       more="fourier_d3 1.0 0.7875 0.4289 4.4407 fd3_mesh 16 18 20", dispersion=fd3)


@_variants("variant", ["staged", "cpu"])
def test_lammps_fourier_d3_keeps_its_mesh_during_a_run(tmp_path, model_path, variant):
    """The default mesh of a run is that of its first box, so the energy has no jumps while the box grows past the next
    mesh size. The next run chooses again."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.build import bulk
    from ase.io import write

    atoms = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 4)
    atoms.set_atomic_numbers(np.random.default_rng(5).choice((1, 6, 8), size=len(atoms)))
    atoms.rattle(0.05, seed=5)
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)

    def energies(mesh):
        rows = _energy_rows(run_lammps(tmp_path, 1, f"""{_HEAD}read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model_path()} precision fp64 {extra} fourier_d3 1.0 0.7875 0.4289 4.4407 {mesh}
pair_coeff * * H C O
fix grow all deform 1 z scale 1.04 remap x
thermo_style custom step pe
thermo_modify format float %.15g
thermo 1
run 5
run 0
""", RUN))
        assert [step for step, _ in rows] == [0, 1, 2, 3, 4, 5, 5]
        return np.array([e for _, e in rows])

    default, start, end = (energies(mesh) for mesh in ("", "fd3_mesh 16 16 18", "fd3_mesh 16 16 20"))
    np.testing.assert_allclose(default[:6], start[:6], rtol=0, atol=1e-9)
    np.testing.assert_allclose(default[6], end[6], rtol=0, atol=1e-9)
    assert np.abs(start - end).min() > 1e-6  # the two meshes differ at every step


@_variants("variant,precision", [("cpu", "fp32"), ("cpu", "fp64"), ("plain", "fp32"), ("plain", "fp64"), ("kk", "fp32")])
def test_lammps_leaves_out_dead_weights(tmp_path, monkeypatch, variant, precision):
    """With angular weights of 1e-97 in the last layer, as in MACE-MP-0, the pair style leaves these channels out:
    the numbers of the full calculation (TM_ZERO_PROJECTION=0) and of turbomace.compute, on one and two ranks. On the
    CPU every digit is the same."""
    lammps_variant(variant)
    from support.model_cases import variant_export

    program = variant_export("residual")
    last = [op for op in program.ops if op.op == "linear" and len(op.attrs["irreps_out"]) > 1][-1]
    for j, (_, out) in enumerate(last.attrs["paths"]):
        if out:
            program.tensors[last.params[f"w{j}"]] = program.tensors[last.params[f"w{j}"]] * 1e-97
    path, dumps = str(tmp_path / "dead.tmace"), {}
    program.save(path)
    for on in "01":
        monkeypatch.setenv("TM_ZERO_PROJECTION", on)
        for n in (1, 2):
            row = thermo_row(check_single_point(tmp_path, variant, precision, path, ranks=(n,)), "Step")
            dumps[on, n] = row, (tmp_path / "f.dump").read_text()
    if variant == "cpu":
        assert dumps["0", 1] == dumps["1", 1] and dumps["0", 2] == dumps["1", 2]


def test_lammps_fp64_nested_activation_scales(tmp_path, monkeypatch):
    """Successive radial activations restore a projection which looks dead in fp32."""
    lammps_variant("cpu")
    from support.model_cases import rescaled_radial_export

    _check_restored(tmp_path, monkeypatch, rescaled_radial_export(split=True))


def test_lammps_fp64_contraction_scales(tmp_path, monkeypatch):
    """A cubic contraction restores an apparently tiny weight on each rank."""
    lammps_variant("cpu")
    from support.model_cases import rescaled_contraction_export

    _check_restored(tmp_path, monkeypatch, rescaled_contraction_export("residual", 55))


def test_lammps_fp64_attention_scales(tmp_path, monkeypatch):
    """Successive edge matrices restore a tiny coefficient of the second contraction."""
    lammps_variant("cpu")
    from support.model_cases import cubic_radial_pair

    _, scaled = cubic_radial_pair("edge")
    _check_restored(tmp_path, monkeypatch, scaled)


def _check_restored(tmp_path, monkeypatch, program):
    path = str(tmp_path / "restored.tmace")
    program.save(path)
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "1")
    dumps = {}
    for on in "01":
        monkeypatch.setenv("TM_ZERO_PROJECTION", on)
        for n in (1, 2):
            output = check_single_point(tmp_path, "cpu", "fp64", path, ranks=(n,))
            dumps[on, n] = thermo_row(output, "Step"), (tmp_path / "f.dump").read_text()
    for n in (1, 2):
        assert dumps["0", n] == dumps["1", n]


@_variants("variant,ghbuf", [("staged", "no"), ("staged", "yes"), ("cpu", "yes")])
def test_lammps_ghbuf_keyword(tmp_path, model_path, variant, ghbuf):
    """`ghbuf no|yes` turns the CUDA engine's per-edge dE/dH rows off or on: the same results either way
    (rounding); the CPU engines accept it and ignore it."""
    _check_single_point(tmp_path, variant, "fp64", model_path, more=f"ghbuf {ghbuf}")


@_variants("variant", ["plain", "cpu"])
def test_lammps_runs_an_embedding_model_with_fixed_charge_and_spin(tmp_path, variant):
    """A joint-embedding model with its charge and spin fixed at export (turbomace.embedding.fix_features,
    turbomace-export --total-charge/--total-spin) has no per-atom input, so the pair style takes it."""
    lammps_variant(variant)
    from support.helpers import make_model
    from turbomace.embedding import fix_features
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "fixed.tmace")
    fix_features(export_model(make_model(embedding=True)), total_charge=1.0, total_spin=3.0).save(path)
    check_single_point(tmp_path, variant, "fp64", path)


@_variants("variant", ["plain", "kk", "cpu"])
def test_lammps_attention_model_matches_turbomace(tmp_path, model_path, variant):
    """An attention block reads its sender term (edge_mlp) as well as the conv features at ghosts: both are
    exchanged (two ranks: images on the device and MPI)."""
    _check_single_point(tmp_path, variant, "fp64", model_path, kind="att")


@_variants("variant", ["plain", "staged", "cpu"])
def test_lammps_per_atom_virials_match_mace(tmp_path, variant):
    """compute stress/atom: each edge's symmetrised vec (x) dE/dvec half at its sender and half at its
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


def _polar_case(tmp_path, kind="crystal"):
    """A polar model (fp64 export), a polar structure with its charge and spin (no field), its LAMMPS data file, and
    the structure as LAMMPS reads it back (rotated to LAMMPS's cell, positions as written). kind: "crystal" (fully
    periodic, 64 atoms), "slab" (periodic in x and y, 32 atoms, vacuum along z) or "molecule" (open, 4 atoms in a
    box with vacuum)."""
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

    cases = with_inputs(structures())
    if kind == "crystal":
        base = cases[3]
        atoms, pbc = base * (2, 2, 2), (True, True, True)
    elif kind == "slab":
        base = cases[2]
        atoms, pbc = base * (2, 2, 1), (True, True, False)
        atoms.pbc = pbc
        atoms.center(vacuum=5.0, axis=2)  # the rattled atoms stay inside LAMMPS's fixed z boundaries
    else:
        base = cases[1]
        atoms, pbc = base.copy(), (False, False, False)
        atoms.set_cell([0.0, 0.0, 0.0])
        atoms.center(vacuum=8.0)
    path = str(tmp_path / "polar.tmace")
    program.save(path)
    order = sorted(set(atoms.get_chemical_symbols()), key=lambda s: atomic_numbers[s])
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=order, masses=True)
    seen = read(tmp_path / "data.lmp", format="lammps-data", atom_style="atomic",
                Z_of_type={i + 1: atomic_numbers[s] for i, s in enumerate(order)})
    seen.pbc = pbc
    seen.wrap()  # LAMMPS remaps the atoms into its box; with a field the energy follows the wrapped positions
    seen.info.update(total_charge=base.info["total_charge"], total_spin=base.info["total_spin"],
                     external_field=[0.0, 0.0, 0.0])
    return path, order, seen


def _metal_polar_bounds(path, atoms, tm):
    """fp32 bounds of a Metal polar single point against compute on Metal: 4x the larger fp32 error of Metal and the
    CPU engine against the CPU in fp64 on the same structure (floors 1e-6 per atom, 1e-5 for forces, 2 bar), as the
    synthetic polar model's large energies put Metal's own fp32 error at 1e-6 to 1e-5 of them."""
    from support.lammps_helpers import BAR
    from turbomace import load

    r64 = load(path, device="cpu", precision="fp64").compute(atoms)
    e64, f64 = float(np.sum(r64["energy"])), np.asarray(r64["forces"])
    se64, sf64 = max(1.0, abs(e64) / len(atoms)), max(1.0, np.abs(f64).max())
    s64 = np.asarray(r64["stress"]).reshape(3, 3)
    de, df, ds = [], [], []
    for r in (tm.compute(atoms), load(path, device="cpu", precision="fp32").compute(atoms)):
        de.append(abs(float(np.sum(r["energy"])) - e64) / len(atoms) / se64)
        df.append(np.abs(np.asarray(r["forces"]) - f64).max() / sf64)
        ds.append(np.abs(np.asarray(r["stress"]).reshape(3, 3) - s64).max() * BAR)
    return max(1e-6, 4 * max(de)), max(1e-5, 4 * max(df)), max(2.0, 4 * max(ds)), 0.0


# fp64 and fp32 bounds of a LAMMPS single point against compute (lammps_helpers.check_single_point): energy per atom,
# forces (both relative to their scale above 1), pressure (bar, and relative to the largest component)
_TOLS = {"fp64": (1e-10, 1e-9, 1e-6, 1e-9), "fp32": (1e-6, 1e-5, 2.0, 2e-6)}


@_variants("variant", ["plain", "staged", "cpu", "metal"])
def test_lammps_polar_model_matches_turbomace(tmp_path, variant):
    """A polar model in pair_style turbomace, with the structure's total charge and spin as keywords: energy,
    per-atom energies, forces and pressure equal turbomace.compute on one and two ranks (CUDA), and one, two and four
    (the CPU in fp64 and Metal in fp32). The long-range sums (structure factors, Fukui totals and their
    gradients) are each rank's owned atoms all-reduced over the ranks with MPI, the per-k-vector strain terms count on
    rank 0 (as under domains=)."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from support.lammps_helpers import BAR
    from turbomace import load

    path, order, atoms = _polar_case(tmp_path)
    q, spin = atoms.info["total_charge"], atoms.info["total_spin"]
    prec = "fp32" if variant == "metal" else "fp64"
    tol_e, tol_f, tol_p, rel_p = _TOLS[prec]
    tm = load(path, device={"cpu": "cpu", "metal": "metal"}.get(variant, "cuda"), precision=prec)
    if variant == "metal":
        tol_e, tol_f, tol_p, rel_p = _metal_polar_bounds(path, atoms, tm)
    ref = tm.compute(atoms)
    neutral = atoms.copy()
    neutral.info.update(total_charge=0.0, total_spin=1.0)
    assert abs(tm.compute(neutral)["energy"] - ref["energy"]) > 1e-4  # the keywords matter
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    for n in (1, 2) if variant in ("plain", "staged") else (1, 2, 4):
        out = run_lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision {prec} charge {q} spin {spin} {extra}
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
        assert abs(vals[1] - E) / len(atoms) < tol_e * se, (n, vals[1], E)
        assert abs(vals[8] - E) / len(atoms) < tol_e * se, (n, "per-atom energies", vals[8], E)
        assert np.abs(fl - F).max() < tol_f * sf, (n, np.abs(fl - F).max(), sf)
        dp = np.abs(np.array(vals[2:8]) - p_ref).max()
        assert dp < max(tol_p, rel_p * np.abs(p_ref).max()), (n, dp, np.abs(p_ref).max())


def test_lammps_polar_keywords_on_the_cpu(tmp_path, model_path):
    """What the plugin decides for the polar keywords: charge, spin and efield are refused for a model
    that is not polar, a spin multiplicity below 1 is refused, and efield needs three values."""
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
            ("plain.lmp", model_path(), "charge 1.0", "H C O", "apply to polar models"),
            ("plain.lmp", model_path(), "efield 0 0 0.1", "H C O", "apply to polar models"),
            ("data.lmp", path, "efield 0 0.1", " ".join(order), "efield needs three values"),
            ("data.lmp", path, "spin 0.5", " ".join(order), "spin is a multiplicity, at least 1"),
            ("plain.lmp", model_path(), "spin 0.5", "H C O", "spin is a multiplicity, at least 1")):
        rc, errors, log = run(data, model, keywords, elements)
        assert rc != 0 and any(message in l for l in errors), (keywords, errors or log[-3000:])


_BOUNDARY = {"crystal": "p p p", "slab": "p p f", "molecule": "f f f"}


@pytest.mark.parametrize("field", [None, (0.02, -0.01, 0.03)], ids=["nofield", "field"])
@pytest.mark.parametrize("kind", ["crystal", "slab", "molecule"])
@_variants("variant", ["plain", "cpu", "metal"])
def test_lammps_polar_boxes_and_field_match_turbomace(tmp_path, variant, kind, field):
    """A polar model in pair_style turbomace in a periodic, slab (p p f) and open (f f f) box, with and without
    an `efield` keyword (V/Angstrom), on the CUDA, the CPU and the Metal engine: total and per-atom energies and forces
    equal turbomace.compute on the same structure (its pbc from the boundary, the charge, spin and field as
    atoms.info), and the fully periodic pressure too. Open and slab boxes, a field, the CPU and the Metal engine run on
    one rank; the periodic box without a field on CUDA also on two. Metal runs fp32 against turbomace.compute on
    Metal; its bounds are 4x the larger fp32 error of Metal and the CPU engine against the CPU in fp64 on the same
    structure (floors 1e-6 per atom, 1e-5 for forces, 2 bar), as the synthetic polar model's energies (up to 3.6e3
    eV/atom) put Metal's own fp32 error at 1e-6 to 1e-5 of them."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from support.lammps_helpers import BAR
    from turbomace import load

    path, order, atoms = _polar_case(tmp_path, kind)
    q, spin = atoms.info["total_charge"], atoms.info["total_spin"]
    atoms.info["external_field"] = list(field or (0.0, 0.0, 0.0))
    precision = "fp32" if variant == "metal" else "fp64"
    # tolerances relative to the energy and force scales; pressure: an absolute floor (bar) and a relative bound
    tol_e, tol_f, tol_p, rel_p = 1e-10, 1e-9, 1e-6, 1e-9
    tm = load(path, device="metal" if variant == "metal" else reference_device(variant), precision=precision)
    if variant == "metal":  # the fp32 floor: Metal's and the CPU engine's fp32 errors against the CPU in fp64
        tol_e, tol_f, tol_p, rel_p = _metal_polar_bounds(path, atoms, tm)
    ref = tm.compute(atoms)
    if field:
        still = atoms.copy()
        still.info["external_field"] = [0.0, 0.0, 0.0]
        assert abs(tm.compute(still)["energy"] - ref["energy"]) > 1e-6  # the keyword matters
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    keywords = f"charge {q} spin {spin}" + (f" efield {field[0]} {field[1]} {field[2]}" if field else "")
    for n in (1, 2) if kind == "crystal" and variant == "plain" and not field else (1,):
        out = run_lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary {_BOUNDARY[kind]}
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision {precision} {keywords} {extra}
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
        if variant == "metal":
            assert "on the Metal GPU" in out, out[-2000:]
        vals = [float(v) for v in thermo_row(out, "Step")]
        fl = np.loadtxt(tmp_path / "f.dump", skiprows=9)
        fl = fl[np.argsort(fl[:, 0]), 1:4]
        se, sf = max(1.0, abs(E) / len(atoms)), max(1.0, np.abs(F).max())
        assert abs(vals[1] - E) / len(atoms) < tol_e * se, (n, vals[1], E)
        assert abs(vals[8] - E) / len(atoms) < tol_e * se, (n, "per-atom energies", vals[8], E)
        assert np.abs(fl - F).max() < tol_f * sf, (n, np.abs(fl - F).max(), sf)
        if kind == "crystal":
            dp = np.abs(np.array(vals[2:8]) - p_ref).max()
            assert dp < max(tol_p, rel_p * np.abs(p_ref).max()), (n, dp, np.abs(p_ref).max())


@_refusals({"cpu_slab_two_ranks": "cpu", "slab_two_ranks": "staged", "field_two_ranks": "staged",
            "no_per_atom_virials": "cpu"})
def test_lammps_polar_refusals(tmp_path, variant, case):
    """What stays refused. An open or slab box and a field run on one rank, on the CPU and CUDA alike
    (their sums need every atom on the rank), and a polar model has no per-atom virials."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    kind = "slab" if case in ("slab_two_ranks", "cpu_slab_two_ranks") else "crystal"
    path, order, atoms = _polar_case(tmp_path, kind)
    ranks = 1 if case == "no_per_atom_virials" else 2
    if case == "field_two_ranks":
        extra += " efield 0 0 0.1"
    more = ("compute s all stress/atom NULL virial\ndump d all custom 1 s.dump id c_s[1]\n"
            if case == "no_per_atom_virials" else "")
    script = f"""units metal
atom_style atomic
boundary {_BOUNDARY[kind]}
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision fp64 charge 0.0 spin 1.0 {extra}
pair_coeff * * {' '.join(order)}
{more}run 0
"""
    rc, log = run_lammps(tmp_path, ranks, script, RUN, check=False)
    errors = [l for l in log.splitlines() if "ERROR" in l]
    message = ("per-atom virials are not available for polar models" if case == "no_per_atom_virials"
               else "efield runs on one MPI rank" if case == "field_two_ranks" else "run on one MPI rank")
    assert rc != 0 and any(message in l for l in errors), errors or log[-3000:]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cpu_profile_bit_identical(tmp_path, monkeypatch, model_path, precision, ranks):
    """TM_LAMMPS_PROFILE=1 prints each rank's engine time record (CPU engines) when the pair style is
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


def _fold_case(tmp_path, small):
    """lammps_structure(), or (small) a sheared 2x2x2 diamond cell of 7.1 A, under cutoff + skin across: every
    atom then has several images of itself and of its neighbours among its ghosts."""
    from ase.build import bulk
    from ase.io import write

    atoms = lammps_structure()
    if small:
        atoms = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
        rng = np.random.default_rng(11)
        atoms.set_atomic_numbers(rng.choice((1, 6, 8), size=len(atoms)))
        cell = atoms.cell.array.copy()
        cell[1, 0] += 0.6  # xy tilt: a triclinic LAMMPS box
        cell[2, 0] += 0.4
        atoms.set_cell(cell, scale_atoms=True)
        atoms.rattle(0.08, seed=11)
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    return atoms


@pytest.mark.parametrize("small", [False, True], ids=["box", "small_triclinic"])
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cpu_fold_matches_halo_path(tmp_path, monkeypatch, model_path, precision, ranks, small):
    """The CPU pair style folds the ghosts that are periodic images of a rank's own atoms onto their owners
    (TM_LAMMPS_FOLD, the default; on one rank no ghost rows are left, on several only the other ranks' ghosts).
    Against the old path (TM_LAMMPS_FOLD=0, every ghost a row) over NPT steps with a changing triclinic box and
    neighbour-list rebuilds: energies, per-atom energy and per-atom virial sums, the virial and the final forces and
    per-atom virials, to rounding. The profile record shows the fold and its rows."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    model = model_path()
    atoms = _fold_case(tmp_path, small)
    script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
change_box all triclinic
plugin load {PLUGIN}
pair_style turbomace {model} precision {precision} {extra}
pair_coeff * * H C O
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 1500.0 3 mom yes rot no
timestep 0.0005
fix npt all npt temp 1500.0 1500.0 0.05 tri 0.0 0.0 0.2
compute vir all pressure NULL virial
compute pe all pe/atom
compute pesum all reduce sum c_pe
compute sa all stress/atom NULL virial
compute sasum all reduce sum c_sa[1] c_sa[2] c_sa[3] c_sa[4] c_sa[5] c_sa[6]
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] c_pesum c_sasum[1] c_sasum[4] xy
thermo_modify format float %.17g
thermo 5
run 30
write_dump all custom final.dump id fx fy fz c_sa[1] c_sa[2] c_sa[3] c_sa[4] c_sa[5] c_sa[6] modify sort id format float %.17g
"""
    rows, final, errs = {}, {}, {}
    for fold in ("0", "1"):
        monkeypatch.setenv("TM_LAMMPS_FOLD", fold)
        monkeypatch.setenv("TM_LAMMPS_PROFILE", "1")
        out, errs[fold] = run_lammps(tmp_path, ranks, script, RUN, stderr=True)
        lines = out.splitlines()
        i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["Step"])
        rows[fold] = np.array([[float(v) for v in l.split()] for l in lines[i + 1:]
                               if l.split() and l.split()[0].isdigit()])
        final[fold] = np.loadtxt(tmp_path / "final.dump", skiprows=9)
        builds = [l for l in lines if "Neighbor list builds" in l]
        assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2, builds
    assert rows["0"].shape == rows["1"].shape and len(rows["1"]) >= 6
    assert np.ptp(rows["1"][:, -1]) > 0  # the tilt moved: the images moved with the box
    rel = 1e-9 if precision == "fp64" else 2e-4
    for k in range(1, rows["1"].shape[1]):
        a, b = rows["0"][:, k], rows["1"][:, k]
        assert np.abs(a - b).max() <= rel * max(1.0, np.abs(a).max()), (k, np.abs(a - b).max(), np.abs(a).max())
    a, b = final["0"][:, 1:], final["1"][:, 1:]
    assert np.abs(a - b).max() <= rel * max(1.0, np.abs(a).max()), np.abs(a - b).max()
    # one record per rank; the fold's rows: the owned atoms only on one rank
    assert errs["1"].count("(images folded)") == ranks, errs["1"][-2000:]
    assert "(images folded)" not in errs["0"]
    if ranks == 1:
        rec = [l for l in errs["1"].splitlines() if "turbomace lammps profile" in l][0].split()
        assert rec[rec.index("rows") + 1] == str(len(atoms)) and rec[rec.index("ghosts") + 1] == "0", rec


@pytest.mark.parametrize("ranks", [1, 4])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cpu_near_pairs_match_the_whole_list(tmp_path, monkeypatch, model_path, precision, ranks):
    """The CPU pair style gives the engine the pairs of the LAMMPS list within the cutoff plus 0.5 A and chooses them
    anew when an atom has moved 0.25 A. Against all pairs of a list with a skin of 2 A (TM_LAMMPS_SKIN=2) over NPT steps
    of a hot triclinic box: energies, virials and the final forces and per-atom virials, to rounding. The profile record
    shows fewer edges, more graphs than list builds and, on several ranks, fewer ghosts to exchange."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    _fold_case(tmp_path, True)
    script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
change_box all triclinic
plugin load {PLUGIN}
pair_style turbomace {model_path()} precision {precision} {extra}
pair_coeff * * H C O
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
velocity all create 3000.0 3 mom yes rot no
timestep 0.0005
fix npt all npt temp 3000.0 3000.0 0.05 tri 0.0 0.0 0.2
compute vir all pressure NULL virial
compute sa all stress/atom NULL virial
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] xy
thermo_modify format float %.17g
thermo 1
run 40
write_dump all custom final.dump id fx fy fz c_sa[1] c_sa[2] c_sa[3] c_sa[4] c_sa[5] c_sa[6] modify sort id format float %.17g
"""
    monkeypatch.setenv("TM_LAMMPS_PROFILE", "1")
    rows, final, graphs, edges, ghosts, lists = {}, {}, {}, {}, {}, {}
    for skin in ("2", None):
        monkeypatch.delenv("TM_LAMMPS_SKIN", raising=False) if skin is None else monkeypatch.setenv("TM_LAMMPS_SKIN", skin)
        out, err = run_lammps(tmp_path, ranks, script, RUN, stderr=True)
        rows[skin] = np.array([[float(v) for v in l.split()] for l in out.splitlines()
                               if len(l.split()) == 9 and l.split()[0].isdigit()])
        final[skin] = np.loadtxt(tmp_path / "final.dump", skiprows=9)
        rec = [l.split() for l in err.splitlines() if "turbomace lammps profile" in l]
        assert len(rec) == ranks, err[-2000:]
        graphs[skin], edges[skin], ghosts[skin] = (sum(int(r[r.index(k) + 1]) for r in rec)
                                                   for k in ("builds", "edges", "ghosts"))
        lists[skin] = int([l for l in out.splitlines() if "Neighbor list builds" in l][-1].split("=")[1].split()[0])
    assert lists["2"] == lists[None] and graphs[None] > graphs["2"] and edges[None] < 0.8 * edges["2"], (lists, graphs, edges)
    assert ghosts[None] < 0.8 * ghosts["2"] if ranks > 1 else ghosts[None] == 0, ghosts
    assert rows[None].shape == rows["2"].shape == (41, 9)
    rel = 1e-9 if precision == "fp64" else 2e-4
    for a, b in [*zip(rows["2"].T, rows[None].T), (final["2"][:, 1:4], final[None][:, 1:4]), (final["2"][:, 4:], final[None][:, 4:])]:
        assert np.abs(a - b).max() <= rel * max(1.0, np.abs(a).max()), (np.abs(a - b).max(), np.abs(a).max())


@pytest.mark.parametrize("ranks", [1, 4])
def test_lammps_cpu_near_pairs_follow_the_atoms(tmp_path, monkeypatch, model_path, ranks):
    """Atoms that fly 0.8 A in random directions through a box that shrinks and shears, in 50 steps under a list with a
    skin of 5 A that LAMMPS never rebuilds: many pairs that the first choice left out come inside the cutoff, on several
    ranks with ghosts that were not exchanged before. Energy, forces and virial equal turbomace.compute on the positions
    and box of the step. On one rank the list has enough pairs for the threads to share them."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    from ase import Atoms, units
    from ase.io import write
    from ase.neighborlist import neighbor_list
    from support.lammps_helpers import BAR
    from turbomace import load

    atoms = lammps_structure()
    way = np.random.default_rng(3).normal(size=(len(atoms), 3))
    atoms.set_velocities(way / np.linalg.norm(way, axis=1)[:, None] * 0.8 / (50 * units.fs))
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True, velocities=True,
          units="metal")
    monkeypatch.setenv("TM_LAMMPS_PROFILE", "1")
    out, err = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
change_box all triclinic
plugin load {PLUGIN}
pair_style turbomace {model_path()} precision fp64 {extra}
pair_coeff * * H C O
neighbor 5.0 bin
neigh_modify every 1 delay 0 check yes one 20000 page 2000000
timestep 0.001
fix fly all nve/noforce
fix box all deform 20 x scale 1.02 z scale 0.95 xy delta 0.4 remap x
compute vir all pressure NULL virial
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] lx ly lz xy xz yz
thermo_modify format float %.17g
thermo 10
dump d all custom 10 f.*.dump id x y z fx fy fz
dump_modify d sort id format float %.17g
run 50
""", RUN, stderr=True)
    assert [l for l in out.splitlines() if "Neighbor list builds" in l][-1].split("=")[1].split()[0] == "0"
    rec = [l.split() for l in err.splitlines() if "turbomace lammps profile" in l]
    assert len(rec) == ranks and all(int(r[r.index("builds") + 1]) >= 3 for r in rec), err[-2000:]
    model = load(model_path(), device="cpu", precision="fp64")
    pairs = {}
    for row in np.array([[float(v) for v in l.split()] for l in out.splitlines()
                         if len(l.split()) == 14 and l.split()[0] in ("0", "10", "30", "50")]):  # the box changes after 20 and 40
        d = np.loadtxt(tmp_path / f"f.{int(row[0])}.dump", skiprows=9)
        lx, ly, lz, xy, xz, yz = row[8:]
        at = Atoms(atoms.numbers, d[:, 1:4], cell=[[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]], pbc=True)
        i, j, S = neighbor_list("ijS", at, model.r_max + 0.5 * (row[0] == 0))  # the atoms keep their images
        pairs[int(row[0])] = {*zip(i.tolist(), j.tolist(), map(tuple, S.tolist()))}
        ref = model.compute(at)
        F, S = np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
        p = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
        assert abs(row[1] - float(np.sum(ref["energy"]))) < 1e-10 * len(at) * max(1.0, abs(row[1]) / len(at)), row[0]
        assert np.abs(d[:, 4:7] - F).max() < 1e-10 * max(1.0, np.abs(F).max()), row[0]
        assert np.abs(row[2:8] - p).max() < max(1e-6, 1e-11 * np.abs(p).max()), (row[0], row[2:8], p)
    assert sorted(pairs) == [0, 10, 30, 50] and len(pairs[50] - pairs[0]) > 100


def _cuda_fold_script(plugin, model, precision, extra, case, atom_virials):
    """NPT with rebuilds in the box of `case`; the thermo columns are the energy, the virial and the reduced sums."""
    slab = case == "slab"
    sa = ("compute sa all stress/atom NULL virial\n"
          "compute sasum all reduce sum c_sa[1] c_sa[2] c_sa[3] c_sa[4] c_sa[5] c_sa[6]\n") if atom_virials else ""
    return f"""units metal
atom_style atomic
boundary p p {"f" if slab else "p"}
atom_modify map array
read_data data.lmp
{"" if slab else "change_box all triclinic"}
plugin load {plugin}
pair_style turbomace {model} precision {precision} {extra}
pair_coeff * * H C O
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 1500.0 3 mom yes rot no
timestep 0.0005
fix npt all npt temp 1500.0 1500.0 0.05 {"x 0.0 0.0 0.2 y 0.0 0.0 0.2" if slab else "tri 0.0 0.0 0.2"}
compute vir all pressure NULL virial
compute pe all pe/atom
compute pesum all reduce sum c_pe
{sa}thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] c_pesum {"c_sasum[1] c_sasum[4]" if sa else ""} lx
thermo_modify format float %.17g
thermo 5
run 30
write_dump all custom final.dump id fx fy fz {"c_sa[1] c_sa[2] c_sa[3] c_sa[4] c_sa[5] c_sa[6]" if sa else ""} modify sort id format float %.17g
"""


def _cuda_fold_case(tmp_path, case):
    if case != "slab":
        return _fold_case(tmp_path, case == "small_triclinic")
    from ase.io import write

    atoms = lammps_structure()
    atoms.center(vacuum=6.0, axis=2)
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    return atoms


def _compare_switch(tmp_path, monkeypatch, switch, ranks, script, run, precision, logs=None):
    """Runs `script` with the environment variable `switch` at 0 and 1 and compares the thermo rows and the final dump
    to rounding. Returns both error streams (the profile records), and puts the outputs in `logs`."""
    rows, final, errs = {}, {}, {}
    monkeypatch.setenv("TM_LAMMPS_PROFILE", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    for on in ("0", "1"):
        monkeypatch.setenv(switch, on)
        out, errs[on] = run_lammps(tmp_path, ranks, script, run, stderr=True)
        if logs is not None:
            logs[on] = out
        lines = out.splitlines()
        i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["Step"])
        rows[on] = np.array([[float(v) for v in l.split()] for l in lines[i + 1:]
                             if l.split() and l.split()[0].isdigit()])
        final[on] = np.loadtxt(tmp_path / "final.dump", skiprows=9)
        builds = [l for l in lines if "Neighbor list builds" in l]
        assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2, builds
    assert rows["0"].shape == rows["1"].shape and len(rows["1"]) >= 6
    assert np.ptp(rows["1"][:, -1]) > 0  # the box moved, and the images with it
    rel = 1e-9 if precision == "fp64" else 2e-4
    for k in range(1, rows["1"].shape[1]):
        a, b = rows["0"][:, k], rows["1"][:, k]
        assert np.abs(a - b).max() <= rel * max(1.0, np.abs(a).max()), (k, np.abs(a - b).max(), np.abs(a).max())
    a, b = final["0"][:, 1:], final["1"][:, 1:]
    assert np.abs(a - b).max() <= rel * max(1.0, np.abs(a).max()), np.abs(a - b).max()
    return errs


@pytest.mark.parametrize("case", ["box", "small_triclinic", "slab"])
@_variants("variant,ranks", [("staged", 1), ("kk_staged", 1), ("staged", 2), ("kk_staged", 2)])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cuda_fold_matches_halo_path(tmp_path, monkeypatch, model_path, precision, variant, ranks, case):
    """On one rank the CUDA pair styles fold every ghost onto its owner and run without a halo (TM_LAMMPS_FOLD, the
    default); with ghosts of other ranks they keep the halo, and the convolutions run on the owned rows as a whole
    graph (TM_HALO_WHOLE). Each against its switch at 0 over NPT steps with neighbour-list rebuilds in a box several
    cutoffs wide, a small sheared one with several images of each atom, and a slab: energies, per-atom energies and
    virials, the virial and the final forces, to rounding. On the default path, not the suite's TM_DETERMINISTIC=1."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    model = model_path()
    atoms = _cuda_fold_case(tmp_path, case)
    script = _cuda_fold_script(PLUGIN, model, precision, extra, case, atom_virials=not variant.startswith("kk"))
    switch = "TM_LAMMPS_FOLD" if ranks == 1 else "TM_HALO_WHOLE"
    monkeypatch.setenv("TM_LAMMPS_SEARCH", "0")
    errs = _compare_switch(tmp_path, monkeypatch, switch, ranks, script, RUN, precision)
    assert "(images folded)" not in errs["0"]
    rec = [l.split() for l in errs["1"].splitlines() if f"turbomace lammps profile] cuda-{precision}" in l]
    assert len(rec) == ranks, errs["1"][-2000:]
    if ranks == 1:
        assert "(images folded)" in errs["1"] and rec[0][rec[0].index("rows") + 1] == str(len(atoms)), rec
        assert int(rec[0][rec[0].index("builds") + 1]) < int(rec[0][rec[0].index("calls") + 1]), rec
    else:
        assert "(images folded)" not in errs["1"]


@pytest.mark.parametrize("case", ["box", "small_triclinic", "slab"])
@_variants("variant,ranks", [("staged", 1), ("kk_staged", 1), ("staged", 2), ("kk_staged", 2)])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cuda_search_matches_lammps_lists(tmp_path, monkeypatch, model_path, precision, variant, ranks, case):
    """The engine's own neighbour search (TM_LAMMPS_SEARCH=1, the default) against the LAMMPS
    lists: the same energies, virials and forces to rounding over NPT steps with rebuilds, and the same number of
    pairs, with no list requested from LAMMPS."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    _cuda_fold_case(tmp_path, case)
    script = _cuda_fold_script(PLUGIN, model_path(), precision, extra, case, atom_virials=not variant.startswith("kk"))
    errs = _compare_switch(tmp_path, monkeypatch, "TM_LAMMPS_SEARCH", ranks, script, RUN, precision)
    tag = f"turbomace lammps profile] cuda-{precision}"
    recs = {k: [l for l in v.splitlines() if tag in l] for k, v in errs.items()}
    assert len(recs["0"]) == len(recs["1"]) == ranks, errs["1"][-2000:]
    assert all("(searched)" in l for l in recs["1"]) and not any("(searched)" in l for l in recs["0"]), recs
    assert all(("(images folded)" in l) == (ranks == 1) for l in recs["1"]), recs
    edges = {k: sum(int(l.split()[l.split().index("edges") + 1]) for l in v) for k, v in recs.items()}
    assert abs(edges["1"] - edges["0"]) <= 1e-3 * edges["0"], edges  # (the trajectories differ by rounding)


@_variants("variant,ranks", [("staged", 2), ("kk_staged", 2), ("staged", 4)])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lammps_cuda_halo_from_gpu_to_gpu(tmp_path, monkeypatch, model_path, precision, variant, ranks):
    """The ranks of one machine copy the halo from each other's GPU memory (TM_LAMMPS_PEER) as through host memory, over
    NPT steps with rebuilds and a growing halo."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    _cuda_fold_case(tmp_path, "box")
    script = _cuda_fold_script(PLUGIN, model_path(), precision, extra, "box", atom_virials=variant == "staged")
    logs = {}
    _compare_switch(tmp_path, monkeypatch, "TM_LAMMPS_PEER", ranks, script, RUN, precision, logs)
    assert "host-staged MPI exchange" in logs["0"]
    if "GPU to GPU exchange" not in logs["1"]:
        pytest.skip("the processes cannot map each other's GPU memory here")


@_variants("variant", ["staged", "kk_staged"])
def test_lammps_cuda_search_keeps_exclusions(tmp_path, monkeypatch, model_path, variant):
    """A LAMMPS list that leaves pairs out (neigh_modify exclude) is used by default too, and the next run without
    exclusions searches: each energy equals the one with TM_LAMMPS_SEARCH=0."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    _cuda_fold_case(tmp_path, "box")
    monkeypatch.setenv("TM_LAMMPS_PROFILE", "1")
    energies = {}
    for on in ("0", "1"):
        if on == "0":
            monkeypatch.setenv("TM_LAMMPS_SEARCH", "0")
        else:
            monkeypatch.delenv("TM_LAMMPS_SEARCH")
        out, err = run_lammps(tmp_path, 1, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model_path()} precision fp64 {extra}
pair_coeff * * H C O
neigh_modify exclude type 1 3
thermo_style custom step pe
thermo_modify format float %.15g
run 0
neigh_modify exclude none
run 0
""", RUN, stderr=True)
        lines = [l.split() for l in out.splitlines()]
        energies[on] = [float(lines[i + 1][1]) for i, l in enumerate(lines) if l == ["Step", "PotEng"]]
        assert ("(searched)" in err) == (on == "1")
    assert len(energies["1"]) == 2 and abs(energies["1"][0] - energies["1"][1]) > 1e-3
    np.testing.assert_allclose(energies["1"], energies["0"], rtol=0, atol=1e-7)


@_variants("variant", ["staged", "kk_staged"])
def test_lammps_cuda_ghosts_bring_an_element(tmp_path, monkeypatch, model_path, variant):
    """Two ranks that own different elements (H and C on one, O on the other): each sees an element only on its
    ghosts. Energy and forces equal turbomace.compute, on the default path (not TM_DETERMINISTIC=1)."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    from ase.io import write
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    atoms.wrap()
    left = atoms.positions[:, 0] < 0.5 * atoms.cell[0, 0]
    atoms.numbers[left] = np.where(atoms.numbers[left] == 8, 6, atoms.numbers[left])
    atoms.numbers[~left] = 8
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref = load(model, device="cuda", precision="fp64").compute(atoms)
    out = run_lammps(tmp_path, 2, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
processors 2 1 1
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 split.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
""", RUN)
    E, F = float(np.sum(ref["energy"])), np.asarray(ref["forces"])
    e = _energy_rows(out)[0][1]
    assert abs(e - E) / len(atoms) < 1e-9 * max(1.0, abs(E) / len(atoms)), (e, E)
    assert np.abs(_forces_dump(tmp_path, "split.dump") - F).max() < 1e-9 * max(1.0, np.abs(F).max())


@pytest.mark.parametrize("ranks", [1, 2])
def test_lammps_log_names_the_library_build(tmp_path, model_path, ranks):
    """The screen and log.lammps each have one line with the version and commit of libturbomace_lammps, above the
    start-up line of the model."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    model = model_path()
    _fold_case(tmp_path, False)
    out = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp32 {extra}
pair_coeff * * H C O
run 0
""", RUN)
    for text in (out, (tmp_path / "log.lammps").read_text()):
        lines = text.splitlines()
        at = [i for i, l in enumerate(lines) if re.fullmatch(r"TurboMACE \S+ \(commit (\w{8}|unknown)(, modified)?\)", l)]
        assert len(at) == 1 and lines[at[0] + 1].startswith(f"TurboMACE: {model} "), text


def test_lammps_cpu_isa_variants(tmp_path, monkeypatch, model_path):
    """On x86-64 Linux libturbomace_lammps loads the newest ISA variant of its CPU engines the CPU runs
    (libturbomace_lammps_v4.so / _v3.so beside it) and names it in the start-up line; TM_ISA=base keeps the portable
    build. The builds agree to fp64 rounding. Skipped where the library has no variants (macOS, arm64, a
    TURBOMACE_LAMMPS_MARCH build)."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    model = model_path()
    _fold_case(tmp_path, False)
    script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
compute vir all pressure NULL virial
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.17g
run 0
write_dump all custom f.dump id fx fy fz modify sort id format float %.17g
"""
    logs, vals, forces = {}, {}, {}
    for isa in ("auto", "base"):
        monkeypatch.setenv("TM_ISA", isa)
        logs[isa] = run_lammps(tmp_path, 1, script, RUN)
        vals[isa] = np.array([float(v) for v in thermo_row(logs[isa], "Step")[1:]])
        forces[isa] = np.loadtxt(tmp_path / "f.dump", skiprows=9)[:, 1:]
    line = [l for l in logs["auto"].splitlines() if "on the CPU" in l][0]
    if "x86-64-v" not in line:
        pytest.skip(f"no ISA variant loaded here: {line}")
    assert "(x86-64 portable engine)" in [l for l in logs["base"].splitlines() if "on the CPU" in l][0]
    assert np.abs(vals["auto"] - vals["base"]).max() <= 1e-10 * max(1.0, np.abs(vals["base"]).max())
    assert np.abs(forces["auto"] - forces["base"]).max() <= 1e-10 * max(1.0, np.abs(forces["base"]).max())


@_variants("variant,peer", [(v, "0") for v in ALL] + [("staged", "1")])
def test_lammps_md_with_rebuilds_matches_turbomace(tmp_path, monkeypatch, model_path, variant, peer):
    """NVE with neighbour-list rebuilds every few steps on two ranks (atoms migrate, the ghosts and the exchanged
    rows, images of own rows and MPI peers, change): the final forces equal turbomace.compute on the final
    positions, through host memory and with the halo copied from GPU to GPU (``peer``)."""
    monkeypatch.setenv("TM_LAMMPS_PEER", peer)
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
    if variant == "staged" and peer == "0":
        assert "host-staged MPI exchange" in out
    d = np.loadtxt(tmp_path / "final.dump", skiprows=9)
    numbers = np.array([(1, 6, 8)[int(t) - 1] for t in d[:, 1]])
    final = Atoms(numbers=numbers, positions=d[:, 2:5], cell=atoms.cell, pbc=True)
    ref = load(model, device=reference_device(variant), precision="fp64").compute(final)
    assert np.abs(np.asarray(ref["forces"]) - d[:, 5:8]).max() < 1e-9


# ---- pair-style edge cases ----

_HEAD = "units metal\natom_style atomic\nboundary p p p\natom_modify map array\n"


NEIGH = "neigh_modify one 20000 page 2000000\n"  # D3 has a 12 A cutoff: long neighbour lists


def _energy_rows(out):
    """The (step, pe) rows of every thermo table in a log."""
    rows = []  # a run prints its last step twice (the setup row and the end-of-run row)
    for line in out.splitlines():
        w = line.split()
        if len(w) == 2 and w[0].isdigit():
            try:
                row = (int(w[0]), float(w[1]))
            except ValueError:
                continue
            if not rows or rows[-1] != row:
                rows.append(row)
    return rows

def _forces_dump(tmp_path, name="f.dump"):
    d = np.loadtxt(tmp_path / name, skiprows=9, ndmin=2)
    return d[np.argsort(d[:, 0]), 1:4]


def _errors(log):
    return [l for l in log.splitlines() if "ERROR" in l]


def _model_zs(tmp_path, zs, name):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / name)
    export_model(make_model(zs=zs)).save(path)
    return path


@_variants("variant", ALL)
def test_lammps_type_change_without_a_rebuild(tmp_path, model_path, variant):
    """Atom types set between two steps with no neighbour-list rebuild (what fix sgcmc does from post_force) change
    the energy at once: the species are compared on every call, not only at a rebuild. A shrink-wrapped box on one
    rank has no ghosts, whose types LAMMPS would not refresh after `set`; the neighbour list is rebuilt only every
    1000 steps and `run 1 pre no` skips the setup, so a stale species gives dE = 0."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    atoms.pbc = False
    atoms.center(vacuum=3.0)
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    out = run_lammps(tmp_path, 1, f"""units metal
atom_style atomic
boundary s s s
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
neighbor 2.0 bin
neigh_modify every 1000 delay 1000 check no
thermo_style custom step pe
thermo_modify format float %.15g
thermo 1
run 0
group g id <= 20
set group g type 3
run 1 pre no
set group g type 1
run 1 pre no
""", RUN)
    rows = _energy_rows(out)
    assert [s for s, _ in rows] == [0, 1, 2], rows
    tm = load(model, device="cpu", precision="fp64")
    numbers = atoms.numbers.copy()
    expected = []
    for z in (None, 8, 1):
        if z is not None:
            numbers[:20] = z
        ref = atoms.copy()
        ref.numbers = numbers
        expected.append(float(np.sum(tm.compute(ref)["energy"])))
    assert abs(expected[1] - expected[0]) > 1e-3  # the flips matter
    for (_, e), ref in zip(rows, expected):
        assert abs(e - ref) / len(atoms) < 1e-9 * max(1.0, abs(ref) / len(atoms)), (rows, expected)


@_variants("variant", ["cpu", "staged", "kk_staged"])
def test_lammps_requires_units_metal(tmp_path, model_path, variant):
    """Under another unit style the energies would be eV labelled as kcal/mol: the pair style refuses."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write

    write(tmp_path / "data.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)
    rc, log = run_lammps(tmp_path, 1, f"""units real
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model_path()} precision fp64 {extra}
pair_coeff * * H C O
run 0
""", RUN, check=False)
    assert rc != 0 and any("needs units metal" in l for l in _errors(log)), _errors(log) or log[-3000:]


def _hybrid_run(tmp_path, n, pair_lines, run, plugin, data="data.lmp", tag="x", more=""):
    """Energy and forces of a run 0 with the given pair_style/pair_coeff lines: (pe, forces by atom id)."""
    out = run_lammps(tmp_path, n, _HEAD + f"""{more}read_data {data}
plugin load {plugin}
{pair_lines}
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 {tag}.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
""", run)
    return _energy_rows(out)[0][1], _forces_dump(tmp_path, f"{tag}.dump")

@pytest.mark.parametrize("ranks", [1, 2])
@_variants("variant", ["cpu", "staged", "kk"])
def test_lammps_hybrid_with_null_types(tmp_path, model_path, variant, ranks):
    """pair_style hybrid: TurboMACE takes types 1 and 2 (H, C) with `pair_coeff * * turbomace H C NULL` and
    Lennard-Jones the O atoms and every pair with one. The O atoms are neither receivers nor senders of the model
    (no edges, no E0, no energy): the sum equals the model's energy and forces on the H/C atoms alone (turbomace.compute
    without the O atoms) plus the LJ run on its own."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    keep = atoms.numbers != 8
    tm = load(model, device="cpu", precision="fp64")
    ref = tm.compute(atoms[keep])
    f_ref = np.zeros((len(atoms), 3))
    f_ref[keep] = np.asarray(ref["forces"])
    e_ref = float(np.sum(ref["energy"]))
    lj = "pair_coeff 1 3 lj/cut 0.02 2.0\npair_coeff 2 3 lj/cut 0.03 2.2\npair_coeff 3 3 lj/cut 0.05 2.4\n"
    e_lj, f_lj = _hybrid_run(tmp_path, 1, "pair_style lj/cut 5.0\npair_coeff * * 0.0 2.0\n" + lj.replace("lj/cut ", ""),
                             RUN, PLUGIN, tag="lj")
    e, f = _hybrid_run(tmp_path, ranks, f"""pair_style hybrid turbomace {model} precision fp64 {extra} lj/cut 5.0
pair_coeff * * turbomace H C NULL
{lj}""", RUN, PLUGIN, tag="hy")
    assert abs(e - (e_ref + e_lj)) / len(atoms) < 1e-9, (e, e_ref, e_lj)
    sf = max(1.0, np.abs(f_ref + f_lj).max())
    assert np.abs(f - (f_ref + f_lj)).max() < 1e-8 * sf, np.abs(f - (f_ref + f_lj)).max()


@_variants("variant", ["cpu"])
def test_lammps_null_types_need_hybrid(tmp_path, model_path, variant):
    """Without pair_style hybrid every type needs a model element: LAMMPS refuses the NULL type."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write

    write(tmp_path / "data.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)
    rc, log = run_lammps(tmp_path, 1, _HEAD + f"""read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {model_path()} precision fp64 {extra}
pair_coeff * * H C NULL
run 0
""", RUN, check=False)
    assert rc != 0 and any("pair coeffs are not set" in l for l in _errors(log)), _errors(log) or log[-3000:]


@pytest.mark.parametrize("ranks", [2, 3, 4])
@pytest.mark.parametrize("partner", ["lj", "d3"])
def test_lammps_hybrid_overlay_on_several_ranks(tmp_path, model_path, partner, ranks):
    """pair_style hybrid/overlay with a second style over every pair (Lennard-Jones, or D3 dispersion) on 2 to 4 ranks
    (Symmetrix-XL overran LAMMPS's communication buffers there; the pair style does its own exchange): the sum of the
    model's energy and forces (turbomace.compute) and the partner's one-rank run."""
    PLUGIN, RUN, extra = lammps_variant("cpu")
    from ase.io import write
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref = load(model, device="cpu", precision="fp64").compute(atoms)
    if partner == "lj":
        style, alone, overlay = "lj/cut 5.0", "pair_coeff * * 0.02 2.2\n", "pair_coeff * * lj/cut 0.02 2.2\n"
    else:
        style, alone = "dispersion/d3 bj pbe 12.0 10.0", "pair_coeff * * H C O\n"
        overlay = "pair_coeff * * dispersion/d3 H C O\n"
    rc, log = run_lammps(tmp_path, 1, _HEAD + NEIGH + f"read_data data.lmp\npair_style {style}\n{alone}run 0\n", RUN, check=False)
    if rc != 0 and "Unrecognized pair style" in log:
        pytest.skip(f"this LAMMPS has no pair style {style.split()[0]}")
    e_p, f_p = _hybrid_run(tmp_path, 1, f"pair_style {style}\n{alone}", RUN, PLUGIN, tag="p", more=NEIGH)
    e, f = _hybrid_run(tmp_path, ranks, f"""pair_style hybrid/overlay turbomace {model} precision fp64 {extra} {style}
pair_coeff * * turbomace H C O
{overlay}""", RUN, PLUGIN, tag="ov", more=NEIGH)
    e_ref = float(np.sum(ref["energy"])) + e_p
    f_ref = np.asarray(ref["forces"]) + f_p
    assert abs(e - e_ref) / len(atoms) < 1e-9, (e, e_ref)
    assert np.abs(f - f_ref).max() < 1e-8 * max(1.0, np.abs(f_ref).max()), np.abs(f - f_ref).max()


@_variants("variant", ["cpu", "staged"])
def test_lammps_model_load_failure_is_reported_by_every_rank(tmp_path, variant):
    """A model file that cannot be read fails alike on every rank: error->all, one `ERROR:` line and a normal exit.
    error->one would be `ERROR on proc N` and an MPI abort (fatal for the library interface, and the other ranks
    would wait)."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write

    write(tmp_path / "data.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)
    rc, log = run_lammps(tmp_path, 2, _HEAD + f"""read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {tmp_path / 'missing.tmace'} precision fp64 {extra}
""", RUN, check=False)
    errors = _errors(log)
    assert rc != 0 and any("loading" in l and "failed" in l for l in errors), errors or log[-3000:]
    assert not any("ERROR on proc" in l for l in errors), errors


@_variants("variant", ["cpu", "staged", "kk_staged"])
def test_lammps_reissued_pair_style_follows_the_new_models_elements(tmp_path, model_path, variant):
    """pair_style again after pair_coeff reloads the model and keeps the coefficients: the species follow each type's
    element in the new model's order (O H C here, not H C O), and an element the new model lacks is an error."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write
    from turbomace import load

    first = model_path()
    second = _model_zs(tmp_path, (8, 6, 1), "ohc.tmace")
    third = _model_zs(tmp_path, (1, 6), "hc.tmace")
    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    head = _HEAD + f"""read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {first} precision fp64 {extra}
pair_coeff * * H C O
pair_style turbomace {{}} precision fp64 {extra}
"""
    out = run_lammps(tmp_path, 1, head.format(second) + "thermo_style custom step pe\nthermo_modify format float %.15g\nrun 0\n",
                     RUN)
    e = _energy_rows(out)[0][1]
    ref = float(np.sum(load(second, device="cpu", precision="fp64").compute(atoms)["energy"]))
    assert abs(e - ref) / len(atoms) < 1e-9 * max(1.0, abs(ref) / len(atoms)), (e, ref)
    rc, log = run_lammps(tmp_path, 1, head.format(third) + "run 0\n", RUN, check=False)
    assert rc != 0 and any("not in model" in l for l in _errors(log)), _errors(log) or log[-3000:]


def _cluster_data(tmp_path, atoms):
    """A non-periodic cluster at the low-x end of a box four times as long: with `processors 4 1 1` the first rank owns
    every atom, the second has ghosts only, the others neither atoms nor ghosts."""
    from ase.io import write

    pos = atoms.positions - atoms.positions.min(0) + 1.0
    far = pos.max(0) + 1.0
    box = atoms.copy()
    box.set_cell([4 * far[0], far[1], far[2]])
    box.positions = pos
    box.pbc = False
    write(tmp_path / "cluster.lmp", box, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    return box


@_variants("variant,ranks", [("cpu", 4), ("cpu", 2), ("plain", 2), ("staged", 2), ("kk", 2)])
def test_lammps_ranks_without_atoms(tmp_path, model_path, variant, ranks):
    """Ranks that own no atoms: one with ghosts only (nlocal = 0), and with 4 ranks two with neither atoms nor ghosts
    (N = 0, no edges). The energy and forces equal turbomace.compute of the cluster."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from turbomace import load

    model = model_path()
    box = _cluster_data(tmp_path, lammps_structure())
    ref = load(model, device="cpu", precision="fp64").compute(box)
    out = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary f f f
atom_modify map array
processors {ranks} 1 1
read_data cluster.lmp
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
thermo_style custom step pe
thermo_modify format float %.15g
dump d all custom 1 c.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
""", RUN)
    e = _energy_rows(out)[0][1]
    f = _forces_dump(tmp_path, "c.dump")
    E, F = float(np.sum(ref["energy"])), np.asarray(ref["forces"])
    assert abs(e - E) / len(box) < 1e-9 * max(1.0, abs(E) / len(box)), (e, E)
    assert np.abs(f - F).max() < 1e-7 * max(1.0, np.abs(F).max())


@_variants("variant,ranks", [("cpu", 1), ("cpu", 2), ("staged", 1), ("staged", 2), ("kk", 1), ("kk", 2)])
def test_lammps_box_created_without_atoms(tmp_path, model_path, variant, ranks):
    """A first run of a box with no atoms (zero energy), then atoms created in it and a second run: the energy equals
    turbomace.compute."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase import Atoms
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    atoms.wrap()
    sub = atoms[:48]
    L = float(atoms.cell[0, 0])  # Python floats: NumPy 2's repr of np.float64 is "np.float64(...)"
    create = "".join(f"create_atoms {(1, 6, 8).index(int(z)) + 1} single {float(x)!r} {float(y)!r} {float(w)!r} "
                     "units box\n" for z, (x, y, w) in zip(sub.numbers, sub.positions))
    out = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
region box block 0 {L!r} 0 {L!r} 0 {L!r}
create_box 3 box
mass * 12.0
plugin load {PLUGIN}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
thermo_style custom step pe
thermo_modify format float %.15g
run 0
{create}run 0
""", RUN)
    rows = _energy_rows(out)
    assert len(rows) == 2 and rows[0][1] == 0.0, rows
    ref = Atoms(numbers=sub.numbers, positions=sub.positions, cell=atoms.cell, pbc=True)
    E = float(np.sum(load(model, device="cpu", precision="fp64").compute(ref)["energy"]))
    assert abs(rows[1][1] - E) / len(sub) < 1e-9 * max(1.0, abs(E) / len(sub)), (rows, E)


# ---------------------------------------------------------------------------------------------- MACELES


@pytest.fixture(scope="module")
def les_path(tmp_path_factory):
    """A synthetic MACELES model (fp64 export; needs the les package and mace-torch >= 0.3.17), saved once."""
    import torch

    try:
        import les  # noqa: F401
        from mace.modules.extensions import MACELES  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"MACELES oracle unavailable ({exc})")
    from turbomace._testing import make_les_model
    from turbomace.export.mace_export import export_model

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        program = export_model(make_les_model(seed=3))
    finally:
        torch.set_default_dtype(old)
    path = tmp_path_factory.mktemp("les") / "les.tmace"
    program.save(str(path))
    return str(path)


def _les_case(tmp_path, kind):
    """A MACELES structure, its LAMMPS data file and the structure as LAMMPS reads it back: "crystal"
    (lammps_structure(), periodic, 216 atoms), "slab" (the same, open along z) or "molecule" (open, in a box)."""
    from ase.build import molecule
    from ase.data import atomic_numbers
    from ase.io import read, write

    if kind == "molecule":
        atoms, pbc = molecule("CH3OH"), (False, False, False)
        atoms.center(vacuum=8.0)
    else:
        atoms = lammps_structure()
        pbc = (True, True, kind == "crystal")
        if kind == "slab":
            atoms.pbc = pbc
            atoms.center(vacuum=5.0, axis=2)
    order = ["H", "C", "O"]
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=order, masses=True)
    seen = read(tmp_path / "data.lmp", format="lammps-data", atom_style="atomic",
                Z_of_type={i + 1: atomic_numbers[s] for i, s in enumerate(order)})
    seen.pbc = pbc
    seen.wrap()
    return order, seen


def _les_run(tmp_path, n, PLUGIN, RUN, path, boundary, keywords, more="", precision="fp64"):
    return run_lammps(tmp_path, n, f"""units metal
atom_style atomic
boundary {boundary}
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision {precision} {keywords}
pair_coeff * * H C O
compute vir all pressure NULL virial
compute pe all pe/atom
compute pesum all reduce sum c_pe
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] c_pesum
thermo_modify format float %.15g
dump d all custom 1 f.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
{more}""", RUN)


def _les_check(tmp_path, out, atoms, ref, what, periodic=True, dump="f.dump", precision="fp64"):
    from support.lammps_helpers import BAR

    tol_e, tol_f, tol_p, rel_p = _TOLS[precision]
    E, F = float(np.sum(ref["energy"])), np.asarray(ref["forces"])
    lines = out.splitlines()
    last = [k for k, l in enumerate(lines) if l.split()[:1] == ["Step"]][-1]  # the last run's thermo row
    vals = [float(v) for v in lines[last + 1].split()]
    fl = np.loadtxt(tmp_path / dump, skiprows=9)
    fl = fl[np.argsort(fl[:, 0]), 1:4]
    se, sf = max(1.0, abs(E) / len(atoms)), max(1.0, np.abs(F).max())
    assert abs(vals[1] - E) / len(atoms) < tol_e * se, (what, vals[1], E)
    assert abs(vals[8] - E) / len(atoms) < tol_e * se, (what, "per-atom energies", vals[8], E)
    assert np.abs(fl - F).max() < tol_f * sf, (what, np.abs(fl - F).max(), sf)
    if periodic:
        S = np.asarray(ref["stress"]).reshape(3, 3)
        p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
        dp = np.abs(np.array(vals[2:8]) - p_ref).max()
        assert dp < max(tol_p, rel_p * np.abs(p_ref).max()), (what, dp, np.abs(p_ref).max())


@pytest.mark.parametrize("kind", ["crystal", "molecule"])
@_variants("variant", ["plain", "staged", "cpu", "metal"])
def test_lammps_maceles_matches_turbomace(tmp_path, les_path, variant, kind):
    """A MACELES model in pair_style turbomace: total and per-atom energies, forces and the periodic pressure
    equal turbomace.compute in a periodic (p p p) and an open (f f f) box. The periodic box also runs on several ranks
    (CUDA: two; the CPU in fp64 and Metal in fp32: two and four): the latent Ewald op's structure factors are each
    rank's owned atoms all-reduced over the ranks, as for the polar models; open boxes run on one rank with the
    ghosts folded onto their owners. A rescaled box (remap, other reciprocal-vector counts) is evaluated afresh."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from turbomace import load

    order, atoms = _les_case(tmp_path, kind)
    prec = "fp32" if variant == "metal" else "fp64"
    tm = load(les_path, device="metal" if variant == "metal" else reference_device(variant), precision=prec)
    ref = tm.compute(atoms)
    assert abs(float(np.sum(ref["les_energy"]))) > 1e-3, "the long-range energy must matter in this test"
    periodic = kind == "crystal"
    ranks = ((1, 2) if variant in ("plain", "staged") else (1, 2, 4)) if periodic else (1,)
    for n in ranks:
        out = _les_run(tmp_path, n, PLUGIN, RUN, les_path, _BOUNDARY[kind], extra, precision=prec)
        _les_check(tmp_path, out, atoms, ref, (variant, kind, n), periodic, precision=prec)
    if periodic:
        scaled = atoms.copy()
        scaled.set_cell(atoms.cell.array * 1.02, scale_atoms=True)
        out = _les_run(tmp_path, 1, PLUGIN, RUN, les_path, _BOUNDARY[kind], extra,
                       "undump d\nchange_box all x scale 1.02 y scale 1.02 z scale 1.02 remap\n"
                       "dump d2 all custom 1 f2.dump id fx fy fz\ndump_modify d2 sort id format float %.15g\nrun 0\n",
                       precision=prec)
        _les_check(tmp_path, out, scaled, tm.compute(scaled), (variant, "scaled"), True, dump="f2.dump", precision=prec)


@_refusals({"kk": "kk", "charge": "staged", "slab": "staged", "cpu_open_two_ranks": "cpu",
            "open_two_ranks": "staged", "no_per_atom_virials": "cpu"})
def test_lammps_maceles_refusals(tmp_path, les_path, variant, case):
    """What a MACELES model refuses in LAMMPS, by name: turbomace/kk (KOKKOS), the polar keywords (charge,
    spin, efield), slab boxes (as turbomace.compute), open boxes on more than one rank (CUDA and the CPU), and
    per-atom virials (the k-space strain terms belong to no atom)."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    kind = {"slab": "slab", "open_two_ranks": "molecule", "cpu_open_two_ranks": "molecule"}.get(case, "crystal")
    order, atoms = _les_case(tmp_path, kind)
    ranks = 2 if case in ("cpu_open_two_ranks", "open_two_ranks") else 1
    keywords = extra + (" charge 1.0" if case == "charge" else "")
    more = ("compute s all stress/atom NULL virial\ndump d all custom 1 s.dump id c_s[1]\n"
            if case == "no_per_atom_virials" else "")
    script = f"""units metal
atom_style atomic
boundary {_BOUNDARY[kind]}
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {les_path} precision fp64 {keywords}
pair_coeff * * {' '.join(order)}
{more}run 0
"""
    rc, log = run_lammps(tmp_path, ranks, script, RUN, check=False)
    errors = [l for l in log.splitlines() if "ERROR" in l]
    message = {"kk": "does not run MACELES", "charge": "takes no charge, spin or efield",
               "slab": "periodic in all three directions or in none",
               "cpu_open_two_ranks": "MACELES models in a box that is not periodic",
               "open_two_ranks": "MACELES models in a box that is not periodic",
               "no_per_atom_virials": "per-atom virials are not available"}[case]
    assert rc != 0 and any(message in l for l in errors), errors or log[-3000:]


# ---- compute turbomace/timing ----

_TIMING = ("total", "graph", "h2d", "forward", "backward", "d2h", "comm_forward", "comm_reverse", "other", "imbalance",
           "calls", "rank")


def _timing_run(tmp_path, ranks, plugin, run, model, extra, timing):
    """NVE with neighbour-list rebuilds, thermo every 10 steps (pe and the virial at full precision, plus the timing
    vector when `timing`) and a force dump: the thermo rows and the dump text."""
    cols = " ".join(f"c_t[{k + 1}]" for k in range(len(_TIMING))) if timing else ""
    script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {plugin}
pair_style turbomace {model} precision fp64 {extra}
pair_coeff * * H C O
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 2000.0 7 mom yes rot no
timestep 0.0005
fix nve all nve
compute vir all pressure NULL virial
{"compute t all turbomace/timing" if timing else ""}
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6] {cols}
thermo_modify format float %.17g
thermo 10
dump d all custom 10 f.dump id fx fy fz
dump_modify d sort id format float %.17g
run 40
"""
    out = run_lammps(tmp_path, ranks, script, run)
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["Step"])
    rows = [l.split() for l in lines[i + 1:] if l.split() and l.split()[0].isdigit()]
    builds = [l for l in lines if "Neighbor list builds" in l]
    assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2, builds
    return rows, (tmp_path / "f.dump").read_text()


@pytest.mark.parametrize("ranks", [1, 2])
@_variants("variant", ["cpu", "staged", "plain", "kk"])
def test_lammps_timing_compute(tmp_path, model_path, variant, ranks):
    """compute turbomace/timing reports the time per pair call by stage, the slowest rank's breakdown adding up
    to its total, the calls since the last evaluation, no exchange on one rank and some on two, no host-device copies
    on the CPU; and it changes no result bit (energies, virial and forces over NVE steps with rebuilds are the same
    text with and without it)."""
    PLUGIN, RUN, extra = lammps_variant(variant)
    from ase.io import write

    model = model_path()
    write(tmp_path / "data.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)
    rows0, dump0 = _timing_run(tmp_path, ranks, PLUGIN, RUN, model, extra, timing=False)
    rows1, dump1 = _timing_run(tmp_path, ranks, PLUGIN, RUN, model, extra, timing=True)
    if variant == "kk":
        # turbomace/kk is not bit-reproducible from run to run (the last digits of the virial and the forces
        # differ, and the 2000 K trajectory then drifts apart): the first step equal to rounding
        a, b = np.array(rows1[0][:8], float), np.array(rows0[0], float)
        assert np.allclose(a, b, rtol=1e-12, atol=0.0), (a - b)

        def first_frame(d):
            lines = d.splitlines()
            n = int(lines[3])
            return np.array([l.split() for l in lines[9:9 + n]], float)

        fa, fb = first_frame(dump1), first_frame(dump0)
        assert np.abs(fa - fb).max() < 1e-10, np.abs(fa - fb).max()
    else:
        assert [r[:8] for r in rows1] == rows0
        assert dump1 == dump0
    assert [int(r[0]) for r in rows1] == [0, 10, 20, 30, 40]
    for r in rows1:
        t = dict(zip(_TIMING, (float(v) for v in r[8:])))
        assert len(r) == 8 + len(_TIMING) and all(np.isfinite(list(t.values()))), r
        assert t["calls"] == (1 if r[0] == "0" else 10), r  # the setup call, then 10 steps per evaluation
        stages = ("graph", "h2d", "forward", "backward", "d2h", "comm_forward", "comm_reverse")
        assert all(t[k] >= 0.0 for k in stages) and t["forward"] > 0.0 and t["backward"] > 0.0, t
        assert t["other"] >= -1e-6 * t["total"] - 1e-9, t
        assert abs(sum(t[k] for k in stages) + t["other"] - t["total"]) <= 1e-9 * t["total"] + 1e-12, t
        assert t["imbalance"] >= 1.0 and 0 <= t["rank"] < ranks, t
        if ranks == 1:
            assert t["comm_forward"] == 0.0 and t["comm_reverse"] == 0.0 and t["imbalance"] == 1.0, t
        else:
            assert t["comm_forward"] > 0.0 and t["comm_reverse"] > 0.0, t
        if variant == "cpu":
            assert t["h2d"] == 0.0 and t["d2h"] == 0.0, t
        elif variant != "kk":  # host arrays: positions up, forces down (KOKKOS: device arrays in place)
            assert t["h2d"] > 0.0 and t["d2h"] > 0.0, t
    assert float(rows1[0][8 + _TIMING.index("graph")]) > 0.0  # the first call builds the graph


def test_lammps_timing_compute_needs_the_pair_style(tmp_path):
    """compute turbomace/timing without pair_style turbomace ends the run with an error naming it."""
    PLUGIN, RUN, _ = lammps_variant("cpu")
    from ase.io import write

    write(tmp_path / "data.lmp", lammps_structure(), format="lammps-data", specorder=["H", "C", "O"], masses=True)
    rc, log = run_lammps(tmp_path, 1, f"""units metal
atom_style atomic
boundary p p p
read_data data.lmp
plugin load {PLUGIN}
pair_style lj/cut 3.0
pair_coeff * * 0.01 2.0
compute t all turbomace/timing
thermo_style custom step pe c_t[1]
run 0
""", RUN, check=False)
    errors = _errors(log)
    assert rc != 0 and any("compute turbomace/timing needs pair_style turbomace" in l for l in errors), \
        errors or log[-3000:]
