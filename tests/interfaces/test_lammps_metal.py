"""pair_style turbomace with the Metal engine (device metal, macOS, #391): fp32; on one MPI rank the ghosts folded onto
their owners, on several the engine's halo exchange through host memory (#513). Against turbomace.compute on the Metal
GPU and against the plugin's CPU engine (device cpu): single points on 1, 2 and 4 ranks, NVE and NPT runs with
neighbour-list rebuilds, and the device selection and its errors.

Needs a Metal device, a LAMMPS with the PLUGIN package and the plugin built against the macOS
libturbomace_lammps.dylib; skipped otherwise. Set TM_LAMMPS_PLUGIN (path of turbomaceplugin.so) and TM_LAMMPS_RUN
(a command template with {n} for the rank count; with conda-forge MPICH on a Mac, FI_PROVIDER=tcp and
"mpirun -launcher fork -hosts localhost -np {n} /path/to/lmp"); docs/guide/lammps.md has the build.
"""

import numpy as np
import pytest

from support.devices import requires_metal
from support.lammps_helpers import (check_single_point, lammps_structure, lammps_variant, model_exporter,
                                   run_lammps, thermo_row)

pytestmark = [pytest.mark.metal, requires_metal]

# fp32 tolerances of the CUDA and CPU variants (tests/support/lammps_helpers.check_single_point)
TOL_F = 1e-5


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    return model_exporter(tmp_path_factory)


def _header(plugin, model, keywords):
    return f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {plugin}
pair_style turbomace {model} {keywords}
pair_coeff * * H C O
"""


def _write_data(tmp_path, atoms=None):
    from ase.io import write

    write(tmp_path / "data.lmp", atoms if atoms is not None else lammps_structure(), format="lammps-data",
          specorder=["H", "C", "O"], masses=True)


@pytest.mark.parametrize("kind,reference", [("residual", ("metal", "fp32")), ("residual", ("cpu", "fp32")),
                                            ("residual", ("cpu", "fp64")), ("att", ("metal", "fp32")),
                                            ("att", ("cpu", "fp32"))])
def test_lammps_metal_matches_turbomace(tmp_path, model_path, kind, reference):
    """Energy, per-atom energies, forces and the virial pressure on one rank against turbomace.compute on the
    Metal GPU and on the CPU, within the fp32 tolerances of the other variants (relative to the energy scale: the
    synthetic attention model's energy, 3.5e4 eV/atom, is compared in fp32 only). The attention model also reads
    its sender term at the folded ghosts."""
    lammps_variant("metal")  # skip before exporting the model
    check_single_point(tmp_path, "metal", "fp32", model_path(kind), ranks=(1,), reference=reference)


@pytest.mark.parametrize("kind", ["residual", "att", "plain_mace", "three_layers"])
@pytest.mark.parametrize("reference", [("metal", "fp32"), ("cpu", "fp32")])
def test_lammps_metal_several_ranks_match_turbomace(tmp_path, model_path, kind, reference):
    """device metal on 2 and 4 ranks (#513): the layer features of the ghosts come from their owners through the halo
    exchange (host-staged MPI). Energy, per-atom energies, forces and the virial pressure against turbomace.compute
    on the Metal GPU and on the CPU, within the fp32 tolerances of the one-rank test. The 10.7 A box on 4 ranks has
    ghosts several subdomains away and several images of one atom per rank; the attention model exchanges its sender
    term too, and three_layers exchanges twice per pass."""
    lammps_variant("metal")
    out = check_single_point(tmp_path, "metal", "fp32", model_path(kind), ranks=(2, 4), reference=reference)
    assert "on the Metal GPU (4 ranks, host-staged MPI exchange)" in out, out[-2000:]


@pytest.mark.parametrize("kind", ["residual", "att"])
def test_lammps_metal_halo_path_on_one_rank(tmp_path, model_path, kind, monkeypatch):
    """TM_LAMMPS_METAL_HALO=1 takes the halo path on one rank (ghosts as rows, every peer an image of an own row:
    host copies, no MPI) instead of the fold: the same results within fp32 rounding. Separates the engine's exchange
    from the MPI glue."""
    lammps_variant("metal")
    monkeypatch.setenv("TM_LAMMPS_METAL_HALO", "1")
    check_single_point(tmp_path, "metal", "fp32", model_path(kind), ranks=(1,), reference=("metal", "fp32"))


def _single_point_rows(case, plugin, run, model, n):
    """One run 0 on n ranks with TM_TIMING: energy, per-atom energies, forces and virial pressure (by atom id), and
    the engine's (rows after layer 1, rows) of every call on every rank."""
    import re

    out, err = run_lammps(case, n, _header(plugin, model, "precision fp32 device metal") + """compute vir all pressure NULL virial
compute pe all pe/atom
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.15g
dump d all custom 1 f.dump id c_pe fx fy fz
dump_modify d sort id format float %.15g
run 0
""", run, stderr=True)
    vals = np.array([float(v) for v in thermo_row(out, "Step")[1:]])
    d = np.loadtxt(case / "f.dump", skiprows=9)
    d = d[np.argsort(d[:, 0])]
    rows = [(int(a), int(b)) for a, b in re.findall(r"rows after layer 1: (\d+) of (\d+)", out + err)]
    return vals, d[:, 1], d[:, 2:5], rows


@pytest.mark.parametrize("kind", ["residual", "att", "three_layers"])
@pytest.mark.parametrize("kernels", ["default", "unfused_linear", "generic"])
def test_lammps_metal_skip_ghosts(tmp_path, model_path, kind, kernels, monkeypatch):
    """On 2 and 4 ranks the engine skips the ghost rows after the first interaction layer (TM_SKIP_GHOSTS, default on,
    as the CPU engine): the ghosts sort after the owned rows, and from the first conv on the row-local ops cover the
    owned rows only (TM_TIMING reports fewer rows after layer 1 than rows). Energy, per-atom energies, forces and the
    virial pressure equal those with TM_SKIP_GHOSTS=0 within fp32 rounding, on the default kernels, the unfused linear
    layers (TM_METAL_LIN_FUSED=0) and the generic kernels (TM_JIT=0). Three species: the split graph's per-element
    ranges (element = range mod n_elements) select the per-element weights."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    model = model_path(kind)
    _write_data(tmp_path)
    monkeypatch.setenv("TM_TIMING", "1")
    if kernels == "unfused_linear":
        monkeypatch.setenv("TM_METAL_LIN_FUSED", "0")
    if kernels == "generic":
        monkeypatch.setenv("TM_JIT", "0")
    for n in (2, 4):
        res = {}
        for skip in ("1", "0"):
            monkeypatch.setenv("TM_SKIP_GHOSTS", skip)
            res[skip] = _single_point_rows(tmp_path, PLUGIN, RUN, model, n)
        (v1, e1, f1, rows1), (v0, e0, f0, rows0) = res["1"], res["0"]
        assert rows1 and all(a < b for a, b in rows1), (n, rows1)  # the skip ran on every rank
        assert rows0 and all(a == b for a, b in rows0), (n, rows0)
        se = max(1.0, abs(v0[0]) / len(e0))  # per-atom energy scale (the synthetic att model is large)
        sa, sf = max(1.0, np.abs(e0).max()), max(1.0, np.abs(f0).max())  # its atoms reach 3.8e5 eV
        assert abs(v1[0] - v0[0]) / len(e0) < 1e-6 * se, (n, v1[0], v0[0])
        assert np.abs(e1 - e0).max() < 1e-5 * sa, (n, np.abs(e1 - e0).max())
        assert np.abs(f1 - f0).max() < 1e-5 * sf, (n, np.abs(f1 - f0).max())
        assert np.abs(v1[1:] - v0[1:]).max() < max(2.0, 2e-6 * np.abs(v0[1:]).max()), (n, v1[1:], v0[1:])


@pytest.mark.parametrize("kind", ["residual", "att"])
def test_lammps_metal_per_atom_virials(tmp_path, model_path, kind, monkeypatch):
    """compute stress/atom with device metal (#513): each edge's symmetrised vec (x) dE/dvec half at its sender and half
    at its receiver. One rank folds the ghosts (a folded edge's half goes to the owner), the halo path (one rank with
    TM_LAMMPS_METAL_HALO=1, and 2 and 4 ranks, with and without the ghost skip) leaves the ghosts' halves on the ghost
    rows, which newton pair sums back: the same per-atom values. Against the CPU engine's fp64 per-atom virials
    (compute(atom_virial=True)) within fp32 rounding, and each run's rows sum to minus the volume times its virial
    pressure."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    from support.lammps_helpers import BAR
    from turbomace import load

    model = model_path(kind)
    atoms = lammps_structure()
    _write_data(tmp_path, atoms)
    voigt = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])  # xx yy zz xy xz yz
    W = load(model, device="cpu", precision="fp64").compute(atoms, atom_virial=True)["atom_virial"]
    ref = BAR * W[(slice(None),) + voigt]
    scale = np.abs(ref).max()
    script = _header(PLUGIN, model, "precision fp32 device metal") + """compute s all stress/atom NULL virial
compute vir all pressure NULL virial
thermo_style custom step c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.15g
dump d all custom 1 s.dump id c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6]
dump_modify d sort id format float %.15g
run 0
"""
    for n, halo, skip in ((1, "0", "1"), (1, "1", "1"), (2, "0", "1"), (2, "0", "0"), (4, "0", "1")):
        monkeypatch.setenv("TM_LAMMPS_METAL_HALO", halo)
        monkeypatch.setenv("TM_SKIP_GHOSTS", skip)
        out = run_lammps(tmp_path, n, script, RUN)
        st = np.loadtxt(tmp_path / "s.dump", skiprows=9)
        st = st[np.argsort(st[:, 0]), 1:7]
        assert np.abs(st - ref).max() < 5e-5 * scale, (n, halo, skip, np.abs(st - ref).max(), scale)
        p = np.array([float(v) for v in thermo_row(out, "Step")[1:7]])
        assert np.abs(-st.sum(0) / atoms.get_volume() - p).max() < 1e-9 * max(1.0, np.abs(p).max()), (n, halo, skip)


@pytest.mark.parametrize("ranks,half", [(1, False), (2, False), (4, False), (2, True)])
def test_lammps_metal_box_created_without_atoms(tmp_path, model_path, ranks, half):
    """device metal on a box with no atoms (zero energy), then 48 atoms created in it and a second run (#513); the
    energy equals turbomace.compute on the Metal GPU. half: the atoms in the lower half of x on 2 ranks split along x,
    so rank 1 owns none and holds only ghosts, but still takes part in every exchange (a rank that skipped one would
    hang its peer)."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    from ase import Atoms
    from turbomace import load

    model = model_path()
    atoms = lammps_structure()
    atoms.wrap()
    L = float(atoms.cell[0, 0])
    sub = atoms[[k for k, p in enumerate(atoms.positions) if p[0] < 0.45 * L][:48]] if half else atoms[:48]
    create = "".join(f"create_atoms {(1, 6, 8).index(int(z)) + 1} single {float(x)!r} {float(y)!r} {float(w)!r} "
                     "units box\n" for z, (x, y, w) in zip(sub.numbers, sub.positions))
    out = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
{"processors 2 1 1" if half else ""}
region box block 0 {L!r} 0 {L!r} 0 {L!r}
create_box 3 box
mass * 12.0
plugin load {PLUGIN}
pair_style turbomace {model} precision fp32 device metal
pair_coeff * * H C O
thermo_style custom step pe
thermo_modify format float %.15g
run 0
{create}run 0
""", RUN)
    rows = [r for r in (l.split() for l in out.splitlines()) if len(r) == 2 and r[0] == "0"]
    assert len(rows) == 2 and float(rows[0][1]) == 0.0, rows
    if half:  # "Nlocal: ave 24 max 48 min 0" of the second run
        nlocal = [l.split() for l in out.splitlines() if l.startswith("Nlocal:")][-1]
        assert float(nlocal[nlocal.index("min") - 1]) == 0, nlocal
    ref = Atoms(numbers=sub.numbers, positions=sub.positions, cell=atoms.cell, pbc=True)
    E = float(np.sum(load(model, device="metal", precision="fp32").compute(ref)["energy"]))
    assert abs(float(rows[1][1]) - E) / len(sub) < 1e-6 * max(1.0, abs(E) / len(sub)), (rows, E)


def _relax(tmp_path, plugin, run, model):
    """lammps_structure() relaxed at fixed box on the CPU in fp64 (relaxed.lmp). The rattled random H/C/O box is far
    from a minimum; MD started from it, or with a synthetic model without pair repulsion, loses energy conservation
    within 300 steps on every engine (atoms run into each other)."""
    _write_data(tmp_path)
    run_lammps(tmp_path, 1, _header(plugin, model, "precision fp64 device cpu") + """min_style fire
minimize 0.0 1.0e-3 500 5000
write_data relaxed.lmp
""", run)


def _md(tmp_path, plugin, run, model, device, ensemble, steps, ranks=1):
    """Run NVE or NPT from relaxed.lmp with neighbour-list rebuilds on `ranks` ranks; thermo rows (step pe ke etotal
    press vol) and the final dump."""
    fix = "fix md all nve" if ensemble == "nve" else "fix md all npt temp 300.0 300.0 0.05 iso 0.0 0.0 0.2"
    head = _header(plugin, model, f"precision fp32 device {device}").replace("read_data data.lmp",
                                                                              "read_data relaxed.lmp")
    out = run_lammps(tmp_path, ranks, head + f"""neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 300.0 7 mom yes rot no
timestep 0.0005
{fix}
thermo_style custom step pe ke etotal press vol
thermo_modify format float %.12g
thermo 25
run {steps}
write_dump all custom final.dump id type x y z fx fy fz modify sort id format float %.15g
""", run)
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["Step"])
    rows = []
    for l in lines[i + 1:]:
        if not (l.split() and l.split()[0].isdigit()):
            break
        rows.append([float(v) for v in l.split()])
    builds = [l for l in lines if "Neighbor list builds" in l]
    assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2, builds
    return np.array(rows), (tmp_path / "final.dump").read_text()


def _final(dump_text):
    """Atoms of a final dump (orthorhombic box) and its forces."""
    from ase import Atoms

    lines = dump_text.splitlines()
    b = lines.index(next(l for l in lines if l.startswith("ITEM: BOX BOUNDS")))
    lo_hi = np.array([[float(v) for v in lines[b + 1 + k].split()[:2]] for k in range(3)])
    d = np.array([[float(v) for v in l.split()] for l in lines[b + 5:]])
    numbers = np.array([(1, 6, 8)[int(t) - 1] for t in d[:, 1]])
    atoms = Atoms(numbers=numbers, positions=d[:, 2:5] - lo_hi[:, 0], cell=np.diag(lo_hi[:, 1] - lo_hi[:, 0]),
                  pbc=True)
    return atoms, d[:, 5:8]


@pytest.mark.parametrize("ensemble", ["nve", "npt"])
def test_lammps_metal_md_matches_cpu(tmp_path, model_path, ensemble):
    """300 steps (150 fs, 300 K) with neighbour-list rebuilds on one rank, device metal against device cpu (both
    fp32): the first rows agree to fp32 rounding, the trajectories stay close, NVE conserves energy as well as on
    the CPU, and the final forces equal turbomace.compute on the Metal GPU at the final positions and box (NPT: the
    box changes between rebuilds, so the folded ghosts' shifts must follow it). The model has a ZBL pair repulsion,
    which keeps the dynamics stable.

    Measured on an M1 Max: potential energies within 4e-6 eV/atom over the run, NVE total energy drift 3e-5 eV/atom
    on both engines, NPT volumes within 1e-5 (relative); the bounds below have about 5x headroom. NPT from the
    relaxation the CPU pair style gives since #513 (the images folded onto their owners, the same minimum to
    rounding): potential energies within 2.2e-6 eV/atom to step 275 and 2.2e-5 at step 300, as the trajectory
    separates, the same with the CPU's old path (TM_LAMMPS_FOLD=0; the two CPU paths within 5e-7 eV/atom), so the NPT
    bound is 1e-4."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    model = model_path("plain_mace")
    _relax(tmp_path, PLUGIN, RUN, model)
    steps = 300
    metal, dump = _md(tmp_path, PLUGIN, RUN, model, "metal", ensemble, steps)
    cpu, _ = _md(tmp_path, PLUGIN, RUN, model, "cpu", ensemble, steps)
    n_atoms = len(lammps_structure())
    assert metal.shape == cpu.shape and metal.shape[0] == steps // 25 + 1
    # step 0: potential energy per atom and pressure to fp32 rounding (the forces are compared below)
    assert abs(metal[0, 1] - cpu[0, 1]) / n_atoms < 1e-6, (metal[0], cpu[0])
    assert abs(metal[0, 4] - cpu[0, 4]) < 2.0 * max(1.0, abs(cpu[0, 4]) * 1e-6), (metal[0], cpu[0])
    # the trajectories separate only through float32 rounding
    bound = 2e-5 if ensemble == "nve" else 1e-4
    assert np.abs(metal[:, 1] - cpu[:, 1]).max() / n_atoms < bound, np.c_[metal[:, :2], cpu[:, 1]]
    if ensemble == "nve":
        drift = np.abs(metal[:, 3] - metal[0, 3]).max() / n_atoms
        assert drift < 2e-4 and drift < 5 * max(np.abs(cpu[:, 3] - cpu[0, 3]).max() / n_atoms, 1e-5), \
            np.c_[metal[:, 3], cpu[:, 3]]
    else:
        assert np.abs(metal[:, 5] - cpu[:, 5]).max() / cpu[0, 5] < 5e-5, np.c_[metal[:, 5], cpu[:, 5]]
        assert abs(metal[-1, 5] - metal[0, 5]) / metal[0, 5] > 1e-2, "the box did not change"
    from turbomace import load

    atoms, forces = _final(dump)
    ref = np.asarray(load(model, device="metal", precision="fp32").compute(atoms)["forces"])
    assert np.abs(forces - ref).max() < TOL_F * max(1.0, np.abs(ref).max()), np.abs(forces - ref).max()


@pytest.mark.parametrize("ensemble", ["nve", "npt"])
def test_lammps_metal_md_on_two_ranks(tmp_path, model_path, ensemble):
    """150 steps with neighbour-list rebuilds (and, under NPT, a changing box) and atoms migrating between the
    subdomains, device metal on 2 ranks against 1 rank (#513): the halo is rebuilt with every list and the runs
    differ only by float32 rounding (the summation orders differ)."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    model = model_path("plain_mace")
    _relax(tmp_path, PLUGIN, RUN, model)
    steps = 150
    two, dump = _md(tmp_path, PLUGIN, RUN, model, "metal", ensemble, steps, ranks=2)
    one, _ = _md(tmp_path, PLUGIN, RUN, model, "metal", ensemble, steps)
    n_atoms = len(lammps_structure())
    assert two.shape == one.shape and two.shape[0] == steps // 25 + 1
    assert abs(two[0, 1] - one[0, 1]) / n_atoms < 1e-6, (two[0], one[0])
    assert np.abs(two[:, 1] - one[:, 1]).max() / n_atoms < 2e-5, np.c_[two[:, :2], one[:, 1]]
    if ensemble == "nve":
        assert np.abs(two[:, 3] - two[0, 3]).max() / n_atoms < 2e-4, two[:, 3]
    else:
        assert np.abs(two[:, 5] - one[:, 5]).max() / one[0, 5] < 5e-5, np.c_[two[:, 5], one[:, 5]]
    from turbomace import load

    atoms, forces = _final(dump)
    ref = np.asarray(load(model, device="metal", precision="fp32").compute(atoms)["forces"])
    assert np.abs(forces - ref).max() < TOL_F * max(1.0, np.abs(ref).max()), np.abs(forces - ref).max()


@pytest.mark.parametrize("keywords,expect", [
    ("precision fp32", "on the Metal GPU (one rank)"),
    ("precision fp32 device metal", "on the Metal GPU (one rank)"),
    ("precision fp64", "on the CPU (the Metal GPU runs fp32 only)"),
    ("precision fp32 device cpu", "elements, on the CPU\n"),
])
def test_lammps_metal_device_selection(tmp_path, model_path, keywords, expect):
    """device auto (the default) takes the Metal GPU on one rank in fp32 and the CPU in fp64; device cpu stays on the
    CPU."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    _write_data(tmp_path)
    out = run_lammps(tmp_path, 1, _header(PLUGIN, model_path(), keywords) + "run 0\n", RUN)
    assert expect in out, out[-2000:]


@pytest.mark.parametrize("keywords,ranks,expect", [
    ("precision fp64 device metal", 1, "device metal computes in float32"),
    ("precision fp64 device metal", 2, "device metal computes in float32"),
])
def test_lammps_metal_rejects(tmp_path, model_path, keywords, ranks, expect):
    """device metal in fp64 is an error, on any number of ranks."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    _write_data(tmp_path)
    code, out = run_lammps(tmp_path, ranks, _header(PLUGIN, model_path(), keywords) + "run 0\n", RUN, check=False)
    assert code != 0 and expect in out, out[-2000:]


def test_lammps_metal_auto_on_two_ranks_uses_metal(tmp_path, model_path):
    """device auto on two ranks in fp32 runs on the Metal GPU, as device metal does (#641: several Metal ranks beat
    several CPU ranks, though they share the GPU); fp64 and device cpu run on the CPU."""
    PLUGIN, RUN, _ = lammps_variant("metal")
    _write_data(tmp_path)
    for keywords in ("precision fp32", "precision fp32 device metal"):
        out = run_lammps(tmp_path, 2, _header(PLUGIN, model_path(), keywords) + "run 0\n", RUN)
        assert "on the Metal GPU (2 ranks, host-staged MPI exchange)" in out, (keywords, out[-2000:])
        assert thermo_row(out, "Step")
    out = run_lammps(tmp_path, 2, _header(PLUGIN, model_path(), "precision fp64") + "run 0\n", RUN)
    assert "on the CPU (the Metal GPU runs fp32 only)" in out, out[-2000:]
    out = run_lammps(tmp_path, 2, _header(PLUGIN, model_path(), "precision fp32 device cpu") + "run 0\n", RUN)
    assert "elements, on the CPU\n" in out, out[-2000:]
