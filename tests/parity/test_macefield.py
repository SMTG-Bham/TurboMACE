"""MACEField models (#545, part B) against mace-field's own calculator: energy, forces, stress, polarisation, Born
effective charges and susceptibility of the example checkpoints that mace-field's tutorial repository ships
(BaTiO3 and SiO2), at zero and at a general field.

mace-field (distribution ``mace-field-torch``, namespace ``mace``) cannot share a process with mace-torch, so the
oracle runs as a subprocess (``tests/support/macefield_oracle.py``) that also exports the model. Set
``TM_MACEFIELD_OVERLAY`` (a directory holding mace-field's ``mace`` package, e.g. ``pip install --no-deps --target``)
and ``TM_MACEFIELD_DIR`` (the tutorial's ``tutorials/macefield/data`` directory); without them these tests skip.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = os.environ.get("TM_MACEFIELD_DIR", "")
_OVERLAY = os.environ.get("TM_MACEFIELD_OVERLAY", "")
_SKIP = None if (_DIR and _OVERLAY and Path(_DIR).is_dir() and Path(_OVERLAY).is_dir()) else (
    "set TM_MACEFIELD_OVERLAY (mace-field's package directory) and TM_MACEFIELD_DIR (the tutorial's "
    "tutorials/macefield/data directory)")
needs_oracle = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")

CASES = {
    "batio3": ("batio3/MACE-Field-BaTiO3.model", "batio3/batio3_qe_train_sample.extxyz"),
    "sio2": ("sio2/MACE-field-SiO2.model", "sio2/quartz_qe_train_sample.extxyz"),
}
# exactly representable in float32: the mace-field calculator rounds the field to float32 (a field of 0.1 differs from
# its float64 value by 1.5e-9 V/A, 9e-7 eV in the energy of a 135-atom cell)
FIELD = (0.125, -0.25, 0.375)
EPS0 = 0.0055263494  # vacuum permittivity, e / (V Angstrom)


@pytest.fixture(scope="module", params=list(CASES))
def case(request, tmp_path_factory):
    if _SKIP:
        pytest.skip(_SKIP)
    from ase import Atoms

    from turbomace import load

    ckpt, struct = CASES[request.param]
    out = tmp_path_factory.mktemp(request.param)
    script = Path(__file__).resolve().parents[1] / "support" / "macefield_oracle.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [_OVERLAY, os.environ.get("PYTHONPATH", "")])))
    subprocess.run([sys.executable, "-W", "ignore", str(script), str(Path(_DIR) / ckpt), str(Path(_DIR) / struct),
                    str(out), *map(str, FIELD)], env=env, check=True, capture_output=True, text=True)
    ref = np.load(out / "oracle.npz")
    at = Atoms(numbers=ref["numbers"], positions=ref["positions"], cell=ref["cell"], pbc=True)
    return dict(tm=load(str(out / "program.tmace"), radial="exact"), ref=ref, at=at, path=str(out / "program.tmace"))


def _with_field(at, field):
    a = at.copy()
    a.info["external_field"] = list(field)
    return a


@needs_oracle
@pytest.mark.parametrize("tag", ["zero", "field"])
def test_energy_forces_stress(case, tag):
    """Exact mode against mace-field's calculator in float64: the contributions of the field blocks (the node
    features' coupling to the field) reproduce its energy, forces and stress at zero and at a general field."""
    from ase.stress import full_3x3_to_voigt_6_stress

    tm, ref, at = case["tm"], case["ref"], case["at"]
    assert tm.is_field and not tm.is_polar
    res = tm.compute(_with_field(at, FIELD if tag == "field" else (0, 0, 0)), forces=True, stress=True)
    n = len(at)
    assert abs(float(res["energy"]) - float(ref[tag + "_energy"])) <= 1e-10 * n
    assert np.abs(res["forces"] - ref[tag + "_forces"]).max() <= 1e-9
    assert np.abs(full_3x3_to_voigt_6_stress(res["stress"]) - ref[tag + "_stress"]).max() <= 1e-9


@needs_oracle
def test_field_changes_the_energy(case):
    """A guard for the test above: the field matters, so a program that ignored it would fail there."""
    tm, ref = case["tm"], case["ref"]
    assert abs(float(ref["field_energy"]) - float(ref["zero_energy"])) > 1e-3
    assert np.abs(ref["field_forces"] - ref["zero_forces"]).max() > 1e-4


@needs_oracle
def test_polarisation_from_the_field_gradient(case):
    """-dE/dfield of the engine's backward pass (``compute``'s ``dipole``) over the volume is mace-field's
    polarisation; no response evaluations are needed for it."""
    tm, ref, at = case["tm"], case["ref"], case["at"]
    res = tm.compute(_with_field(at, FIELD), forces=True)
    vol = abs(np.linalg.det(at.cell.array))
    assert np.abs(res["dipole"] / vol - ref["field_polarization"]).max() <= 1e-9
    only_energy = tm.compute(_with_field(at, FIELD), forces=False, stress=False)  # no backward pass, no dipole
    assert "dipole" not in only_energy


@needs_oracle
def test_response_against_mace_field(case):
    """Born effective charges and susceptibility (central differences in the field, part A's machinery) against
    mace-field's autograd; the BEC sum rule; the polarisation of ``compute(response=True)``."""
    from turbomace.response import compute_with_response

    tm, ref, at = case["tm"], case["ref"], case["at"]
    a = _with_field(at, FIELD)
    res = compute_with_response(tm, [a], True, step=1e-4)
    n = len(at)
    bec = ref["field_becs"].reshape(n, 3, 3)
    assert np.abs(res["becs"] - bec).max() <= 1e-5 * max(1.0, np.abs(bec).max())
    chi = ref["field_polarizability"].reshape(3, 3)
    assert np.abs(res["susceptibility"] - chi).max() <= 1e-5 * max(1.0, np.abs(chi).max())
    vol = abs(np.linalg.det(at.cell.array))
    assert np.allclose(res["polarizability"], chi * vol * EPS0, rtol=1e-5, atol=1e-8)
    assert np.abs(res["polarization"] - ref["field_polarization"]).max() <= 1e-9
    assert np.abs(res["becs"].sum(0)).max() <= 1e-6 * max(1.0, np.abs(bec).max())  # the forces sum to zero at any field
    again = tm.compute(a, response=True)  # the default step: less accurate, same quantities
    assert np.abs(again["becs"] - bec).max() <= 1e-3 * max(1.0, np.abs(bec).max())


@needs_oracle
def test_ase_calculator(case):
    """``results["becs"]``, ``["polarizability"]`` and ``["dipole"]`` of the ASE calculator, and the field read from
    ``atoms.info["external_field"]`` (a changed field recalculates)."""
    from turbomace.ase import TurboMACECalculator

    tm, ref, at = case["tm"], case["ref"], case["at"]
    calc = TurboMACECalculator(tm)
    for p in ("dipole", "becs", "polarizability"):
        assert p in calc.implemented_properties
    a = _with_field(at, FIELD)
    a.calc = calc
    e = a.get_potential_energy()
    assert abs(e - float(ref["field_energy"])) <= 1e-10 * len(at)
    vol = abs(np.linalg.det(at.cell.array))
    assert np.abs(calc.results["dipole"] / vol - ref["field_polarization"]).max() <= 1e-9
    assert "becs" not in calc.results
    becs = calc.get_property("becs", a)
    assert becs.shape == (len(at), 3, 3)
    a.info["external_field"] = [0.0, 0.0, 0.0]
    assert abs(a.get_potential_energy() - float(ref["zero_energy"])) <= 1e-10 * len(at)


@needs_oracle
def test_unsupported_devices_and_models_are_refused(case):
    """The field blocks have CPU, CUDA and Metal kernels only (#641): a HIP MACEField model fails when it is loaded (a
    build without HIP fails earlier, for that reason)."""
    from turbomace import load

    with pytest.raises((NotImplementedError, RuntimeError, ValueError)):
        load(case["tm"].program, device="hip")


def _metal(case):
    from support.devices import skip_unless_metal

    from turbomace import load

    skip_unless_metal()
    return load(case["tm"].program, device="metal", precision="fp32", radial="exact")


@needs_oracle
@pytest.mark.metal
def test_metal_engine(case):
    """The Metal engine (#641; float32, the field blocks' dot_uvu / scale_uvu on the host in float64) against the
    float64 oracle, to the gates of the float32 CPU engine (test_fp32_engine): energy and forces at zero and at a
    field, the polarisation from the field input's gradient, and no dipole from a call without a backward pass."""
    tm, ref, at = _metal(case), case["ref"], case["at"]
    assert tm.is_field
    vol = abs(np.linalg.det(at.cell.array))
    for tag, field in (("zero", (0, 0, 0)), ("field", FIELD)):
        res = tm.compute(_with_field(at, field), forces=True, stress=True)
        assert abs(float(res["energy"]) - float(ref[tag + "_energy"])) <= 2e-5 * len(at)
        assert np.abs(res["forces"] - ref[tag + "_forces"]).max() <= 2e-3
        pol = ref[tag + "_polarization"] if tag + "_polarization" in ref else None
        if pol is not None:
            assert np.abs(res["dipole"] / vol - pol).max() <= 2e-4 * max(np.abs(pol).max(), 1e-12)
    res = tm.compute(_with_field(at, FIELD), forces=True)
    pol = ref["field_polarization"]
    assert np.abs(res["dipole"] / vol - pol).max() <= 2e-4 * np.abs(pol).max()
    assert "dipole" not in tm.compute(_with_field(at, FIELD), forces=False, stress=False)


@needs_oracle
@pytest.mark.metal
def test_metal_batch_changed_fields_and_atom_virials(case):
    """One Metal call on systems of two sizes with different fields gives each system the CPU engine's float64
    energy, forces and dipole to float32 rounding; a second call with the fields changed is not served from the
    first; per-atom virials (the field blocks read no positions, so they are allowed, as on the CPU) match the CPU's
    and sum to the virial."""
    from turbomace import load

    tm, at = _metal(case), case["at"]
    cpu = load(case["tm"].program, radial="exact")
    big = at.repeat((2, 1, 1))
    big.rattle(0.02, seed=4)
    fields = [[FIELD, (0.0, 0.3, -0.1), (0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0), FIELD, (-0.2, 0.1, 0.05)]]
    for f in fields:
        batch = [_with_field(at, f[0]), _with_field(big, f[1]), _with_field(at, f[2])]
        res = tm.compute(batch, forces=True)
        start = 0
        for s, a in enumerate(batch):
            one = cpu.compute(a, forces=True)
            n = len(a)
            assert abs(float(res["energy"][s]) - float(one["energy"])) <= 2e-5 * n
            assert np.abs(res["forces"][start:start + n] - one["forces"]).max() <= 2e-3
            assert np.abs(res["dipole"][s] - one["dipole"]).max() <= 2e-4 * max(1.0, np.abs(one["dipole"]).max())
            start += n
    a = _with_field(at, FIELD)
    want, got = cpu.compute(a, stress=True, atom_virial=True), tm.compute(a, stress=True, atom_virial=True)
    scale = max(1.0, np.abs(want["atom_virial"]).max())
    assert np.abs(got["atom_virial"] - want["atom_virial"]).max() <= 2e-5 * scale
    vol = abs(np.linalg.det(at.cell.array))
    assert np.abs(got["atom_virial"].sum(0) - got["stress"] * vol).max() <= 2e-5 * scale * len(at)
    _check_mps_tensors(tm, a, want, scale)


def _check_mps_tensors(tm, a, want, scale):
    """compute_torch on resident mps tensors (the engine's device-array path): the per-atom virials (formed on the
    host and written to the device buffer, #641) in the caller's atom order, and the dipole, on mps in float32 like
    the other outputs, equal the CPU engine's to float32 rounding."""
    import torch

    from turbomace.neighbors import build_graph

    if not torch.backends.mps.is_available():
        return
    g, cells, pbc = build_graph([a], tm.r_max, tm.species_of)

    def t(x, dt):
        return torch.as_tensor(np.ascontiguousarray(x)).to(dtype=dt, device="mps")

    res = tm.compute_torch(t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32),
                           t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float32),
                           g.n_systems, -1, cells=cells, pbc=pbc, external_fields=np.array([FIELD]), atom_virial=True)
    W, d = res["atom_virial"], res["dipole"]
    assert W.device.type == "mps" and W.dtype == torch.float32 and tuple(W.shape) == (len(a), 3, 3)
    assert d.device.type == "mps" and d.dtype == torch.float32 and tuple(d.shape) == (1, 3)
    assert np.abs(W.cpu().double().numpy() - want["atom_virial"]).max() <= 2e-5 * scale
    assert np.abs(d.cpu().double().numpy()[0] - want["dipole"]).max() <= 2e-4 * max(1.0, np.abs(want["dipole"]).max())


@needs_oracle
@pytest.mark.metal
def test_metal_response(case):
    """``compute(response=True)`` on Metal: Born charges and susceptibility (central differences in the field at the
    float32 step) against mace-field's autograd as accurate as the float32 CPU engine's (both within 2.1e-5 of the
    largest entry on these checkpoints), the polarisation to the float32 dipole gate."""
    tm, ref, at = _metal(case), case["ref"], case["at"]
    res = tm.compute(_with_field(at, FIELD), response=True)
    n = len(at)
    bec = ref["field_becs"].reshape(n, 3, 3)
    chi = ref["field_polarizability"].reshape(3, 3)
    assert np.abs(res["becs"] - bec).max() <= 1e-4 * np.abs(bec).max()
    assert np.abs(res["susceptibility"] - chi).max() <= 1e-4 * np.abs(chi).max()
    pol = ref["field_polarization"]
    assert np.abs(res["polarization"] - pol).max() <= 2e-4 * np.abs(pol).max()


@needs_oracle
def test_md_and_relaxation_read_the_field(case):
    """MD and relaxation on the CPU engine pass ``atoms.info["external_field"]`` to a MACEField model (#641: the
    drivers passed it no system inputs, and a run raised): the first MD energy is the energy at that field, not at
    zero field, and a relaxation ends below it."""
    from turbomace.md import MD, NVE
    from turbomace.relax import NoCell, Relaxation

    tm, ref, at = case["tm"], case["ref"], _with_field(case["at"], FIELD)
    run = MD(tm, ensemble=NVE(), log_interval=1, timestep=0.5, seed=1).run([at], temperature=300.0, steps=2)[0]
    assert abs(run.log["energy"][0] - float(ref["field_energy"])) <= 1e-10 * len(at)
    assert abs(run.log["energy"][0] - float(ref["zero_energy"])) > 1e-3
    rel = Relaxation(tm, cell=NoCell()).run([at], steps=3)[0]
    assert not rel.failed and rel.energy < float(ref["field_energy"])


@needs_oracle
@pytest.mark.metal
@pytest.mark.parametrize("state", ["cpu", "mps"])
def test_metal_md_and_relaxation_read_the_field(case, monkeypatch, state):
    """MD and relaxation pass ``atoms.info["external_field"]`` to a MACEField model (#641; they passed no system
    inputs to it before, and raised): the first MD energy is the energy at the field, and the host and GPU-resident
    Metal states (TM_METAL_STATE) follow the CPU engine's run."""
    import torch

    from turbomace import load
    from turbomace.md import MD, NVE
    from turbomace.relax import NoCell, Relaxation

    if state == "mps" and not torch.backends.mps.is_available():
        pytest.skip("needs torch with the MPS backend")
    tm, at = _metal(case), _with_field(case["at"], FIELD)
    cpu = load(case["tm"].program, radial="exact")
    monkeypatch.setenv("TM_METAL_STATE", state)
    opts = dict(ensemble=NVE(), log_interval=1, timestep=0.5, seed=1)
    run = MD(tm, **opts).run([at], temperature=300.0, steps=6)[0]
    want = MD(cpu, **opts).run([at], temperature=300.0, steps=6)[0]
    e_field = float(cpu.compute(at)["energy"])
    assert abs(run.log["energy"][0] - e_field) <= 2e-5 * len(at)
    assert np.abs(np.asarray(run.log["energy"]) - np.asarray(want.log["energy"])).max() <= 2e-5 * len(at)
    assert np.abs(run.atoms.positions - want.atoms.positions).max() <= 1e-5
    rel = Relaxation(tm, cell=NoCell()).run([at], steps=3)[0]
    ref = Relaxation(cpu, cell=NoCell()).run([at], steps=3)[0]
    assert not rel.failed and abs(rel.energy - ref.energy) <= 2e-5 * len(at)


@needs_oracle
def test_field_contribution_calculator(case):
    """The field term relative to zero field: ``E(field) - E(0)`` (and forces, stress) of mace-field, from a given
    field or from ``atoms.info``, recalculated when the field changes, and added to the model at zero field it gives
    the model at the field."""
    from ase.calculators.mixing import SumCalculator
    from ase.stress import full_3x3_to_voigt_6_stress  # noqa: F401

    from turbomace.ase import FieldContributionCalculator, TurboMACECalculator

    tm, ref, at = case["tm"], case["ref"], case["at"]
    n = len(at)
    de = float(ref["field_energy"]) - float(ref["zero_energy"])
    df = ref["field_forces"] - ref["zero_forces"]
    ds = ref["field_stress"] - ref["zero_stress"]
    a = at.copy()
    a.calc = FieldContributionCalculator(tm, electric_field=FIELD)
    assert abs(a.get_potential_energy() - de) <= 2e-10 * n
    assert np.abs(a.get_forces() - df).max() <= 2e-9
    assert np.abs(a.get_stress() - ds).max() <= 2e-9
    b = _with_field(at, FIELD)
    b.calc = FieldContributionCalculator(tm)
    assert abs(b.get_potential_energy() - de) <= 2e-10 * n
    b.info["external_field"] = [0.0, 0.0, 0.0]
    assert b.get_potential_energy() == 0.0 and not np.any(b.get_forces())  # a changed field recalculates
    s = at.copy()
    s.calc = SumCalculator([TurboMACECalculator(tm), FieldContributionCalculator(tm, electric_field=FIELD)])
    assert abs(s.get_potential_energy() - float(ref["field_energy"])) <= 2e-10 * n
    assert np.abs(s.get_forces() - ref["field_forces"]).max() <= 2e-9
    with pytest.raises(ValueError, match="three finite"):
        FieldContributionCalculator(tm, electric_field=[1.0, 2.0])


@needs_oracle
def test_fp32_engine(case):
    """The float32 CPU engine (the field blocks run in float32 with the rest) against the float64 oracle."""
    from turbomace import load

    ref, at = case["ref"], case["at"]
    tm32 = load(case["tm"].program, precision="fp32", radial="exact")
    res = tm32.compute(_with_field(at, FIELD), forces=True)
    assert abs(float(res["energy"]) - float(ref["field_energy"])) <= 2e-5 * len(at)
    assert np.abs(res["forces"] - ref["field_forces"]).max() <= 2e-3
    vol = abs(np.linalg.det(at.cell.array))
    assert np.abs(res["dipole"] / vol - ref["field_polarization"]).max() <= 2e-4 * np.abs(ref["field_polarization"]).max()


@needs_oracle
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("field", [(0.0, 0.0, 0.0), FIELD], ids=["nofield", "field"])
def test_lammps_cpu_matches_turbomace(case, tmp_path, field, ranks):
    """pair_style turbomace on the CPU engine with the ``efield`` keyword (V/Angstrom, shared with the polar models,
    #554): total and per-atom energies, forces and pressure of a MACEField model equal ``compute`` on the structure as
    LAMMPS reads it, on one and two ranks (the model is node-local: the ordinary halo, the field at the ghosts)."""
    from support.lammps_helpers import reference_device

    _lammps_single_point(case, tmp_path, field, ranks, "cpu", "fp64", dict(device=reference_device("cpu")),
                         tol_e=1e-9, tol_f=1e-8, tol_p=(1e-6, 1e-8))


@needs_oracle
@pytest.mark.metal
@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("field", [(0.0, 0.0, 0.0), FIELD], ids=["nofield", "field"])
def test_lammps_metal_matches_turbomace(case, tmp_path, field, ranks):
    """pair_style turbomace on the Metal engine (#641; fp32) with the ``efield`` keyword: energies, forces and pressure
    equal ``compute`` on Metal to the fp32 bounds of the other Metal LAMMPS tests (lammps_helpers.check_single_point),
    on one rank (the ghosts folded onto their owners) and on two and four (the halo exchange; the field blocks run on
    the host engine on the owned rows)."""
    _lammps_single_point(case, tmp_path, field, ranks, "metal", "fp32", dict(device="metal"),
                         tol_e=1e-6, tol_f=1e-5, tol_p=(2.0, 2e-6))


@needs_oracle
@pytest.mark.metal
@pytest.mark.parametrize("path", ["halo_one_rank", "ghost_layers"])
def test_lammps_metal_halo_variants(case, tmp_path, monkeypatch, path):
    """The Metal halo path of a MACEField model on one rank (TM_LAMMPS_METAL_HALO=1: every ghost from the rank's own
    images through the exchange) and on two ranks with every layer on the ghosts (TM_SKIP_GHOSTS=0: the host engine's
    rows are then all rows): ``compute`` on Metal to the same bounds."""
    if path == "halo_one_rank":
        monkeypatch.setenv("TM_LAMMPS_METAL_HALO", "1")
    else:
        monkeypatch.setenv("TM_SKIP_GHOSTS", "0")
    _lammps_single_point(case, tmp_path, FIELD, 1 if path == "halo_one_rank" else 2, "metal", "fp32",
                         dict(device="metal"), tol_e=1e-6, tol_f=1e-5, tol_p=(2.0, 2e-6))


@needs_oracle
@pytest.mark.metal
def test_lammps_metal_md_on_two_ranks(case, tmp_path):
    """100 NVE steps at a field with neighbour-list rebuilds and atoms migrating between the subdomains, device metal
    on two ranks against one (#641): the runs differ only by float32 rounding (the bound of
    tests/interfaces/test_lammps_metal.py's two-rank MD, 2e-5 eV/atom)."""
    from ase.data import atomic_numbers
    from ase.io import write

    from support.lammps_helpers import lammps_variant, run_lammps

    PLUGIN, RUN, extra = lammps_variant("metal")
    tm, at = case["tm"], case["at"]
    path = str(tmp_path / "field.tmace")
    tm.program.save(path)
    order = sorted(set(at.get_chemical_symbols()), key=lambda s: atomic_numbers[s])
    write(tmp_path / "data.lmp", at, format="lammps-data", specorder=order, masses=True)
    rows = {}
    for ranks in (1, 2):
        out = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision fp32 efield {FIELD[0]} {FIELD[1]} {FIELD[2]} {extra}
pair_coeff * * {' '.join(order)}
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
velocity all create 600 4928459 mom yes rot no
fix 1 all nve
timestep 0.001
thermo 10
thermo_style custom step pe ke etotal
thermo_modify format float %.15g
run 100
""", RUN)
        lines = out.splitlines()
        start = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ["Step", "PotEng"])
        rows[ranks] = np.array([[float(v) for v in ln.split()] for ln in lines[start + 1:start + 12]])
        builds = [int(ln.split("=")[1]) for ln in lines if ln.startswith("Neighbor list builds")]
        assert builds and builds[-1] >= 2, (ranks, builds)  # the halo was rebuilt with the list
    n = len(at)
    assert rows[1].shape == rows[2].shape == (11, 4)
    assert np.abs(rows[1][:, 1] - rows[2][:, 1]).max() / n < 2e-5, np.c_[rows[1][:, 1], rows[2][:, 1]]
    assert abs(rows[1][-1, 1] - rows[1][0, 1]) / n > 1e-4, "the atoms did not move"


def _lammps_single_point(case, tmp_path, field, ranks, variant, precision, ref_kw, *, tol_e, tol_f, tol_p):
    """A LAMMPS single point of the case's MACEField model (``variant``: lammps_helpers.VARIANTS) at ``field`` against
    ``compute`` (``ref_kw``: the device of the reference) on the structure as LAMMPS reads it: total and per-atom
    energies (``tol_e`` eV/atom, relative to |E|/atom above 1), forces (``tol_f``, relative to the largest above 1)
    and the virial pressure (``tol_p``: bar, and relative to the largest component)."""
    from ase.data import atomic_numbers
    from ase.io import read, write

    from support.lammps_helpers import BAR, lammps_variant, run_lammps, thermo_row
    from turbomace import load

    PLUGIN, RUN, extra = lammps_variant(variant)
    tm, at = case["tm"], case["at"]
    path = str(tmp_path / "field.tmace")
    tm.program.save(path)
    order = sorted(set(at.get_chemical_symbols()), key=lambda s: atomic_numbers[s])
    write(tmp_path / "data.lmp", at, format="lammps-data", specorder=order, masses=True)
    seen = read(tmp_path / "data.lmp", format="lammps-data", atom_style="atomic",
                Z_of_type={i + 1: atomic_numbers[s] for i, s in enumerate(order)})
    seen.pbc = True
    seen.wrap()  # LAMMPS remaps the atoms into its box; the energy follows the wrapped positions
    seen.info["external_field"] = list(field)
    ref = load(path, precision=precision, radial="spline", **ref_kw).compute(seen)
    if any(field):
        still = seen.copy()
        still.info["external_field"] = [0.0, 0.0, 0.0]
        assert abs(tm.compute(still)["energy"] - ref["energy"]) > 1e-3  # the keyword matters
    E, F, S = float(np.sum(ref["energy"])), np.asarray(ref["forces"]), np.asarray(ref["stress"]).reshape(3, 3)
    p_ref = -np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]) * BAR
    keywords = f"efield {field[0]} {field[1]} {field[2]}" if any(field) else ""
    out = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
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
    vals = [float(v) for v in thermo_row(out, "Step")]
    fl = np.loadtxt(tmp_path / "f.dump", skiprows=9)
    fl = fl[np.argsort(fl[:, 0]), 1:4]
    se, sf = max(1.0, abs(E) / len(seen)), max(1.0, np.abs(F).max())
    assert abs(vals[1] - E) / len(seen) < tol_e * se, (ranks, vals[1], E)
    assert abs(vals[8] - E) / len(seen) < tol_e * se, (ranks, "per-atom energies", vals[8], E)
    assert np.abs(fl - F).max() < tol_f * sf, (ranks, np.abs(fl - F).max(), sf)
    dp = np.abs(np.array(vals[2:8]) - p_ref).max()
    assert dp < max(tol_p[0], tol_p[1] * np.abs(p_ref).max()), (ranks, dp, np.abs(p_ref).max())


def test_lammps_head_keyword_with_a_field_model(case, tmp_path):
    """A MACEField program has one head: ``head Default`` loads it (and takes the field), an unknown name is refused by
    the reader with the available heads."""
    from ase.data import atomic_numbers
    from ase.io import write

    from support.lammps_helpers import lammps_variant, run_lammps

    PLUGIN, RUN, extra = lammps_variant("cpu")
    tm, at = case["tm"], case["at"]
    path = str(tmp_path / "field.tmace")
    tm.program.save(path)
    order = sorted(set(at.get_chemical_symbols()), key=lambda s: atomic_numbers[s])
    write(tmp_path / "data.lmp", at, format="lammps-data", specorder=order, masses=True)

    def script(head):
        return f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} head {head} precision fp64 efield {FIELD[0]} {FIELD[1]} {FIELD[2]} {extra}
pair_coeff * * {' '.join(order)}
run 0
"""

    rc, out = run_lammps(tmp_path, 1, script("Default"), RUN, check=False)
    assert rc == 0, out[-2000:]
    rc, out = run_lammps(tmp_path, 1, script("nosuch"), RUN, check=False)
    assert rc != 0 and "unknown head" in out, out[-2000:]


# ---------------------------------------------------------------------------------------------------- CUDA (#641)
def _cuda(case, precision="fp64", **kw):
    from support.devices import cuda_available

    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    from turbomace import load

    return load(case["tm"].program, device="cuda", precision=precision, radial="exact", **kw)


@needs_oracle
@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_against_mace_field(case, precision):
    """The CUDA engine (#641) against mace-field's calculator at zero and at a general field: energy, forces, stress
    and the polarisation ``-dE/dE / V`` from the backward pass; an energy-only call has no dipole."""
    from ase.stress import full_3x3_to_voigt_6_stress

    tm, ref, at = _cuda(case, precision), case["ref"], case["at"]
    assert tm.is_field
    n, vol = len(at), abs(np.linalg.det(at.cell.array))
    fp64 = precision == "fp64"
    for tag, field in (("zero", (0.0, 0.0, 0.0)), ("field", FIELD)):
        res = tm.compute(_with_field(at, field), forces=True, stress=True)
        de = abs(float(res["energy"]) - float(ref[tag + "_energy"]))
        df = np.abs(res["forces"] - ref[tag + "_forces"]).max()
        ds = np.abs(full_3x3_to_voigt_6_stress(res["stress"]) - ref[tag + "_stress"]).max()
        dp = np.abs(res["dipole"] / vol - ref[tag + "_polarization"]).max()
        pscale = max(np.abs(ref[tag + "_polarization"]).max(), 1e-3)
        if fp64:
            assert de <= 1e-9 * n and df <= 1e-8 and ds <= 1e-8 and dp <= 1e-8, (tag, de, df, ds, dp)
        else:
            assert de <= 2e-5 * n and df <= 2e-3 and ds <= 2e-4 and dp <= 2e-4 * pscale, (tag, de, df, ds, dp)
    only_energy = tm.compute(_with_field(at, FIELD), forces=False, stress=False)
    assert "dipole" not in only_energy
    assert abs(float(only_energy["energy"]) - float(ref["field_energy"])) <= (1e-9 if fp64 else 2e-5) * n


@needs_oracle
@pytest.mark.cuda
def test_cuda_matches_the_cpu_engine(case):
    """fp64 CUDA against the CPU engine on the same program: energy, forces, stress and dipole agree to rounding, also
    for a batch of two structures with different fields (each system reads its own field and sums its own dipole)."""
    cpu, gpu, at = case["tm"], _cuda(case), case["at"]
    b = at.copy()
    b.rattle(0.02, seed=3)
    batch = [_with_field(at, FIELD), _with_field(b, (-0.25, 0.0, 0.125))]
    rc, rg = cpu.compute(batch), gpu.compute(batch)
    scale = max(1.0, np.abs(rc["forces"]).max())
    assert np.abs(rg["energy"] - rc["energy"]).max() <= 1e-10 * len(at)
    assert np.abs(rg["forces"] - rc["forces"]).max() <= 1e-10 * scale
    assert np.abs(rg["stress"] - rc["stress"]).max() <= 1e-10
    assert rg["dipole"].shape == (2, 3)
    assert np.abs(rg["dipole"] - rc["dipole"]).max() <= 1e-9 * max(1.0, np.abs(rc["dipole"]).max())
    for s, a in enumerate(batch):  # the batch equals the structures one at a time
        one = gpu.compute(a)
        assert abs(float(one["energy"]) - rg["energy"][s]) <= 1e-10 * len(at)
        assert np.abs(one["dipole"] - rg["dipole"][s]).max() <= 1e-9 * max(1.0, np.abs(one["dipole"]).max())


@needs_oracle
@pytest.mark.cuda
def test_cuda_response_against_mace_field(case):
    """Born charges, susceptibility and polarisation of ``compute(response=True)`` on CUDA (central differences in the
    field: six evaluations of the batch at fields that differ only in the field input) against mace-field's autograd."""
    from turbomace.response import compute_with_response

    tm, ref, at = _cuda(case), case["ref"], case["at"]
    a = _with_field(at, FIELD)
    res = compute_with_response(tm, [a], True, step=1e-4)
    n = len(at)
    bec = ref["field_becs"].reshape(n, 3, 3)
    assert np.abs(res["becs"] - bec).max() <= 1e-5 * max(1.0, np.abs(bec).max())
    chi = ref["field_polarizability"].reshape(3, 3)
    assert np.abs(res["susceptibility"] - chi).max() <= 1e-5 * max(1.0, np.abs(chi).max())
    assert np.abs(res["polarization"] - ref["field_polarization"]).max() <= 1e-8
    assert np.abs(res["becs"].sum(0)).max() <= 1e-6 * max(1.0, np.abs(bec).max())


@needs_oracle
@pytest.mark.cuda
def test_cuda_receiver_tiling(case):
    """Forced receiver tiles: the layers holding a field block are not row-local, so they run whole and the others are
    tiled; the results equal the untiled call to rounding."""
    at = _with_field(case["at"], FIELD)
    whole = _cuda(case)
    whole.engine.auto_tile = False
    tiled = _cuda(case)
    tiled.engine.tile_rows = 16
    rw, rt = whole.compute(at), tiled.compute(at)
    assert whole.engine.memory_report()["tile_rows_active"] == 0
    report = tiled.engine.memory_report()
    assert report["tile_rows_active"] == 16
    assert report["tile_arena"] > 0  # a layer without a field block (the last) did run in tiles
    for k in ("energy", "forces", "stress", "dipole"):
        assert np.abs(np.asarray(rt[k]) - np.asarray(rw[k])).max() <= 1e-10 * max(1.0, np.abs(rw[k]).max()), k


_GRAPH_CHILD = """
import dataclasses, sys, numpy as np
from ase.io import read
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
at = read({xyz!r})
tm = load({path!r}, device={device!r}, precision="fp64", radial="exact")
g, cells, pbcs = build_graph([at], tm.r_max, tm.species_of)
g = dataclasses.replace(g, version=next_graph_version())  # one neighbour list: graphs capture and replay
out = []
for field in ([0.0, 0.0, 0.0], [0.125, -0.25, 0.375], [0.125, -0.25, 0.375], [-0.5, 0.25, 0.0], [0.0, 0.0, 0.0]):
    for _ in range(3):  # direct call, capture, replay; a new field replays the same graph with the new values
        r = tm.compute_graph(g, cells=cells, pbc=pbcs, external_fields=[field])
        out.append(np.concatenate([np.ravel(r[k]) for k in ("energy", "forces", "dE_dstrain", "dipole")]))
np.save({out!r}, np.array(out))
"""


@needs_oracle
@pytest.mark.cuda
def test_cuda_graph_replay_reads_the_current_field(case, tmp_path):
    """CUDA-graph replay (#641): the field is staged before the pipeline, so a replayed graph at a new field gives that
    field's results (the field response changes only the field). The same call sequence with ``TM_GRAPH=1`` (graphs
    captured, checked in the debug log), ``TM_GRAPH=0`` and on the CPU engine gives the same numbers."""
    from ase.io import write

    from support.devices import cuda_available
    from support.process_helpers import python_env, run_python

    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    xyz = str(tmp_path / "at.xyz")
    write(xyz, case["at"], format="extxyz")
    runs = {}
    for name, device, env in (("cpu", "cpu", {}), ("direct", "cuda", {"TM_GRAPH": "0"}),
                              ("graphs", "cuda", {"TM_GRAPH": "1", "TM_DEBUG": "1"})):
        out = str(tmp_path / f"{name}.npy")
        res = run_python(_GRAPH_CHILD.format(xyz=xyz, path=case["path"], device=device, out=out),
                         env=python_env(env, remove=("TM_PROFILE",)), options=("-W", "ignore"))
        runs[name] = np.load(out)
        if name == "graphs":
            assert "cuda graph: instantiated" in res.stderr, res.stderr[-3000:]
    d, g, c = runs["direct"], runs["graphs"], runs["cpu"]
    scale = max(1.0, np.abs(c).max())
    assert np.abs(g - d).max() <= 1e-12 * scale
    assert np.abs(d - c).max() <= 1e-9 * scale
    assert np.abs(d[3] - d[0]).max() > 1e-4  # the field matters: a stale replay would fail above