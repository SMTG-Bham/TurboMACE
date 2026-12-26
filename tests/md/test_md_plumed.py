"""A PLUMED bias on classical MD (#853): forces, energies and the virial against an analytic restraint, PLUMED
updated once per accepted step (PRINT rows and METAD hills) through a dropped structure, and the refusals of the
first slice."""

from pathlib import Path

import numpy as np
import pytest
import torch
from ase import units
from ase.geometry import find_mic
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from support.devices import requires_cuda
from support.relax_helpers import LJModel, thermal_argon
from turbomace.constraints import Hookean
from turbomace.md import HMA, MD, NPT, NVE, NVT, CRescale, Langevin, MonteCarloBarostat, Ramp, ReplicaExchange
from turbomace.pimd import PlumedBias
from turbomace.pimd.plumed import plumed_kernel

torch.set_default_dtype(torch.float64)


def _has_plumed():
    try:
        import plumed  # noqa: F401
    except ImportError:
        return False
    k = plumed_kernel()
    return bool(k) and Path(k).exists()


pytestmark = pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")
DT = 4.0
K = 0.5  # eV/A^2


def write(d, body):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plumed.dat"
    p.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\n" + body)
    return p


def restraint(d):
    return write(d, f"""d1: DISTANCE ATOMS=1,2
r: RESTRAINT ARG=d1 AT=0.0 KAPPA={K}
PRINT ARG=d1,r.bias STRIDE=1 FILE={d}/COLVAR
""")


def metad(d, pace=5):
    return write(d, f"""d1: DISTANCE ATOMS=1,2
m: METAD ARG=d1 SIGMA=0.05 HEIGHT=0.002 PACE={pace} BIASFACTOR=8 FILE={d}/HILLS
PRINT ARG=d1,m.bias STRIDE=1 FILE={d}/COLVAR
""")


def table(path):
    return np.array([[float(x) for x in line.split()] for line in Path(path).read_text().splitlines()
                     if line and not line.startswith("#")])


def test_restraint_matches_the_same_hookean_spring(tmp_path):
    """RESTRAINT AT=0 on a minimum-image distance is Hookean(k, rt=0): same forces (trajectory) and energies, and the
    spring's virial in the stress; the log's energy leaves the bias out and conserved keeps it."""
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    kw = dict(ensemble=NVE(), timestep=DT, log_interval=1, trajectory_interval=1, log_stress=True)
    ref = MD(LJModel(), constraints=Hookean(0, 1, k=K), **kw).run(at, steps=25)
    got = MD(LJModel(), constraints=None, **kw).run(at, steps=25, bias=PlumedBias(restraint(tmp_path)))
    assert not got.failed and got.steps == 25
    np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=1e-9)
    # The bias's virial dB/dstrain = K r (x) r enters the stress (Hookean adds its own only for a barostat)
    frames = np.concatenate([at.positions[None], got.trajectory])
    r, _ = find_mic(frames[:, 1] - frames[:, 0], at.cell, pbc=True)
    spring = K * r[:, :, None] * r[:, None, :] / at.get_volume() / units.GPa
    np.testing.assert_allclose(got.log["stress"] - ref.log["stress"], spring, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got.log["energy"] + got.log["bias"], ref.log["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(got.log["conserved"], ref.log["conserved"], rtol=0, atol=1e-10)
    d = np.linalg.norm(at.get_distance(0, 1, mic=True))
    assert got.log["bias"][0] == pytest.approx(0.5 * K * d**2, rel=1e-12)
    assert got.bias == pytest.approx(got.log["bias"][-1], rel=0, abs=0)
    assert got.energy == pytest.approx(ref.energy, rel=0, abs=1e-10)  # the biased run's energy, bias included
    colvar = table(tmp_path / "COLVAR")
    np.testing.assert_array_equal(colvar[:, 0], DT * np.arange(26))  # one row per step, step 0 included
    np.testing.assert_allclose(colvar[:, 2], got.log["bias"], rtol=1e-6)


def test_metad_deposits_once_per_pace_through_a_dropped_structure(tmp_path):
    """A structure that blows up in the first step is dropped and the step taken again for the other: its PLUMED
    is evaluated twice at that step but updated once, so its COLVAR and HILLS are those of the run alone."""
    ok = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    wild = thermal_argon((2, 2, 2), 40.0, 2, 5.26)
    wild.set_velocities(wild.get_velocities() * 1e12)
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=DT, log_interval=5, seed=3, noise="hash")
    alone = md.run(ok, temperature=40.0, steps=20, structure_ids=[0], bias=PlumedBias(metad(tmp_path / "alone")))
    with pytest.warns(UserWarning):
        both = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1],
                      bias=PlumedBias([metad(tmp_path / "ok"), metad(tmp_path / "wild")]))
    assert not both[0].failed and both[0].steps == 20
    assert both[1].failed and both[1].bias is None
    np.testing.assert_array_equal(both[0].atoms.positions, alone.atoms.positions)
    for name in ("COLVAR", "HILLS"):
        np.testing.assert_array_equal(table(tmp_path / "ok" / name), table(tmp_path / "alone" / name))
    np.testing.assert_array_equal(table(tmp_path / "ok" / "COLVAR")[:, 0], DT * np.arange(21))
    np.testing.assert_array_equal(table(tmp_path / "ok" / "HILLS")[:, 0], DT * np.array([5, 10, 15, 20]))
    assert len(table(tmp_path / "wild" / "COLVAR")) == 1  # its step 0, and nothing from the abandoned step


@pytest.mark.parametrize("case", ["ramp", "first_step", "exchange", "hma", "domains", "inputs", "type"])
def test_refusals_before_any_plumed_file(tmp_path, case):
    ats = [thermal_argon((2, 2, 2), 40.0, s, 5.26) for s in (1, 2)]
    inputs = [restraint(tmp_path / "a"), restraint(tmp_path / "b")]
    md_kw, run_kw = dict(ensemble=NVT(Langevin(0.02)), timestep=DT), dict(steps=3, temperature=40.0)
    bias = PlumedBias(inputs)
    err, match = NotImplementedError, None  # the reasons the MD guide states (#991)
    if case == "ramp":  # (with METAD: its well-tempering kBT is set once)
        run_kw["temperature"] = Ramp(40.0, 60.0)
        bias, match = PlumedBias([metad(tmp_path / "a"), metad(tmp_path / "b")]), "takes kBT once"
    elif case == "first_step":  # (a managed bias: only passthrough inputs with continuation=True continue)
        run_kw["first_step"], err, match = 5, ValueError, "no PLUMED state"
    elif case == "hma":  # (biased forces or reweighting: not settled)
        md_kw["hma"], match = HMA(), "not settled"
    elif case == "domains":  # (a split structure is not gathered for PLUMED)
        md_kw["domains"], match = (1, 1, 2), "not gathered"
    elif case == "exchange":  # (passthrough: TurboMACE cannot tell where its biases belong)
        run_kw["exchange"] = ReplicaExchange(interval=2)
        bias = PlumedBias([metad(tmp_path / "a"), metad(tmp_path / "b")], policy="passthrough")
    elif case == "inputs":
        bias, err = PlumedBias(inputs[:1]), ValueError
    else:
        bias, err = object(), TypeError
    with pytest.raises(err, match=match):
        MD(LJModel(), **md_kw).run(ats, bias=bias, **run_kw)
    assert not (tmp_path / "a" / "COLVAR").exists()


def test_batches_that_split_keep_each_structure_s_plumed(tmp_path):
    """With one structure per batch, each structure's context waits while the other runs: the same COLVAR, HILLS and
    trajectories as one batch of both."""
    ats = [thermal_argon((2, 2, 2), 40.0, s, 5.26) for s in (1, 2)]
    kw = dict(ensemble=NVT(Langevin(0.02)), timestep=DT, seed=3, noise="hash", log_interval=5)
    run = dict(temperature=40.0, steps=20, structure_ids=[0, 1])
    one = MD(LJModel(), **kw).run(ats, bias=PlumedBias([metad(tmp_path / "one" / f"s{i}") for i in (0, 1)]), **run)
    split, stats = MD(LJModel(), max_systems=1, **kw).run(
        ats, bias=PlumedBias([metad(tmp_path / "split" / f"s{i}") for i in (0, 1)]), return_stats=True, **run)
    assert stats.batches == 2
    for i in (0, 1):
        np.testing.assert_array_equal(split[i].atoms.positions, one[i].atoms.positions)
        np.testing.assert_array_equal(split[i].log["bias"], one[i].log["bias"])
        for name in ("COLVAR", "HILLS"):
            np.testing.assert_array_equal(table(tmp_path / "split" / f"s{i}" / name),
                                          table(tmp_path / "one" / f"s{i}" / name))


@requires_cuda
@pytest.mark.cuda
def test_cuda_engine_restraint_matches_hookean(tmp_path):
    """The same comparison on the CUDA engine (a device batch): the bias's host round trip at every step."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              radial="exact")
    at = sample_structures()[0]
    MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(0))
    Stationary(at)
    kw = dict(ensemble=NVE(), timestep=0.5, log_interval=1, trajectory_interval=1)
    ref = MD(tm, constraints=Hookean(0, 1, k=K), **kw).run(at, steps=20)
    got = MD(tm, constraints=None, **kw).run(at, steps=20, bias=PlumedBias(restraint(tmp_path)))
    np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-9)
    np.testing.assert_allclose(got.log["energy"] + got.log["bias"], ref.log["energy"], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(table(tmp_path / "COLVAR")[:, 0], 0.5 * np.arange(21))


def test_energy_restraint_scales_the_model_forces_and_virial(tmp_path):
    """RESTRAINT on ENERGY (passthrough): the bias force and virial are k (E - E0) times the model's, the bias energy
    k (E - E0)^2 / 2, at step 0 and through a short run (one PRINT row per step)."""
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    md = MD(LJModel(), ensemble=NVE(), timestep=DT, log_interval=1)
    ref = md.run(at, steps=0)
    k, gap = 2.0, 0.1
    inp = write(tmp_path, f"""e: ENERGY
r: RESTRAINT ARG=e AT={ref.energy - gap!r} KAPPA={k}
PRINT ARG=e,r.bias STRIDE=1 FILE={tmp_path}/COLVAR
""")
    got = md.run(at, steps=0, bias=PlumedBias(inp, policy="passthrough"))
    scale = 1.0 + k * gap
    assert got.bias == pytest.approx(0.5 * k * gap**2, rel=1e-9)
    assert got.energy == pytest.approx(ref.energy + got.bias, rel=0, abs=1e-12)
    np.testing.assert_allclose(got.atoms.get_forces(), scale * ref.atoms.get_forces(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got.atoms.get_stress(), scale * ref.atoms.get_stress(), rtol=1e-9, atol=1e-12)
    run = md.run(at, steps=5, bias=PlumedBias(inp, policy="passthrough"))
    assert not run.failed and run.steps == 5
    np.testing.assert_array_equal(table(tmp_path / "COLVAR")[:, 0], DT * np.arange(6))


@pytest.mark.parametrize("barostat", ["crescale", "mtk"])
def test_npt_restraint_matches_the_same_hookean_spring(tmp_path, barostat):
    """Under a continuous barostat the bias's virial drives the cell: the cell and the trajectory match Hookean's,
    whose pair virial a barostat reads (PLUMED gets the moving box at every step)."""
    from turbomace.md import MTK, Bussi, NoseHooverChain

    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    if barostat == "crescale":
        ens = NPT(Bussi(), CRescale(pressure=1.0, compressibility=0.05, tau=50.0))
    else:
        ens = NPT(NoseHooverChain(), MTK(pressure=1.0, tau=200.0))
    kw = dict(ensemble=ens, timestep=DT, log_interval=1, trajectory_interval=1, seed=5, noise="hash")
    ref = MD(LJModel(), constraints=Hookean(0, 1, k=K), **kw).run(at, steps=25, temperature=40.0)
    got = MD(LJModel(), constraints=None, **kw).run(at, steps=25, temperature=40.0,
                                                    bias=PlumedBias(restraint(tmp_path)))
    assert not got.failed and got.steps == 25
    if barostat == "crescale":
        # PLUMED must see this geometry without committing another output row.
        distance = got.atoms.get_distance(0, 1, mic=True)
        assert got.bias == pytest.approx(.5 * K * distance**2, rel=1e-10)
        assert got.energy == pytest.approx(ref.energy, abs=1e-9)
        np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=1e-9)
        np.testing.assert_allclose(got.atoms.get_stress(), ref.atoms.get_stress(), rtol=0, atol=1e-9)
        assert len(table(tmp_path / "COLVAR")) == len(got.log)
    assert abs(got.log["volume"][-1] - got.log["volume"][0]) > 1e-6  # the cell moved
    np.testing.assert_allclose(got.log["volume"], ref.log["volume"], rtol=1e-10)
    np.testing.assert_allclose(got.atoms.cell.array, ref.atoms.cell.array, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-9)
    np.testing.assert_allclose(got.log["conserved"], ref.log["conserved"], rtol=0, atol=1e-9)


@pytest.mark.parametrize("case", ["skewed", "bond"])
def test_restraint_matches_hookean_in_a_skewed_cell_and_with_a_rigid_bond(tmp_path, case):
    """The comparison of the first test in a triclinic cell (PLUMED's minimum image through a skewed box), and with
    a RATTLE bond elsewhere in the structure (the bias force is projected with the model's)."""
    from turbomace.constraints import FixBondLengths

    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    extra = []
    if case == "skewed":
        at.set_cell(at.cell.array @ np.array([[1.0, 0.0, 0.0], [0.18, 1.0, 0.0], [-0.12, 0.09, 1.0]]),
                    scale_atoms=True)
    else:
        extra = [FixBondLengths([(2, 3)])]
    kw = dict(ensemble=NVE(), timestep=DT, log_interval=1, trajectory_interval=1)
    ref = MD(LJModel(), constraints=[Hookean(0, 1, k=K)] + extra, **kw).run(at, steps=25)
    got = MD(LJModel(), constraints=extra or None, **kw).run(at, steps=25, bias=PlumedBias(restraint(tmp_path)))
    assert not got.failed and got.steps == 25
    np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got.log["energy"] + got.log["bias"], ref.log["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(got.log["conserved"], ref.log["conserved"], rtol=0, atol=1e-10)
    r, _ = find_mic(at.positions[1] - at.positions[0], at.cell, pbc=True)
    assert got.log["bias"][0] == pytest.approx(0.5 * K * (r @ r), rel=1e-12)
    if case == "bond":
        frames = got.trajectory
        lengths = np.linalg.norm(find_mic(frames[:, 3] - frames[:, 2], at.cell, pbc=True)[0], axis=1)
        np.testing.assert_allclose(lengths, at.get_distance(2, 3, mic=True), rtol=1e-9)


def test_bias_matches_one_bead_pimd_at_the_same_geometry(tmp_path):
    """The same input on the same structure gives the same bias in MD and in one-bead PIMD at step 0 (where both
    sit at the input geometry), and the same first COLVAR row."""
    from turbomace.pimd import pimd

    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    md = MD(LJModel(), ensemble=NVE(), timestep=DT, log_interval=1).run(
        at, steps=0, bias=PlumedBias(restraint(tmp_path / "md")))
    pi = pimd([at], LJModel(), beads=1, steps=0, temperature=40.0, timestep=DT, log_interval=1,
              bias=PlumedBias(restraint(tmp_path / "pimd")))
    pi = pi[0] if isinstance(pi, list) else pi
    assert md.log["bias"][0] == pytest.approx(float(pi.log["bias"][0]), rel=1e-12)
    np.testing.assert_allclose(table(tmp_path / "md" / "COLVAR")[0], table(tmp_path / "pimd" / "COLVAR")[0],
                               rtol=1e-9)


def test_passthrough_continuation_repeats_no_row_or_hill(tmp_path):
    """20 steps, then 20 more with first_step=20 and continuation=True, give the HILLS and COLVAR of 40 steps in one
    call: no row or hill repeated at step 20, and the trajectory continues (PLUMED reads its hills back as text)."""
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    md = MD(LJModel(), ensemble=NVE(), timestep=DT, log_interval=5)
    whole = md.run(at, steps=40, bias=PlumedBias(metad(tmp_path / "whole"), policy="passthrough"))
    part = md.run(at, steps=20, bias=PlumedBias(metad(tmp_path / "part"), policy="passthrough"))
    rest = md.run(part.atoms, steps=20, first_step=20,
                  bias=PlumedBias(tmp_path / "part" / "plumed.dat", policy="passthrough", continuation=True))
    assert not rest.failed and rest.steps == 40
    a, b = table(tmp_path / "whole" / "HILLS"), table(tmp_path / "part" / "HILLS")
    np.testing.assert_array_equal(b[:, 0], DT * np.array([5, 10, 15, 20, 25, 30, 35, 40]))
    np.testing.assert_array_equal(b[:, 0], a[:, 0])
    np.testing.assert_allclose(b[:, 1:], a[:, 1:], rtol=1e-9, atol=1e-12)
    colvar = table(tmp_path / "part" / "COLVAR")
    np.testing.assert_array_equal(colvar[:, 0], DT * np.arange(41))  # step 20 once
    np.testing.assert_allclose(colvar, table(tmp_path / "whole" / "COLVAR"), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(rest.atoms.positions, whole.atoms.positions, rtol=0, atol=1e-8)


def test_monte_carlo_barostat_includes_the_bias_in_trial_volumes(tmp_path):
    """MonteCarloBarostat with a PLUMED restraint against the same Hookean spring (whose energy the trial volumes
    include): the same accepted moves, cells and trajectory. A PRINT at every step shows the accepted geometry once
    per step, also after a rejected trial (PLUMED is calculated at the accepted geometry again before its update)."""
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    baro = dict(pressure=1.0, interval=1, max_dv=0.3, adapt=False)
    kw = dict(timestep=DT, log_interval=1, trajectory_interval=1, seed=5, noise="hash")
    ref = MD(LJModel(), ensemble=NPT(Langevin(0.02), MonteCarloBarostat(**baro)), constraints=Hookean(0, 1, k=K),
             **kw).run(at, steps=30, temperature=40.0)
    got = MD(LJModel(), ensemble=NPT(Langevin(0.02), MonteCarloBarostat(**baro)), constraints=None, **kw).run(
        at, steps=30, temperature=40.0, bias=PlumedBias(restraint(tmp_path)))
    assert not got.failed and got.steps == 30
    volumes = got.log["volume"]
    assert 0 < np.count_nonzero(np.diff(volumes)) < 30  # some moves accepted, some rejected
    np.testing.assert_allclose(volumes, ref.log["volume"], rtol=1e-12)
    np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-10)
    colvar = table(tmp_path / "COLVAR")
    np.testing.assert_array_equal(colvar[:, 0], DT * np.arange(31))
    frames = np.concatenate([at.positions[None], got.trajectory])
    scale = (volumes / volumes[0]) ** (1 / 3)
    d = [np.linalg.norm(find_mic(f[1] - f[0], at.cell.array * s, pbc=True)[0]) for f, s in zip(frames, scale)]
    np.testing.assert_allclose(colvar[:, 1], d, rtol=1e-6)  # PRINT saw the accepted geometry, not a trial one


def test_replica_exchange_with_a_restraint_matches_hookean(tmp_path):
    """Temperature swaps between structures that keep their own static bias: the acceptance reads the biased
    energies, so the swaps, targets and trajectories are those of the same Hookean spring on each replica."""
    ats = [thermal_argon((2, 2, 2), 40.0, 1, 5.26) for _ in range(4)]
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=DT, log_interval=1, trajectory_interval=1, seed=7, noise="hash")
    run = dict(temperature=[30.0, 40.0, 55.0, 75.0], steps=40, exchange=ReplicaExchange(interval=2))
    ref = MD(LJModel(), constraints=Hookean(0, 1, k=K), **kw).run(ats, **run)
    got = MD(LJModel(), constraints=None, **kw).run(
        ats, bias=PlumedBias([restraint(tmp_path / f"r{i}") for i in range(4)]), **run)
    swaps = sum(np.count_nonzero(np.diff(r.log["target_temperature"])) for r in got)
    assert swaps > 0  # some temperatures moved
    for a, b in zip(got, ref):
        assert not a.failed
        np.testing.assert_array_equal(a.log["target_temperature"], b.log["target_temperature"])
        np.testing.assert_allclose(a.trajectory, b.trajectory, rtol=0, atol=1e-10)
        np.testing.assert_allclose(a.log["energy"] + a.log["bias"], b.log["energy"], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(got[0].exchange["acceptance"], ref[0].exchange["acceptance"])


def test_metad_with_replica_exchange_keeps_each_bias_at_its_temperature(tmp_path):
    """Parallel-tempering metadynamics: each well-tempered METAD (its HILLS, COLVAR and kBT) belongs to a
    temperature, and a structure that takes another temperature takes its bias. Each structure's logged bias is the
    one PLUMED printed for the temperature it held at that step, and every swap moved a bias."""
    temps = [30.0, 40.0, 55.0, 75.0]
    ats = [thermal_argon((2, 2, 2), 40.0, 1, 5.26) for _ in range(4)]
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=DT, log_interval=1, trajectory_interval=1, seed=7, noise="hash")
    inputs = [write(tmp_path / f"t{k}", f"""d1: DISTANCE ATOMS=1,2
m: METAD ARG=d1 SIGMA=0.05 HEIGHT=0.002 PACE=2 BIASFACTOR=8 FILE={tmp_path}/t{k}/HILLS
PRINT ARG=d1,m.bias STRIDE=1 FILE={tmp_path}/t{k}/COLVAR FMT=%.17g
""") for k in range(4)]
    out = MD(LJModel(), **kw).run(ats, bias=PlumedBias(inputs),
                                  temperature=temps, steps=60, exchange=ReplicaExchange(interval=2))
    colvar = [table(tmp_path / f"t{k}" / "COLVAR") for k in range(4)]  # time, d1, m.bias of each temperature
    held = np.array([[temps.index(t) for t in np.round(r.log["target_temperature"], 6)] for r in out])
    assert np.any(held != held[:, :1])  # temperatures moved
    assert all(sorted(col) == [0, 1, 2, 3] for col in held.T)  # each temperature held by one structure at a time
    for s, r in enumerate(out):
        assert not r.failed
        for row in range(len(r.log["step"])):
            k, step = held[s, row], int(r.log["step"][row])
            # the bias of step n was evaluated before step n's exchange, at the temperature held after step n-1
            k = held[s, row - 1] if row and step % 2 == 0 else k
            line = colvar[k][np.isclose(colvar[k][:, 0], step * DT)]
            np.testing.assert_allclose(r.log["bias"][row], line[-1, 2], rtol=1e-9, atol=1e-12)
    for k in range(4):
        assert (tmp_path / f"t{k}" / "HILLS").exists()


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_native_context_gives_the_python_binding_s_run(tmp_path, ensemble):
    """backend='native' (turbomace._plumed_native, #852) runs the same kernel with the same calls: a METAD run on
    two structures, and a restraint under a barostat, give identical trajectories, biases and PLUMED files."""
    pytest.importorskip("turbomace._plumed_native")
    ats = [thermal_argon((2, 2, 2), 40.0, s, 5.26) for s in (1, 2)]
    kw = dict(timestep=DT, log_interval=1, trajectory_interval=1, seed=3)
    if ensemble == "npt":
        kw["ensemble"] = NPT(Langevin(0.05), CRescale(pressure=0.1, tau=200.0, compressibility=1e-2))
        make = restraint
    else:
        kw["ensemble"] = NVT(Langevin(0.05))
        make = lambda d: metad(d, pace=2)  # noqa: E731
    runs = {}
    for be in ("python", "native"):
        bias = PlumedBias([make(tmp_path / be / f"s{i}") for i in range(2)], backend=be)
        runs[be] = MD(LJModel(), **kw).run(ats, bias=bias, temperature=40.0, steps=30)
    for a, b in zip(runs["python"], runs["native"]):
        np.testing.assert_array_equal(b.trajectory, a.trajectory)
        np.testing.assert_array_equal(b.log["bias"], a.log["bias"])
    for i in range(2):
        for name in ("COLVAR",) + (("HILLS",) if ensemble == "nvt" else ()):
            np.testing.assert_array_equal(table(tmp_path / "native" / f"s{i}" / name),
                                          table(tmp_path / "python" / f"s{i}" / name))


def test_native_backend_is_checked():
    with pytest.raises(ValueError, match="backend"):
        PlumedBias([], backend="fast")


def _opes_input(d):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d1: DISTANCE ATOMS=1,2
opes: OPES_METAD ARG=d1 PACE=2 BARRIER=0.05 SIGMA=0.05 FILE={d}/KERNELS STATE_WFILE={d}/STATE STATE_WSTRIDE=10
PRINT ARG=d1,opes.bias STRIDE=1 FILE={d}/COLVAR FMT=%.17g
""")
    return p


def _needs_opes(tmp_path):
    """Skip unless the PLUMED kernel has the OPES module (PLUMED_OPES=1 bash build_tools/install_plumed.sh)."""
    from turbomace.pimd.plumed import _Context

    try:
        _Context(2, np.ones(2), None, 0.01, 1.0, _opes_input(tmp_path / "probe"), tmp_path / "probe.log", False,
                 plumed_kernel()).close()
    except Exception:
        pytest.skip("needs a PLUMED kernel with the OPES module")


@pytest.mark.parametrize("backend", ["python", "native"])
def test_opes_metad_passthrough_in_md(tmp_path, backend):
    """OPES (#856) through a passthrough input: each structure's logged bias is the one OPES printed at that step,
    the bias grows from zero as kernels are deposited, and OPES writes its kernels and state."""
    _needs_opes(tmp_path)
    if backend == "native":
        pytest.importorskip("turbomace._plumed_native")
    ats = [thermal_argon((2, 2, 2), 40.0, s, 5.26) for s in (1, 2)]
    bias = PlumedBias([_opes_input(tmp_path / f"s{i}") for i in range(2)], policy="passthrough", backend=backend)
    out = MD(LJModel(), ensemble=NVT(Langevin(0.05)), timestep=DT, log_interval=1, seed=3).run(
        ats, bias=bias, temperature=40.0, steps=40)
    for i, r in enumerate(out):
        assert not r.failed
        col = table(tmp_path / f"s{i}" / "COLVAR")
        for row, step in enumerate(r.log["step"]):
            line = col[np.isclose(col[:, 0], step * DT)]
            np.testing.assert_allclose(r.log["bias"][row], line[-1, 2], rtol=1e-12, atol=1e-15)
        assert np.ptp(r.log["bias"]) > 0
        assert (tmp_path / f"s{i}" / "KERNELS").stat().st_size > 0 and (tmp_path / f"s{i}" / "STATE").exists()


def test_a_ramp_with_a_restraint_matches_hookean(tmp_path):
    """A static bias under a moving target temperature: the same trajectories and energies as the Hookean spring."""
    ats = [thermal_argon((2, 2, 2), 40.0, s, 5.26) for s in (1, 2)]
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=DT, log_interval=1, trajectory_interval=1, seed=4, noise="hash")
    run = dict(temperature=Ramp(30.0, 90.0), steps=40)
    ref = MD(LJModel(), constraints=Hookean(0, 1, k=K), **kw).run(ats, **run)
    got = MD(LJModel(), **kw).run(ats, bias=PlumedBias([restraint(tmp_path / f"r{i}") for i in range(2)]), **run)
    for a, b in zip(got, ref):
        assert np.ptp(a.log["target_temperature"]) > 50
        np.testing.assert_array_equal(a.log["target_temperature"], b.log["target_temperature"])
        np.testing.assert_allclose(a.trajectory, b.trajectory, rtol=0, atol=1e-10)
        np.testing.assert_allclose(a.log["energy"] + a.log["bias"], b.log["energy"], rtol=0, atol=1e-10)


def _stop_inputs(d, basins):
    """One passthrough input per structure printing the distance 1-2, with a COMMITTOR on it where ``basins`` has
    one (``(lower, upper)`` in A)."""
    out = []
    for i, basin in enumerate(basins):
        line = ("" if basin is None else
                f"COMMITTOR ARG=d1 STRIDE=1 BASIN_LL1={basin[0]} BASIN_UL1={basin[1]} FILE={d}/committor{i}\n")
        out.append(write(d / f"s{i}", f"d1: DISTANCE ATOMS=1,2\n{line}PRINT ARG=d1 STRIDE=1 FILE={d}/COLVAR{i} "
                                      "FMT=%.17g\n"))
    return out


@pytest.mark.parametrize("backend", ["python", "native"])
def test_a_committor_stops_only_its_structure(tmp_path, backend):
    """PLUMED stop requests (#850). Without one, the distance 1-2 of structure 0 first falls to 3.705 A at step 12
    and that of structure 1 first rises to 3.80 A at step 8. A COMMITTOR on each ends that structure at that step
    (``stopped``, not failed) with the state of a run of that many steps. The other continues with the same hash
    noise in a new batch. A structure that starts in its basin ends at step 0; a stop at the last
    step ends the batch as usual."""
    if backend == "native":
        from turbomace.pimd.plumed import _native_context

        try:
            _native_context("native")
        except Exception:  # noqa: BLE001
            pytest.skip("the native PLUMED module is not built")
    ats = [thermal_argon((2, 2, 2), 40.0, s, 5.26) for s in (1, 2)]
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=DT, log_interval=1, seed=3, noise="hash")
    run = dict(temperature=40.0, structure_ids=[0, 1])

    def bias(d, basins):
        return PlumedBias(_stop_inputs(tmp_path / d, basins), policy="passthrough", backend=backend)

    ref = md.run(ats, steps=20, bias=bias("ref", (None, None)), **run)
    d0, d1 = (table(tmp_path / "ref" / f"COLVAR{i}")[:, 1] for i in (0, 1))
    assert np.flatnonzero(d0 <= 3.705)[0] == 12 and np.flatnonzero(d1 >= 3.80)[0] == 8
    short = {n: md.run(ats, steps=n, bias=bias(f"short{n}", (None, None)), **run) for n in (8, 12)}

    one, stats = md.run(ats, steps=20, bias=bias("one", ((0, 3.705), None)), return_stats=True, **run)
    assert [(r.stopped, r.failed, r.steps) for r in one] == [(True, False, 12), (False, False, 20)]
    assert stats.batches == 2
    got, want = one[0], short[12][0]  # ended in the batch both started in: the same bits
    np.testing.assert_array_equal(got.atoms.positions, want.atoms.positions)
    np.testing.assert_array_equal(got.atoms.get_velocities(), want.atoms.get_velocities())
    np.testing.assert_array_equal(got.log, want.log)
    assert (got.energy, got.bias) == (want.energy, want.bias)
    # continued in a new batch, which evaluates its forces again at the same positions (a new neighbour list and
    # batch). Last-bit force differences (1e-17 eV/A here) changed one
    # position by 3.5e-18 A over the remaining eight steps on Linux.
    got, want = one[1], ref[1]
    np.testing.assert_allclose(got.atoms.positions, want.atoms.positions, rtol=0, atol=1e-16)
    np.testing.assert_allclose(got.atoms.get_velocities(), want.atoms.get_velocities(), rtol=1e-12, atol=1e-16)
    for name in ("energy", "kinetic", "conserved", "bias"):
        np.testing.assert_allclose(got.log[name], want.log[name], rtol=1e-12, atol=1e-14)
    assert [ln for ln in (tmp_path / "one" / "committor0").read_text().splitlines() if "COMMITTED" in ln]
    np.testing.assert_array_equal(table(tmp_path / "one" / "COLVAR1"), table(tmp_path / "ref" / "COLVAR1"))

    both = md.run(ats, steps=20, bias=bias("both", ((0, 3.705), (3.80, 9))), **run)
    assert [(r.stopped, r.steps) for r in both] == [(True, 12), (True, 8)]
    np.testing.assert_array_equal(both[1].atoms.positions, short[8][1].atoms.positions)
    # Repeat the split at step 8 with no COMMITTOR on structure 0.
    split = md.run(ats, steps=12, bias=bias("split", (None, (3.80, 9))), **run)
    np.testing.assert_array_equal(both[0].atoms.positions, split[0].atoms.positions)
    np.testing.assert_array_equal(both[0].log, split[0].log)
    # Structure 0 advances four steps in a different batch after the stop at 8.
    # Two coordinates differed by at most 1.1e-18 A on Linux.
    np.testing.assert_allclose(both[0].atoms.positions, short[12][0].atoms.positions, rtol=0, atol=1e-16)

    start = md.run(ats, steps=20, bias=bias("start", (None, (3.71, 3.73))), **run)  # d1 = 3.7194 A at step 0
    assert [(r.stopped, r.steps) for r in start] == [(False, 20), (True, 0)]
    np.testing.assert_array_equal(start[1].atoms.positions, ats[1].positions)
    np.testing.assert_array_equal(start[0].atoms.positions, ref[0].atoms.positions)

    last = md.run(ats, steps=12, bias=bias("last", ((0, 3.705), None)), **run)
    assert [(r.stopped, r.steps) for r in last] == [(True, 12), (False, 12)]
    np.testing.assert_array_equal(last[1].atoms.positions, short[12][1].atoms.positions)
