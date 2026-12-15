"""Isotropic constant-pressure path-integral MD by stochastic cell rescaling of the centroids.

Checks that hold exactly:

* **Ideal gas.** Free particles in a periodic box have ``Z(V) ~ V^N`` at any bead number (the internal modes do not
  depend on the volume), so the volume is gamma-distributed: mean ``(N+1) kB T/P0``, variance ``(N+1) (kB T/P0)^2``.
  The internal modes are not scaled, so their spread is the free ring polymer's at every volume.
* **Any potential.** ``<P_cv> = P0`` (the centroid-virial pressure is the generalised force on the volume, and
  ``int dV d/dV [exp(-beta P0 V) Z(V)] = 0``).
* **One bead.** The same ensemble as :class:`turbomace.md.CRescale` on the same potential.
* **A restrained pair.** A centroid restraint holding two of the ideal gas's atoms together leaves
  ``Z(V) ~ V^(N-1)``: mean ``N kB T/P0``. Without the bias's ``dB/dstrain`` in the barostat's pressure it would be
  ``(N+1) kB T/P0``.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from support.relax_helpers import LJCalculator, LJModel, thermal_argon
from turbomace import units
from turbomace.pimd import (PILE, CentroidBarostat, DistanceCV, DistanceRestraint, isotope_fep, isotope_free_energy,
                            mean_and_error, pimd, read_trajectory, rpmd, rpmd_rate)
from turbomace.pimd.config import PIMDConfig
from turbomace.pimd.driver import LOG_NPT_DTYPE
from turbomace.pimd.forces import Contraction
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

T_AR = 60.0


def walker_mean(series, skip):
    stats = [mean_and_error(s, skip=skip) for s in series]
    return np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)


def argon(n=8):
    return [thermal_argon((2, 2, 2), T_AR, seed=i) for i in range(n)]


def gamma_gas(n_atoms, n_walkers, shape, scale, seed, pair=False):
    """Ideal-gas walkers whose volumes are drawn from their exact Gamma law, so the runs need no equilibration and
    the walkers are independent replicates (#741); with ``pair`` atom 1 starts 1 A from atom 0."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_walkers):
        edge = rng.gamma(shape, scale) ** (1 / 3)
        pos = rng.random((n_atoms, 3)) * edge
        if pair:
            u = rng.normal(size=3)
            pos[1] = pos[0] + u / np.linalg.norm(u)
        out.append(Atoms("H" * n_atoms, positions=pos, cell=np.eye(3) * edge, pbc=True))
    return out


def replicate_mean(series):
    """Mean over walkers of each walker's mean, with the standard error from the spread of the walkers' means."""
    means = np.array([np.mean(s) for s in series])
    return means.mean(), means.std(ddof=1) / np.sqrt(len(means))


def test_ideal_gas_volume_is_gamma_distributed():
    """Free hydrogens (P = 2, 300 K): the volume's mean and variance are the gamma distribution's within errors, and
    the internal modes keep the free ring polymer's spread while the box breathes.

    The walkers start from the Gamma law and the barostat's tau is 150 fs, so 3000 steps give a standard error of
    about 2% of the mean (#741; 10000 steps from a fixed box with tau 500 fs before). Over seeds 1-3 the mean is
    within 0.94 standard errors and the variance within 0.98; the error is 1.8-2.1% of v0."""
    T, N, W, P = 300.0, 8, 48, 2
    kt = units.kB * T
    v0 = 500.0
    p0 = (N + 1) * kt / v0  # eV/A^3: the mean volume is v0
    gas = gamma_gas(N, W, N + 1, kt / p0, seed=102)
    res = pimd(gas, HarmonicTrap(0.0), beads=P, temperature=T, timestep=0.5, steps=3000, seed=2, init="free",
               thermostat=PILE(tau=50.0), log_interval=10, trajectory_interval=50,
               barostat=CentroidBarostat(pressure=p0 / units.GPa, compressibility=units.GPa / p0, tau=150.0))
    mean, err = replicate_mean([r.log["volume"] for r in res])
    assert abs(mean - v0) < 4 * err and err < 0.025 * v0, (mean, err)
    var, verr = replicate_mean([(r.log["volume"] - v0) ** 2 for r in res])
    assert abs(var - (N + 1) * (kt / p0) ** 2) < 4 * verr, (var, verr)
    beta = 1.0 / kt
    wk = frequencies(P)[1:] * P / (beta * units.hbar)
    internal = np.sum(1.0 / (beta * 1.008 * wk ** 2))  # <u^2> per Cartesian component
    rg2 = np.concatenate([r.rgyr ** 2 for r in res])
    assert np.mean(rg2) == pytest.approx(3 * internal, rel=0.03)


def test_restrained_pair_adds_its_virial_once():
    """The ideal gas with two atoms' centroids held at 1 A by a ``DistanceRestraint`` (minimum image): the pair has
    one free position, so the volume is gamma-distributed with shape ``N``, mean ``N kB T/P0`` and variance
    ``N (kB T/P0)^2``; leaving the bias's ``dB/dstrain`` out of the barostat's pressure would give the free gas's
    ``(N+1)/N`` times larger mean.

    N = 3 makes that gap 33% (12.5% at N = 8), so 3000 steps from the Gamma law resolve it (#741; 10000 steps of
    N = 8 from a fixed box before): over seeds 1-6 the wrong mean is 5.3-7.3 standard errors away (5.6 before), the
    mean is within 0.83 and the variance within 2.2. The barostat's tau stays 500 fs: at 150 fs the restraint energy
    came out 8-13% above kT/2 (3% at 500 fs)."""
    T, N, W, P = 300.0, 3, 48, 2
    kt = units.kB * T
    v0 = 500.0
    p0 = N * kt / v0
    gas = gamma_gas(N, W, N, kt / p0, seed=103, pair=True)
    res = pimd(gas, HarmonicTrap(0.0), beads=P, temperature=T, timestep=0.5, steps=3000,
               seed=3, init="free", thermostat=PILE(tau=50.0), log_interval=10,
               bias=DistanceRestraint(0, 1, 1.0, 20.0, pbc=True),
               barostat=CentroidBarostat(pressure=p0 / units.GPa, compressibility=units.GPa / p0, tau=500.0))
    mean, err = replicate_mean([r.log["volume"] for r in res])
    assert abs(mean - v0) < 4 * err and 4 * err < v0 / N, (mean, err)
    var, verr = replicate_mean([(r.log["volume"] - v0) ** 2 for r in res])
    assert abs(var - N * (kt / p0) ** 2) < 4 * verr, (var, verr)
    bias = np.concatenate([r.log["bias"] for r in res])
    assert np.mean(bias) == pytest.approx(0.5 * kt, rel=0.1)  # one restrained degree of freedom


def test_biased_restarts_are_bit_for_bit(tmp_path, monkeypatch):
    """With a bias and a barostat, a crashed run restarts bit for bit (the bias's strain derivative is
    checkpointed), and speculative chunks give the single-step bits with rebuilt lists (an undone chunk evaluates the
    bias again at its start)."""
    trap = dict(beads=4, temperature=300.0, timestep=0.5, seed=5, thermostat=PILE(tau=20.0), log_interval=5,
                init="free", bias=DistanceRestraint(0, 2, 0.5, 2.0, pbc=True),
                barostat=CentroidBarostat(pressure=0.5, compressibility=1.0, tau=100.0))
    model = HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0))
    ref = pimd(trapped(2), model, steps=60, **trap)
    d = tmp_path / "crash"
    with pytest.raises(Crash):
        pimd(trapped(2), crash_after(HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0)), 45), steps=60, checkpoint_dir=d,
             checkpoint_interval=20, **trap)
    again = pimd(trapped(2), model, steps=60, checkpoint_dir=d, **trap)
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_array_equal(b.log, a.log)
    assert np.ptp(ref[0].log["volume"]) > 0
    kw = dict(beads=4, temperature=T_AR, timestep=4.0, seed=5, thermostat=PILE(tau=100.0), log_interval=5, skin=0.3,
              bias=DistanceRestraint(0, 1, 3.9, 1.0, pbc=True), steps=60, return_stats=True,
              barostat=CentroidBarostat(pressure=0.5, compressibility=0.3, tau=200.0))
    monkeypatch.setenv("TM_PIMD_SYNC", "1")
    single, _ = pimd(argon(2), LJModel(), **kw)
    monkeypatch.setenv("TM_PIMD_SYNC", "16")
    chunked, stats = pimd(argon(2), LJModel(), **kw)
    assert stats.chunks > 0 and stats.replays > 0
    for a, b in zip(single, chunked):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_array_equal(b.log, a.log)


def test_plumed_bias_follows_the_device_restraint(tmp_path):
    """PLUMED's RESTRAINT on a DISTANCE under the barostat gives the trajectory of the same ``DistanceRestraint``:
    PLUMED's virial enters the barostat's pressure with the right sign, and PLUMED sees the cell as it changes."""
    plumed = pytest.importorskip("plumed")  # noqa: F841
    from turbomace.pimd import PlumedBias
    from turbomace.pimd.plumed import plumed_kernel

    if plumed_kernel() is None:
        pytest.skip("needs PLUMED's kernel (PLUMED_KERNEL)")
    inp = tmp_path / "plumed.dat"
    inp.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,3\nRESTRAINT ARG=d AT=0.5 KAPPA=2.0\n")
    trap = dict(beads=4, temperature=300.0, timestep=0.5, steps=40, seed=5, thermostat=PILE(tau=20.0), log_interval=5,
                init="free", barostat=CentroidBarostat(pressure=0.5, compressibility=1.0, tau=100.0))
    model = HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0))
    dev = pimd(trapped(1)[0], model, bias=DistanceRestraint(0, 2, 0.5, 2.0, pbc=True), **trap)
    plu = pimd(trapped(1)[0], model, bias=PlumedBias(inp), **trap)
    assert np.ptp(dev.log["volume"]) > 0
    for name in ("volume", "bias", "potential", "pressure_cv"):
        np.testing.assert_allclose(plu.log[name], dev.log[name], rtol=1e-9, atol=1e-12)


BARO_AR = dict(pressure=0.2, compressibility=0.3, tau=400.0)
KW_AR = dict(temperature=T_AR, timestep=4.0, seed=1, thermostat=PILE(tau=100.0), log_interval=5)


def test_crystal_pressure_identity():
    """LJ argon (60 K, P = 4): the mean centroid-virial pressure equals the target within errors while the neighbour
    lists are rebuilt as the cell moves."""
    res, stats = pimd(argon(), LJModel(), beads=4, steps=2500, barostat=CentroidBarostat(**BARO_AR),
                      return_stats=True, **KW_AR)
    mean, err = walker_mean([r.log["pressure_cv"] for r in res], 100)
    assert abs(mean - 0.2) < 4 * err and err < 0.01, (mean, err)
    assert stats.rebuilds > 20


@pytest.mark.slow
def test_one_bead_matches_md_crescale():
    """LJ argon at one bead: the mean volume is :class:`turbomace.md.CRescale`'s on the same potential (an
    independent implementation of stochastic cell rescaling, with the kinetic pressure and velocity scaling)."""
    from turbomace.md import MD, NPT, CRescale, Langevin

    one = pimd(argon(), LJModel(), beads=1, steps=4000, barostat=CentroidBarostat(**BARO_AR), **KW_AR)
    md = MD(LJModel(), ensemble=NPT(Langevin(0.01), CRescale(**BARO_AR)), timestep=4.0, log_interval=5,
            seed=1).run(argon(), temperature=T_AR, steps=4000)
    v1, e1 = walker_mean([r.log["volume"] for r in one], 160)
    v2, e2 = walker_mean([r.log["volume"] for r in md], 160)
    assert abs(v1 - v2) < 4 * np.hypot(e1, e2), (v1, e1, v2, e2)
    s1, f1 = walker_mean([(r.log["volume"] - v1) ** 2 for r in one], 160)  # and the volume's variance
    s2, f2 = walker_mean([(r.log["volume"] - v2) ** 2 for r in md], 160)
    assert abs(s1 - s2) < 4 * np.hypot(f1, f2), (s1, f1, s2, f2)


def test_compression_keeps_the_lists_and_the_energy_consistent():
    """A crystal compressed by 1 GPa: its cell shrinks by several percent with rebuilt lists, and the final logged
    potential is a fresh evaluation of the final beads in the final cell; the result carries that cell."""
    res, stats = pimd(argon(2), LJModel(), beads=4, temperature=T_AR, timestep=4.0, steps=600, seed=3,
                      thermostat=PILE(tau=100.0), log_interval=50, skin=0.3, return_stats=True,
                      barostat=CentroidBarostat(pressure=1.0, compressibility=0.3, tau=200.0))
    v0 = thermal_argon((2, 2, 2), T_AR).get_volume()
    for r in res:
        assert r.log["volume"][-1] < 0.95 * v0
        assert r.atoms.get_volume() == pytest.approx(r.log["volume"][-1], rel=1e-12)
        calc = LJCalculator()
        energies = []
        for bead in r.beads:
            a = r.atoms.copy()
            a.positions = bead
            a.calc = calc
            energies.append(a.get_potential_energy())
        assert np.mean(energies) == pytest.approx(r.energy, rel=1e-10, abs=1e-10)
    assert stats.rebuilds > 5


def trapped(n_walkers, box=6.0):
    """Hydrogens in a trap at the centre of a periodic box (no pairs, so no neighbour list: restarts are bit for bit;
    the trap's strain derivative is not zero)."""
    pos = box / 2 + 0.3 * np.arange(3)[:, None] * np.ones(3)
    return [Atoms("H3", positions=pos, cell=np.eye(3) * box, pbc=True) for _ in range(n_walkers)]


def test_restarts_chunks_frames_and_splittings(tmp_path, monkeypatch):
    """A crashed run restarts bit for bit (the cells and the strain derivative are checkpointed) and a run extended
    from a checkpoint equals the longer run; speculative chunks give the single-step bits with rebuilt lists; the
    frames keep their cells; BCOCB with the Cayley step and Eco springs run."""
    trap = dict(beads=4, temperature=300.0, timestep=0.5, seed=5, thermostat=PILE(tau=20.0), log_interval=5,
                trajectory_interval=5, init="free",
                barostat=CentroidBarostat(pressure=0.5, compressibility=1.0, tau=100.0))
    model = HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0))
    ref = pimd(trapped(2), model, steps=60, **trap)
    d = tmp_path / "crash"
    with pytest.raises(Crash):
        pimd(trapped(2), crash_after(HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0)), 45), steps=60, checkpoint_dir=d,
             checkpoint_interval=20, **trap)
    again = pimd(trapped(2), model, steps=60, checkpoint_dir=d, **trap)
    short = tmp_path / "short"
    pimd(trapped(2), model, steps=30, checkpoint_dir=short, **trap)
    longer = pimd(trapped(2), model, steps=60, checkpoint_dir=short, **trap)
    for a, b, c in zip(ref, again, longer):
        for x in (b, c):
            np.testing.assert_array_equal(x.beads, a.beads)
            np.testing.assert_array_equal(x.log["volume"], a.log["volume"])
            np.testing.assert_array_equal(x.trajectory_cells, a.trajectory_cells)
    assert ref[0].log.dtype == LOG_NPT_DTYPE and ref[0].config["barostat"]["type"] == "CentroidBarostat"
    assert ref[0].trajectory_cells.shape == (13, 3, 3)
    np.testing.assert_allclose(np.abs(np.linalg.det(ref[0].trajectory_cells)), ref[0].log["volume"][::1], rtol=1e-12)
    np.testing.assert_array_equal(read_trajectory(d, 1)["cells"], ref[1].trajectory_cells)
    with pytest.raises(ValueError, match="barostat"):
        pimd(trapped(2), model, steps=80, checkpoint_dir=d, **dict(trap, barostat=CentroidBarostat(pressure=0.6)))
    kw = dict(beads=4, temperature=T_AR, timestep=4.0, seed=5, thermostat=PILE(tau=100.0), log_interval=5,
              trajectory_interval=5, skin=0.3, barostat=CentroidBarostat(pressure=0.5, compressibility=0.3, tau=200.0))
    for sync in (1, 16):
        monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
        runs = pimd(argon(2), LJModel(), steps=60, return_stats=True, **kw)
        if sync == 1:
            single = runs[0]
        else:
            assert runs[1].chunks > 0
            for a, b in zip(single, runs[0]):
                np.testing.assert_array_equal(b.beads, a.beads)
                np.testing.assert_array_equal(b.log, a.log)
    monkeypatch.delenv("TM_PIMD_SYNC")
    for extra in (dict(splitting="bcocb", free_ring="cayley"), dict(path_integral="eco", omega_max=500.0)):
        r = pimd(argon(1)[0], LJModel(), steps=40, **dict(kw, **extra))
        assert np.isfinite(r.log["pressure_cv"]).all() and np.ptp(r.log["volume"]) > 0


def test_configuration_and_refusals():
    """A configuration from before the barostat reads as none; the barostat is refused with isolated walkers, fixed
    atoms, frozen or constrained centroids or contraction, by Takahashi-Imada reweighting and by the RPMD and isotope
    drivers."""
    plain = pimd(argon(1)[0], LJModel(), beads=2, temperature=T_AR, steps=2).config
    legacy = {k: v for k, v in plain.items() if k != "barostat"}
    assert PIMDConfig.from_dict(legacy).barostat is None and plain["barostat"] is None
    baro = CentroidBarostat(pressure=0.1, compressibility=0.3, tau=200.0)
    short = dict(beads=2, temperature=T_AR, steps=1, barostat=baro)
    mol = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    with pytest.raises(ValueError, match="periodic"):
        pimd(mol, HarmonicTrap(1.0), **short)
    fixed = argon(1)[0]
    fixed.set_constraint(FixAtoms([0]))
    cases = [(dict(), fixed), (dict(freeze_centroid=[np.eye(32, 3, dtype=bool)]), None),
             (dict(constrain_centroid=(DistanceCV([(0, 1)]), 3.7)), None),
             (dict(contraction=Contraction(LJModel(), beads=1)), None)]
    for extra, structure in cases:
        with pytest.raises(ValueError, match="barostat"):
            pimd(structure if structure is not None else argon(1)[0], LJModel(), **dict(short, **extra))
    with pytest.raises(TypeError, match="CentroidBarostat"):
        pimd(argon(1)[0], LJModel(), **dict(short, barostat=PILE()))
    r = pimd(argon(1)[0], LJModel(), **dict(short, steps=10, log_interval=2))
    with pytest.raises(ValueError, match="constant volume"):
        r.mean("potential", reweight="ti")
    a = argon(1)[0]
    with pytest.raises(ValueError, match="barostat"):
        rpmd(a, LJModel(), beads=2, barostat=baro)
    with pytest.raises(ValueError, match="barostat"):
        rpmd_rate(a, LJModel(), atom=0, axis=0, x_reactant=0.0, x_barrier=1.0, beads=2, barostat=baro)
    with pytest.raises(ValueError, match="barostat"):
        isotope_free_energy(a, LJModel(), {"Ar": 40.0}, beads=2, barostat=baro)
    with pytest.raises(ValueError, match="barostat"):
        isotope_fep(a, LJModel(), {"Ar": 40.0}, beads=2, barostat=baro)


@pytest.mark.parametrize("max_atoms", [None, 16])
def test_engine_lists_follow_the_cell(max_atoms):
    """A synthetic MACE crystal on the C++ engine, compressed with a small skin, in one force call and in
    microbatches of whole beads: the lists are rebuilt as the cell shrinks, and the final logged potential is the
    engine's own evaluation of the final beads in the final cell."""
    pytest.importorskip("mace")
    from turbomace import load
    from turbomace._testing import bulk_structures, make_model
    from turbomace.export.mace_export import export_model

    model = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)))
    crystal = bulk_structures(16, 1, (1, 6, 8), seed=2)[0]
    r, stats = pimd(crystal.copy(), model, beads=4, temperature=300.0, timestep=0.25, steps=150, seed=1, init="free",
                    thermostat=PILE(tau=50.0), log_interval=50, skin=0.2, max_atoms=max_atoms, return_stats=True,
                    barostat=CentroidBarostat(pressure=20.0, compressibility=0.2, tau=50.0))
    assert r.log["volume"][-1] < 0.99 * crystal.get_volume() and stats.rebuilds > 1
    if max_atoms is not None:
        assert stats.force_batches > 1
    energies = []
    for bead in r.beads:
        a = r.atoms.copy()
        a.positions = bead
        energies.append(float(np.asarray(model.compute(a)["energy"]).reshape(-1)[0]))
    assert np.mean(energies) == pytest.approx(r.energy, rel=1e-9, abs=1e-9)


def test_frames_with_tensors_and_cells_on_disk(tmp_path):
    """With a barostat and ``kinetic_cv_tensors``, frames kept on disk equal those kept in memory, both extras in
    place."""
    kw = dict(beads=2, temperature=300.0, timestep=0.5, steps=20, seed=1, init="free", thermostat=PILE(tau=20.0),
              trajectory_interval=5, kinetic_cv_tensors=True,
              barostat=CentroidBarostat(pressure=0.5, compressibility=1.0, tau=100.0))
    mem = pimd(trapped(1)[0], HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0)), **kw)
    disk = pimd(trapped(1)[0], HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0)), checkpoint_dir=tmp_path, **kw)
    for name in ("trajectory_cells", "kinetic_cv_tensors", "trajectory", "centroid_forces"):
        np.testing.assert_array_equal(getattr(disk, name), getattr(mem, name))
    assert mem.trajectory_cells.shape == (5, 3, 3) and mem.kinetic_cv_tensors.shape == (5, 3, 3, 3)
