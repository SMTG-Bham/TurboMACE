"""Quantum thermal bath spectrum, oscillator energies, adaptation and continuation."""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.io import read, write

from support.pimd_helpers import HarmonicTrap
from turbomace import TurboMACEWarning
from turbomace.md import AdaptiveQTB, MD, NVT, QTB, ensemble_from_dict
from turbomace.md.stepper import MDState


def bath_state(bath, temperature, atoms=1, timestep=0.5):
    state = MDState()
    state.timestep, state.dt = timestep, timestep * units.fs
    state.kt = torch.tensor([temperature * units.kB], dtype=torch.float64)
    state.keys = torch.arange(atoms)
    state.system = torch.zeros(atoms, dtype=torch.long)
    state.mass = torch.ones(atoms, dtype=torch.float64)
    state.inv_mass = state.mass
    state.vel = torch.zeros((atoms, 3), dtype=torch.float64)
    state.n_per_atom = torch.full_like(state.keys, atoms)
    state.S, state.seed, state.fix_com = 1, 17, False
    state.cstate = bath.init_state(state)
    state.comp_state = [state.cstate]
    return state


@pytest.mark.parametrize("bath_type, temperature", [(QTB, 20.), (QTB, 2500.), (AdaptiveQTB, 20.)])
def test_harmonic_mode_energy(bath_type, temperature):
    """Three frequencies spanning the phonon band, independently replicated and weakly damped."""
    bath = bath_type(friction=0.006, segment=256, cutoff=4200)
    n = 36
    st = bath_state(bath, temperature, atoms=n)
    omega = np.array([900., 1700., 3000.]) * 2*np.pi * units._c * 1e-13  # rad/fs
    k = torch.tensor((omega / units.fs)**2)
    expected = 0.5 * omega * units._hbar * units.J * 1e15
    expected /= np.tanh(expected / (units.kB * temperature))
    x = torch.zeros_like(st.vel)
    energies = []
    for st.nstep in range(1, 3073):
        st.vel -= (0.5 * st.dt) * k * x
        x += (0.5 * st.dt) * st.vel
        bath.apply(st, None)
        x += (0.5 * st.dt) * st.vel
        st.vel -= (0.5 * st.dt) * k * x
        if st.nstep > 1200 and st.nstep % 16 == 0:
            energies.append(0.5 * (st.vel.square() + k*x.square()).numpy())
    means = np.mean(energies, axis=0)
    np.testing.assert_array_less(abs(means.mean(0) - expected), 4*means.std(0)/np.sqrt(n) + 0.03 * expected)


@pytest.mark.parametrize("cls", [QTB, AdaptiveQTB])
def test_noise_power_between_grid_frequencies(cls):
    """Evaluate the actual FIR response at 801 points, including the gaps between grid bins."""
    omega = np.linspace(3000., 3800., 801) * 2 * np.pi * units._c * 1e-13
    x = 0.5 * omega * units._hbar * units.J * 1e15
    target = x / np.tanh(x / (300 * units.kB))
    phase = np.exp(0.5j * np.outer(omega, np.arange(256)))

    def error(bath):
        st = bath_state(bath, 300., timestep=0.5)
        taps = bath._taps(st, bath._spectrum(st))[0].numpy()
        return np.abs(abs(phase @ taps)**2 / target - 1).max()

    assert error(cls(smooth=False)) > 0.06
    assert error(cls()) < 0.005


def test_segment_advice_accounts_for_low_temperature_and_the_shortest_resolved_time():
    import warnings

    with pytest.warns(TurboMACEWarning, match="segment=512"):
        QTB()._check_segment(0.5, [300.])
    with pytest.warns(TurboMACEWarning, match="segment=2292"):
        QTB(segment=512)._check_segment(0.5, [300., 20.])
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        QTB(segment=2300)._check_segment(0.5, [300., 20.])
    with pytest.raises(ValueError, match="smooth"):
        AdaptiveQTB(smooth=1)


def test_legacy_noise_records_need_the_original_filter():
    a = Atoms("H", positions=[[.14, .07, .23]])
    args = dict(timestep=1., seed=11, fix_com=False)
    md = MD(HarmonicTrap(2.0), ensemble=NVT(QTB(smooth=False)), **args)
    whole = md.run(a, steps=260, temperature=300)
    old = md.run(a, steps=3, temperature=300).atoms
    del old.info[QTB.restart_key]["thermostat"]["smooth"]
    with pytest.raises(ValueError, match="matching saved bath"):
        MD(HarmonicTrap(2.0), ensemble=NVT(QTB()), **args).run(old, first_step=3, steps=257, temperature=300)
    resumed = md.run(old, first_step=3, steps=257, temperature=300)
    np.testing.assert_array_equal(resumed.atoms.positions, whole.atoms.positions)
    np.testing.assert_array_equal(resumed.atoms.get_momenta(), whole.atoms.get_momenta())


def test_element_spectra_pool_periodograms_within_each_structure():
    # Two H atoms carry unequal powers. Taking the mean of their residuals
    # instead of pooling the two spectra first would give zero.
    bath = AdaptiveQTB(friction=.05, cutoff=15000., segment=32, memory=0., rate=.1, group_by="element")
    st = bath_state(bath, 300., atoms=4)
    st.items = [Atoms("HOH"), Atoms("H")]
    st.S = 2
    st.system[-1] = 1
    t = torch.arange(bath.segment, dtype=torch.float64)
    wave = torch.cos(2*np.pi*3*t/bath.segment)
    st.cstate["velocity"][:] = wave * wave.new_tensor([1., 1., 2., 1.])[:, None, None]
    st.cstate["noise"][:] = (bath.friction * np.sqrt(st.timestep/(2*bath.friction))
                             * wave * wave.new_tensor([2., 1., 1., .5])[:, None, None])
    bath._adapt(st)
    # For H of the first structure, cross = 2+2 and loss = 1+4.
    expected = np.array([-1/9, 0., -1/9, -1/3])
    np.testing.assert_allclose(st.cstate["residual"][:, 3], expected, atol=1e-14)
    np.testing.assert_allclose(st.cstate["coupling"][:, 3], np.exp(bath.rate * expected), atol=1e-14)
    for key in ("cross", "power", "residual", "coupling"):
        assert torch.equal(st.cstate[key][0], st.cstate[key][2])
    assert "group_by" not in AdaptiveQTB().to_dict()
    assert not bath._matches_bath(AdaptiveQTB(friction=.05, cutoff=15000., segment=32, memory=0., rate=.1).to_dict())
    with pytest.raises(ValueError, match="group_by"):
        AdaptiveQTB(group_by="system")


def test_empty_domain_joins_the_element_spectrum_reduction():
    from types import SimpleNamespace
    from ase.data import chemical_symbols

    bath = AdaptiveQTB(segment=16, group_by="element")
    st = bath_state(bath, 300., atoms=0)
    st.dom = SimpleNamespace(atoms=SimpleNamespace(numbers=torch.empty(0, dtype=torch.int64)))
    reductions = []
    st.comm = SimpleNamespace(allreduce=reductions.append)
    bath._adapt(st)
    assert len(reductions) == 1
    assert reductions[0].shape == (len(chemical_symbols), 2 * 9 + 1)
    assert not reductions[0].any()


def test_fdt_update_scales_noise_by_frequency():
    bath = AdaptiveQTB(friction=0.05, cutoff=15000, segment=32, memory=0, rate=0.1)
    st = bath_state(bath, 300.)
    t = torch.arange(bath.segment, dtype=torch.float64)
    modes = torch.stack([torch.cos(2*np.pi*k*t/bath.segment) for k in (1, 3, 6)])
    st.cstate["velocity"][0] = modes
    # R/sqrt(m) is respectively twice, once, and half gamma * v * sqrt(m).
    st.cstate["noise"][0] = (bath.friction * np.sqrt(st.timestep/(2*bath.friction))
                             * modes * modes.new_tensor([2., 1., 0.5])[:, None])
    bath._adapt(st)
    ratio = st.cstate["coupling"][0, [1, 3, 6]].numpy()
    np.testing.assert_allclose(ratio, np.exp(bath.rate * np.array([1/3, 0, -1/3])), atol=1e-14)
    assert 0 < bath.deviation(st)[0] <= 1


@pytest.mark.parametrize("bath, split", [(QTB(segment=16), 19), (AdaptiveQTB(segment=16), 3),
                                         (AdaptiveQTB(segment=16), 19),
                                         (AdaptiveQTB(segment=16, group_by="element"), 19)])
def test_single_device_restart_and_batch_independence(tmp_path, bath, split):
    atoms = Atoms("HHeH", positions=[[.14, .07, .23], [.78, -.02, -.15], [1.13, 0., -.14]])
    md = MD(HarmonicTrap(2.0), ensemble=NVT(bath), timestep=0.4, seed=11, log_interval=2, fix_com=False)
    assert ensemble_from_dict(md.ensemble.to_dict()) == md.ensemble
    whole = md.run([atoms, atoms.copy()], steps=37, temperature=[200, 300], structure_ids=[8, 20])[1]
    first = md.run(atoms, steps=split, temperature=300, structure_ids=[20])
    target = tmp_path / "qtb.traj"
    write(target, first.atoms)
    resumed = md.run(read(target), first_step=split, steps=37-split, temperature=300, structure_ids=[20])
    np.testing.assert_array_equal(whole.atoms.positions, resumed.atoms.positions)
    np.testing.assert_array_equal(whole.atoms.get_momenta(), resumed.atoms.get_momenta())
    if bath.adaptive:
        fdt = resumed.log["qtb_fdt"]
        assert np.isnan(fdt[resumed.log["step"] < bath.segment]).all()
        assert np.isfinite(fdt[resumed.log["step"] >= bath.segment]).all() and fdt[-1] > 0
        np.testing.assert_array_equal(fdt, whole.log["qtb_fdt"][whole.log["step"] > split])
        corrupted = read(target)
        residual = corrupted.info[bath.restart_key]["bath"]["residual"]
        residual[0, 0] = 0. if split < bath.segment else np.nan
        with pytest.raises(ValueError, match="checkpoint residual"):
            md.run(corrupted, first_step=split, steps=1, temperature=300, structure_ids=[20])
    with pytest.raises(ValueError, match="matching saved bath"):
        md.run(read(target), first_step=split-1, steps=1, temperature=300, structure_ids=[20])


def test_restart_needs_the_whole_saved_state(tmp_path):
    atoms = Atoms("HHe", positions=[[.14, .07, .23], [.78, -.02, -.15]])
    md = MD(HarmonicTrap(2.0), ensemble=NVT(QTB(segment=16)), timestep=0.4, seed=11, fix_com=False)
    target = tmp_path / "qtb.traj"
    write(target, md.run(atoms, steps=5, temperature=300, structure_ids=[3]).atoms)
    key = QTB.restart_key
    incomplete = read(target)
    del incomplete.info[key]["bath"][next(iter(QTB.state_tags))]
    with pytest.raises(ValueError, match="incomplete QTB checkpoint state"):
        md.run(incomplete, first_step=5, steps=1, temperature=300, structure_ids=[3])
    kicked = read(target)
    kicked.set_momenta(1.5 * kicked.get_momenta())
    with pytest.raises(ValueError, match="QTB continuation needs the saved endpoint momenta"):
        md.run(kicked, first_step=5, steps=1, temperature=300, structure_ids=[3])


def test_restartable_baths_need_counter_based_noise():
    from turbomace.md import GLE, NPT, CRescale

    atoms = Atoms("HHe", positions=[[.14, .07, .23], [.78, -.02, -.15]])
    with pytest.raises(ValueError, match="QTB requires counter-based noise; use noise='auto' or 'hash'"):
        MD(HarmonicTrap(2.0), ensemble=NVT(QTB(segment=16)), noise="torch").run(atoms, steps=1, temperature=300)
    with pytest.raises(ValueError, match="QTB supports constant-temperature NVT without replica exchange"):
        MD(HarmonicTrap(2.0), ensemble=NPT(QTB(segment=16), CRescale())).run(atoms, steps=1, temperature=300)
    with pytest.raises(ValueError, match="continued GLE needs single-device NVT and counter-based noise"):
        MD(HarmonicTrap(2.0), ensemble=NVT(GLE([[0.1]], [[300.0]], 300.0)), noise="torch").run(
            atoms, first_step=4, steps=1, temperature=300)


def test_invalid_spectral_parameters():
    with pytest.raises(ValueError, match="even"):
        QTB(segment=5)
    with pytest.raises(ValueError, match="Nyquist"):
        bath_state(QTB(cutoff=10000), 300, timestep=5.)


def test_anharmonic_benchmark_quantum_reference(monkeypatch):
    """The uncoupled limit has exact oscillator energies and a Maxwell distribution of pair distances."""
    from scipy.stats import maxwell
    from bench import qtb_anharmonic as bench

    monkeypatch.setattr(bench, "COUPLING", 0.)
    thermal = 1 / np.tanh(bench.QUANTA / (2 * units.kB * bench.TEMPERATURE))
    kinetic = 0.25 * bench.QUANTA * thermal
    scale = np.sqrt(0.5 * (bench.LENGTHS**2 * thermal).sum())
    expected = np.r_[kinetic, kinetic.sum(), maxwell.cdf(bench.RADII, scale=scale)]
    np.testing.assert_allclose(bench.harmonic_reference(), expected, rtol=1e-14)
    ref = bench.quantum_reference(basis=10)
    np.testing.assert_allclose(ref[:3], expected[:3], rtol=5e-14)
    np.testing.assert_allclose(ref[3:], expected[3:], atol=3e-5)

    monkeypatch.setattr(bench, "COUPLING", 0.08)
    exact = bench.quantum_reference(basis=10)
    coarse = bench.quantum_reference(basis=10, beads=64)
    fine = bench.quantum_reference(basis=10, beads=128)
    # The symmetric primitive trace approaches the exact trace with second-order error.
    np.testing.assert_array_less(abs(fine - exact), 0.32 * abs(coarse - exact))


def test_resonant_pimd_reference_uses_same_potential_and_bead_distances():
    from bench import qtb_anharmonic as bench

    pos = torch.tensor([[.13, -.12, .024], [.08, .05, -.04]], dtype=torch.float64, requires_grad=True)
    length = pos.new_tensor(bench.LENGTHS)[None, :, None]
    energy, force = bench.potential_force(pos.reshape(1, 2, 3) / length, length)
    np.testing.assert_allclose(torch.autograd.grad(energy.sum(), pos)[0].numpy(),
                               -force.detach().numpy().reshape(2, 3), rtol=1e-12)
    values = bench.sample_pimd(beads=4, replicas=3, steps=64, seed=17)
    assert values.shape == (3, len(bench.FIELDS))
    assert np.isfinite(values).all()
    assert np.all((values[:, 3:] >= 0) & (values[:, 3:] <= 1))
    assert np.all(np.diff(values[:, 3:], axis=1) >= 0)


def test_harmonic_bath_control_pairs_noise_and_removes_only_the_interaction():
    from bench import qtb_anharmonic as bench

    bath = AdaptiveQTB(friction=.01, cutoff=3000., segment=32)
    coupled = bench.sample(bath, 3, 128, seed=17)
    control = bench.sample(bath, 3, 128, seed=17, coupling=0.)
    np.testing.assert_array_equal(control, bench.sample(bath, 3, 128, seed=17, coupling=0.))
    assert not np.allclose(coupled[:, :3], control[:, :3])
    q = torch.ones(1, 2, 3, dtype=torch.float64)
    length = torch.tensor(bench.LENGTHS)[None, :, None]
    _, f = bench.potential_force(q, length, coupling=0.)
    np.testing.assert_allclose(f * length, -q * torch.tensor(bench.QUANTA)[None, :, None])


def test_element_feedback_benchmark_keeps_independent_systems():
    from bench.qtb_anharmonic import sample

    atom = AdaptiveQTB(segment=32, rate=.2)
    element = AdaptiveQTB(segment=32, rate=.2, group_by="element")
    # One pair per system gives the two site types one atom each.
    single = sample(atom, 8, 192, seed=25)
    np.testing.assert_array_equal(sample(element, 8, 192, seed=25), single)
    grouped = sample(atom, 8, 192, seed=25, pairs_per_system=4)
    np.testing.assert_allclose(grouped, single.reshape(2, 4, -1).mean(1), atol=1e-14)
    shared = sample(element, 8, 192, seed=25, pairs_per_system=4)
    assert shared.shape == grouped.shape and not np.allclose(grouped, shared)
    with pytest.raises(ValueError, match="divide"):
        sample(atom, 8, 192, seed=25, pairs_per_system=3)


def test_finite_friction_position_correction_against_harmonic_impulse_response():
    from bench.qtb_anharmonic import correct_position_spectrum

    segment, dt, gamma = 128, 0.5, 0.03
    theta = np.maximum(0.01, np.arange(segment // 2 + 1) * 0.003)
    theta[15:] = 0.
    corrected = correct_position_spectrum(theta, gamma, dt)
    impulse = np.roll(np.fft.irfft(np.sqrt(corrected)), segment // 2)
    # Drive the actual staggered update with one impulse of filtered unit white noise.
    # The sum of the squared response is its stationary thermal position variance.
    phase = 2 * np.pi * np.arange(1, 15) / segment
    gd = gamma * dt
    q, v, variance = np.zeros_like(phase), np.zeros_like(phase), np.zeros_like(phase)
    for noise in np.pad(impulse, (0, 8192)):
        v -= phase * q / 2
        q += phase * v / 2
        v = ((1 - gd / 2) * v + np.sqrt(2 * gd) * noise) / (1 + gd / 2)
        q += phase * v / 2
        v -= phase * q / 2
        variance += q**2
    np.testing.assert_allclose(variance, theta[1:15], rtol=2e-7)
