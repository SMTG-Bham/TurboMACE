"""Conservation and independence checks for the liquid force-split benchmark."""

import json

from ase import Atoms
import numpy as np
import pytest

from bench.liquid_mts import PairPotential, Trajectory, _component_spectrum, diagnostic, main


@pytest.fixture
def dimer():
    """A stretching dimer that crosses a periodic boundary, with a known cubic repulsion."""
    atoms = Atoms("OH", cell=(8., 8., 8.), pbc=True)
    x = np.zeros((64, 2, 3))
    r = np.linspace(.3, 3., len(x))
    x[:, 0, 0] = 7.9
    x[:, 1, 0] = r - .1
    f = np.zeros_like(x)
    f[:, 1, 0] = (3. - r)**3
    f[:, 0, 0] = -f[:, 1, 0]
    return Trajectory(atoms, .5, x, f)


def test_radial_fit_conserves_energy_and_momentum(dimer):
    fit = PairPotential(dimer.atoms, 3., intervals=12).fit([dimer], ridge=1.e-12)
    for r in (.75, 1., 1.23, 2.8, 3., 3.1):
        x = np.array([[7.9, 0., 0.], [r * .6 - .1, r * .8, 0.]])
        energy, force = fit(x)
        np.testing.assert_allclose(energy, max(0., 3. - r)**4 / 4, atol=1.e-8)
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-14)
        for d in range(3):
            dx = np.zeros_like(x)
            dx[1, d] = 1.e-5
            fd = (fit(x-dx)[0] - fit(x+dx)[0]) / 2.e-5
            assert force[1, d] == pytest.approx(fd, abs=1.e-8)
    row, residual = diagnostic(fit, dimer)
    assert row["residual_rms"] < 1.e-8 and row["change_rms_ratio"] < 1.e-8
    assert residual["residual"].shape == dimer.positions.shape


def test_no_difference_across_trajectories(dimer):
    # With strong weighting, joining the two different series changes the fit.
    a = Trajectory(dimer.atoms, .5, dimer.positions[:25], dimer.forces[:25])
    b = Trajectory(dimer.atoms, .5, dimer.positions[:25], 2 * dimer.forces[:25])
    outer = PairPotential(dimer.atoms, 3., 12).fit([a, b], change_weight=20.)
    rev = Trajectory(b.atoms, .5, b.positions[::-1], b.forces[::-1])
    check = PairPotential(dimer.atoms, 3., 12).fit([a, rev], change_weight=20.)
    for x in a.positions:
        np.testing.assert_allclose(outer(x)[1], check(x)[1], atol=1.e-9)


@pytest.mark.parametrize("n", [63, 64])
def test_component_power_and_linear_autocorrelation(n):
    x = np.zeros((n, 2, 3))
    x[:, 1, 0] = np.cos(2 * np.pi * np.arange(n) * 7 / n)
    x[:, 0, 2] = np.sin(2 * np.pi * np.arange(n) * 11 / n)
    power, acf = _component_spectrum(x)
    window = np.hanning(n)[:, None, None]
    np.testing.assert_allclose(power.sum(axis=0), ((x * window)**2).sum(axis=0) / (window**2).sum())
    assert power[:, 1, 0].argmax() == 7 and power[:, 0, 2].argmax() == 11
    assert not acf[:, 1, 1].any()
    y = x[:, 0, 2]
    expected = [y[:n-lag] @ y[lag:] / (y @ y) for lag in range(n//2)]
    np.testing.assert_allclose(acf[:, 0, 2], expected, atol=1.e-14)


def test_file_split_and_output_guards(dimer, tmp_path, capsys):
    def save(name, start, dt=.5):
        path = tmp_path / name
        np.savez(path, positions=dimer.positions[start:], forces=dimer.forces[start:], numbers=dimer.atoms.numbers,
                 cell=dimer.atoms.cell.array, dt_fs=dt)
        return str(path)

    train = save("train.npz", 0)
    args = ["--train", train, "--cutoff", "3", "--output", str(tmp_path), "--test"]
    for bad in (train, save("copy.npz", 0), save("residual-0.npz", 1)):
        with pytest.raises(SystemExit):
            main([*args, bad])
    with pytest.raises(ValueError, match="dt_fs"):
        main([*args, save("wrong.npz", 1, 0)])
    main([*args, save("other.npz", 2)])
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 62 and report["change_weight"] == 4.
    with np.load(tmp_path / "residual-0.npz") as data:
        assert data["acf"].shape == (31, 2, 3)
        assert data["power"].shape == (32, 2, 3)


def test_minimum_image_and_topology_guards(dimer):
    with pytest.raises(ValueError, match="half"):
        PairPotential(dimer.atoms, 5.)
    fit = PairPotential(dimer.atoms, 3.).fit([dimer])
    with pytest.raises(ValueError, match="coincident"):
        fit(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="ordered"):
        fit.check(dimer.atoms[::-1])
    tilted = dimer.atoms.copy()
    tilted.cell[0, 1] = .2
    with pytest.raises(ValueError, match="orthorhombic"):
        PairPotential(tilted, 3.)


def test_pair_images_through_the_shortest_side():
    """All eight corner images can contribute. Check against a full 3 by 3 by 3 shell."""
    side = np.array([4., 4.4, 4.7])
    atoms = Atoms("H2", cell=side, pbc=True)
    offsets = (np.indices((3, 3, 3)).reshape(3, -1).T - 1) * side

    def reference(x):
        d = x[0] - x[1] + offsets
        r = np.linalg.norm(d, axis=1)
        w = np.maximum(4. - r, 0.)
        f = (w**3 / r) @ d
        return (w**4).sum() / 4., np.array([f, -f])

    x = np.random.default_rng(1282).random((256, 2, 3)) * side
    batch = Trajectory(atoms, .5, x, np.array([reference(y)[1] for y in x]))
    fit = PairPotential(atoms, 4., intervals=6, all_images=True).fit([batch], ridge=1.e-12)
    cases = np.zeros((4, 2, 3))
    cases[:, 1] = [side / 2, [.8, 2.2, 1.1], [1.1, 0., 0.], [3.8, .2, .5]]
    assert len(fit._pairs(cases[0])[0]) == 8
    for y in [*cases, *x[::13]]:
        energy, forces = reference(y)
        for shift in (0, side * [4, -3, 2]):
            trial = y.copy()
            trial[1] += shift
            actual, result = fit(trial)
            np.testing.assert_allclose(actual, energy, rtol=0., atol=2.e-8)
            np.testing.assert_allclose(result, forces, rtol=0., atol=2.e-8)
    with pytest.raises(ValueError, match="shortest"):
        PairPotential(atoms, 4.01, all_images=True)
    with pytest.raises(ValueError, match="coincident"):
        fit(np.zeros((2, 3)))


@pytest.mark.parametrize("cutoff, intervals", [(2., 2), (2., 32), (4., 7), (4., 64)])
def test_sparse_columns_match_the_dense_per_species_fit(cutoff, intervals, monkeypatch):
    """Keep the per-column addition order, even with repeated atom indices from periodic images."""
    from scipy.interpolate import BSpline

    atoms = Atoms("OHCOHCH", cell=[4., 4.4, 4.7], pbc=True)
    fit = PairPotential(atoms, cutoff, intervals, all_images=True)
    dense = BSpline(fit.knots, np.eye(intervals + 3, intervals), 3)
    real = BSpline.design_matrix
    calls = []

    def single(r, *args):
        calls.append(len(r))
        return real(r, *args)

    monkeypatch.setattr(BSpline, "design_matrix", single)
    for x in np.random.default_rng(1021).random((12, len(atoms), 3)) * fit.lengths:
        expected = np.zeros((len(atoms), 3, len(fit.groups), intervals))
        pairs = 0
        for k, (i, j) in enumerate(fit.groups):
            keep, d, r = fit._distances(x[i] - x[j])
            pairs += len(r)
            values = (d / r[:, None])[:, :, None] * dense(r)[:, None, :]
            np.add.at(expected[:, :, k], i[keep], values)
            np.add.at(expected[:, :, k], j[keep], -values)
        calls.clear()
        np.testing.assert_array_equal(fit._design(x), expected.reshape(len(atoms) * 3, -1))
        assert calls == ([pairs] if pairs else [])
    short = x.astype(np.float32)
    np.testing.assert_array_equal(fit._design(short), fit._design(short.astype(float)))


def test_extra_images_leave_a_short_cutoff_unchanged(dimer):
    usual = PairPotential(dimer.atoms, 3.).fit([dimer])
    extra = PairPotential(dimer.atoms, 3., all_images=True).fit([dimer])
    for y in dimer.positions[::5]:
        np.testing.assert_array_equal(usual(y)[1], extra(y)[1])
        assert usual(y)[0] == extra(y)[0]


def water_pair():
    at = Atoms("OHHOHH", positions=[[7.90, 0., 0.], [.66, .59, 0.], [7.14, .59, 0.],
                                    [2.78, 0., .1], [3.53, .58, .1], [2., .55, .1]],
               cell=[8., 8., 8.], pbc=True)
    rng = np.random.default_rng(108)
    x = at.positions + rng.normal(0., .03, (64, 6, 3))
    return Trajectory(at, 0.5, x, rng.normal(size=x.shape))


@pytest.mark.parametrize("cutoff, opts", [(3., {}), (3., {"water": True}),
                                           (5., {"water_sites": (.12, .15), "all_images": True})])
def test_inner_kicks_skip_energy_and_reuse_water_arms(monkeypatch, cutoff, opts):
    from bench import liquid_mts as liquid
    from bench.liquid_windows import full_path

    frames = water_pair()
    fit = PairPotential(frames.atoms, cutoff, 12, **opts)
    with pytest.raises(ValueError, match="fit"):
        fit.forces(frames.positions[0])
    arms, calls = liquid._arms, []

    def counted(x, lengths):
        calls.append(len(x))
        return arms(x, lengths)

    monkeypatch.setattr(liquid, "_arms", counted)
    fit.fit([frames])
    per_frame = int(fit.water is not None)
    assert len(calls) == per_frame * len(frames.positions)
    for x in frames.positions[::5]:
        calls.clear()
        np.testing.assert_array_equal(fit.forces(x), fit(x)[1])
        assert len(calls) == 2 * per_frame
    with pytest.raises(ValueError, match="position"):
        fit.forces(frames.positions[0, :-1])

    # Every use of the inner fit in these paths needs only forces.
    def no_energy(*args):
        pytest.fail("unnecessary inner energy")

    monkeypatch.setattr(PairPotential, "__call__", no_energy)
    diagnostic(fit, frames)
    atoms = frames.atoms.copy()
    atoms.set_velocities(np.zeros_like(atoms.positions))

    def full(x):
        return 0., np.zeros_like(x)

    _, saved = liquid._integrate(atoms, full, fit, .01, 2, 4)
    assert len(saved["positions"]) == 9
    full_path(atoms, full, fit, .01, 300., 2., 4, 385)


def test_force_only_rejects_a_broken_water_molecule():
    frames = water_pair()
    fit = PairPotential(frames.atoms, 4., water_sites=(.12, .15)).fit([frames])
    x = frames.positions[0].copy()
    x[1] = x[0] + [1.55, .1, 0.]
    with pytest.raises(ValueError, match="intact"):
        fit.forces(x)


@pytest.mark.parametrize("cutoff,sites", [(3.2, None), (3.2, (.12, .15)), (5.9, (.12, .15))])
def test_water_terms_are_conservative_and_exchange_symmetric_at_periodic_seams(cutoff, sites):
    series = water_pair()
    fit = PairPotential(series.atoms, cutoff, intervals=12, water=True, all_images=cutoff > 4.,
                        water_sites=sites).fit([series])
    x = series.positions[12].copy()
    energy, force = fit(x)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1e-12)
    indices = [0, 2, 1, 3, 5, 4]
    e, f = fit(x[indices])
    assert e == pytest.approx(energy, abs=1.e-11, rel=0.)
    np.testing.assert_allclose(f, force[indices], atol=1.e-11, rtol=0.)
    wrapped = x.copy()
    wrapped[1] += [8., -8., 0.]
    e, f = fit(wrapped)
    assert e == pytest.approx(energy, abs=1.e-11, rel=0.)
    np.testing.assert_allclose(f, force, atol=1.e-11, rtol=0.)
    for direction in np.eye(x.size).reshape(-1, *x.shape):
        h = 2.e-6
        difference = (fit(x - h * direction)[0] - fit(x + h * direction)[0]) / (2 * h)
        assert difference == pytest.approx((force * direction).sum(), abs=3.e-8, rel=1.e-7)


def test_water_fit_recovers_coupled_bonds_and_excludes_all_intramolecular_splines():
    series = water_pair()
    fit = PairPotential(series.atoms, 3., intervals=8, water=True)
    assert all((a // 3 != b // 3).all() for a, b in fit.groups)
    terms = fit.water
    coeff = np.random.default_rng(8).normal(size=len(terms.exponents))
    exact = [(terms.design(x) @ coeff).reshape(-1, 3) for x in series.positions]
    fit.fit([Trajectory(series.atoms, .5, series.positions, np.array(exact))], ridge=1.e-11)
    for x, expected in zip(series.positions[::7], exact[::7]):
        np.testing.assert_allclose(fit(x)[1], expected, atol=1e-7, rtol=1e-7)
    bad = series.positions[0].copy()
    bad[1, 2] += 2.
    with pytest.raises(ValueError, match="intact"):
        fit(bad)
    with pytest.raises(ValueError, match="O,H,H"):
        PairPotential(series.atoms[::-1], 3., water=True)
    small = series.atoms.copy()
    small.cell = [2.7] * 3
    with pytest.raises(ValueError, match="wider"):
        PairPotential(small, 1., water=True)


def test_virtual_water_sites_fit_in_atomic_coordinates():
    series = water_pair()
    sites = (.12, .15)
    fit = PairPotential(series.atoms, 5., 8, water_sites=sites, all_images=True)
    assert fit.water is not None
    with pytest.raises(ValueError, match="O,H,H"):
        PairPotential(series.atoms[::-1], 3., water_sites=sites)
    for bad in [(0.,), (0., np.inf), (np.nan, 0.), (0., 0., 0.)]:
        with pytest.raises(ValueError, match="site"):
            PairPotential(series.atoms, 3., water_sites=bad)

    # Construct data using an independently transformed force design.
    physical = PairPotential(series.atoms, 5., 8, water=True, all_images=True)
    coeff = np.random.default_rng(1282).normal(size=len(fit.groups) * 8)
    targets = []
    for x in series.positions:
        u = x.reshape(2, 3, 3).copy()
        u[0, 1, 0] += 8.
        mapped = u.copy()
        arms = u[:, 1:] - u[:, :1]
        mapped[:, 0] += sites[0] * arms.sum(axis=1)
        mapped[:, 1:] += sites[1] * arms
        mat = physical._design(mapped.reshape(x.shape))[:, :len(coeff)]
        f = (mat @ coeff).reshape(2, 3, 3)
        contribution = sites[0] * f[:, :1] + sites[1] * f[:, 1:]
        f[:, 0] -= contribution.sum(axis=1)
        f[:, 1:] += contribution
        targets.append(f.reshape(x.shape))
    fit.fit([Trajectory(series.atoms, .5, series.positions, np.array(targets))], ridge=1.e-12)
    for x, target in zip(series.positions[::5], targets[::5]):
        np.testing.assert_allclose(fit(x)[1], target, atol=1.e-6, rtol=0.)


@pytest.mark.parametrize("options,sites", [(["--water"], None), (["--water-sites", ".12", ".15"], [.12, .15])])
def test_water_option_uses_intact_molecules_in_the_measurement(tmp_path, capsys, options, sites):
    series = water_pair()
    paths = [tmp_path / f"part-{i}.npz" for i in [0, 1]]
    for path, frame in zip(paths, [slice(0, 48), slice(48, 64)]):
        np.savez(path, positions=series.positions[frame], forces=series.forces[frame],
                 dt_fs=.5, cell=series.atoms.cell.array, numbers=series.atoms.numbers)
    main(["--train", str(paths[0]), "--test", str(paths[1]), *options, "--cutoff", "3",
          "--intervals", "8", "--output", str(tmp_path / "out")])
    result = json.loads(capsys.readouterr().out)
    assert result["water"] and result["frames"] == 16
    assert result["water_sites"] == sites
    assert np.isfinite(result["residual_rms"])


def test_virtual_water_options_are_recorded_in_both_studies(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import turbomace
    from bench.liquid_windows import main as windows

    def compute(atoms, **kwargs):
        size = sum(map(len, atoms)) if isinstance(atoms, list) else len(atoms)
        return {"energy": 0., "forces": np.zeros((size, 3))}

    monkeypatch.setattr(turbomace, "load", lambda *a, **k: SimpleNamespace(compute=compute))
    model = tmp_path / "model.tmace"
    model.write_bytes(b"free water")
    series = water_pair()
    paths = [tmp_path / f"part-{i}.npz" for i in [0, 1]]
    for path, x in zip(paths, np.split(series.positions, 2)):
        np.savez(path, positions=x, forces=np.zeros_like(x), dt_fs=.5,
                 cell=series.atoms.cell.array, numbers=series.atoms.numbers, velocities=np.zeros_like(x[0]))
    args = ["--model", str(model), "--train", str(paths[0]), "--test", str(paths[1]), "--cutoff", "5",
            "--all-images", "--water-sites", ".12", ".15", "--intervals", "8", "--calls", "2"]
    main([*args, "--nve-fs", "1", "--inner-fs", ".25", "--full-ratios", "1", "--ratios", "2",
          "--output", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    with np.load(tmp_path / "split-0-2.npz") as data:
        plan = json.loads(str(data["study_json"]))
    path = tmp_path / "windows.json"
    windows([*args, "--dt-fs", ".25", "--warmup", "2", "--steps", "4", "--widths", "2", "--output", str(path)])
    for record in (plan, report, json.loads(path.read_text())["settings"]):
        assert record["water"] is True and record["all_images"] is True
        assert record["water_sites"] == [.12, .15]


def test_direct_spline_polynomials_match_force_design_and_integrated_energy(dimer):
    fit = PairPotential(dimer.atoms, 3., 12).fit([dimer], ridge=1.e-12)
    # Probe both sides of every interior knot, the cutoff and a wrapped image.
    for r in np.r_[np.arange(1, 13) * .25, np.arange(1, 13) * .25 - 1.e-10, 3.2]:
        x = np.array([[7.9, 0., 0.], [r - .1, 0., 0.]])
        energy, f = fit(x)
        assert energy == pytest.approx(max(3. - r, 0.)**4 / 4., abs=1.e-8)
        assert f[1, 0] == pytest.approx(max(3. - r, 0.)**3, abs=1.e-8)
    with pytest.raises(ValueError, match="one position"):
        fit(np.zeros((3, 3)))


def test_one_water_needs_no_intermolecular_pairs():
    series = water_pair()
    at = series.atoms[:3]
    data = Trajectory(at, .5, series.positions[:, :3], series.forces[:, :3])
    fit = PairPotential(at, 3., water=True).fit([data])
    energy, force = fit(data.positions[0])
    assert np.isfinite(energy)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1e-12)


def test_water_excursion_stops_just_the_failed_trial():
    from bench.liquid_mts import _integrate

    frames = water_pair()
    inner = PairPotential(frames.atoms, 3.2, water=True).fit([frames])
    atoms = frames.atoms.copy()
    atoms.set_velocities([[0., 0., 0.], [0., 0., 35.]] + [[0., 0., 0.]] * 4)
    stats, trial = _integrate(atoms, inner, inner, .5, 3, 10)
    assert not stats["completed"] and stats["unsafe_water_step"] == 1
    assert trial["unsafe_water_step"] == 1
    assert trial["positions"].shape == trial["velocities"].shape == (1, 6, 3)
    assert trial["total_ev"].shape == (1,)


def test_symmetric_kicks_recover_verlet_and_reverse(dimer):
    from bench.liquid_mts import _integrate

    def full(x):
        return .5 * np.sum(x*x), -x

    def fast(x):
        return .2 * np.sum(x*x), -.4 * x

    state = dimer.atoms.copy()
    state.positions[0, 0] = .5
    state.set_velocities([[0., .1, 0.], [.1, 0., 0.]])
    start = state.copy()
    _, direct = _integrate(state, full, None, .5, 1, 32)
    for m in (1, 4):
        stats, forward = _integrate(state, full, fast, .5, m, 32 // m)
        assert stats["completed"] and stats["outer_steps"] == 32 // m
        if m == 1:
            for key in ("positions", "velocities", "total_ev"):
                np.testing.assert_allclose(forward[key], direct[key], atol=1.e-13, rtol=0)
        assert len(forward["positions"]) == 33 and len(forward["total_ev"]) == 32 // m + 1
        end = state.copy()
        end.positions[:] = forward["positions"][-1]
        end.set_velocities(-forward["velocities"][-1])
        _, backward = _integrate(end, full, fast, .5, m, 32 // m)
        np.testing.assert_allclose(backward["positions"][-1], start.positions, atol=1.e-14)
        np.testing.assert_allclose(backward["velocities"][-1], -start.get_velocities(), atol=1.e-14)
    assert state == start
    stats, _ = _integrate(state, full, fast, 100., 4, 32)
    assert not stats["completed"] and stats["outer_steps"] == 1 and stats["drift_mev_atom_ps"] is None


def test_repartitioned_start_has_no_translation_and_preserves_kinetic_energy():
    from ase.build import molecule
    from bench.liquid_mts import _start

    atoms = molecule("H2O")
    atoms.center(vacuum=3.)
    atoms.pbc = True
    x = np.repeat(atoms.positions[None], 4, axis=0)
    batch = Trajectory(atoms, .5, x, np.zeros_like(x))
    v = np.random.default_rng(1021).normal(size=atoms.positions.shape)
    original = _start(batch, v, None)
    heavy = _start(batch, v, 4.032)
    assert original.get_kinetic_energy() == pytest.approx(heavy.get_kinetic_energy())
    assert heavy.get_masses()[1] == pytest.approx(4.032)
    assert original.get_masses().sum() == pytest.approx(heavy.get_masses().sum())
    np.testing.assert_allclose(heavy.get_momenta().sum(axis=0), 0., atol=1.e-14)
    with pytest.raises(ValueError, match="velocities"):
        _start(batch, v[:1], None)



def test_nve_records_fit_sources_and_expected_trials(dimer, tmp_path, monkeypatch, capsys):
    import hashlib
    from types import SimpleNamespace

    import turbomace

    def compute(atoms, **kwargs):
        r = atoms.positions[1, 0] - atoms.positions[0, 0] + 8.
        f = np.zeros((2, 3))
        f[1, 0] = (3. - r)**3
        f[0] = -f[1]
        return {"energy": (3. - r)**4 / 4., "forces": f}

    monkeypatch.setattr(turbomace, "load", lambda *a, **k: SimpleNamespace(compute=compute))
    model = tmp_path / "test.tmace"
    model.write_bytes(b"test model id")
    train, test = [tmp_path / f"data-{i}.npz" for i in range(2)]
    for i, path in enumerate((train, test)):
        sl = slice(32*i, 32*(i+1))
        np.savez(path, positions=dimer.positions[sl], forces=dimer.forces[sl], dt_fs=.5,
                 numbers=dimer.atoms.numbers, cell=dimer.atoms.cell.array, velocities=np.zeros((2, 3)))
    args = ["--model", str(model), "--train", str(train), "--test", str(test), "--output", str(tmp_path),
            "--cutoff", "3", "--nve-fs", "8", "--inner-fs", ".25", "--full-ratios", "1", "2", "--ratios"]
    with pytest.raises(SystemExit):
        main([*args, "2", "2"])
    with pytest.raises(SystemExit):
        main([*args, "3"])
    with pytest.raises(SystemExit):
        main([*args, "2", "--model", str(tmp_path / "full-0-1.npz")])
    main([*args, "2", "4", "--all-images"])
    report = json.loads(capsys.readouterr().out)
    with np.load(tmp_path / "split-0-4.npz") as data:
        plan = str(data["study_json"])
        assert hashlib.sha256(plan.encode()).hexdigest() == report["study_sha256"]
        assert json.loads(plan)["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
        assert json.loads(plan)["full_ratios"] == [1, 2]
        assert json.loads(plan)["ratios"] == [2, 4]
        assert json.loads(plan)["all_images"] is report["all_images"] is True
        assert data["start"] == 0 and data["mode"] == "split" and data["ratio"] == 4
        assert len(data["positions"]) == 33 and len(data["velocities"]) == 9


def test_saved_step_uses_the_proposal_over_full_ratio():
    from bench.liquid_windows import coefficients, match_probability

    # Compare densities in velocity coordinates for unequal masses.
    decay, kick, noise = coefficients([1., 16.], .8, 320., 10.)
    rng = np.random.default_rng(42)
    z, v, f, delta = rng.normal(size=(4, 17, 2, 3))
    full = decay * v + kick * f
    proposal = full - kick * .07 * delta
    y = full + noise * z

    def density(mean):
        return np.exp(-.5 * (((y - mean) / noise)**2).sum(axis=(1, 2)))

    actual = match_probability((full - proposal) / noise, z)
    np.testing.assert_allclose(actual, np.minimum(1., density(proposal) / density(full)), atol=1.e-12)
    assert np.any(actual == 1) and np.any(actual < .8)
    np.testing.assert_array_equal(match_probability(np.zeros_like(z), z), 1.)


def test_batches_average_over_first_failures_and_the_short_tail():
    from bench.liquid_windows import expected_batches

    # Independently enumerate the first mismatch in each possible window.
    rng = np.random.default_rng(455)
    for n, width in [(9, 4), (7, 7), (8, 2), (6, 1)]:
        probs = rng.uniform(size=(n, width - 1))

        def calls(start):
            if start == n:
                return 0.
            cost, alive = 1., 1.
            end = min(start + width, n)
            for i in range(start, end - 1):
                p = probs[start, i - start]
                cost += alive * (1 - p) * calls(i + 1)
                alive *= p
            return cost + alive * calls(end)

        assert expected_batches(probs) == pytest.approx(calls(0))
        assert expected_batches(np.zeros_like(probs)) == n
        assert expected_batches(np.ones_like(probs)) == (n + width - 1) // width


def test_window_predictor_uses_only_preceding_completed_steps():
    from bench.liquid_windows import expected_batches, screen

    errors = np.zeros((11, 1, 3))
    errors[:, 0, 0] = np.arange(11)
    noise = np.zeros_like(errors)
    linear = screen(errors, noise, 2, [2, 4], "linear")
    assert linear["first_match"] == 1.
    assert [row["batches"] for row in linear["windows"]] == [5, 3]
    last = screen(errors, noise, 2, [4], "last")
    assert last["first_match"] == pytest.approx(np.exp(-.5))
    # Holding the anchor gives errors 1, 2, 3 in each four-step window.
    # Updating it after each match would incorrectly give 1, 1, 1.
    p = np.broadcast_to(np.exp(-.5 * np.arange(1, 4)**2), (9, 3))
    assert last["windows"][0]["batches"] == pytest.approx(expected_batches(p))
    plain = screen(errors, noise, 2, [4], "none")
    assert plain["first_match"] == pytest.approx(np.exp(-.5 * np.arange(2, 11)**2).mean())


def test_window_variance_and_unused_slots_include_corrections_and_the_last_call():
    from bench.liquid_windows import batch_moments, screen

    # Branch probabilities change with the next start. Enumerate complete
    # paths so a recurrence assuming identical independent batches fails.
    rng = np.random.default_rng(1280)
    for steps, width in [(9, 4), (7, 7), (8, 2), (6, 1)]:
        probs = rng.uniform(size=(steps, width - 1))

        def paths(i, count, weight):
            if i == steps:
                yield count, weight
                return
            end = min(i + width, steps)
            for k in range(i, end - 1):
                p = probs[i, k - i]
                yield from paths(k + 1, count + 1, weight * (1 - p))
                weight *= p
            yield from paths(end, count + 1, weight)

        outcomes = list(paths(0, 0, 1.))
        assert sum(p for k, p in outcomes) == pytest.approx(1.)
        mean = sum(k*p for k, p in outcomes)
        variance = sum((k - mean)**2*p for k, p in outcomes)
        assert batch_moments(probs) == pytest.approx((mean, variance))
        assert batch_moments(np.zeros_like(probs)) == (steps, 0.)
        assert batch_moments(np.ones_like(probs)) == ((steps + width - 1) // width, 0.)

    # Always match. Only the last call has unused lanes.
    ideal = np.zeros((11, 2, 3))
    row, = screen(ideal, ideal, 2, [4], "last")["windows"]
    assert row["batches"] == 3 and row["batch_sd"] == 0
    assert row["unused_slots"] == 3 and row["utilization"] == .75
    # Always correct the first step, which still counts towards progress.
    row, = screen(np.full_like(ideal, 50.), ideal, 2, [4], "none")["windows"]
    assert row["batches"] == 9 and row["batch_sd"] == 0
    assert row["unused_slots"] == 27 and row["utilization"] == .25


def test_window_checks_inputs_before_reporting_cost():
    from bench.liquid_windows import coefficients, expected_batches, match_probability, screen

    z = np.zeros((10, 2, 3))
    for mass, dt, temp, gamma in [([1., 0.], 1., 300., 1.), ([1.], 0., 300., 1.),
                                  ([1.], 1., np.nan, 1.), ([1.], 1., 300., 0.)]:
        with pytest.raises(ValueError):
            coefficients(mass, dt, temp, gamma)
    for warmup, windows, method in [(1, [4], "linear"), (8, [4], "last"),
                                    (2, [1], "last"), (2, [], "none"), (2, [4], "next")]:
        with pytest.raises(ValueError):
            screen(z, z, warmup, windows, method)
    with pytest.raises(ValueError):
        match_probability(z, z[:, :1])
    with pytest.raises(ValueError):
        expected_batches([[.5, 1.01]])
    z[1, 0, 0] = np.nan
    with pytest.raises(ValueError):
        screen(z, z, 2, [5], "last")


def test_saved_midpoints_follow_full_symmetric_steps(dimer):
    from ase import units
    from bench.liquid_windows import full_path

    atoms = dimer.atoms.copy()
    atoms.positions[:] = dimer.positions[3]
    atoms.set_velocities([[.2, -.1, 0.], [0., .1, -.3]])
    inner = PairPotential(atoms, 3., 12).fit([dimer])

    def full(x):
        return 0., -2 * x

    x, f, err, z = full_path(atoms, full, inner, .7, 330., 9., 7, 42)
    pos, vel = atoms.positions.copy(), atoms.get_velocities()
    h, c, mass = .7 * units.fs, np.exp(-.7 * 9. / 1000), atoms.get_masses()[:, None]
    scale = np.sqrt((1 - c**2) * units.kB * 330. / mass)
    for i, noise in enumerate(z):
        pos += .5 * h * vel
        np.testing.assert_allclose(pos, x[i], atol=1.e-14)
        force = full(pos)[1]
        np.testing.assert_allclose(force, f[i], atol=1.e-14)
        cheap = inner(pos)[1]
        v_guess = c * (vel + .5 * h * cheap / mass) + scale * noise + .5 * h * cheap / mass
        vel += .5 * h * force / mass
        vel = c * vel + scale * noise
        vel += .5 * h * force / mass
        np.testing.assert_allclose((vel - v_guess) / scale, err[i], atol=1.e-12)
        pos += .5 * h * vel
    with pytest.raises(ValueError, match="nonfinite"):
        full_path(atoms, lambda x: (0., np.full_like(x, np.nan)), inner, .7, 330., 9., 7, 42)


def test_langevin_window_driver(dimer, tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import turbomace
    from bench.liquid_windows import main as windows
    from turbomace_doctor import benchmarks

    root = Path(__file__).resolve().parents[2]
    assert benchmarks.resolve("liquid-mts", ["--windows", "--help"], root) == ("bench.liquid_windows", ["--help"])

    batches = []

    def compute(atoms, **kwargs):
        if isinstance(atoms, list):
            batches.append(np.stack([frame.positions for frame in atoms]))
            batch = np.concatenate([compute(item)["forces"] for item in atoms])
            if len(batches) == bad_walker:
                batch[-1, 0] += 1.
            return {"forces": batch + float(bad_batch and len(atoms) > 1)}
        r = atoms.positions[1, 0] - atoms.positions[0, 0] + 8.
        f = np.zeros((2, 3))
        f[1, 0] = (3. - r)**3
        f[0] = -f[1]
        return {"energy": 0., "forces": f}

    bad_batch, bad_walker = False, None
    monkeypatch.setattr(turbomace, "load", lambda *a, **k: SimpleNamespace(compute=compute))
    model = tmp_path / "test.tmace"
    model.write_bytes(b"test model id")
    train, test = [tmp_path / f"data-{i}.npz" for i in range(2)]
    for i, path in enumerate((train, test)):
        sl = slice(32*i, 32*(i+1))
        np.savez(path, positions=dimer.positions[sl], forces=dimer.forces[sl], dt_fs=.5,
                 numbers=dimer.atoms.numbers, cell=dimer.atoms.cell.array, velocities=np.zeros((2, 3)))
    output = tmp_path / "report.json"
    args = ["--model", str(model), "--train", str(train), "--test", str(test), "--cutoff", "3",
            "--dt-fs", ".5", "--warmup", "2", "--steps", "11", "--calls", "2", "--widths", "2", "4", "--output"]
    for invalid in [[str(train)], [str(output), "--widths", "2", "2"], [str(output), "--friction", "0"]]:
        with pytest.raises(SystemExit):
            windows([*args, *invalid])
    bad_batch = True
    with pytest.raises(AssertionError, match="batch differs"):
        windows([*args, str(output)])
    assert not output.exists()
    bad_batch = False
    windows([*args, str(output)])
    report = json.loads(output.read_text())
    assert report["settings"]["steps"] == 11 and report["train_sha256"] != report["test_sha256"]
    result, = report["results"]
    assert result["seed"] == 1279 and list(result["full_us"]) == ["1", "2", "4"]
    assert set(result["predictors"]) == {"none", "last", "linear"}
    for record in result["predictors"].values():
        assert 0 <= record["first_match"] <= 1
        for row in record["windows"]:
            size = row["width"]
            assert (11 + size - 1) // size <= row["batches"] <= 11
            assert row["steps_per_batch"] == pytest.approx(11 / row["batches"])
            units = row["steps_per_batch"] * result["full_us"]["1"]
            cost = result["full_us"][str(size)] + size * result["cheap_us"]
            assert row["force_only_ratio"] == pytest.approx(units / cost)
            assert row["batch_budget_for_2x_us"] == pytest.approx(.5 * units - size * result["cheap_us"])

    assert "walker_us" not in result
    batches.clear()
    controls = [*args, str(output), "--walkers"]
    windows(controls)
    control, = json.loads(output.read_text())["results"]
    assert control["seed"] == 1279 and list(control["walker_us"]) == ["2", "4"]
    assert len(control["cheap_samples_us"]) == 2
    assert control["cheap_us"] == pytest.approx(np.median(control["cheap_samples_us"]))
    for kind in ("full", "walker"):
        for size, median in control[f"{kind}_us"].items():
            samples = control[f"{kind}_samples_us"][size]
            assert len(samples) == 2 and min(samples) > 0
            assert median == pytest.approx(np.median(samples))

    # One warmup, then two timed rounds. Rotate the single, consecutive and walker
    # groups together. The first walker rejoins the true path at its measured step.
    assert list(map(len, batches)) == [1, 2, 4, 2, 4, 2, 4, 2, 4, 1, 4, 2, 4, 1, 2]
    np.testing.assert_array_equal(batches[3], batches[4][:2])
    np.testing.assert_array_equal(batches[7], batches[8][:2])
    np.testing.assert_array_equal(batches[8][0], batches[2][0])
    np.testing.assert_array_equal(batches[12][0], batches[2][1])
    for index in (4, 8, 12):
        assert len(np.unique(batches[index], axis=0)) == 4
    for method, record in control["predictors"].items():
        original = result["predictors"][method]
        assert record["first_match"] == original["first_match"]
        for row, prior in zip(record["windows"], original["windows"], strict=True):
            assert row["batches"] == prior["batches"]
            w, emitted = row["width"], row["steps_per_batch"]
            cost = control["full_us"][str(w)] + w * control["cheap_us"]
            walker_rate = .5 * 1.e3 * w / control["walker_us"][str(w)]
            assert row["walker_ps_per_s"] == pytest.approx(walker_rate)
            assert row["force_ps_per_s"] == pytest.approx(.5 * 1.e3 * emitted / cost)
            assert row["ratio_to_walkers"] == pytest.approx(row["force_ps_per_s"] / walker_rate)

    first = list(batches)
    batches.clear()
    windows(controls)
    for a, b in zip(batches, first, strict=True):
        np.testing.assert_array_equal(a, b)

    # Corrupt only the final lane of a timed independent batch.
    batches.clear()
    bad_walker = 9
    output.unlink()
    with pytest.raises(AssertionError, match="walker batch differs"):
        windows(controls)
    assert not output.exists()
