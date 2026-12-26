"""Stage 2 workflow: WHAM/MBAR free-energy profiles and batched, restartable umbrella windows."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import PILE, UmbrellaWindows, free_energy_profile, statistical_inefficiency, umbrella, umbrella_pmf
from turbomace.pimd.analysis import harmonic_bias, mbar, overlap_matrix

torch.set_default_dtype(torch.float64)
T = 300.0
KT = units.kB * T


def true_free_energy(x):
    """A double well with a 0.12 eV barrier and an asymmetry."""
    return 0.12 * (x * x - 1.0) ** 2 + 0.02 * x


def sample_windows(centres, kappa, n, seed):
    """Exact independent samples of exp(-beta (F + B_k)) on a fine grid."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(-2.5, 2.5, 50001)
    out = []
    for c in centres:
        w = np.exp(-(true_free_energy(grid) + 0.5 * kappa * (grid - c) ** 2) / KT)
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        out.append(np.interp(rng.random(n), cdf, grid))
    return out


@pytest.mark.parametrize("method", ["mbar", "wham"])
def test_profile_recovers_an_analytic_free_energy(method):
    centres = np.linspace(-1.6, 1.6, 17)
    kappa = 2.0
    x_k = sample_windows(centres, kappa, 2000, seed=1)
    pmf = free_energy_profile(x_k, harmonic_bias(centres, kappa), T, bins=np.linspace(-1.5, 1.5, 31), method=method,
                              n_bootstrap=20)
    ref = true_free_energy(pmf.grid)
    ref -= ref[np.nanargmin(pmf.free_energy)]
    dev = pmf.free_energy - pmf.free_energy[np.nanargmin(pmf.free_energy)] - ref
    assert np.nanmax(np.abs(dev)) < 0.01  # eV
    assert np.mean(np.abs(dev) < 4 * pmf.error + 1e-3) > 0.9  # the bootstrap errors cover the deviations
    O = pmf.overlap
    np.testing.assert_allclose(O.sum(1), 1.0, rtol=1e-10)
    assert all(O[k, k + 1] > 0.03 for k in range(len(centres) - 1))
    assert "PMF" in pmf.label and pmf.method == method


def test_wham_takes_a_temperature():
    """``wham`` takes the temperature in K, like ``free_energy_profile``."""
    from turbomace.pimd.analysis import wham

    centres = np.linspace(-0.8, 0.8, 9)
    x_k = sample_windows(centres, 2.0, 500, seed=3)
    edges = np.linspace(-0.8, 0.8, 17)
    _, F, _ = wham(x_k, harmonic_bias(centres, 2.0), T, edges)
    pmf = free_energy_profile(x_k, harmonic_bias(centres, 2.0), T, bins=edges, method="wham", n_bootstrap=0,
                              decorrelate=False)
    np.testing.assert_allclose(F, pmf.free_energy, rtol=0, atol=1e-12)


def test_counted_mbar_matches_expanding_samples():
    u = np.random.default_rng(14).normal(size=(4, 6))
    counts = np.array([1, 4, 0, 3, 2, 1])
    N = np.array([0, 5, 4, 2])
    f, logw = mbar(u, N, counts=counts)
    expanded, logs = mbar(u.repeat(counts, axis=1), N)
    np.testing.assert_allclose(f, expanded, atol=1e-12)
    assert f[0] == 0 and np.isneginf(logw[2])
    np.testing.assert_allclose(overlap_matrix(u, N, f, counts=counts),
                               overlap_matrix(u.repeat(counts, axis=1), N, expanded), atol=1e-13)
    totals = np.bincount(np.arange(len(counts)).repeat(counts), weights=np.exp(logs))
    np.testing.assert_allclose(np.exp(logw), totals, atol=1e-12)
    scaled = mbar(u, N / 2, counts=counts / 2)
    np.testing.assert_allclose(scaled[0], f, atol=1e-12)
    np.testing.assert_allclose(scaled[1], logw, atol=1e-12)
    for invalid in (counts[:-1], -counts, counts + 1, counts * np.nan):
        with pytest.raises(ValueError, match="counts"):
            mbar(u, N, counts=invalid)


def test_wham_matches_weighted_histogram_with_empty_bins():
    from turbomace.pimd.analysis import wham

    x = [[0.1, 0.2, 0.5, 1.4, 3.2], [0.3, 1.2, 1.4, 3.8, 4.0]]
    edges = [0, 1, 2, 3, 4]
    bias = harmonic_bias([0.8, 1.2], .03)
    grid, profile, f = wham(x, bias, T, edges, g_k=[1, 2])
    counts = np.array([3.5, 2., 0., 2.])
    fw, lw = mbar(bias(grid) / KT, [5, 2.5], counts=counts)
    np.testing.assert_allclose(fw, f, atol=1e-9)
    assert np.isnan(profile[2])
    used = counts > 0
    np.testing.assert_allclose(profile[used], KT * (lw.max() - lw[used]), atol=1e-10)
    with pytest.raises(ValueError, match="g_k"):
        wham(x, bias, T, edges, g_k=[1, 0])


def test_solvers_warn_on_unconverged_output():
    from turbomace._warn import TurboMACEWarning
    from turbomace.pimd.analysis import wham

    bias = harmonic_bias([0., .3], 2.)
    x = [[0., .1, .18], [.2, .23, .35]]
    with pytest.warns(TurboMACEWarning, match="did not converge"):
        mbar(bias(np.concatenate(x)) / KT, [3, 3], max_iter=0)
    with pytest.warns(TurboMACEWarning, match="did not converge"):
        wham(x, bias, T, np.linspace(0., .4, 11), max_iter=0)


@pytest.mark.parametrize("method", ["mbar", "wham"])
def test_weight_errors_against_perturbed_states(method):
    """Compare each indicator-function state and its error with the public PyMBAR estimator."""
    pymbar = pytest.importorskip("pymbar")
    rng = np.random.default_rng(729)
    c = np.linspace(-.25, .25, 5)
    xs = [rng.normal(mu, .15, 500) for mu in c]
    bias = harmonic_bias(c, KT / .15**2)
    edges = np.linspace(-.45, .45, 10)
    p = free_energy_profile(xs, bias, T, edges, method, decorrelate=False)
    ref = int(np.nanargmin(p.free_energy))
    if method == "wham":
        xs = [np.repeat(p.grid, np.histogram(x, edges)[0]) for x in xs]
    x = np.concatenate(xs)
    oracle = pymbar.MBAR(bias(x) / KT, np.array([len(v) for v in xs]))
    idx = np.digitize(x, edges) - 1
    states = np.where(idx[None, :] == np.arange(len(p.grid))[:, None], 0., np.inf)
    result = oracle.compute_perturbed_free_energies(states)
    np.testing.assert_allclose(p.error / KT, result["dDelta_f"][ref], atol=1e-8)
    np.testing.assert_allclose(p.free_energy / KT, result["Delta_f"][ref], atol=1e-8)


@pytest.mark.parametrize("method", ["mbar", "wham"])
def test_profile_weight_errors_and_bin_conventions(method):
    # In a single unbiased window the log probability ratio has variance 1/n + 1/n_ref.
    # The last bin includes its right endpoint. The first and third have equal density.
    xs = [np.repeat([0., 1.25, 5.], [40, 120, 80])]
    args = dict(x_k=xs, bias=harmonic_bias([0.], 0.), temperature=T, bins=[0, 1, 1.5, 3, 5],
                method=method, decorrelate=False)
    p = free_energy_profile(**args)
    assert np.isnan(p.error[2]) and np.isnan(p.free_energy[2])
    np.testing.assert_allclose(p.free_energy[[0, 1, 3]], KT * np.log([6., 1., 6.]), atol=1e-12)
    np.testing.assert_allclose(p.error[[0, 1, 3]], KT * np.sqrt([1 / 40 + 1 / 120, 0., 1 / 80 + 1 / 120]))
    assert np.isnan(free_energy_profile(**args, n_bootstrap=0).error).all()
    boot = free_energy_profile(**args, n_bootstrap=200, seed=73)
    np.testing.assert_allclose(boot.error, p.error, rtol=.2, equal_nan=True)
    with pytest.raises(ValueError, match="bins"):
        free_energy_profile(**{**args, "bins": [3, 1, 4]})
    with pytest.raises(ValueError, match="no samples"):
        free_energy_profile(**{**args, "bins": [7, 8, 9]})
    with pytest.raises(ValueError, match="n_bootstrap"):
        free_energy_profile(**args, n_bootstrap=-2)


def test_mbar_reproduces_known_window_free_energies():
    """Harmonic windows on a flat landscape have analytic free energies: f_k equal for unconfined windows."""
    centres = np.array([0.0, 0.15, 0.3])
    n = 40000  # the statistical error of f_k is then about 0.01
    x_k = [np.random.default_rng(k).normal(c, np.sqrt(KT / 3.0), n) for k, c in enumerate(centres)]
    u = harmonic_bias(centres, 3.0)(np.concatenate(x_k)) / KT
    f, logw = mbar(u, [n] * 3)
    np.testing.assert_allclose(f, 0.0, atol=0.03)
    assert np.isfinite(logw).all()
    O = overlap_matrix(u, np.array([n] * 3), f)
    assert O[0, 2] < O[0, 1] < O[0, 0]


def test_mbar_against_pymbar():
    pymbar = pytest.importorskip("pymbar")
    centres = np.linspace(-1.2, 1.2, 7)
    x_k = sample_windows(centres, 3.0, 500, seed=4)
    u = harmonic_bias(centres, 3.0)(np.concatenate(x_k)) / KT
    f, _ = mbar(u, [500] * 7)
    ref = pymbar.MBAR(u, np.array([500] * 7)).compute_free_energy_differences()["Delta_f"][0]
    np.testing.assert_allclose(f, ref, atol=1e-6)


def test_windows_without_overlap_or_samples_raise():
    """Windows that share no overlap leave their relative free energies undetermined: a clear error, not a
    singular matrix; MBAR itself still returns finite values on such data."""
    rng = np.random.default_rng(2)
    centres = np.array([0.0, 0.1, 3.0, 3.1])
    x_k = [rng.normal(c, 0.02, 300) for c in centres]
    bias = harmonic_bias(centres, 40.0)
    f, logw = mbar(bias(np.concatenate(x_k)) / KT, [300] * 4)
    assert np.isfinite(f).all() and np.isfinite(logw).all()
    with pytest.raises(ValueError, match=r"do not overlap.*\[\[0, 1\], \[2, 3\]\]"):
        free_energy_profile(x_k, bias, T, bins=20)
    with pytest.raises(ValueError, match="no samples"):
        free_energy_profile([x_k[0], x_k[1][:0]], harmonic_bias(centres[:2], 40.0), T, bins=20)


def test_statistical_inefficiency_weights_each_finite_lag_once():
    x = np.repeat([0., 1., 0., 1.], 8)
    centered = x - x.mean()
    g = 1.
    for lag in range(1, len(x)):
        correlation = np.mean(centered[lag:] * centered[:-lag]) / np.var(x)
        if lag > 3 and correlation <= 0:
            break
        g += 2 * (1 - lag / len(x)) * correlation
    assert statistical_inefficiency(x) == pytest.approx(g)


def test_statistical_inefficiency_of_an_ar1_series():
    rng = np.random.default_rng(0)
    phi = 0.9
    x = np.zeros(200000)
    for i in range(1, len(x)):
        x[i] = phi * x[i - 1] + rng.normal()
    assert statistical_inefficiency(x) == pytest.approx((1 + phi) / (1 - phi), rel=0.1)


def test_energy_of_a_weakly_damped_vibration():
    """Two independent Gaussian quadratures with AR(1) decay give a vibration with correlation
    exp(-lag/400) cos(pi lag/10). Its squared amplitude has the square of that correlation. Across
    64 independent series its estimated variance should be within 20% of the known value. The first
    crossing alone misses most of the tail when noise makes the minimum at lag five negative.
    """
    from scipy.signal import lfilter

    rng = np.random.default_rng(143)
    n = 40000
    t = np.arange(n)
    w = np.pi / 10
    r = np.exp(-1 / 400)
    corr = (r ** t * np.cos(w * t)) ** 2
    exact = 1 + 2 * np.sum((1 - t[1:] / n) * corr[1:])
    estimates = []
    for _ in range(64):
        noise = rng.normal(size=(2, n))
        noise[:, 1:] *= np.sqrt(1 - r * r)
        x, y = lfilter([1.], [1., -r], noise)
        energy = (x * np.cos(w * t) + y * np.sin(w * t)) ** 2
        estimates.append(statistical_inefficiency(energy))
    assert np.mean(estimates) == pytest.approx(exact, rel=0.2)
    assert statistical_inefficiency([1.]) == statistical_inefficiency([1., 1.]) == 1.
    assert statistical_inefficiency([1., -1.], mintime=0) == 1.


def test_windows_write_absolute_inputs(tmp_path):
    win = UmbrellaWindows.proton_transfer(0, 1, 2, np.linspace(-0.5, 0.5, 3), 4.0, tmp_path / "pt")
    paths = win.write()
    text = paths[1].read_text()
    assert "AT=0.0" in text and "KAPPA=4.0" in text and f"FILE={tmp_path}/pt/window_001/COLVAR" in text
    assert "ATOMS=1,2" in text and "ATOMS=3,2" in text
    assert win.write() == paths  # idempotent
    other = UmbrellaWindows.proton_transfer(0, 1, 2, np.linspace(-0.6, 0.5, 3), 4.0, tmp_path / "pt")
    with pytest.raises(ValueError, match="other windows"):
        other.write()
    with pytest.raises(ValueError, match="placeholder"):
        UmbrellaWindows("RESTRAINT ARG=x AT=1 KAPPA=1", [0.0], 1.0, tmp_path)
    # argument checks
    with pytest.raises(ValueError, match="stride"):
        UmbrellaWindows.proton_transfer(0, 1, 2, [0.0], 4.0, tmp_path / "s", stride=0)
    with pytest.raises(ValueError, match="finite"):
        UmbrellaWindows.proton_transfer(0, 1, 2, [0.0, np.nan], 4.0, tmp_path / "n")
    template = UmbrellaWindows.proton_transfer(0, 1, 2, [0.0], 4.0, tmp_path / "t").template
    with pytest.raises(ValueError, match="cv='x'"):
        UmbrellaWindows(template, [0.0], 4.0, tmp_path / "cv", cv="x").write()


def _colvar_text(times, x, centre, kappa):
    rows = "".join(f"{float(t)!r} {float(v)!r} {float(0.5 * kappa * (v - centre) ** 2)!r}\n" for t, v in zip(times, x))
    return "#! FIELDS time pt umbrella.bias\n#! SET min_pt -pi\n\n" + rows


def test_read_colvar_drops_the_bootstrap_records_of_a_restart(tmp_path):
    import json

    from turbomace.pimd.analysis import read_colvar

    path = tmp_path / "COLVAR"
    head = _colvar_text([0.0, 1.0, 2.0], [0.1, 0.2, 0.3], 0.0, 1.0)
    # a restart repeats the FIELDS line and writes the checkpoint step again (the bootstrap) before going on
    restart = "#! FIELDS time pt umbrella.bias\n"
    boot = "2.0 0.3 0.045\n"
    tail = "3.0 0.4 0.08\n"
    path.write_text(head + restart + boot + tail)
    start = len((head + restart).encode())
    (tmp_path / "COLVAR.continuation.json").write_text(json.dumps({"bootstrap": [{"start": start,
                                                                                  "end": start + len(boot)}]}))
    col = read_colvar(path)
    assert col.dtype.names == ("time", "pt", "umbrella.bias")
    np.testing.assert_array_equal(col["time"], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(col["pt"], [0.1, 0.2, 0.3, 0.4])
    every = read_colvar(path, exclude_bootstrap=False)
    np.testing.assert_array_equal(every["time"], [0.0, 1.0, 2.0, 2.0, 3.0])
    path.write_text(head + "#! FIELDS time pt\n" + tail)
    with pytest.raises(ValueError, match="the FIELDS line changes"):
        read_colvar(path)
    path.write_text("0.0 0.1\n")
    with pytest.raises(ValueError, match="has no '#! FIELDS' line"):
        read_colvar(path)


def test_umbrella_pmf_of_saved_windows(tmp_path):
    """umbrella_pmf reads each window's COLVAR (after ``discard``) and its centres and stiffness from the run
    directory, as free_energy_profile of the same samples; the temperature is the recorded run's."""
    centres, kappa = np.linspace(-0.8, 0.8, 5), 2.0
    win = UmbrellaWindows.proton_transfer(0, 1, 2, centres, kappa, tmp_path)
    win.write()
    x_k = sample_windows(centres, kappa, 300, seed=4)
    times = 10.0 * np.arange(300)
    for k, x in enumerate(x_k):
        win.colvar(k).write_text(_colvar_text(times, x, centres[k], kappa))
    with pytest.raises(ValueError, match="records no run; pass the temperature"):
        umbrella_pmf(tmp_path)
    bins = np.linspace(-1.0, 1.0, 11)
    pmf = umbrella_pmf(tmp_path, T, bins=bins, discard=500.0, n_bootstrap=0)
    kept = [x[times >= 500.0] for x in x_k]
    direct = free_energy_profile(kept, harmonic_bias(centres, kappa), T, bins=bins, n_bootstrap=0)
    np.testing.assert_array_equal(pmf.free_energy, direct.free_energy)
    assert pmf.label == "centroid PMF of pt" and pmf.samples.sum() <= 5 * 250
    win._record_run({"temperature": T, "beads": 4, "timestep": 0.5, "checkpoint_dir": str(tmp_path / "checkpoint")})
    loaded = UmbrellaWindows.load(tmp_path)
    np.testing.assert_array_equal(umbrella_pmf(loaded, bins=bins, discard=500.0, n_bootstrap=0).free_energy,
                                  pmf.free_energy)
    with pytest.raises(ValueError, match="differs from the run's"):
        umbrella_pmf(tmp_path, T + 10)


def _has_plumed():
    from pathlib import Path

    from turbomace.pimd.plumed import plumed_kernel
    try:
        import plumed  # noqa: F401
    except ImportError:
        return False
    k = plumed_kernel()
    return bool(k) and Path(k).exists()


@pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")
def test_umbrella_windows_run_restart_and_reconstruct(tmp_path):
    """A toy donor-H-acceptor in traps: batched windows, interrupted and resumed, give a centroid PMF whose
    curvature matches the trap's (the proton coordinate of a harmonic trap is harmonic)."""
    mol = Atoms("OHO", positions=[[-1.2, 0, 0], [0.1, 0, 0], [1.2, 0, 0]])

    class Traps(HarmonicTrap):
        """Each atom in its own trap about its starting position (heavy atoms stiff, H soft)."""

        def compute_torch(self, positions, species, system, *a, **k):
            centre = torch.tensor([[-1.2, 0, 0], [0.0, 0, 0], [1.2, 0, 0]] * (len(positions) // 3))
            d = positions - centre
            kk = torch.where(species == 1, 1.0, 20.0)[:, None]
            out = {"energy": positions.new_zeros(int(a[3])).index_add(0, system.long(), 0.5 * (kk * d * d).sum(1)),
                   "forces": -kk * d}
            return out

    centres = np.linspace(-0.6, 0.6, 7)
    win = UmbrellaWindows.proton_transfer(0, 1, 2, centres, 3.0, tmp_path / "run", stride=5)
    kw = dict(beads=4, temperature=T, timestep=0.5, thermostat=PILE(tau=20.0), seed=3, checkpoint_interval=500,
              log_interval=50)
    first = umbrella(mol, Traps(1.0), win, steps=1500, **kw)
    assert all(r.steps == 1500 for r in first)
    assert win.run == {"temperature": T, "beads": 4, "timestep": 0.5,
                       "checkpoint_dir": str(tmp_path / "run" / "checkpoint")}
    with pytest.raises(ValueError, match="beads=4"):  # resuming with other values
        umbrella(mol, Traps(1.0), win, steps=3000, **dict(kw, beads=8))
    loaded = UmbrellaWindows.load(tmp_path / "run")  # resumes from the run directory alone
    assert loaded.template == win.template
    again = umbrella(mol, Traps(1.0), loaded, steps=3000, **kw)
    assert all(r.steps == 3000 for r in again)
    with pytest.raises(ValueError, match="differs from the run"):
        umbrella_pmf(tmp_path / "run", T + 10)
    raw = umbrella_pmf(tmp_path / "run", bins=np.linspace(-0.6, 0.6, 13), discard=100.0, n_bootstrap=0,
                       decorrelate=False)
    assert raw.samples.sum() > 6 * 500  # every sample kept
    pmf = umbrella_pmf(tmp_path / "run", bins=np.linspace(-0.6, 0.6, 13), discard=100.0, n_bootstrap=30)
    assert pmf.label == "centroid PMF of pt"
    assert all(pmf.overlap[k, k + 1] > 0.03 for k in range(len(centres) - 1))
    ok = np.isfinite(pmf.free_energy)
    curv = np.polyfit(pmf.grid[ok], pmf.free_energy[ok], 2)[0]
    # pt = 2 x_H for a fixed frame; x_H has stiffness 1 eV/A^2 (heavy atoms nearly fixed): F(pt) ~ 0.125 pt^2
    assert curv == pytest.approx(0.125, rel=0.35)


@pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")
def test_exchanged_plumed_records_accepted_geometry(tmp_path):
    """Each of two unequal restraints prints the accepted path exactly once, including across extension."""
    from turbomace.pimd import ReplicaExchange
    from turbomace.pimd.analysis import read_colvar

    dirs = [tmp_path / "whole", tmp_path / "extend"]
    centres, stiffness = [-0.7, 0.7], [2.0, 5.0]
    windows = [UmbrellaWindows.proton_transfer(0, 1, 2, centres, stiffness, d, stride=1) for d in dirs]
    mol = [Atoms("OHO", positions=[[-1.2, 0, 0], [x, 0, 0], [1.2, 0, 0]]) for x in [0.35, -0.35]]
    opts = dict(beads=4, temperature=260, timestep=0.1, log_interval=1, trajectory_interval=1,
                checkpoint_interval=3, exchange=ReplicaExchange(interval=1))
    whole = umbrella(mol, HarmonicTrap(1), windows[0], steps=8, **opts)
    umbrella(mol, HarmonicTrap(1), windows[1], steps=3, **opts)
    extended = umbrella(mol, HarmonicTrap(1), UmbrellaWindows.load(dirs[1]), steps=8, **opts)
    assert whole[0].exchanges == extended[0].exchanges == (4, 1)
    for i, (a, b) in enumerate(zip(whole, extended)):
        np.testing.assert_array_equal(a.trajectory, b.trajectory)
        np.testing.assert_array_equal(a.log, b.log)
        for w in windows:
            col = read_colvar(w.colvar(i))
            q = a.trajectory
            cv = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) - np.linalg.norm(q[:, 1] - q[:, 2], axis=1)
            np.testing.assert_allclose(col["time"], a.trajectory_steps * opts["timestep"], atol=1e-6)
            np.testing.assert_allclose(col["pt"], cv, atol=6e-7)
            np.testing.assert_allclose(col["umbrella.bias"], 0.5 * stiffness[i] * (cv - centres[i])**2, atol=6e-7)
    altered = UmbrellaWindows(windows[0].template + "# custom input\n", centres, stiffness, tmp_path / "custom")
    with pytest.raises(ValueError, match="generated"):
        umbrella(mol, HarmonicTrap(1), altered, steps=1, **opts)


_PT_HEAD = """UNITS LENGTH=A ENERGY=eV TIME=fs
dh: DISTANCE ATOMS=1,2 NOPBC
ah: DISTANCE ATOMS=3,2 NOPBC
pt: COMBINE ARG=dh,ah COEFFICIENTS=1,-1 PERIODIC=NO
"""
_PT_PRINT = "PRINT ARG=pt,r.bias STRIDE={STRIDE} FILE={DIR}/COLVAR\n"


@pytest.mark.parametrize("restraint, units, problem", [
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA} SLOPE=0.1\n", None, "SLOPE=0.1"),
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n", "UNITS LENGTH=A TIME=fs", "UNITS"),
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n", "", "UNITS"),
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\nw: RESTRAINT ARG=dh AT=1.0 KAPPA=3.0\n", None, "2 RESTRAINT"),
    ("r: RESTRAINT ARG=dh AT={AT} KAPPA={KAPPA}\n", None, "not on the printed CV pt"),
    ("r: RESTRAINT ARG=pt AT=0.1 KAPPA={KAPPA}  # (centre {AT} unused)\n", None, "AT=0.1"),
    ("r: RESTRAINT ARG=pt AT={KAPPA} KAPPA={AT}\n", None, "AT=KAPPA KAPPA=AT"),
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA} SLOPE=0\n", None, None),
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n", "UNITS LENGTH=A ENERGY=eV", None),  # time units: isotopes only
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n", None, None),
])
def test_umbrella_pmf_refuses_a_bias_it_does_not_rebuild(tmp_path, restraint, units, problem):
    """umbrella_pmf rebuilds every window's bias as KAPPA/2 (cv - AT)^2 (#849): a template with a slope, other
    units, extra restraints or metadynamics, a restraint on another CV or swapped placeholders raises, for windows
    as written and as loaded from disk; it analyses them with an explicit bias. A valid custom template gives the
    PMF of free_energy_profile with the harmonic bias."""
    from turbomace.pimd.umbrella import harmonic_window_problem

    head = _PT_HEAD if units is None else _PT_HEAD.replace("UNITS LENGTH=A ENERGY=eV TIME=fs", units)
    template = head + restraint + _PT_PRINT
    centres, kappa = np.linspace(-0.8, 0.8, 5), 2.0
    win = UmbrellaWindows(template, centres, kappa, tmp_path, cv="pt")
    win.write()
    x_k = sample_windows(centres, kappa, 200, seed=6)
    for k, x in enumerate(x_k):
        win.colvar(k).write_text(_colvar_text(10.0 * np.arange(200), x, centres[k], kappa).replace("umbrella", "r"))
    bins = np.linspace(-1.0, 1.0, 11)
    harmonic = harmonic_bias(centres, kappa)
    direct = free_energy_profile(x_k, harmonic, T, bins=bins, n_bootstrap=0)
    found = harmonic_window_problem(template, "pt")
    if problem is None:
        assert found is None, found
        for w in (win, tmp_path):
            np.testing.assert_array_equal(umbrella_pmf(w, T, bins=bins, n_bootstrap=0).free_energy,
                                          direct.free_energy)
        return
    assert problem in found, found
    for w in (win, tmp_path):
        with pytest.raises(ValueError, match="requires exactly one harmonic restraint"):
            umbrella_pmf(w, T, bins=bins, n_bootstrap=0)
    pmf = umbrella_pmf(tmp_path, T, bins=bins, n_bootstrap=0, bias=harmonic)  # the caller vouches for the bias
    np.testing.assert_array_equal(pmf.free_energy, direct.free_energy)


@pytest.mark.parametrize("head", [
    _PT_HEAD.replace("COEFFICIENTS=1,-1", "COEFFICIENTS=1,{KAPPA}"),
    _PT_HEAD.replace("dh: DISTANCE ATOMS=1,2 NOPBC", "x: DISTANCE ATOMS=1,2 NOPBC\n"
                     "dh: COMBINE ARG=x COEFFICIENTS={AT} PERIODIC=NO"),
])
def test_umbrella_pmf_refuses_a_cv_that_changes_between_windows(tmp_path, head):
    """A placeholder in the CV's definition (not only in the RESTRAINT) makes each window sample a different CV,
    which the harmonic reweighting cannot combine (#849, ported from codex/plumed-runtime 4d34e25f)."""
    from turbomace.pimd.umbrella import harmonic_window_problem

    template = head + "r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n" + _PT_PRINT
    assert "CV definition changes between windows" in harmonic_window_problem(template, "pt")
    assert harmonic_window_problem(_PT_HEAD + "r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n" + _PT_PRINT, "pt") is None
    win = UmbrellaWindows(template, np.linspace(-0.8, 0.8, 3), 2.0, tmp_path, cv="pt")
    with pytest.raises(ValueError, match="CV definition changes"):
        umbrella_pmf(win, T, bins=np.linspace(-1.0, 1.0, 11), n_bootstrap=0)


def test_umbrella_pmf_checks_an_explicit_bias_and_old_run_directories(tmp_path):
    """An explicit bias must be a function giving finite (windows, samples) energies; a run directory without the
    template (windows.json from before templates were recorded) needs one. Metadynamics on top of the restraint
    (which UmbrellaWindows.write refuses today) is not the harmonic bias either."""
    import json

    from turbomace.pimd.umbrella import harmonic_window_problem

    metad = (_PT_HEAD + "r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\nm: METAD ARG=pt SIGMA=0.1 HEIGHT=0.01 PACE=10 "
             "BIASFACTOR=5 FILE={DIR}/HILLS\n" + _PT_PRINT)
    assert "also applies METAD" in harmonic_window_problem(metad, "pt")

    centres, kappa = np.linspace(-0.8, 0.8, 5), 2.0
    win = UmbrellaWindows.proton_transfer(0, 1, 2, centres, kappa, tmp_path)
    win.write()
    x_k = sample_windows(centres, kappa, 100, seed=2)
    for k, x in enumerate(x_k):
        win.colvar(k).write_text(_colvar_text(10.0 * np.arange(100), x, centres[k], kappa))
    bins = np.linspace(-1.0, 1.0, 11)
    with pytest.raises(TypeError, match="function"):
        umbrella_pmf(win, T, bins=bins, n_bootstrap=0, bias=np.zeros((5, 3)))
    with pytest.raises(ValueError, match="shape"):
        umbrella_pmf(win, T, bins=bins, n_bootstrap=0, bias=harmonic_bias(centres[:4], kappa))
    with pytest.raises(ValueError, match="finite"):
        umbrella_pmf(win, T, bins=bins, n_bootstrap=0, bias=lambda x: np.full((5, len(x)), np.nan))
    meta = json.loads((tmp_path / "windows.json").read_text())
    del meta["template"]
    (tmp_path / "windows.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="records no template"):
        umbrella_pmf(tmp_path, T, bins=bins, n_bootstrap=0)
    np.testing.assert_array_equal(umbrella_pmf(tmp_path, T, bins=bins, n_bootstrap=0,
                                               bias=harmonic_bias(centres, kappa)).free_energy,
                                  umbrella_pmf(win, T, bins=bins, n_bootstrap=0).free_energy)


@pytest.mark.parametrize("restraint, units, problem", [
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA} SLOPE=0.1\n", None, "SLOPE=0.1"),
    ("r: RESTRAINT ARG=pt AT={AT} KAPPA={KAPPA}\n", "UNITS LENGTH=A ENERGY=eV", "TIME=fs"),
])
def test_isotope_windows_need_the_harmonic_restraint(tmp_path, restraint, units, problem):
    """The isotope perturbation's MBAR rebuilds the same harmonic biases, so it refuses the same templates before
    running (the shared check of umbrella_pmf), and it also needs PLUMED times in fs."""
    head = _PT_HEAD if units is None else _PT_HEAD.replace("UNITS LENGTH=A ENERGY=eV TIME=fs", units)
    win = UmbrellaWindows(head + restraint + _PT_PRINT, [-0.2, 0.2], 2.0, tmp_path, cv="pt")
    atoms = Atoms("OHO", positions=[[0, 0, 0], [1.2, 0, 0], [2.4, 0, 0]])
    with pytest.raises(ValueError, match=f"isotope MBAR requires exactly one harmonic restraint.*{problem}"):
        umbrella(atoms, HarmonicTrap(0.2), win, beads=2, steps=1, isotope_masses={"H": 2.014})
