"""Stage 2 of the path-integral code: biases on the centroid, PLUMED's lifecycle and restarts.

``H_P + P B(qbar)`` sampled at ``exp(-beta H_P / P)`` weights the centroid by ``exp(-beta B)``: a harmonic restraint
on the centroid distance of two free particles gives the classical distance distribution ``r^2 exp(-beta B(r))``
at every bead count (dividing the bead force by P would widen it P-fold).
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, NaNLater, OOMOnce, RunawayLater, state_from
from turbomace import units
from turbomace.pimd import PILE, DistanceRestraint, PlumedBias, pimd, read_colvar
from turbomace.pimd.plumed import parse_input, plumed_kernel, validate_input

torch.set_default_dtype(torch.float64)


def _has_plumed():
    try:
        import plumed  # noqa: F401
    except ImportError:
        return False
    k = plumed_kernel()
    return bool(k) and Path(k).exists()


needs_plumed = pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")


def pair(r0=2.0):
    return Atoms("H2", positions=[[0, 0, 0], [r0, 0, 0]])


def exact_distance_moments(kappa, at, T):
    """Mean and variance of r with density r^2 exp(-beta kappa (r - at)^2 / 2)."""
    beta = 1 / (units.kB * T)
    r = np.linspace(1e-6, at + 12 / np.sqrt(beta * kappa), 200001)
    w = r ** 2 * np.exp(-0.5 * beta * kappa * (r - at) ** 2)
    w /= np.trapezoid(w, r)
    mean = np.trapezoid(r * w, r)
    return mean, np.trapezoid((r - mean) ** 2 * w, r)


def centroid_distance(res):
    return np.concatenate([np.linalg.norm(r.trajectory[:, 1] - r.trajectory[:, 0], axis=-1) for r in res])


def test_distance_restraint_forces_are_minus_the_centroid_gradient():
    state = state_from([pair(1.7), Atoms("HHe", positions=[[0, 0, 0], [0.4, 1.1, 0.3]])], P=3)
    state.q += 0.05 * torch.randn(state.q.shape, generator=torch.Generator().manual_seed(0))
    bias = DistanceRestraint(0, 1, at=[1.5, 1.0], kappa=3.0)
    bias.setup(state, 0.5)
    E, F, _ = bias.evaluate(0, state)
    h = 1e-6
    for a in range(state.A):
        for c in range(3):
            dq = torch.zeros_like(state.q)
            dq[:, a, c] = h  # moves the centroid of atom a by h
            state.q += dq
            ep = bias.evaluate(0, state)[0].sum()
            state.q -= 2 * dq
            em = bias.evaluate(0, state)[0].sum()
            state.q += dq
            assert float(F[a, c]) == pytest.approx(-float(ep - em) / (2 * h), abs=1e-7)
    assert float(E[0]) == pytest.approx(0.5 * 3.0 * (float((state.centroid()[1] - state.centroid()[0]).norm()) - 1.5)
                                        ** 2, rel=1e-12)


def test_distance_restraint_minimum_image():
    """With ``pbc=True`` a periodic walker's restraint uses the minimum-image centroid distance (checked against a
    search over neighbouring images in a triclinic cell); forces and the strain derivative match finite
    differences; an isolated walker in the same call keeps the plain distance."""
    cell = np.array([[6.0, 0.0, 0.0], [0.8, 6.2, 0.0], [0.3, -0.5, 5.9]])
    periodic = Atoms("H2", positions=[[0.3, 0.4, 0.2], [5.7, 5.9, 5.6]], cell=cell, pbc=True)
    isolated = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.6, 0.3, 0.0]])
    state = state_from([periodic, isolated], P=3)
    state.q += 0.03 * torch.randn(state.q.shape, generator=torch.Generator().manual_seed(1))
    bias = DistanceRestraint(0, 1, at=[1.0, 1.4], kappa=2.5, pbc=True)
    bias.setup(state, 0.5)
    E, F, W = bias.evaluate(0, state)
    c = state.centroid().numpy()
    d = c[1] - c[0]
    images = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ cell
    r = np.linalg.norm(d[None] + images, axis=1).min()
    assert float(E[0]) == pytest.approx(0.5 * 2.5 * (r - 1.0) ** 2, rel=1e-12)
    assert r < np.linalg.norm(d) - 1.0  # the minimum image is far shorter than the plain distance here
    r_iso = np.linalg.norm(c[3] - c[2])
    assert float(E[1]) == pytest.approx(0.5 * 2.5 * (r_iso - 1.4) ** 2, rel=1e-12)
    h = 1e-6
    for a in range(state.A):
        for k in range(3):
            state.q[:, a, k] += h
            ep = float(bias.evaluate(0, state)[0].sum())
            state.q[:, a, k] -= 2 * h
            em = float(bias.evaluate(0, state)[0].sum())
            state.q[:, a, k] += h
            assert float(F[a, k]) == pytest.approx(-(ep - em) / (2 * h), abs=1e-7)
    q0, cells0 = state.q.clone(), state.cells.clone()
    for mode in (torch.diag(torch.tensor([1.0, 0.0, 0.0])), torch.tensor([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0.0]]),
                 torch.tensor([[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0.0]])):  # symmetric strains x -> x (1 + h mode)
        vals = []
        for sign in (1, -1):
            deform = torch.eye(3) + sign * h * mode
            state.q.copy_(q0 @ deform)
            state.cells.copy_(cells0 @ deform)
            vals.append(float(bias.evaluate(0, state)[0][0]))
        state.q.copy_(q0)
        state.cells.copy_(cells0)
        assert float((W[0] * mode).sum()) == pytest.approx((vals[0] - vals[1]) / (2 * h), abs=1e-6)
    plain = DistanceRestraint(0, 1, at=[1.0, 1.4], kappa=2.5)
    plain.setup(state, 0.5)
    assert float(plain.evaluate(0, state)[0][0]) == pytest.approx(0.5 * 2.5 * (np.linalg.norm(d) - 1.0) ** 2,
                                                                  rel=1e-12)


def test_skew_restraint_rescales_and_survives_walker_drop(monkeypatch):
    from itertools import product

    cell = np.array([[3., 0., 0.], [25.5, 1., 0.], [0., .2, 5.]])
    skew = Atoms("H2", scaled_positions=[[0., 0., 0.], [.45, .45, 0.]], cell=cell, pbc=True)
    isolated = Atoms("H3", positions=[[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]])
    state = state_from([isolated, skew], P=2)
    restraint = DistanceRestraint(0, 1, at=[1.5, 1.], kappa=[4., 3.], pbc=True)
    restraint.setup(state, .5)
    state.cells[1] *= 1.4
    state.q[:, 3:] *= 1.4
    # Independent exhaustive search in the original lattice: the shortest vector lies four cells away.
    shifts = np.array(list(product(range(-6, 7), repeat=3)))
    vectors = 1.4 * (skew.positions[1] + shifts @ cell)
    d = vectors[np.linalg.norm(vectors, axis=1).argmin()]
    r = np.linalg.norm(d)
    grad = 3. * (r - 1.) * d / r

    def no_host(*args, **kw):
        raise AssertionError("restraint evaluation transferred or extracted host data")

    def check(state, row):
        with monkeypatch.context() as patch:
            for method in ("cpu", "numpy", "item", "tolist", "__bool__"):
                patch.setattr(torch.Tensor, method, no_host)
            patch.setattr(torch, "as_tensor", no_host)
            value, _, _ = restraint.window_terms(state)
            energy, forces, strain = restraint.evaluate(0, state)
        assert float(value[row]) == pytest.approx(r)
        assert float(energy[row]) == pytest.approx(1.5 * (r - 1.)**2)
        np.testing.assert_allclose(forces[-2:], [grad, -grad], atol=1e-13)
        np.testing.assert_allclose(strain[row], np.outer(d, grad), atol=1e-13)

    check(state, 1)
    restraint.drop([0])
    check(state.select([1]), 0)


@pytest.mark.parametrize("skew,periodic_bias", [(True, True), (False, True), (True, False)])
def test_restart_preserves_the_minimum_image_convention(tmp_path, skew, periodic_bias):
    import json
    from turbomace.pimd import checkpoint

    cell = np.array([[3., 0., 0.], [2.5 if skew else 0., 1., 0.], [0., 0., 5.]])
    atoms = Atoms("H2", scaled_positions=[[0., 0., 0.], [.45, .45, 0.]], cell=cell, pbc=True)
    bias = DistanceRestraint(0, 1, at=.7, kappa=1., pbc=periodic_bias)
    options = dict(beads=2, timestep=.1, log_interval=1, checkpoint_dir=tmp_path, bias=bias)
    pimd(atoms, HarmonicTrap(0.), steps=1, **options)
    path = checkpoint.latest(tmp_path) / "meta.json"
    meta = json.loads(path.read_text())
    old = meta["config"]["bias"].pop("minimum_image", None)
    assert (old is not None) == (skew and periodic_bias)
    path.write_text(json.dumps(meta))
    if skew and periodic_bias:
        with (tmp_path / "walker_0" / "log.csv").open("ab") as stream:
            stream.write(b"interrupted output\n")
        with pytest.raises(ValueError, match="different bias"):
            pimd(atoms, HarmonicTrap(0.), steps=2, **options)
        assert (tmp_path / "walker_0" / "log.csv").read_bytes().endswith(b"interrupted output\n")
        assert checkpoint.latest(tmp_path) == path.parent
    else:
        continued = pimd(atoms, HarmonicTrap(0.), steps=2, **options)
        direct = pimd(atoms, HarmonicTrap(0.), steps=2, **dict(options, checkpoint_dir=None))
        np.testing.assert_array_equal(continued.beads, direct.beads)


def test_centroid_restraint_samples_exp_minus_beta_b_with_beads():
    """At P = 4 the restraint keeps the classical width (a bead force divided by P would widen it four-fold)."""
    T, kappa, at, P = 300.0, 5.0, 2.0, 4
    res = pimd([pair()] * 48, HarmonicTrap(0.0), beads=P, temperature=T, timestep=0.5, steps=6000,
               thermostat=PILE(tau=20.0), seed=P, bias=DistanceRestraint(0, 1, at, kappa),
               trajectory_interval=10)
    r = centroid_distance(res)[48 * 20:]
    mean, var = exact_distance_moments(kappa, at, T)
    assert np.mean(r) == pytest.approx(mean, abs=0.004)
    assert np.var(r) == pytest.approx(var, rel=0.08)


def test_bias_appears_in_log_and_conserved_quantity():
    res = pimd(pair(2.3), HarmonicTrap(0.5), beads=4, temperature=300.0, timestep=0.25, steps=400, thermostat=None,
               bias=DistanceRestraint(0, 1, 2.0, 2.0), log_interval=1, seed=1)
    log = res.log
    np.testing.assert_allclose(log["bias_ext"], 4 * log["bias"], rtol=1e-14)
    assert log["bias"][0] == pytest.approx(0.5 * 2.0 * 0.3 ** 2, rel=1e-12)
    assert np.std(log["conserved"]) < 2e-3 * np.std(log["bias_ext"] + log["potential"] * 4)


# ------------------------------------------------------------------------------------------- PLUMED input
def test_parse_and_validate_input(tmp_path):
    text = f"""UNITS LENGTH=A ENERGY=eV TIME=fs  # comment
d1: DISTANCE ATOMS=1,2 NOPBC
DISTANCE ...
   ATOMS=3,2
   LABEL=d2
...
pt: COMBINE ARG=d1,d2 COEFFICIENTS=1,-1 PERIODIC=NO
RESTRAINT ARG=pt AT=0.1 KAPPA=2.0 LABEL=r
PRINT ARG=pt,r.bias STRIDE=5 FILE={tmp_path}/COLVAR
ENDPLUMED
anything after ENDPLUMED is ignored
"""
    acts = parse_input(text)
    assert [a[0] for a in acts] == ["UNITS", "DISTANCE", "DISTANCE", "COMBINE", "RESTRAINT", "PRINT", "ENDPLUMED"]
    assert acts[2][1] == "d2" and acts[1][1] == "d1" and "NOPBC" in acts[1][3]
    assert validate_input(text)["files"] == [f"{tmp_path}/COLVAR"]
    bad = {
        "TORSION ATOMS=1,2,3,4": "not in the tested subset",
        "d: DISTANCE ATOMS=1,2,3": "exactly two",
        "d: DISTANCE ATOMS=1,2 COMPONENTS": "COMPONENTS",
        "c: COMBINE ARG=d COEFFICIENTS=1 PERIODIC=-pi,pi": "PERIODIC=NO",
        "PRINT ARG=d FILE=COLVAR": "absolute",
        "r: RESTRAINT ARG=d AT=1 KAPPA=1 STRIDE=2": "STRIDE",
        f"m: METAD ARG=d SIGMA=0.1 HEIGHT=1 PACE=10 BIASFACTOR=10 FILE={tmp_path}/H": "METAD",
        "INCLUDE FILE=/x": "INCLUDE",
        "RESTART": "RESTART",
        "e: ENERGY": "ENERGY",
        "d: DISTANCE ...\nATOMS=1,2": "not closed",
    }
    for line, msg in bad.items():
        with pytest.raises(ValueError, match=msg):
            validate_input(line)


def _write_inputs(tmp_path, ats, kappa, extra="", stride=1):
    paths = []
    for w, at in enumerate(ats):
        d = tmp_path / f"window_{w:03d}"
        d.mkdir(exist_ok=True)
        p = d / "plumed.dat"
        p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d1: DISTANCE ATOMS=1,2 NOPBC
r: RESTRAINT ARG=d1 AT={at} KAPPA={kappa}
{extra}PRINT ARG=d1,r.bias STRIDE={stride} FILE={d}/COLVAR
""")
        paths.append(p)
    return paths


@needs_plumed
def test_zero_skin_and_runaway_host_bias(tmp_path):
    class BoundedTrap(HarmonicTrap):
        def compute_torch(self, *args, **kwargs):
            assert self.calls < 4, "neighbour rebuild loop"
            return super().compute_torch(*args, **kwargs)

    paths = _write_inputs(tmp_path, [1., 1.], 1.)
    model = BoundedTrap(1.)
    kw = dict(beads=2, steps=3, seed=1)
    ref = pimd(pair(), model, skin=0., bias=PlumedBias(paths[0]), **kw)
    assert model.calls == 4
    other = pair()
    other.numbers[0] = 2
    good, failed = pimd([pair(), other], RunawayLater(after=1), bias=PlumedBias(paths), **kw)
    assert failed.failed and failed.steps == 0 and not good.failed
    np.testing.assert_allclose(good.beads, ref.beads, atol=1e-12, rtol=0)
    assert len(read_colvar(paths[1].parent / "COLVAR")) == 1
    assert len(read_colvar(paths[0].parent / "COLVAR")) == 4


@needs_plumed
def test_plumed_matches_the_torch_restraint(tmp_path):
    """The same harmonic restraint through PLUMED and on the device gives the same trajectory."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=50, seed=2, log_interval=5)
    walkers = [pair(1.9), pair(2.2)]
    torch_run = pimd(walkers, HarmonicTrap(0.3), bias=DistanceRestraint(0, 1, [2.0, 2.1], 4.0), **kw)
    plumed_run = pimd(walkers, HarmonicTrap(0.3), bias=PlumedBias(_write_inputs(tmp_path, [2.0, 2.1], 4.0)), **kw)
    for a, b in zip(torch_run, plumed_run):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-12)
        np.testing.assert_allclose(b.log["bias"], a.log["bias"], rtol=1e-11, atol=1e-14)
    for w in range(2):
        col = read_colvar(tmp_path / f"window_{w:03d}" / "COLVAR")
        assert len(col) == 51  # startup at step 0, then one update per step
        np.testing.assert_allclose(col["time"], 0.5 * np.arange(51), atol=1e-6)
        np.testing.assert_allclose(col["r.bias"][::5], plumed_run[w].log["bias"], rtol=1e-5, atol=1e-6)


@needs_plumed
def test_plumed_forces_virial_and_units(tmp_path):
    """PLUMED's centroid forces are minus the gradient of its bias; its virial is +dB/dstrain (finite differences
    under a homogeneous strain of positions and cell, periodic walker with the minimum image)."""
    cell = np.diag([6.0, 6.5, 7.0])
    at = Atoms("H2", positions=[[0.2, 0.3, 0.1], [5.1, 0.9, 6.5]], cell=cell, pbc=True)
    p = tmp_path / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d1: DISTANCE ATOMS=1,2
r: RESTRAINT ARG=d1 AT=1.0 KAPPA=3.0
PRINT ARG=d1 FILE={tmp_path}/COLVAR
""")

    def energy_forces(positions, cellm):
        a = at.copy()
        a.positions = positions
        a.cell = cellm
        state = state_from([a], P=1)
        bias = PlumedBias([p])
        bias.describe()
        bias.setup(state, 0.5)
        try:
            E, F, W = bias.evaluate(0, state)
            bias.commit(0)
        finally:
            bias.close()
        return float(E[0]), F.numpy(), W[0].numpy()

    E, F, W = energy_forces(at.positions, cell)
    d = at.positions[1] - at.positions[0]
    d -= np.round(d / np.diag(cell)) * np.diag(cell)
    assert E == pytest.approx(0.5 * 3.0 * (np.linalg.norm(d) - 1.0) ** 2, rel=1e-6)
    h = 1e-5
    for i in range(3):
        for j in range(3):
            eps = np.zeros((3, 3))
            eps[i, j] = h
            ep = energy_forces(at.positions @ (np.eye(3) + eps), cell @ (np.eye(3) + eps))[0]
            em = energy_forces(at.positions @ (np.eye(3) - eps), cell @ (np.eye(3) - eps))[0]
            assert W[i, j] == pytest.approx((ep - em) / (2 * h), abs=1e-6)
    for a in range(2):
        for c in range(3):
            x = at.positions.copy()
            x[a, c] += h
            ep = energy_forces(x, cell)[0]
            x[a, c] -= 2 * h
            em = energy_forces(x, cell)[0]
            assert F[a, c] == pytest.approx(-(ep - em) / (2 * h), abs=1e-6)


@needs_plumed
def test_plumed_restart_after_a_failed_walker_and_reuse(tmp_path):
    """After a walker fails, a restart gives PLUMED the surviving walkers' own inputs, and one PlumedBias drives
    several calls: dropping a failed walker leaves the inputs it was given unchanged."""
    walkers = [Atoms("H2", positions=[[0, 0, 0], [0.5, 0, 0]]), Atoms("HeH", positions=[[0, 0, 0], [0.5, 0, 0]]),
               Atoms("H2", positions=[[0, 0, 0], [0, 0.5, 0]])]
    kw = dict(beads=3, seed=1, log_interval=5)
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    ref_bias = PlumedBias(_write_inputs(tmp_path / "a", [0.5, 0.6, 0.7], 1.0))
    ref = pimd(walkers, NaNLater(after=10), steps=40, bias=ref_bias, **kw)
    bias = PlumedBias(_write_inputs(tmp_path / "b", [0.5, 0.6, 0.7], 1.0))
    inputs = list(bias.inputs)
    first = pimd(walkers, NaNLater(after=10), steps=30, bias=bias, checkpoint_dir=tmp_path / "ck",
                 checkpoint_interval=10, **kw)
    assert [r.failed for r in first] == [False, True, False] and bias.inputs == inputs
    again = pimd(walkers, NaNLater(after=10 ** 9), steps=40, bias=bias, checkpoint_dir=tmp_path / "ck", **kw)
    assert [r.failed for r in again] == [False, True, False]
    np.testing.assert_array_equal(again[1].beads, ref[1].beads)
    for w in (0, 2):
        np.testing.assert_allclose(again[w].beads, ref[w].beads, rtol=0, atol=1e-10)


@needs_plumed
def test_plumed_rejects_shared_files_and_counts_inputs(tmp_path):
    paths = _write_inputs(tmp_path, [2.0], 1.0) * 2
    with pytest.raises(ValueError, match="both write"):
        pimd([pair(), pair()], HarmonicTrap(0.1), beads=2, steps=2, bias=PlumedBias(paths))
    with pytest.raises(ValueError, match="inputs for"):
        pimd([pair(), pair()], HarmonicTrap(0.1), beads=2, steps=2, bias=PlumedBias(paths[:1]))
    # inputs side by side get their own default logs
    side = []
    for k, at in enumerate((1.9, 2.1)):
        p = tmp_path / f"w{k}.dat"
        p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd1: DISTANCE ATOMS=1,2 NOPBC\n"
                     f"r: RESTRAINT ARG=d1 AT={at} KAPPA=1.0\nPRINT ARG=d1 STRIDE=1 FILE={tmp_path}/COLVAR{k}\n")
        side.append(p)
    bias = PlumedBias(side)
    assert [p.name for p in bias.logs] == ["w0.log", "w1.log"]
    assert PlumedBias([tmp_path / "plumed.dat", tmp_path / "x.log"], kernel="unused").logs == \
        [tmp_path / "plumed.log", tmp_path / "x.log.log"]
    pimd([pair(1.9), pair(2.1)], HarmonicTrap(0.1), beads=2, steps=2, bias=bias)
    assert (tmp_path / "w0.log").exists() and (tmp_path / "w1.log").exists()


@needs_plumed
def test_plumed_restart_continues_the_run_and_its_files(tmp_path):
    """Interrupted and restarted, a PLUMED-biased run follows the uninterrupted one and its COLVAR reads the same
    once the restart's bootstrap record is dropped."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=7, log_interval=5, init="free")
    walkers = [pair(1.9), pair(2.2)]
    ref_dir, run_dir = tmp_path / "ref", tmp_path / "run"
    ref_dir.mkdir()
    run_dir.mkdir()
    ref = pimd(walkers, HarmonicTrap(0.3), steps=40, bias=PlumedBias(_write_inputs(ref_dir, [2.0, 2.1], 4.0)), **kw)
    inputs = _write_inputs(run_dir, [2.0, 2.1], 4.0)
    ck = run_dir / "checkpoint"
    pimd(walkers, HarmonicTrap(0.3), steps=20, bias=PlumedBias(inputs), checkpoint_dir=ck, **kw)
    # pretend the first run went on past its checkpoint and crashed: extra records must disappear
    with open(run_dir / "window_000" / "COLVAR", "a") as f:
        f.write(" 99.0 9.9 9.9\n")
    again = pimd(walkers, HarmonicTrap(0.3), steps=40, bias=PlumedBias(inputs), checkpoint_dir=ck, **kw)
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.log, b.log)
    for w in range(2):
        a = read_colvar(ref_dir / f"window_{w:03d}" / "COLVAR")
        b = read_colvar(run_dir / f"window_{w:03d}" / "COLVAR")
        np.testing.assert_array_equal(a, b)
        assert len(read_colvar(run_dir / f"window_{w:03d}" / "COLVAR", exclude_bootstrap=False)) == len(a) + 1
    assert os.path.exists(str(run_dir / "window_000" / "COLVAR") + ".continuation.json")


@needs_plumed
def test_force_retry_completes_before_plumed(tmp_path):
    """An out-of-memory error in the middle of a PLUMED-biased run is retried as a pure force evaluation before
    PLUMED sees the step: one PLUMED update per step, and the trajectory of a run without the error."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=30, seed=8, log_interval=5, init="free")
    walkers = [pair(1.9), pair(2.2), pair(2.0)]
    ref_dir, run_dir = tmp_path / "ref", tmp_path / "run"
    ref_dir.mkdir()
    run_dir.mkdir()
    ref = pimd(walkers, HarmonicTrap(0.3), bias=PlumedBias(_write_inputs(ref_dir, [2.0, 2.1, 1.9], 4.0)), **kw)
    model = OOMOnce(HarmonicTrap(0.3), at_call=12, above=8)
    got, stats = pimd(walkers, model, bias=PlumedBias(_write_inputs(run_dir, [2.0, 2.1, 1.9], 4.0)),
                      return_stats=True, **kw)
    assert model.raised and stats.force_retries >= 1 and stats.force_batches > 1
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.log, b.log)
    for w in range(3):
        col = read_colvar(run_dir / f"window_{w:03d}" / "COLVAR")
        np.testing.assert_allclose(col["time"], 0.5 * np.arange(31), atol=1e-6)  # one update per step
        np.testing.assert_array_equal(col, read_colvar(ref_dir / f"window_{w:03d}" / "COLVAR"))


@needs_plumed
@pytest.mark.parametrize("stop", [5, 6])
def test_print_only_off_stride_checkpoints_and_fresh_start(tmp_path, stop):
    path = tmp_path / "in.dat"
    path.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                    + "".join(f"PRINT ARG=d STRIDE={s} FILE={tmp_path}/COL{s}\n" for s in (2, 3)))

    def run(n, ck=None):
        pimd(pair(), HarmonicTrap(.2), beads=2, steps=n, timestep=.5, bias=PlumedBias(path),
             checkpoint_dir=ck, checkpoint_interval=5 if ck else 0, keep=8 if ck else 1)
        return [read_colvar(tmp_path / f"COL{s}") for s in (2, 3)]

    ck = tmp_path / "ck"
    expected = run(16)
    run(stop, ck)
    run(12, ck)
    for rows, ref in zip(run(16, ck), expected):
        np.testing.assert_array_equal(rows, ref)
    # Roll back to an off-stride intermediate checkpoint and discard later metadata.
    older = next(p for p in ck.iterdir() if p.is_dir() and p.name.endswith("10"))
    (ck / "latest").write_text(older.name)
    for rows, ref in zip(run(16, ck), expected):
        np.testing.assert_array_equal(rows, ref)
    for rows, ref in zip(run(16), expected):
        np.testing.assert_array_equal(rows, ref)


def test_managed_file_aliases_are_rejected(tmp_path):
    path = tmp_path / "in.dat"
    (tmp_path / "d").mkdir()
    for target in (path, path.with_suffix(".log"), tmp_path / "d/../COL", tmp_path / "COL.continuation.json"):
        path.write_text(f"d: DISTANCE ATOMS=1,2\nPRINT ARG=d FILE={tmp_path}/COL\nPRINT ARG=d FILE={target}\n")
        with pytest.raises(ValueError, match="alias"):
            PlumedBias(path)._validate()


def test_optional_backends_missing_before_opening_inputs(monkeypatch, tmp_path):
    import sys

    dat = tmp_path / "plumed.dat"
    dat.write_text("d: DISTANCE ATOMS=1,2 NOPBC\n")
    log = dat.with_suffix(".log")
    monkeypatch.setitem(sys.modules, "turbomace._plumed_native", None)
    with pytest.raises(ImportError, match="TURBOMACE_PLUMED_ROOT"):
        PlumedBias(dat, backend="native").describe()
    auto = PlumedBias(dat, backend="auto")
    monkeypatch.setitem(sys.modules, "plumed", None)
    with pytest.raises(ImportError, match="PLUMED Python binding"):
        auto.describe()
    assert auto.backend == "python" and not log.exists()
    assert not pimd(pair(), HarmonicTrap(.01), beads=1, steps=2).failed
