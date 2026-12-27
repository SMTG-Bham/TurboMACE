"""A finished native sampling run, replayed through ``plumed driver --noatoms`` from its COLVAR alone (#735).

The run's HILLS, KERNELS or DELTAFS and its logged bias fields must be what PLUMED's own METAD, OPES or OPES_EXPANDED
builds from the CVs the run logged: through restarts, undone chunks and walkers that share a history, and failing for a
history with a deposition lost or repeated. Needs ``PLUMED_KERNEL`` (PLUMED 2.10 with OPES;
``build_tools/install_plumed.sh`` with ``PLUMED_OPES=1``), and ``PLUMED_MPI_DRIVER`` for the walkers."""

import os

import numpy as np
import pytest
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.units import GPa, kB

from support.devices import requires_cuda
from support.helpers import sample_structures
from support.model_cases import variant_export
from support.native_replay import PLUMED_KB, assert_native_replays, plumed_action
from support.relax_helpers import LJModel, thermal_argon
from turbomace import load
from turbomace.cv import Distance
from turbomace.md import driver
from turbomace.md import (MD, NPT, NVE, NVT, OPES, Bussi, CRescale, Metadynamics, MultiThermal, MultiThermalMultiBaric,
                          OPESExpanded)

pytestmark = pytest.mark.skipif(not os.getenv("PLUMED_KERNEL"), reason="requires PLUMED_KERNEL")

STEPS, DT = 60, 1.0


def _run(bias, steps=STEPS, first=0, atoms=None, *, model=None, return_stats=False, **options):
    if atoms is None:
        atoms = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    ensemble, expansion = NVE(), getattr(bias, "expansion", None)
    if expansion is not None:
        bath = Bussi(tau=100.0)
        ensemble = NPT(bath, CRescale(pressure=expansion.pressure)) if expansion.baric else NVT(bath)
    return MD(model or LJModel(), ensemble=ensemble, timestep=DT, log_interval=1, noise="hash", **options).run(
        atoms, steps=steps, temperature=40.0, bias=bias, first_step=first, return_stats=return_stats)


def _metad(tmp_path, colvar="COLVAR"):
    return Metadynamics(Distance(0, 1), 0.05, 0.004, 300.0, 5.0, 3, capacity=64, hills=tmp_path / "HILLS",
                        colvar=tmp_path / colvar)


def _opes(tmp_path, explore, compression, adaptive, colvar="COLVAR"):
    return OPES(Distance(0, 1), 0.05, 300.0, 5.0, 0.05, 3, explore=explore, compression=compression,
                adaptive=adaptive, minimum=0.01, capacity=64, kernels=tmp_path / "KERNELS",
                colvar=tmp_path / colvar)


LADDERS = {
    "points": MultiThermal(40.0, [36.0, 40.0, 45.0]),
    "range": MultiThermal(40.0, temperature_range=(2.0, 400.0)),
    "multibaric": MultiThermalMultiBaric(40.0, 0.01, [38.0, 42.0], [-0.02, 0.01, 0.03]),
    "multibaric-range": MultiThermalMultiBaric(40.0, 0.0, temperature_range=(4.0, 160.0), pressure_range=(-1.5, 1.5)),
}


def _expanded(tmp_path, ladder, observations, colvar="COLVAR"):
    return OPESExpanded(LADDERS[ladder], 3, observations, colvar=tmp_path / colvar, deltafs=tmp_path / "DELTAFS")


HISTORY = {"metad": "HILLS", "opes": "KERNELS", "expanded": "DELTAFS"}


def _make(kind, tmp_path, colvar="COLVAR"):
    return (_metad(tmp_path, colvar) if kind == "metad" else _opes(tmp_path, False, 1.0, 6, colvar) if kind == "opes"
            else _expanded(tmp_path, "multibaric", 6, colvar))


def _skip_without_opes(exc):
    if 'module "opes"' in str(exc) or "OPES_METAD" in str(exc) and "not known" in str(exc):
        pytest.skip("PLUMED built without OPES")
    raise exc


def test_grid_run_replays_against_direct_sum(tmp_path):
    from turbomace.md import GridMetadynamics

    # Adjacent nodes are 1/20 and 1/100 sigma apart. Check the accumulated
    # interpolation error in the hills and the bias, including a restart.
    errors = []
    for n, atol in [(401, 1e-7), (2001, 1e-9)]:
        files = [tmp_path / f"COLVAR.{j}" for j in range(2)]
        hills = tmp_path / "HILLS"
        def make(file):
            return GridMetadynamics(Distance(0, 1), 0.2, 0.004, 300., 5., 3, capacity=64,
                                    axes=[np.linspace(2., 6., n)], hills=hills, colvar=file)

        start, end = map(make, files)
        first = _run(start, 30)
        end.load_state_dict(start.state_dict())
        assert not _run(end, 30, 30, first.atoms).failed
        r = assert_native_replays(end, files, hills, DT, tmp_path / str(n), grid_atol=atol)
        errors.append(np.max(np.abs(r["trace_run"] - r["trace_replay"])))
    assert errors[0] > errors[1]
    # An energy tolerance must not hide a change of deposition centre.
    data = np.loadtxt(hills)
    data[-1, 1] += 1e-6
    np.savetxt(hills, data, header="! FIELDS time cv sigma_cv height biasf", comments="#")
    with pytest.raises(AssertionError, match="column 1"):
        assert_native_replays(end, files, hills, DT, tmp_path / "mutant", grid_atol=0.01)


def test_native_replay_preserves_finished_run(tmp_path):
    bias = _metad(tmp_path)
    assert not _run(bias, steps=9).failed
    log, hills = tmp_path / "COLVAR", tmp_path / "HILLS"
    before = log.read_bytes(), hills.read_bytes()
    for _ in range(2):
        assert_native_replays(bias, log, hills, DT, tmp_path)
        assert before == (log.read_bytes(), hills.read_bytes())


def test_native_metad_run_replays(tmp_path):
    bias = _metad(tmp_path)
    out = _run(bias)
    assert not out.failed
    r = assert_native_replays(bias, tmp_path / "COLVAR", tmp_path / "HILLS", DT, tmp_path / "replay")
    assert len(r["run"]) == STEPS // 3 and np.ptp(r["trace_run"][:, 0]) > 0  # every pace, and the bias moved


@pytest.mark.parametrize("explore", [False, True], ids=["opes", "explore"])
@pytest.mark.parametrize("compression,adaptive", [(0.0, 0), (1.0, 6)], ids=["plain", "compressed-adaptive"])
def test_native_opes_run_replays(tmp_path, explore, compression, adaptive):
    bias = _opes(tmp_path, explore, compression, adaptive)
    assert not _run(bias).failed
    try:
        r = assert_native_replays(bias, tmp_path / "COLVAR", tmp_path / "KERNELS", DT, tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)
    assert len(r["run"]) == len(range(max(3, adaptive), STEPS + 1, 3))  # adaptive widths: none before the stride


@pytest.mark.parametrize("observations", [1, 12])
@pytest.mark.parametrize("ladder, points", zip(LADDERS, [3, 11, 6, 18]))
def test_native_expanded_run_replays(tmp_path, ladder, points, observations):
    """Multithermal and multibaric runs, fed to OPES_EXPANDED as the potential energy and volume they logged. For a
    range, PLUMED estimates the number of temperatures and pressures from the same observations."""
    bias = _expanded(tmp_path, ladder, observations)
    assert not _run(bias).failed
    try:
        r = assert_native_replays(bias, tmp_path / "COLVAR", tmp_path / "DELTAFS", DT, tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)
    first = 0 if observations == 1 else 3 * observations  # the end of the observations, where the bias starts
    np.testing.assert_array_equal(r["run"][:, 0], np.arange(first, STEPS + 1, 3))
    if observations > 1 or "range" not in ladder:  # one observation gives no width, and the fewest points
        assert r["run"].shape[1] == 2 + points
    bias = r["trace_run"][:, 0]
    assert not bias[:first + 1].any() and np.abs(bias[first + 1:]).min() > 0


@pytest.mark.parametrize("kind, split", [("metad", 30), ("opes", 30), ("expanded", 10), ("expanded", 18),
                                         ("expanded", 30)])
def test_restarted_run_replays_as_one(tmp_path, kind, split):
    """A run continued from its bias's state (an expanded ensemble also within its observations and at their end): the
    two COLVAR files replay as one uninterrupted run, and the HILLS, KERNELS or DELTAFS the continuation wrote hold
    every deposition."""
    first = _make(kind, tmp_path, "COLVAR.0")
    part = _run(first, split)
    again = _make(kind, tmp_path, "COLVAR.1")
    again.load_state_dict(first.state_dict())
    _run(again, STEPS - split, split, part.atoms)
    try:
        r = assert_native_replays(again, [tmp_path / "COLVAR.0", tmp_path / "COLVAR.1"], tmp_path / HISTORY[kind], DT,
                                  tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)
    assert len(r["run"]) == len(range({"metad": 3, "opes": 6, "expanded": 18}[kind], STEPS + 1, 3))


@pytest.mark.parametrize("device", ["lj", "cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
@pytest.mark.parametrize("kind", ["metad", "opes", "expanded"])
def test_run_with_undone_chunks_replays(tmp_path, monkeypatch, kind, device):
    """Eight steps between host syncs whatever the skin allows, and a thin one, so that neighbour-list rebuilds undo
    chunks: the steps taken again deposit once. With Lennard-Jones and with the engine, on CUDA through step graphs."""
    monkeypatch.setenv("TM_MD_SYNC", "8")
    monkeypatch.setattr(driver, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    bias, model, atoms = _make(kind, tmp_path), None, None
    if device != "lj":
        model, atoms = load(variant_export("residual"), device=device), sample_structures()[0]
        MaxwellBoltzmannDistribution(atoms, temperature_K=40, rng=np.random.default_rng(1))
    out, stats = _run(bias, atoms=atoms, model=model, skin=0.03, return_stats=True)
    assert not out.failed and stats.replays > 2
    try:
        assert_native_replays(bias, tmp_path / "COLVAR", tmp_path / HISTORY[kind], DT, tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)


@pytest.mark.skipif(not os.getenv("PLUMED_MPI_DRIVER"), reason="requires two MPI ranks (see test_walker_oracle.py)")
@pytest.mark.parametrize("split", [STEPS, 30], ids=["whole", "restarted"])
@pytest.mark.parametrize("kind", ["metad", "opes"])
def test_walkers_that_share_a_history_replay(tmp_path, kind, split):
    """Structures 0 and 2 share a history and 1 has its own. The shared one replays on two ranks, and fails when two
    simultaneous depositions change places."""
    history = [tmp_path / f"{HISTORY[kind]}.{g}" for g in "ab"]

    def make(part):
        options = dict(colvar=[tmp_path / f"COLVAR.{part}.{i}" for i in range(3)], walkers=[0, 1, 0], capacity=64)
        if kind == "metad":
            return Metadynamics(Distance(0, 1), 0.05, 0.004, 300.0, 5.0, 3, hills=history, **options)
        return OPES(Distance(0, 1), 0.05, 300.0, 5.0, 0.05, 3, compression=1.0, adaptive=6, minimum=0.01,
                    kernels=history, **options)

    bias = make(0)
    out = _run(bias, split, atoms=[thermal_argon((2, 2, 2), 40.0, seed, 5.26) for seed in (1, 2, 3)])
    if split < STEPS:
        state = bias.state_dict()
        bias = make(1)
        bias.load_state_dict(state)
        _run(bias, STEPS - split, split, [r.atoms for r in out])
    parts = range(1 if split == STEPS else 2)
    colvars = [[tmp_path / f"COLVAR.{part}.{i}" for part in parts] for i in range(3)]
    r = assert_native_replays(bias, [colvars[0], colvars[2]], history[0], DT, tmp_path / "shared", walkers=True)
    alone = assert_native_replays(bias, colvars[1], history[1], DT, tmp_path / "alone")
    assert len(r["run"]) == 2 * len(alone["run"]) == 2 * len(range(3 if kind == "metad" else 6, STEPS + 1, 3))
    assert len(r["trace_run"]) == 2 and np.ptp(r["trace_run"][..., 0], axis=0).max() > 0.01  # eV: the walkers are apart
    lines = history[0].read_text().splitlines()
    k = len(lines) - 6  # two rows of one step, three depositions before the end
    lines[k], lines[k + 1] = lines[k + 1], lines[k]
    history[0].write_text("\n".join(lines) + "\n")
    with pytest.raises(AssertionError, match="depositions, column"):
        assert_native_replays(bias, [colvars[0], colvars[2]], history[0], DT, tmp_path / "swapped", walkers=True)


@pytest.mark.parametrize("damage", ["lost", "repeated", "late"])
@pytest.mark.parametrize("kind", ["metad", "opes", "expanded"])
def test_damaged_history_fails_the_replay(tmp_path, kind, damage):
    """Mutation check: a deposition lost (as at a restart that dropped one), repeated (as at an undone chunk
    deposited again) or moved to another step is caught."""
    bias = _make(kind, tmp_path)
    _run(bias)
    path = tmp_path / HISTORY[kind]
    lines = path.read_text().splitlines()
    header = [line for line in lines if line.startswith("#")]
    rows = [line for line in lines if not line.startswith("#")]
    k = len(rows) // 2
    if damage == "lost":
        rows = rows[:k] + rows[k + 1:]
    elif damage == "repeated":
        rows = rows[:k + 1] + rows[k:]
    else:
        fields = rows[k].split()
        fields[0] = repr(float(fields[0]) + DT)
        rows[k] = " ".join(fields)
    path.write_text("\n".join(header + rows) + "\n")
    try:
        with pytest.raises(AssertionError):
            assert_native_replays(bias, tmp_path / "COLVAR", path, DT, tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)


def test_clock_mutations_are_refused_before_invoking_the_driver(tmp_path):
    bias = _opes(tmp_path, False, 1., 6)
    colvar = tmp_path / "COLVAR"
    for times, reason in [([], "need COLVAR rows"), ([0., 1., 1.], "increase strictly"),
                          ([0., 1.2, 2.], "integer steps"), ([0., np.nan], "non-finite"),
                          ([0., 3., 6.], "every step")]:
        np.savetxt(colvar, times, comments="#! FIELDS ", header="time")
        with pytest.raises(ValueError, match=reason):
            assert_native_replays(bias, colvar, tmp_path / "KERNELS", DT, tmp_path / "replay")


def test_run_before_first_deposition_replays_in_relative_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bias = _metad(tmp_path)
    assert not _run(bias, steps=2).failed
    r = assert_native_replays(bias, "COLVAR", "HILLS", DT, "replay")
    assert len(r["run"]) == len(r["replay"]) == 0
    assert r["trace_run"].shape == (3, 1)


def test_an_incomplete_or_misordered_colvar_set_is_refused(tmp_path):
    """The replay starts from an empty history: a continued run's COLVAR files must all be given, in order."""
    bias = _metad(tmp_path, "COLVAR.0")
    part = _run(bias, STEPS // 2)
    again = _metad(tmp_path, "COLVAR.1")
    again.load_state_dict(bias.state_dict())
    _run(again, STEPS - STEPS // 2, STEPS // 2, part.atoms)
    files = [tmp_path / "COLVAR.0", tmp_path / "COLVAR.1"]
    with pytest.raises(ValueError, match="step 0"):
        assert_native_replays(again, files[1:], tmp_path / "HILLS", DT, tmp_path / "replay")
    with pytest.raises(ValueError, match="in order"):
        assert_native_replays(again, files[::-1], tmp_path / "HILLS", DT, tmp_path / "replay")
    with pytest.raises(AssertionError, match="deposited"):  # the first part alone: fewer depositions than the HILLS
        assert_native_replays(again, files[:1], tmp_path / "HILLS", DT, tmp_path / "replay")


def test_plumed_actions_of_native_biases(tmp_path):
    """The written actions carry the biases' parameters (explore's input width, not its widened kernels)."""
    line, fields = plumed_action(_metad(tmp_path))
    assert line == "metad: METAD ARG=cv SIGMA=0.05 HEIGHT=0.004 PACE=3 BIASFACTOR=5.0"
    assert fields == {"metad.bias": "metad.bias"}
    line, fields = plumed_action(_opes(tmp_path, True, 1.0, 0))
    assert line.startswith("opes: OPES_METAD_EXPLORE ARG=cv PACE=3 BIASFACTOR=5.0 BARRIER=0.05 SIGMA=0.05 ")
    assert "COMPRESSION_THRESHOLD=1.0 SIGMA_MIN=0.01" in line and list(fields)[-1] == "opes.nker"
    assert "ADAPTIVE_SIGMA_STRIDE=6" in plumed_action(_opes(tmp_path, False, 0.0, 6))[0]
    ecv, line = plumed_action(_expanded(tmp_path, "points", 6))[0].split("\n")
    assert line == "opes: OPES_EXPANDED ARG=ecv.* PACE=3 OBSERVATION_STEPS=6 PRINT_STRIDE=1"
    name, temperatures = ecv.split(" TEMP_SET_ALL=")
    assert name == "ecv: ECV_MULTITHERMAL ARG=U"
    np.testing.assert_allclose([PLUMED_KB * float(t) for t in temperatures.split(",")], kB * np.array([36., 40., 45.]))
    ecv, _ = plumed_action(_expanded(tmp_path, "multibaric-range", 6))[0].split("\n")
    assert ecv.startswith("ecv: ECV_MULTITHERMAL_MULTIBARIC ARG=U,Vol TEMP_MIN=") and " TEMP_MAX=" in ecv
    assert f" PRESSURE=0.0 PRESSURE_MIN={-1.5 * GPa!r} PRESSURE_MAX={1.5 * GPa!r}" in ecv  # eV/A^3
