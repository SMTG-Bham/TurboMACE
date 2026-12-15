"""PLUMED owns the grammar and the state of trusted inputs."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, state_from
from turbomace.pimd import PlumedBias, pimd, read_colvar
from turbomace.pimd.plumed import plumed_kernel

pytest.importorskip("plumed")
pytestmark = pytest.mark.skipif(not plumed_kernel(), reason="set PLUMED_KERNEL")


def molecule():
    return Atoms("H4", positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1.4, 1, 1]])


def input_file(root, actions):
    root.mkdir(exist_ok=True)
    dat = root / "input.dat"
    dat.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n" + actions + "\n")
    return dat


@pytest.fixture(params=["python", "native"])
def backend(request):
    if request.param == "native":
        pytest.importorskip("turbomace._plumed_native")
    return request.param


def test_passthrough_include_and_continuation(tmp_path, backend):
    inc = tmp_path / "torsion.inc"
    inc.write_text("t: TORSION ATOMS=1,2,3,4 NOPBC\nu: UPPER_WALLS ARG=t AT=0 KAPPA=0.01\n")
    col = tmp_path / "values"
    dat = input_file(tmp_path, f"INCLUDE FILE={inc}\nPRINT ARG=t,u.bias FILE={col}")
    with pytest.raises(ValueError, match="INCLUDE"):
        PlumedBias(dat).describe()

    def run(n, start=None):
        b = PlumedBias(dat, kernel=Path(plumed_kernel()), mode="passthrough", backend=backend, restart_step=start)
        result = pimd(molecule(), HarmonicTrap(.1), beads=2, steps=n, bias=b, timestep=.25,
                      checkpoint_dir=tmp_path / "ck", log_interval=1)
        assert b.last_update == n and b.versions["api"] >= 4
        return result

    first = run(3)
    assert first.log["bias"][0] > 0.
    before = col.read_bytes()
    with pytest.raises(ValueError, match="restart_step=3"):
        run(6)
    assert col.read_bytes() == before
    run(6, 3)
    np.testing.assert_array_equal(read_colvar(col)["time"], .25 * np.arange(7))
    assert not Path(str(col) + ".continuation.json").exists()
    dat.write_text(dat.read_text() + "# edited\n")
    with pytest.raises(ValueError, match="bias"):
        run(7, 6)


def test_passthrough_grid_and_stop_flag(tmp_path, backend):
    hills = tmp_path / "HILLS"
    dat = input_file(tmp_path, f"""m: METAD ARG=d SIGMA=0.05 HEIGHT=0.005 PACE=2 BIASFACTOR=8 FILE={hills} GRID_MIN=0 GRID_MAX=2 GRID_BIN=200""")
    b = PlumedBias(dat, mode="passthrough", backend=backend)
    result = pimd(molecule(), HarmonicTrap(.1), beads=2, steps=5, bias=b, log_interval=1)
    assert len(read_colvar(hills)) == 2 and result.log["bias"][-1] > 0
    dat = input_file(tmp_path, f"COMMITTOR ARG=d BASIN_LL1=0 BASIN_UL1=2 FILE={tmp_path}/stop")
    b = PlumedBias(dat, mode="passthrough", backend=backend)
    result = pimd(molecule(), HarmonicTrap(.1), beads=2, steps=10, bias=b)
    assert result.steps == b.last_update < 10 and b.stop_requested


def test_partial_setup_cleanup_and_duplicate_output(tmp_path, backend):
    a, b = [input_file(tmp_path / str(i), f"PRINT ARG=d FILE={tmp_path}/same") for i in range(2)]
    bias = PlumedBias([a, b], mode="passthrough", backend=backend)
    with pytest.raises(ValueError, match="alias"):
        bias.describe()
    b.write_text("MISSING_ACTION\n")
    with pytest.raises(RuntimeError, match="walker 1"):
        bias.setup(state_from([molecule()] * 2, 1), .1)
    assert bias._batch is None


@pytest.mark.parametrize("threads", [1, 2])
def test_compiled_batch_matches_reference(tmp_path, threads, monkeypatch):
    import sys
    import torch

    pytest.importorskip("turbomace._plumed_native")
    atoms = [molecule(), molecule()[:2], molecule()[:3]]
    atoms[0].set_cell([[6., 0, 0], [.2, 6., 0], [.5, .3, 6.]])
    atoms[0].pbc = True
    state = state_from(atoms, 3)
    files = [input_file(tmp_path / str(i), "r: RESTRAINT ARG=d AT=.8 KAPPA=2") for i in range(3)]
    ref, native = PlumedBias(files), PlumedBias(files, logs=[p.with_suffix(".native") for p in files],
                                               backend="native", threads=threads)
    ref.setup(state, .2)
    monkeypatch.setitem(sys.modules, "plumed", None)
    try:
        native.describe()
        native.setup(state, .2)
        for step in range(3):
            if step == 1:
                ref.drop([1])
                native.drop([1])
                state = state.select([0, 2])
            state.q[:, 1, 0] += .01
            for x, y in zip(ref.evaluate(step, state), native.evaluate(step, state)):
                torch.testing.assert_close(x, y, rtol=1e-13, atol=1e-13)
            ref.commit(step)
            native.commit(step)
    finally:
        native.close()
        ref.close()
    with pytest.raises(RuntimeError, match="kernel"):
        PlumedBias(files, kernel=tmp_path / "missing.so", backend="native").describe()


def test_file_based_walker_outputs(tmp_path, backend):
    paths = []
    for i in range(2):
        paths.append(input_file(tmp_path / str(i), (
            f"m: METAD ARG=d SIGMA=.1 HEIGHT=.01 PACE=2 BIASFACTOR=8 FILE=HILLS "
            f"WALKERS_N=2 WALKERS_ID={i} WALKERS_DIR={tmp_path} WALKERS_RSTRIDE=1")))
    bias = PlumedBias(paths, backend=backend, mode="passthrough")
    pimd([molecule(), molecule()], HarmonicTrap(.1), beads=2, steps=6, bias=bias)
    for i in range(2):
        np.testing.assert_array_equal(read_colvar(tmp_path / f"HILLS.{i}")["time"], [1., 2., 3.])


def test_walker_mpi_requires_a_group(tmp_path):
    path = input_file(tmp_path, "METAD ARG=d SIGMA=.1 HEIGHT=.01 PACE=2 BIASFACTOR=8 WALKERS_MPI")
    with pytest.raises(ValueError, match="PlumedReplicas"):
        PlumedBias(path, mode="passthrough").describe()


def test_invalid_model_never_reaches_energy(tmp_path, backend, monkeypatch):
    from support.pimd_helpers import NaNLater

    other = molecule()
    other.numbers[1] = 2
    paths = [input_file(tmp_path / str(i), "u: ENERGY\nr: RESTRAINT ARG=u AT=0 KAPPA=.001\n"
                                            f"PRINT ARG=u,r.bias FILE={tmp_path}/c{i}") for i in range(2)]
    bias = PlumedBias(paths, backend=backend, mode="passthrough")
    complete = bias._complete

    def check(model, *args):
        assert np.isfinite(model[0].cpu().numpy()).all()
        return complete(model, *args)

    monkeypatch.setattr(bias, "_complete", check)
    good, bad = pimd([molecule(), other], NaNLater(3), beads=1, timestep=.1, steps=7, bias=bias)
    assert bad.failed and bad.steps == 2 and not good.failed
    assert [len(read_colvar(tmp_path / f"c{i}")) for i in range(2)] == [8, 3]
    with pytest.raises(ValueError, match="at the start"):
        pimd([molecule(), other], NaNLater(0), beads=1, steps=1, bias=bias)
    assert [len(read_colvar(tmp_path / f"c{i}")) for i in range(2)] == [8, 3]


def test_unchanged_torsion_file_matches_standalone_kernel(tmp_path, backend):
    """Use PLUMED's default MD units and single calc command for the independent reference."""
    from plumed import Plumed
    from turbomace.md import MD, NVE
    from turbomace.pimd.plumed import PLUMED_EV_KJMOL

    atoms = molecule()
    atoms.set_cell([[6., 0, 0], [.2, 6., 0], [.5, .3, 6.]])
    atoms.pbc = True
    inc = tmp_path / "torsion.inc"
    inc.write_text("t: TORSION ATOMS=1,2,3,4 NOPBC\nu: UPPER_WALLS ARG=t AT=0 KAPPA=.01\n")
    path = input_file(tmp_path, f"INCLUDE FILE={inc}\nPRINT ARG=t,u.bias FILE={tmp_path}/col FMT=%20.15f")
    original = path.read_bytes()
    pos, cell = .1 * atoms.positions, .1 * atoms.cell.array
    masses, force, strain, energy = atoms.get_masses(), np.zeros_like(pos), np.zeros_like(cell), np.empty(1)
    kernel = Plumed(kernel=plumed_kernel())
    try:
        kernel.cmd("setNatoms", len(atoms))
        kernel.cmd("setTimestep", .0005)
        kernel.cmd("setLogFile", str(tmp_path / "standalone.log"))
        kernel.cmd("setPlumedDat", str(path))
        kernel.cmd("init")
        kernel.cmd("setStep", 0)
        kernel.cmd("setPositions", pos)
        kernel.cmd("setMasses", masses)
        kernel.cmd("setBox", cell)
        kernel.cmd("setForces", force)
        kernel.cmd("setVirial", strain)
        kernel.cmd("calc")
        kernel.cmd("getBias", energy)
    finally:
        kernel.finalize()
    ref = read_colvar(tmp_path / "col")
    e, f, v = energy[0] / PLUMED_EV_KJMOL, force * (.1 / PLUMED_EV_KJMOL), strain / PLUMED_EV_KJMOL
    assert e > 0
    bias = PlumedBias(path, mode="passthrough", backend=backend)
    result = MD(HarmonicTrap(0.), ensemble=NVE(), log_stress=True).run(atoms, steps=0, bias=bias)
    assert result.bias == pytest.approx(e)
    np.testing.assert_allclose(result.atoms.get_forces(), f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.atoms.get_stress(voigt=False) * atoms.get_volume(), v, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(read_colvar(tmp_path / "col"), ref)
    state = state_from([atoms], 4)
    try:
        bias.setup(state, .5)
        for actual, expected in zip(bias.evaluate(0, state), ([e], f, [v])):
            np.testing.assert_allclose(actual.cpu(), expected, rtol=0, atol=1e-13)
        bias.commit(0)
    finally:
        bias.close()
    np.testing.assert_array_equal(read_colvar(tmp_path / "col"), ref)
    assert path.read_bytes() == original
