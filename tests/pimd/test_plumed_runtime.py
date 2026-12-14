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


def test_passthrough_include_and_continuation(tmp_path):
    inc = tmp_path / "torsion.inc"
    inc.write_text("t: TORSION ATOMS=1,2,3,4 NOPBC\nu: UPPER_WALLS ARG=t AT=0 KAPPA=0.01\n")
    col = tmp_path / "values"
    dat = input_file(tmp_path, f"INCLUDE FILE={inc}\nPRINT ARG=t,u.bias FILE={col}")
    with pytest.raises(ValueError, match="INCLUDE"):
        PlumedBias(dat).describe()

    def run(n, start=None):
        b = PlumedBias(dat, kernel=Path(plumed_kernel()), mode="passthrough", restart_step=start)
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


def test_passthrough_grid_and_stop_flag(tmp_path):
    hills = tmp_path / "HILLS"
    dat = input_file(tmp_path, f"""m: METAD ARG=d SIGMA=0.05 HEIGHT=0.005 PACE=2 BIASFACTOR=8 FILE={hills} GRID_MIN=0 GRID_MAX=2 GRID_BIN=200""")
    b = PlumedBias(dat, mode="passthrough")
    result = pimd(molecule(), HarmonicTrap(.1), beads=2, steps=5, bias=b, log_interval=1)
    assert len(read_colvar(hills)) == 2 and result.log["bias"][-1] > 0
    dat = input_file(tmp_path, f"COMMITTOR ARG=d BASIN_LL1=0 BASIN_UL1=2 FILE={tmp_path}/stop")
    b = PlumedBias(dat, mode="passthrough")
    result = pimd(molecule(), HarmonicTrap(.1), beads=2, steps=10, bias=b)
    assert result.steps == b.last_update < 10 and b.stop_requested


def test_partial_setup_cleanup_and_duplicate_output(tmp_path):
    a, b = [input_file(tmp_path / str(i), f"PRINT ARG=d FILE={tmp_path}/same") for i in range(2)]
    bias = PlumedBias([a, b], mode="passthrough")
    with pytest.raises(ValueError, match="alias"):
        bias.describe()
    b.write_text("MISSING_ACTION\n")
    with pytest.raises(RuntimeError, match="walker 1"):
        bias.setup(state_from([molecule()] * 2, 1), .1)
    assert bias._batch is None
