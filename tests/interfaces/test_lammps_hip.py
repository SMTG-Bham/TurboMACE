"""Standalone MPI controls and hardware-gated HIP LAMMPS parity tests."""
import os
from pathlib import Path

import numpy as np
import pytest

from support.hip_drivers import CHECKPOINT
from support.lammps_helpers import BAR, lammps_structure, lammps_variant, run_lammps


@pytest.mark.parametrize("ranks", [1, 2])
def test_explicit_hip_cannot_fall_back(tmp_path, ranks, monkeypatch):
    """With no visible GPU all ranks must refuse HIP, including with an older CPU library."""
    plugin, run, _ = lammps_variant("cpu")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    code, output = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
region box block 0 10 0 10 0 10
create_box 1 box
plugin load {plugin}
pair_style turbomace {CHECKPOINT} device hip
pair_coeff * * H
run 0
""", run, check=False)
    assert code != 0 and ("device hip needs libturbomace_lammps_hip" in output
                         or "no HIP device (device hip)" in output), output[-1500:]


def check_motion(tmp_path, ranks, precision, plugin, run, extra):
    """Check global and per-atom outputs across neighbour rebuilds."""
    from ase.io import write
    from turbomace import load

    atoms = lammps_structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    output = run_lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {plugin}
pair_style turbomace {CHECKPOINT} precision {precision} chunk 7 {extra}
pair_coeff * * H C O
compute vir all pressure NULL virial
compute per all pe/atom
neighbor 0.3 bin
neigh_modify delay 0 every 3 check no
velocity all create 400.0 71 mom yes rot no
fix integrate all nve
timestep 0.00025
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.16g
thermo 9
dump d all custom 9 frame.* id type x y z fx fy fz c_per
dump_modify d sort id format float %.16g
run 9
""", run)
    builds = [line for line in output.splitlines() if "Neighbor list builds" in line]
    assert builds and int(builds[-1].split("=")[1].split()[0]) >= 2
    ref = load(CHECKPOINT, device="cpu", precision=precision)
    for step in (0, 9):
        rows = np.loadtxt(tmp_path / f"frame.{step}", skiprows=9)
        np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(atoms) + 1))
        np.testing.assert_array_equal(rows[:, 1], [1 if z == 1 else 2 if z == 6 else 3 for z in atoms.numbers])
        atoms.positions = rows[:, 2:5]
        values = ref.compute(atoms, node_energy=True)
        # Read exactly this frame from the single thermo block.
        fields = next(line.split() for line in output.splitlines()
                      if len(line.split()) == 8 and line.split()[0] == str(step))
        thermo = np.array(fields, dtype=float)
        energy = np.asarray(values["energy"]).sum()
        stress = np.asarray(values["stress"]).reshape(3, 3)
        pressure = -stress[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)] * BAR
        te, tf, tp, rp = (1e-10, 1e-9, 1e-6, 1e-11) if precision == "fp64" else (1e-6, 1e-5, 2., 2e-6)
        assert abs(thermo[1] - energy) / len(atoms) < te * max(1., abs(energy) / len(atoms))
        np.testing.assert_allclose(rows[:, 8], values["node_energy"], atol=te, rtol=te)
        np.testing.assert_allclose(rows[:, 5:8], values["forces"], atol=tf, rtol=tf)
        assert np.abs(thermo[2:] - pressure).max() < max(tp, rp * np.abs(pressure).max())
    return output


@pytest.mark.parametrize("ranks", [1, 2])
def test_motion_reference(tmp_path, ranks):
    check_motion(tmp_path, ranks, "fp64", *lammps_variant("cpu"))


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_hip_lammps(tmp_path, precision, ranks):
    plugin = os.environ.get("TM_LAMMPS_HIP_PLUGIN", "")
    run = os.environ.get("TM_LAMMPS_HIP_RUN", "")
    if not run or not Path(plugin).is_file():
        pytest.skip("set TM_LAMMPS_HIP_PLUGIN and TM_LAMMPS_HIP_RUN")
    output = check_motion(tmp_path, ranks, precision, plugin, run, "device hip")
    assert "HIP device" in output and "host-staged MPI exchange" in output
