"""Hydrogen mass repartitioning and bonds to hydrogen (#42): ``turbomace.md.repartition_masses`` and
``turbomace.constraints.hydrogen_bonds``.

Checks: the X-H pairs of water, methane and a periodic cell (bonds across the boundary by minimum image); H2 and
isolated hydrogens are left alone; masses move from the heavy atom to its hydrogens with the total unchanged and
existing masses (deuterium) respected; a heavy atom left lighter than its hydrogens raises; and an NVE run with
repartitioned masses and rigid X-H bonds at 2 fs keeps the bonds and uses the new masses.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule

from turbomace.constraints import FixBondLengths, hydrogen_bonds
from turbomace.md import MD, NVE, repartition_masses

torch.set_default_dtype(torch.float64)


def water_box(n=2, spacing=3.1, seed=0):
    """``n^3`` randomly rotated water molecules on a cubic lattice (about 1 g/cm^3)."""
    rng = np.random.default_rng(seed)
    out = Atoms(cell=np.eye(3) * n * spacing, pbc=True)
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                w = molecule("H2O")
                w.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COP")
                w.translate(np.array([ix, iy, iz]) * spacing + spacing / 2 - w.get_center_of_mass())
                out += w
    return out


def test_hydrogen_bonds_of_molecules():
    w = molecule("H2O")  # O first, then the two H
    assert hydrogen_bonds(w) == [(0, 1), (0, 2)]
    ch4 = molecule("CH4")
    assert hydrogen_bonds(ch4) == [(0, k) for k in range(1, 5)]
    assert hydrogen_bonds(molecule("H2")) == []  # no heavy atom
    assert hydrogen_bonds(molecule("N2")) == []
    with pytest.raises(ValueError):
        hydrogen_bonds(w, scale=0.0)


def test_hydrogen_bonds_across_the_periodic_boundary():
    w = molecule("H2O")
    w.center()
    w.positions -= w.positions[0]  # O at the origin: one H sits across the boundary
    w.cell, w.pbc = np.eye(3) * 6.0, True
    w.wrap()
    assert hydrogen_bonds(w) == [(0, 1), (0, 2)]
    box = water_box(2)
    pairs = hydrogen_bonds(box)
    assert len(pairs) == 16 and all(box.numbers[x] == 8 and box.numbers[h] == 1 for x, h in pairs)
    assert sorted(h for _, h in pairs) == [k for k in range(len(box)) if box.numbers[k] == 1]


def test_repartition_masses_moves_mass_to_the_hydrogens():
    box = water_box(2)
    m0 = box.get_masses()
    out = repartition_masses(box, hydrogen_mass=3.024)
    m = out.get_masses()
    assert np.allclose(box.get_masses(), m0)  # the input is not modified
    assert abs(m.sum() - m0.sum()) < 1e-10
    assert np.allclose(m[box.numbers == 1], 3.024)
    assert np.allclose(m[box.numbers == 8], m0[box.numbers == 8] - 2 * (3.024 - m0[box.numbers == 1][0]))
    # deuterium already set: only the difference moves
    d = molecule("H2O")
    d.set_masses([15.999, 2.014, 2.014])
    md = repartition_masses(d).get_masses()
    assert np.allclose(md, [15.999 - 2 * (3.024 - 2.014), 3.024, 3.024])
    # H2 and an isolated H keep their masses
    h2 = molecule("H2") + Atoms("H", positions=[[5.0, 5.0, 5.0]])
    assert np.allclose(repartition_masses(h2).get_masses(), h2.get_masses())


def test_repartition_masses_rejects_too_light_heavy_atoms():
    with pytest.raises(ValueError, match="lighter than hydrogen_mass"):
        repartition_masses(molecule("CH4"), hydrogen_mass=4.0)  # C: 12.011 - 4 * 2.996 < 4
    with pytest.raises(ValueError):
        repartition_masses(molecule("H2O"), hydrogen_mass=-1.0)


def test_md_with_repartitioned_masses_and_rigid_hydrogen_bonds():
    """2 fs NVE with a synthetic MACE model: the X-H lengths stay at their starting values, the run uses the
    repartitioned masses (the logged kinetic energy matches 1/2 sum m v^2 with them)."""
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)))
    box = repartition_masses(water_box(2))
    pairs = hydrogen_bonds(box)
    d0 = np.array([box.get_distance(x, h, mic=True) for x, h in pairs])
    r = MD(tm, ensemble=NVE(), timestep=2.0, log_interval=10, seed=1,
           constraints=[FixBondLengths(pairs)]).run(box, temperature=300.0, steps=40)
    assert not r.failed and r.steps == 40
    d = np.array([r.atoms.get_distance(x, h, mic=True) for x, h in pairs])
    assert np.abs(d - d0).max() < 1e-8
    m = r.atoms.get_masses()
    assert np.allclose(m, box.get_masses())
    v = r.atoms.get_velocities()
    assert abs(0.5 * (m[:, None] * v * v).sum() - r.log["kinetic"][-1]) < 1e-8 * max(1.0, r.log["kinetic"][-1])
