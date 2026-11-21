"""Molecular test structures: a water box and small organic molecules for foundation-model parity, and a water
lattice for the domain-decomposition MD tests."""

import numpy as np


def water_box(seed=0):
    from ase import Atoms

    rng = np.random.default_rng(seed)
    L = (64 * 18.015 / 0.6022) ** (1 / 3)
    oh, ang = 0.9572, np.deg2rad(104.52)
    mol = np.array([[0, 0, 0], [oh, 0, 0], [oh * np.cos(ang), oh * np.sin(ang), 0]])
    pos = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pos += list((mol - mol.mean(0)) @ q.T + (np.array([i, j, k]) + 0.5) * L / 4)
    a = Atoms("OH2" * 64, positions=pos, cell=np.eye(3) * L, pbc=True)
    a.rattle(0.03, seed=seed)
    return a


def water_lattice(n=5, spacing=3.1, seed=0):
    """``n``^3 randomly oriented water molecules, centred on a simple cubic grid of ``spacing`` (A), periodic."""
    from ase import Atoms
    from ase.build import molecule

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


def organic_molecules(pbc=True, seed=1):
    """Peptide-like and other small molecules (H C N O S F P Cl) on a grid; periodic or a cluster."""
    from ase import Atoms
    from ase.build import molecule

    names = ["CH3CONH2", "CH3SH", "CH3SCH3", "CH3OH", "H2O", "HCOOH", "CH3Cl", "PH3", "CH3CH2OH", "CF4",
             "H2CO", "NH3"]
    rng = np.random.default_rng(seed)
    a = Atoms()
    for n, name in enumerate(names):
        m = molecule(name)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        m.positions = (m.positions - m.positions.mean(0)) @ q.T + 5.0 * np.array([n % 3, (n // 3) % 2, n // 6]) + 2.5
        a += m
    a.cell = np.diag([15.0, 10.0, 10.0])
    a.pbc = pbc
    if not pbc:
        a.center(vacuum=6.0)
    a.rattle(0.02, seed=seed)
    return a
