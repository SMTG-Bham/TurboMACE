"""Molecular test structures for foundation-model parity: a water box and small organic molecules."""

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
