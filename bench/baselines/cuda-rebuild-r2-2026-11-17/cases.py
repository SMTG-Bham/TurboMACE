"""#118 round 2: the structures of the measurements (shared by win.py, skinrun.py, search6.py, cpuskin.py).
make(case) -> list of ase.Atoms. Cases: siN (diamond Si, N = 8, 64, 216, 512, 1000, 4096), stoN (SrTiO3, N = 5, 40, 135, 320,
1080, 2560, 5000), hotN (Si with every atom displaced by about 0.5 A), cells64 / cells256 (bench relax_set cells),
waterN (N molecules on a grid, density 1 g/cm3, random orientations: 64 or 216), siclN (a Si cluster cut from bulk, no
periodicity: about N atoms), c60 (one C60 molecule), c60x8 (eight C60 molecules, no periodicity)."""
import numpy as np


def _sto(n):
    from ase.spacegroup import crystal
    rep = {5: 1, 40: 2, 135: 3, 320: 4, 1080: 6, 2560: 8, 5000: 10}[n]
    at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat((rep,) * 3)
    at.rattle(0.02, seed=1)
    return at


def _si(n, rattle=0.02, seed=1):
    from ase.build import bulk
    rep = {8: 1, 64: 2, 216: 3, 512: 4, 1000: 5, 4096: 8}[n]
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat(rep)
    at.rattle(rattle, seed=seed)
    return at


def _water(n, seed=5):
    from ase import Atoms
    from ase.build import molecule
    side = round(n ** (1 / 3))
    assert side ** 3 == n
    L = (n * 18.015 / 0.60221) ** (1 / 3)  # 1 g/cm3
    a = L / side
    rng = np.random.default_rng(seed)
    m = molecule("H2O")
    m.positions -= m.get_center_of_mass()
    pos, nums = [], []
    for i in range(side):
        for j in range(side):
            for k in range(side):
                q, r = np.linalg.qr(rng.normal(size=(3, 3)))
                q = q * np.sign(np.diag(r))
                pos.append(m.positions @ q.T + (np.array([i, j, k]) + 0.5) * a)
                nums += list(m.numbers)
    return Atoms(nums, positions=np.concatenate(pos), cell=[L] * 3, pbc=True)


def _sicl(n):
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat(6)
    c = at.get_center_of_mass()
    d = np.linalg.norm(at.positions - c, axis=1)
    keep = np.argsort(d, kind="stable")[:n]
    cl = at[sorted(keep)]
    cl.pbc = False
    cl.cell = np.zeros((3, 3))
    cl.positions -= cl.get_center_of_mass()
    cl.rattle(0.02, seed=1)
    return cl


def _c60(k=1):
    from ase.build import molecule
    m = molecule("C60")
    if k == 1:
        m.rattle(0.01, seed=1)
        return m
    out = m.copy()
    for i in range(1, k):
        o = m.copy()
        o.positions += np.array([(i % 2), (i // 2) % 2, i // 4]) * 12.0
        out += o
    out.rattle(0.01, seed=1)
    return out


def make(case):
    if case.startswith("cells"):
        from bench.plan.drv import relax_set
        return relax_set(int(case[5:]), max_atoms=40, seed=1)
    if case.startswith("sto"):
        return [_sto(int(case[3:]))]
    if case.startswith("hot"):
        return [_si(int(case[3:]), rattle=0.3, seed=7)]
    if case.startswith("sicl"):
        return [_sicl(int(case[4:]))]
    if case.startswith("si"):
        return [_si(int(case[2:]))]
    if case.startswith("water"):
        return [_water(int(case[5:]))]
    if case == "c60":
        return [_c60()]
    if case == "c60x8":
        return [_c60(8)]
    raise ValueError(case)
