import os, sys, time, json, statistics
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
TMACE = "<project>/omat.tmace"
D = os.path.dirname(os.path.abspath(__file__))


def sto(rep, seed=1):
    from ase.spacegroup import crystal
    at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat(rep)
    at.rattle(0.02, seed=seed)
    return at


def si64():
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat(2)
    at.rattle(0.02, seed=1)
    return at


def cluster(rep):  # a block of SrTiO3 in vacuum: no periodic axis
    at = sto(rep)
    at.pbc = False
    at.center(vacuum=6.0)
    return at


def slab(rep):  # periodic in x and y only
    at = sto(rep)
    at.pbc = (True, True, False)
    at.center(vacuum=6.0, axis=2)
    return at


def c60():  # a molecule in a box, no periodic axis
    from ase.build import molecule
    at = molecule("C60")
    at.rattle(0.02, seed=1)
    at.center(vacuum=6.0)
    return at


CASES = {
    "40": lambda: sto((2, 2, 2)), "64": si64, "90": lambda: sto((2, 3, 3)), "135": lambda: sto((3, 3, 3)),
    "320": lambda: sto((4, 4, 4)), "1080": lambda: sto((6, 6, 6)),
    "clu40": lambda: cluster((2, 2, 2)), "clu90": lambda: cluster((2, 3, 3)), "clu135": lambda: cluster((3, 3, 3)),
    "slab90": lambda: slab((3, 3, 2)), "c60": c60,
    "clu320": lambda: cluster((4, 4, 4)), "clu625": lambda: cluster((5, 5, 5)), "clu1080": lambda: cluster((6, 6, 6)),
    "clu2560": lambda: cluster((8, 8, 8)), "slab320": lambda: slab((4, 4, 4)), "slab1080": lambda: slab((6, 6, 6)),
    "200": lambda: sto((2, 4, 5)),
    "b4clu40": lambda: [cluster((2, 2, 2)) for _ in range(4)], "b3c60": lambda: [c60() for _ in range(3)],
    "b8c60": lambda: [c60() for _ in range(8)], "b4x40": lambda: [sto((2, 2, 2)) for _ in range(4)],
    "clu200": lambda: cluster((2, 4, 5)), "clu240": lambda: cluster((3, 4, 4)),
    # mixed calls: a periodic cell with open structures beside it
    "mix135c60": lambda: [sto((3, 3, 3)), c60()], "mix40clu135": lambda: [sto((2, 2, 2)), cluster((3, 3, 3))],
    "mix64clu90": lambda: [si64(), cluster((2, 3, 3))], "mix135clu135": lambda: [sto((3, 3, 3)), cluster((3, 3, 3))],
}


def case(n):
    return CASES[str(n)]()
