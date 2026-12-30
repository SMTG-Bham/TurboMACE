"""Small bond solves and safe fallback for the optional captured MD path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace.constraints import BatchConstraints, FixAtoms, FixBondLengths, bind_all
from turbomace.constraints.bonds import _small_solve
from turbomace.md import Berendsen, Bussi, Langevin, NVE, NVT
from turbomace.md.driver import _small_bond_groups


@pytest.fixture(autouse=True)
def tensor_operations(monkeypatch):
    monkeypatch.setenv("TM_BONDS_FUSED", "0")


@pytest.mark.parametrize("size", [2, 3])
def test_nonsymmetric_direct_solve(size):
    # The matrices in SHAKE contain the new and old bonds, in that order.
    rng = torch.Generator().manual_seed(1085)
    m = torch.randn(32, size, size, dtype=torch.float64, generator=rng)
    m += 4. * torch.eye(size, dtype=m.dtype)
    m[0] *= 1.e-30
    m[1] *= 1.e30
    rhs = torch.randn(32, size, dtype=m.dtype, generator=rng)
    result, failed = _small_solve(m, rhs)
    assert not failed.any()
    torch.testing.assert_close(result, torch.linalg.solve(m, rhs.unsqueeze(-1)), rtol=1.e-12, atol=1.e-45)

    m[2, 0] = m[2, 1]
    m[3, 0, 0] = torch.nan
    m[4, 0] = m[4, 1] * (1 + 1.e-15)
    _, failed = _small_solve(m, rhs)
    assert failed.nonzero().flatten().tolist() == [2, 3, 4]


def packed_batch(atoms, *constraints):
    bound = bind_all([list(constraints)], [atoms], "md")
    mass = torch.tensor(atoms.get_masses(), dtype=torch.float64)
    constraints = BatchConstraints.build(bound, [0], 1, torch.device("cpu"), mass.reciprocal(), mass)
    return SimpleNamespace(constraints=constraints, system=torch.zeros(len(atoms), dtype=torch.long),
                           cell=torch.tensor(atoms.cell.array[None]), kt_schedule=None, native_bias=None)


def test_group_selection(monkeypatch):
    monkeypatch.delenv("TM_MD_GRAPH_BONDS", raising=False)
    atoms = Atoms("H6", positions=[[i, 0, 0] for i in range(6)])
    pairs = [(i, i + 1) for i in range(5)]
    b = packed_batch(atoms, FixBondLengths(pairs[:2]))
    cfg = {"ensemble": NVE()}
    assert not _small_bond_groups("cuda", b, cfg)
    monkeypatch.setenv("TM_MD_GRAPH_BONDS", "1")
    assert _small_bond_groups("cuda", b, cfg)
    assert _small_bond_groups("cuda", b, {"ensemble": NVT(Langevin())})
    for kind in ("cpu", "hip"):
        assert not _small_bond_groups(kind, b, cfg)
    assert _small_bond_groups("cuda", b, {"ensemble": NVT(Bussi())})
    for ensemble in (NVT(Berendsen()), NVT(Bussi(track_heat=True)), NVT(Langevin(track_heat=True))):
        assert not _small_bond_groups("cuda", b, {"ensemble": ensemble})
    assert not _small_bond_groups("cuda", b, dict(cfg, plumed=object()))
    for attr in ("kt_schedule", "native_bias"):
        assert not _small_bond_groups("cuda", SimpleNamespace(**{**vars(b), attr: object()}), cfg)
    for group in (packed_batch(atoms, FixBondLengths(pairs)),
                  packed_batch(atoms, FixBondLengths(pairs[:2]), FixAtoms([0])),
                  packed_batch(atoms, FixAtoms([1])), packed_batch(atoms)):
        assert not _small_bond_groups("cuda", group, cfg)


@pytest.mark.parametrize("size", [1, 2, 3])
def test_small_shake_and_rattle(size):
    atoms = Atoms("OH2", positions=[[.1, .1, 0], [4.2, .2, .2], [.4, .9, .1]],
                  cell=[[5., .2, 0], [0, 5., .3], [.1, 0, 5.]], pbc=True)
    pairs = [(0, 1), (0, 2), (1, 2)][:size]
    b = packed_batch(atoms, FixBondLengths(pairs))
    part, = b.constraints.packed[0].small_groups()
    x = torch.as_tensor(atoms.positions)
    velocity = torch.tensor([[.1, .2, .1], [.3, -.1, .5], [.1, -.3, .4]], dtype=x.dtype)

    def solve(explicit):
        part.explicit = explicit
        trial, vel = x + .005 * velocity, velocity.clone()
        b.constraints.adjust_positions(b, x, trial)
        b.constraints.project(b, vel, trial)
        return trial, vel

    expected = solve(False)
    part.failure = torch.tensor(False)
    result = solve(True)
    assert not part.failure
    for got, want in zip(result, expected):
        torch.testing.assert_close(got, want, rtol=1.e-13, atol=1.e-13)


def test_device_failure_leaves_singular_group_untouched():
    atoms = Atoms("H3", positions=[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    b = packed_batch(atoms, FixBondLengths([(0, 1), (1, 2), (0, 2)]))
    part, = b.constraints.packed[0].small_groups()
    part.explicit = True
    part.failure = torch.tensor(False)
    pos = torch.as_tensor(atoms.positions)
    vel = torch.tensor([[1., 0., 0.], [-2., 0., 0.], [1., 0., 0.]], dtype=pos.dtype)
    trial = pos + .01 * vel
    original = trial.clone(), vel.clone()
    ctx = b.constraints._ctx(b)
    part.adjust_positions(ctx, pos, trial)
    assert part.failure and torch.equal(trial, original[0])
    part.failure.zero_()
    part.project(ctx, vel, pos)
    assert part.failure and torch.equal(vel, original[1])
    part.failure = None
    part.adjust_positions(ctx, pos, trial)
    part.project(ctx, vel, pos)
    np.testing.assert_allclose(trial, pos, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(vel, 0., rtol=0., atol=1.e-9)
