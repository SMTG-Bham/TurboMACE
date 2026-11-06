"""Contracts of the lower-level domain MD loop (`run_md`, #39), exercised on CPU without a distributed runtime."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import units

from turbomace.domain_decomposition.grid import Grid
from turbomace.domain_decomposition.md import run_md
from turbomace.domain_decomposition.system import DistributedAtoms, _hash_normal
from turbomace.md import Langevin, NVE, NVT


class _Domain:
    def __init__(self, skin, velocities=True):
        self.grid = Grid(np.eye(3) * 100, 1, 1.0)
        self.skin, self.stats = skin, {}
        self.comm = SimpleNamespace(rank=0, allreduce=lambda value, op=None: None)
        self.atoms = DistributedAtoms(
            self.grid, 0, torch.arange(2), torch.tensor([[1.2, 1.0, 1.1], [0.9, 1.3, 1.0]], dtype=torch.float64),
            torch.ones(2, dtype=torch.int64), torch.tensor([1.0, 4.0], dtype=torch.float64),
            velocities=(torch.tensor([[0.2, -0.1, 0.3], [0.1, 0.4, -0.2]], dtype=torch.float64)
                        if velocities else None))

    def build(self):
        pass

    def reset_timing(self):
        pass

    def update_ghosts(self):
        pass

    def compute(self, forces, stress):
        displacement = self.atoms.positions - 1.0
        return {"energy": float(0.5 * (displacement**2).sum()), "forces": -displacement}


@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin(0.04))])
@pytest.mark.parametrize("migrate", [False, True])
@pytest.mark.parametrize("seed", [0, 13, 97])
def test_legacy_md_matches_reference_and_preserves_log_policy(monkeypatch, ensemble, migrate, seed):
    """An independent NumPy harmonic trajectory checks kicks, BAOAB noise keys and migration refresh."""
    dom = _Domain(1e-8 if migrate else 10.0)
    x, v, m = (t.numpy().copy() for t in (dom.atoms.positions, dom.atoms.velocities, dom.atoms.masses))

    def reorder(domain, extra=None):
        at = domain.atoms
        for name in ("ids", "positions", "velocities", "masses", "numbers", "image"):
            setattr(at, name, getattr(at, name).flip(0).clone())
        return {k: v.flip(0).clone() for k, v in (extra or {}).items()}

    monkeypatch.setattr("turbomace.domain_decomposition.md._migrate", reorder)
    expected = []
    dt, kt = 0.3 * units.fs, 200.0 * units.kB
    for step in range(8, 12):
        v += 0.5 * dt * (1.0 - x) / m[:, None]
        if isinstance(ensemble, NVT):
            x += 0.5 * dt * v
            c = math.exp(-ensemble.thermostat.friction / units.fs * dt)
            noise = _hash_normal(torch.arange(2) * 1_000_003 + step, 2 * seed + 2).numpy()
            v = c * v + math.sqrt(1 - c * c) * np.sqrt(kt / m)[:, None] * noise
            x += 0.5 * dt * v
        else:
            x += dt * v
        v += 0.5 * dt * (1.0 - x) / m[:, None]
        if step % 2 == 0:
            kinetic = 0.5 * (m[:, None] * v**2).sum()
            expected.append((step, 0.5 * ((x - 1.0)**2).sum(), kinetic, 2 * kinetic / (6 * units.kB)))
    callbacks = []
    log = run_md(dom, 4, timestep=0.3, ensemble=ensemble, temperature=200.0, seed=seed, first_step=7,
                 log_interval=2, callback=lambda *row: callbacks.append(row))
    order = torch.argsort(dom.atoms.ids)
    np.testing.assert_allclose(dom.atoms.positions[order], x, rtol=0, atol=1e-14)
    np.testing.assert_allclose(dom.atoms.velocities[order], v, rtol=0, atol=1e-14)
    np.testing.assert_allclose(log, expected, rtol=1e-14, atol=1e-14)
    assert callbacks == log
    assert dom.stats["rebuilds"] == (4 if migrate else 0)


def test_legacy_md_removes_only_generated_initial_com():
    supplied = _Domain(10.0)
    before = supplied.atoms.velocities.clone()
    assert run_md(supplied, 0) == []
    assert torch.equal(supplied.atoms.velocities, before)
    generated = _Domain(10.0, velocities=False)
    assert run_md(generated, 0, temperature=300.0, seed=3) == []
    momentum = (generated.atoms.masses[:, None] * generated.atoms.velocities).sum(0)
    torch.testing.assert_close(momentum, torch.zeros_like(momentum), rtol=0, atol=1e-15)


@pytest.mark.parametrize("seed", [0, 13, 97])
def test_legacy_langevin_restart_keeps_absolute_noise_steps(seed):
    whole, resumed = _Domain(10.0), _Domain(10.0)
    kw = dict(ensemble=NVT(Langevin(0.04)), temperature=200.0, timestep=0.3, seed=seed, log_interval=1)
    full_log = run_md(whole, 6, **kw)
    split_log = run_md(resumed, 2, **kw) + run_md(resumed, 4, first_step=2, **kw)
    assert split_log == full_log
    assert torch.equal(resumed.atoms.positions, whole.atoms.positions)
    assert torch.equal(resumed.atoms.velocities, whole.atoms.velocities)
