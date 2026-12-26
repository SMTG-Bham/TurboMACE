"""Host-side parts of the Gaudi2 resident integrators (#168). No runtime or device required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms, units

from turbomace.gaudi import md_device
from turbomace.md import integrators


@pytest.mark.parametrize("counts", [[4], [2, 4, 1]])
@pytest.mark.parametrize("fix_com", [False, True])
def test_batched_thermostats_match_md_counters(counts, fix_com):
    system = np.repeat(np.arange(len(counts)), counts)
    n = len(system)
    s = torch.from_numpy(system)
    keys = torch.cat([integrators.atom_keys(i, torch.arange(m)) for i, m in enumerate(counts)])
    flat_index = torch.cat([torch.arange(m) for m in counts])
    n_atoms = torch.tensor(counts)
    dof = 3 * n_atoms - 3 * fix_com
    seed, temperature = 7, 600.
    kt = torch.full((len(counts),), units.kB * temperature, dtype=torch.float64)
    c = torch.full_like(kt, .93)
    masses = np.linspace(1., 12., n)
    k = torch.linspace(.03, .3, len(counts), dtype=kt.dtype)
    noise = md_device._Noise(n, masses, temperature, seed, fix_com, "bussi", system)
    noise.c = noise.c1 = float(c[0])
    try:
        for step in (1, 31, 32, 63, 64, 1_000_003):
            chi, r1 = integrators.bussi_hash_terms(keys, flat_index, n_atoms[s], dof[s], step, seed,
                                                   torch.arange(len(counts)))
            total = torch.zeros_like(k).index_add_(0, s, chi)
            ref = integrators.bussi_alpha(k, dof, kt, c, total, r1)
            np.testing.assert_allclose(noise.bussi_alphas(k.numpy(), step), ref, rtol=2.e-13)
            draw = integrators.hashed_normals(keys, step, integrators.langevin_stream(seed)).numpy()
            eta = np.sqrt((1 - noise.c1**2) * kt[0].item() / masses)[:, None] * draw
            if fix_com:
                for i in range(len(counts)):
                    mask = system == i
                    eta[mask] -= np.average(eta[mask], weights=masses[mask], axis=0)
            np.testing.assert_allclose(noise.langevin(step), eta, rtol=0, atol=1.e-13)
    finally:
        noise.close()


def test_empty_batch_member_is_rejected_before_any_upload():
    model = SimpleNamespace(dispersion=None, node_inputs=None, host_ops=None, edge_sums=None,
                            species_of=np.asarray)
    with pytest.raises(ValueError, match="empty structure"):
        md_device._Resident(model, [Atoms("H"), Atoms()], .5, "md_nvt")



def _resident():
    model = SimpleNamespace(dispersion=None, node_inputs=None, host_ops=None, edge_sums=None,
                            species_of=np.asarray, rt=None, r_max=2., resident_fast_replay=False,
                            buf=SimpleNamespace(get=lambda *a: 0), resident_async_rebuild=True)
    obj = md_device._Resident(model, Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]]), .5, "test")
    obj.host_geometry = True
    obj.perm, obj.x0 = np.array([1, 0]), np.zeros((2, 3))
    obj.rebuilds = 1
    return obj


@pytest.mark.parametrize("during_swap", [False, True])
def test_pending_rebuild_failure_is_reported_once_and_closes_worker(during_swap):
    obj = _resident()

    def fail(pos, pure):
        raise ValueError("bad geometry")

    obj.prepare = fail
    obj.start(obj.x0)
    pool = obj._pool
    with pytest.raises(ValueError, match="bad geometry"):
        if during_swap:
            obj.step_list(np.ones((2, 3)), .5)
        else:
            obj.close()
    obj.close()
    assert obj._pool is obj.pending is None
    with pytest.raises(RuntimeError):
        pool.submit(lambda: 1)


def test_close_waits_for_thermostat_and_releases_prefetched_blocks():
    noise = md_device._Noise(7, np.ones(7), 300., 7, False, "langevin")
    noise.c1 = .99
    try:
        expected = noise.langevin(32)
        assert len(noise._blk) == 2
    finally:
        noise.close()
    assert not noise._blk and noise._pool is None
    try:
        np.testing.assert_array_equal(noise.langevin(32), expected)
    finally:
        noise.close()
