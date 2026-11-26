"""Walker dispatch, random streams, umbrella bias ownership and restart on the multi-device path (#67)."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace.multi_gpu import MultiGPU
from turbomace.pimd import DistanceRestraint, pimd


def test_walker_dispatch_preserves_identity_and_restart(monkeypatch, tmp_path):
    # Use real samplers in the worker threads. Only the CUDA device context and engine are substituted.
    models = [HarmonicTrap(2.), HarmonicTrap(2.)]
    for i, m in enumerate(models):
        m.device = f"cuda:{i}"  # is_cuda stays false so the reference sampler and forces run on the CPU
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    pool = MultiGPU(models)
    items = [Atoms("H" * n, positions=np.arange(n * 3).reshape(n, 3) * .1) for n in (2, 3, 2)]
    ids, centres = [27, 32, 11], [.5, .7, .8]
    opts = dict(temperature=[200., 300., 260.], structure_ids=ids, seed=2, log_interval=1, trajectory_interval=1,
                masses=[np.full(len(a), 1. + i) for i, a in enumerate(items)])
    def restraint():
        return DistanceRestraint(0, 1, centres, 2.)
    one = pimd(items, HarmonicTrap(2.), beads=4, steps=6, bias=restraint(), **opts)
    seen = []
    pool.pimd(items, beads=4, steps=3, checkpoint_dir=tmp_path, bias=restraint(), **opts)
    results, stats = pimd(items, pool, 4, steps=6, checkpoint_dir=tmp_path, bias=restraint(),
                               return_stats=True, callback=seen.append, **opts)
    assert set(stats) == {"cuda:0", "cuda:1"}
    assert all([ids[i] for i in f.indices] == f.structure_ids for f in seen) and seen
    for i, (a, b) in enumerate(zip(one, results)):
        assert b.structure_id == ids[i]
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.trajectory, b.trajectory)
        np.testing.assert_array_equal(a.log["bias"], b.log["bias"])
    opts["structure_ids"] = ids[::-1]
    with pytest.raises(ValueError, match="other"):
        pool.pimd(items, beads=4, steps=6, checkpoint_dir=tmp_path, bias=restraint(), **opts)


def test_single_device_checkpoint_layout_and_legacy_restart(monkeypatch, tmp_path):
    models = [HarmonicTrap(2.), HarmonicTrap(2.)]
    for i, model in enumerate(models):
        model.device = f"cuda:{i}"
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    pair = MultiGPU(models)
    single = MultiGPU(models[:1])
    atoms = Atoms("H", positions=[[0.2, 0.1, -0.1]])
    walkers = [atoms, atoms.copy()]
    opts = dict(beads=2, timestep=0.1)

    for first, second, folder in ((single, pair, "one"), (pair, single, "two")):
        root = tmp_path / folder
        first.pimd(walkers, steps=2, checkpoint_dir=root, **opts)
        assert (root / "cuda_0" / "latest").exists()
        with pytest.raises(ValueError, match="other"):
            second.pimd(walkers, steps=3, checkpoint_dir=root, **opts)
        if folder == "two":
            with pytest.raises(ValueError, match="other"):
                pair.pimd(atoms, steps=3, checkpoint_dir=root, **opts)
    flat = tmp_path / "legacy"
    pimd(walkers, models[0], steps=2, checkpoint_dir=flat, **opts)
    with pytest.raises(ValueError, match="single-device"):
        pair.pimd(walkers, steps=3, checkpoint_dir=flat, **opts)
    resume, stats = single.pimd(walkers, steps=3, return_stats=True, checkpoint_dir=flat, **opts)
    assert len(resume) == 2 and stats["cuda:0"].restarted_from == 2
