"""Walker dispatch, random streams, umbrella bias ownership and restart on the multi-device path."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from support.tolerances import assert_batch_equal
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
                masses=[np.full(len(a), 1. + i) for i, a in enumerate(items)],
                sampling_masses=[np.full(len(a), 5. - i) for i, a in enumerate(items)])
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


@pytest.fixture
def exchange_pool(monkeypatch):
    models = [HarmonicTrap(0.5), HarmonicTrap(0.5)]
    for i, model in enumerate(models):
        model.device = f"cuda:{i}"
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    return MultiGPU(models)


@pytest.mark.parametrize("window", [False, True])
def test_exchange_group_dispatch_and_restart(exchange_pool, tmp_path, window):
    from turbomace.pimd import ReplicaExchange
    from turbomace.pimd.cv import CartesianCV

    atoms = [Atoms("H2", positions=[[0., 0, 0], [0.7 + i * 0.02, .1, 0]]) for i in range(6)]
    ids = [13, 8, 61, 23, 92, 31]
    groups = [[3, 0], [5, 1]]
    temp = 300. if window else [220, 370, 300, 410, 250, 260]
    centre = [1.1, .9, .68, .55, .75, .6]
    def opts():
        return dict(beads=4, seed=12, temperature=temp, exchange=ReplicaExchange(1, groups),
                    log_interval=1, trajectory_interval=1, init="free", structure_ids=ids,
                    constrain_centroid=(CartesianCV(0, 0), 0.),
                    bias=DistanceRestraint(0, 1, centre, np.linspace(2, 4, 6)) if window else None)

    expected = pimd(atoms, HarmonicTrap(0.5), steps=28, **opts())
    short = pimd(atoms, exchange_pool, checkpoint_dir=tmp_path, steps=13, **opts())
    assert len(short) == len(atoms)
    new, stats = pimd(atoms, exchange_pool, checkpoint_dir=tmp_path, steps=28, return_stats=True, **opts())
    assert set(stats) == {"cuda:0", "cuda:1"}
    assert all(s.restarted_from == 13 for s in stats.values())
    assert all(r.exchanges == (0, 0) for r in (new[2], new[4]))
    assert sum(r.exchanges[1] for r in new) > 0
    for a, b in zip(expected, new):  # batched differently on the workers: on macOS to rounding
        assert a.structure_id == b.structure_id and a.exchanges == b.exchanges
        assert_batch_equal(a.beads, b.beads)
        assert_batch_equal(a.log, b.log)
        assert_batch_equal(a.trajectory, b.trajectory)
    assert new[0].config["exchange"]["groups"] == ([[ids[3], ids[0]]] if window else [[ids[0], ids[3]]])
    assert new[1].config["exchange"]["group_ids"] == [1]
    changed = opts()
    changed["exchange"] = ReplicaExchange(1, groups[::-1])
    with pytest.raises(ValueError, match="other|different"):
        pimd(atoms, exchange_pool, checkpoint_dir=tmp_path, steps=29, **changed)


def test_generated_exchange_windows_keep_their_plumed_files(exchange_pool, tmp_path):
    from pathlib import Path
    from turbomace.pimd import ReplicaExchange
    from turbomace.pimd.analysis import read_colvar
    from turbomace.pimd.plumed import plumed_kernel
    from turbomace.pimd.umbrella import UmbrellaWindows, umbrella

    pytest.importorskip("plumed")
    if not plumed_kernel() or not Path(plumed_kernel()).is_file():
        pytest.skip("requires PLUMED_KERNEL")
    atoms = [Atoms("OHO", positions=[[-1.2, 0, 0], [x, 0, 0], [1.2, 0, 0]]) for x in [.1, .2, -.2, -.1]]
    opts = dict(beads=2, temperature=260, exchange=ReplicaExchange(1, [[3, 0], [2, 1]]),
                trajectory_interval=1, log_interval=1, timestep=0.1)
    def windows(folder):
        return UmbrellaWindows.proton_transfer(0, 1, 2, [-.4, -.2, .1, .5], [2, 3, 4, 5], folder, stride=1)
    ref = umbrella(atoms, HarmonicTrap(0.5), windows(tmp_path / "single"), steps=8, **opts)
    whole = umbrella(atoms, exchange_pool, windows(tmp_path / "whole"), steps=8, **opts)
    win = windows(tmp_path / "distributed")
    umbrella(atoms, exchange_pool, win, steps=3, **opts)
    res = umbrella(atoms, exchange_pool, UmbrellaWindows.load(win.run_dir), steps=8, **opts)
    for i, (a, b) in enumerate(zip(ref, res)):
        # Restart must reproduce the uninterrupted run with the same groups exactly.
        np.testing.assert_array_equal(whole[i].beads, b.beads)
        np.testing.assert_array_equal(whole[i].log, b.log)
        np.testing.assert_array_equal(whole[i].trajectory, b.trajectory)
        assert a.exchanges == b.exchanges == whole[i].exchanges
        # Four walkers together vs two per batch. Over eight steps we measured
        # 5.6e-17 A in the beads and 4.5e-16 eV in the conserved energy.
        tol = 16 * np.finfo(np.float64).eps
        assert_batch_equal(a.beads, b.beads, precision=(tol, tol), bits=False)
        assert_batch_equal(a.log, b.log, precision=(tol, tol), bits=False)
        np.testing.assert_array_equal(a.log["step"], b.log["step"])
        col = read_colvar(win.colvar(i))
        cv = np.linalg.norm(b.trajectory[:, 0] - b.trajectory[:, 1], axis=1)
        cv -= np.linalg.norm(b.trajectory[:, 2] - b.trajectory[:, 1], axis=1)
        np.testing.assert_allclose(col["pt"], cv, atol=6e-7)


def test_split_plumed_bias_keeps_each_walkers_charges(exchange_pool, tmp_path):
    """Every device's PLUMED contexts get the charges of their own walkers, on a resumed run too."""
    from turbomace.pimd import PlumedBias
    from turbomace.pimd.analysis import read_colvar
    from turbomace.pimd.plumed import plumed_kernel

    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("requires PLUMED_KERNEL")
    ids = [57, 8, 6, 45]
    atoms, paths, charges = [], [], []
    for i, wid in enumerate(ids):
        atoms.append(Atoms("H2", positions=[[0, 0, 0], [1. + .1 * i, 0, 0]]))
        charges.append([-1. - i, 1. + i])
        paths.append(tmp_path / f"{wid}.dat")
        paths[-1].write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\np: DIPOLE GROUP=1,2 NOPBC\n"
                             f"PRINT ARG=p FILE={tmp_path}/dipole{wid} FMT=%20.15f\n")
    opts = dict(beads=2, temperature=250., structure_ids=ids, timestep=.1, checkpoint_dir=tmp_path / "ck",
                trajectory_interval=1)
    for steps, resume in ((3, False), (8, True)):
        bias = PlumedBias(paths, charges=charges, policy="passthrough", continuation=resume)
        results = pimd(atoms, exchange_pool, steps=steps, bias=bias, **opts)
        for i, r in enumerate(results):
            assert r.structure_id == ids[i] and not r.failed
            rows = read_colvar(tmp_path / f"dipole{ids[i]}")
            dipole = (i + 1) * np.linalg.norm(r.trajectory[:, 1] - r.trajectory[:, 0], axis=1)
            np.testing.assert_allclose(rows["p"], dipole, rtol=0, atol=1e-12)
            np.testing.assert_allclose(rows["time"], .1 * np.arange(steps + 1), rtol=0, atol=1e-12)


def test_single_ladder_uses_one_device_and_constraints_are_checked_globally(exchange_pool, tmp_path):
    from ase.constraints import FixCom
    from turbomace.pimd import ReplicaExchange

    atoms = [Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]]) for _ in range(4)]
    opts = dict(beads=2, steps=4, exchange=ReplicaExchange(1), temperature=[240, 255, 270, 285])
    out, stats = pimd(atoms, exchange_pool, **opts, return_stats=True, checkpoint_dir=tmp_path)
    assert set(stats) == {"cuda:0"}
    assert all(r.config["exchange"]["groups"] == [[0, 1, 2, 3]] for r in out)
    assert not (tmp_path / "cuda_1").exists()
    atoms[0].set_constraint(FixCom())
    atoms[1].set_constraint(FixCom())
    with pytest.raises(ValueError, match="FixCom on every"):
        pimd(atoms, exchange_pool, **dict(opts, exchange=ReplicaExchange(1, [[0, 1], [2, 3]])))

    # A device with *only* ungrouped walkers gets no accidental exchange between them.
    for a in atoms:
        a.set_constraint()
    atoms[2] = Atoms("H" * 8, positions=np.arange(24).reshape(8, 3)*.1)
    out = pimd(atoms, exchange_pool, **dict(opts, exchange=ReplicaExchange(1, [[0, 1]])))
    assert out[2].config["exchange"]["groups"] == [] and out[2].exchanges == (0, 0)


@pytest.mark.parametrize("walkers,beads,budget", [(1, 7, None), (2, 5, 4), (3, 1, None)])
def test_shared_beads_follow_whole_ring_and_flat_restart(exchange_pool, tmp_path, walkers, beads, budget):
    items = [Atoms("H" * n, positions=np.arange(n * 3).reshape(n, 3) * .1) for n in range(2, 2 + walkers)]
    atoms = items[0] if walkers == 1 else items
    opts = dict(beads=beads, temperature=np.linspace(240., 350., walkers).tolist(), max_atoms=budget, init="free",
                log_interval=1, trajectory_interval=1, beads_in_trajectory=True, skin=.03, seed=816,
                free_ring="cayley", splitting="bcocb", structure_ids=[17 + 2*i for i in range(walkers)])
    ref = pimd(atoms, HarmonicTrap(.5), steps=12, **opts)
    first, report = exchange_pool.pimd(atoms, steps=5, split_beads=True, return_stats=True,
                                       checkpoint_dir=tmp_path, **opts)
    assert (tmp_path / "latest").is_file() and set(report) == {"cuda:0"}
    active = min(beads, 2)
    assert report["cuda:0"].force_batches >= active
    assert report["cuda:0"].rebuilds > 1
    for i, model in enumerate(exchange_pool.models):
        if i >= active:
            assert not model.batch_atoms
        elif budget is not None:
            assert max(model.batch_atoms) <= budget
        else:
            assert set(model.batch_atoms) == {sum(map(len, items)) * ((beads + 1 - i) // 2)}
    got, stats = pimd(atoms, exchange_pool, split_beads=True, steps=12, checkpoint_dir=tmp_path, return_stats=True,
                      **opts)
    assert stats["cuda:0"].restarted_from == 5
    for a, b in zip([ref] if walkers == 1 else ref, [got] if walkers == 1 else got, strict=True):
        assert not b.failed and b.steps == 12
        assert_batch_equal(a.beads, b.beads)
        assert_batch_equal(a.trajectory, b.trajectory)
        assert_batch_equal(a.log, b.log)


def test_shared_exchange_ladder_uses_both_devices(exchange_pool, tmp_path):
    from turbomace.pimd import ReplicaExchange

    atoms = [Atoms("H2", positions=[[0., 0., 0.], [.7 + .02*i, 0., 0.]]) for i in range(3)]

    def settings():
        return dict(beads=6, seed=728, temperature=[290., 300., 310.], exchange=ReplicaExchange(2),
                    log_interval=1, trajectory_interval=1, init="free", structure_ids=[11, 7, 9])

    reference = pimd(atoms, HarmonicTrap(.5), steps=20, **settings())
    pimd(atoms, exchange_pool, steps=7, checkpoint_dir=tmp_path, split_beads=True, **settings())
    resumed = pimd(atoms, exchange_pool, steps=20, checkpoint_dir=tmp_path, split_beads=True, **settings())
    assert all(set(m.batch_atoms) == {18} for m in exchange_pool.models)
    assert sum(r.exchanges[1] for r in resumed) > 0
    for a, b in zip(reference, resumed, strict=True):
        assert a.exchanges == b.exchanges and a.structure_id == b.structure_id
        assert_batch_equal(a.beads, b.beads)
        assert_batch_equal(a.log, b.log)
        assert_batch_equal(a.trajectory, b.trajectory)


def test_shared_beads_refuse_other_hamiltonians_and_checkpoint_layouts(exchange_pool, tmp_path):
    a = Atoms("H", positions=[[0., 0., 0.]])
    opts = dict(beads=4, steps=2, split_beads=True)
    with pytest.raises(TypeError, match="MultiGPU"):
        pimd(a, HarmonicTrap(.5), **opts)
    with pytest.raises(ValueError, match="full-bead"):
        pimd(a, exchange_pool, path_integral="suzuki-chin", **opts)
    with pytest.raises(TypeError, match="boolean"):
        pimd(a, exchange_pool, **dict(opts, split_beads="yes"))
    exchange_pool.pimd(a, beads=4, steps=1, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="flat"):
        pimd(a, exchange_pool, checkpoint_dir=tmp_path, **opts)
    exchange_pool.models[1].r_max += .1
    with pytest.raises(ValueError, match="same potential"):
        pimd(a, exchange_pool, **opts)


def test_shared_pressure_and_periodic_images_survive_rebuild(tmp_path, monkeypatch):
    from support.relax_helpers import LJModel, thermal_argon
    from turbomace.pimd import CentroidBarostat, PILE

    models = [LJModel(), LJModel()]
    for i, model in enumerate(models):
        model.device = f"cuda:{i}"
    atoms = thermal_argon((2, 2, 2), 60., seed=7)
    atoms.positions[0] += atoms.cell[0]
    pool = MultiGPU(models)
    opts = dict(beads=5, temperature=60., timestep=3., seed=8, thermostat=PILE(tau=100.), log_interval=1,
                init="free", trajectory_interval=2, skin=.2, max_atoms=2 * len(atoms),
                barostat=CentroidBarostat(pressure=.5, compressibility=.3, tau=200.))
    monkeypatch.setenv("TM_PIMD_SYNC", "1")
    ref = pimd(atoms, LJModel(), steps=22, **opts)
    # The Lennard-Jones test double uses autograd reductions over the list. Rebuilding
    # at step 9 can change their last bit, so compare the same restarts in both layouts.
    pimd(atoms, LJModel(), steps=9, checkpoint_dir=tmp_path / "one", **opts)
    restarted = pimd(atoms, LJModel(), steps=22, checkpoint_dir=tmp_path / "one", **opts)
    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    whole = pool.pimd(atoms, **opts, split_beads=True, steps=22)
    partial = pool.pimd(atoms, **opts, split_beads=True, steps=9, checkpoint_dir=tmp_path / "pool")
    assert not partial.failed
    out, stats = pool.pimd(atoms, **opts, split_beads=True, steps=22, return_stats=True,
                           checkpoint_dir=tmp_path / "pool")
    assert stats["cuda:0"].force_batches == 3 and stats["cuda:0"].rebuilds > 1
    for expected, actual in ((ref, whole), (restarted, out)):
        assert not actual.failed and np.ptp(actual.log["volume"]) > 0
        assert_batch_equal(expected.beads, actual.beads)
        # (the runs rebuild their lists at different steps, and with them the test double's sums can change a last bit)
        assert_batch_equal(expected.log, actual.log, bits=False)
        assert_batch_equal(expected.trajectory, actual.trajectory)
