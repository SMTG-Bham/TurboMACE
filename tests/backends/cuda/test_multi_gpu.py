"""Batches of independent structures on several GPUs (#37): MultiGPU against one device."""

import numpy as np
import pytest

from support.devices import cuda_available

pytestmark = pytest.mark.cuda


def _need_two_gpus():
    import torch
    if not (cuda_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")


def _structures():
    from support.helpers import sample_structures

    diamond, triclinic, molecule = sample_structures()
    rng = np.random.default_rng(1)
    out = []
    for k in range(7):  # different sizes, so the split is uneven
        a = (diamond if k % 2 else triclinic) * (1 + k % 3, 2, 1 + k % 2)
        a.rattle(0.02, seed=k)
        out.append(a)
    out.append(molecule)
    rng.shuffle(out)
    return out


def test_split_by_work_balances_and_keeps_order():
    from turbomace.multi_gpu import split_by_work

    groups = split_by_work([5, 1, 4, 2, 3, 3], 2)
    assert sorted(i for g in groups for i in g) == list(range(6))
    assert all(g == sorted(g) for g in groups)
    loads = [sum([5, 1, 4, 2, 3, 3][i] for i in g) for g in groups]
    assert max(loads) - min(loads) <= 1


@pytest.mark.parametrize("precision", ["fp32"])
def test_multigpu_compute_matches_one_device(precision):
    _need_two_gpus()
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.multi_gpu import MultiGPU

    prog = export_model(make_model())
    atoms = _structures()
    one = load(prog, device="cuda:0", precision=precision)
    ref = one.compute(atoms, forces=True, stress=True, node_energy=True)
    multi = MultiGPU.load(prog, devices=["cuda:0", "cuda:1"], precision=precision)
    out = multi.compute(atoms, forces=True, stress=True, node_energy=True)
    assert out.keys() == ref.keys()
    tol = 1e-10 if precision == "fp64" else 1e-4  # another batch: rounding (and maybe the host neighbour list)
    for k in ref:
        a, b = np.asarray(out[k]), np.asarray(ref[k])
        assert a.shape == b.shape, k
        assert np.abs(a - b).max() <= tol * (np.abs(b).max() + 1.0), k
    single = multi.compute(atoms[0])
    assert np.array_equal(np.asarray(single["energy"]), np.asarray(one.compute(atoms[0])["energy"]))


def test_multigpu_relax_and_nve_match_one_device():
    _need_two_gpus()
    from support.helpers import make_model
    from turbomace import load
    from turbomace.md import NVE, MD
    from turbomace.relax import NoCell, Relaxation
    from turbomace.export.mace_export import export_model
    from turbomace.multi_gpu import MultiGPU

    prog = export_model(make_model())
    atoms = [a for a in _structures() if a.pbc.all()]
    one = load(prog, device="cuda:0")
    multi = MultiGPU.load(prog, devices=["cuda:0", "cuda:1"])

    ref = Relaxation(one, cell=NoCell()).run(atoms, steps=20)
    got = multi.relax(atoms, steps=20, cell=NoCell())
    assert len(got) == len(ref)
    for a, b in zip(ref, got):
        assert np.allclose(a.atoms.positions, b.atoms.positions, rtol=0, atol=1e-8)
        assert a.energy == pytest.approx(b.energy, rel=1e-10, abs=1e-10)

    temps = [300.0 + 10 * k for k in range(len(atoms))]
    ref = MD(one, ensemble=NVE(), seed=3).run(atoms, temperature=temps, steps=5)
    got = multi.md(atoms, ensemble=NVE(), temperature=temps, steps=5, seed=3)
    for a, b in zip(ref, got):  # same initial velocities per structure (structure_ids), NVE: no noise
        assert np.allclose(a.atoms.positions, b.atoms.positions, rtol=0, atol=1e-8)


@pytest.mark.parametrize("exchange_groups", [False, True])
def test_pimd_whole_walkers_on_two_cuda_devices(exchange_groups):
    from turbomace.multi_gpu import MultiGPU
    from turbomace.pimd import ReplicaExchange, pimd

    _need_two_gpus()
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    pool = MultiGPU.load(export_model(make_model()), devices=["cuda:0", "cuda:1"], precision="fp64")
    items = _structures()[:3]
    options = dict(beads=2, steps=3, seed=17, trajectory_interval=1, structure_ids=[21, 7, 90])
    if exchange_groups:
        items = [a.copy() for a in (items[0], items[1], items[0], items[1])]
        options.update(steps=5, structure_ids=[21, 7, 90, 5], temperature=[240., 270., 260., 240.],
                       exchange=ReplicaExchange(1, [[0, 2], [1, 3]]))
    single = pimd(items, pool.models[0], **options)
    split = pimd(items, pool, **options)
    for a, b in zip(single, split):
        assert b.structure_id == a.structure_id and b.exchanges == a.exchanges
        np.testing.assert_allclose(b.trajectory, a.trajectory, rtol=0, atol=1e-10)
