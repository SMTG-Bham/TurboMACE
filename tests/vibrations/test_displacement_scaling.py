"""Finite displacements beyond one rank and one device, and charged supercells.

* Replicated phonons give the N-cell supercell an extensive total charge (N q) and the spin multiplicity of every
  cell's unpaired spins aligned (N (M - 1) + 1); a neutral closed-shell cell is unchanged.
* Several MPI ranks split the displacements (rank r evaluates r, r + size, ...) and gather every result, so each
  rank returns what one rank would. Two thread-backed ranks with an in-place ``sum`` stand in for MPI here.
* A ``MultiGPU`` model evaluates the batches over its devices (CUDA; one device on a one-GPU machine).
"""

import threading

import numpy as np
import pytest
from ase.build import molecule as ase_molecule

from support.vibration_helpers import HarmonicModel, SpringLatticeModel, lattice_cell, molecule
from support.devices import skip_unless_cuda
from turbomace._displacement_run import _phonon_geometries, _supercell_info, run_displacements
from turbomace.phonons import Phonons
from turbomace.vibrations import Vibrations


def test_supercell_charge_and_spin_are_extensive():
    assert _supercell_info({"total_charge": 1.0, "total_spin": 3.0, "x": "kept"}, (2, 2, 1)) == {
        "total_charge": 4.0, "total_spin": 9.0, "x": "kept"}
    assert _supercell_info({"charge": -1, "spin": 2}, (3, 1, 1)) == {"charge": -3.0, "spin": 4.0}
    assert _supercell_info({"total_charge": 0.0, "total_spin": 1.0}, (4, 4, 4)) == {
        "total_charge": 0.0, "total_spin": 1.0}  # neutral, closed shell: unchanged
    info = {"total_charge": 2.0}
    assert _supercell_info(info, (1, 1, 1)) == info and _supercell_info(info, (1, 1, 1)) is not info


class _EmbeddingLattice(SpringLatticeModel):
    """A spring lattice that declares a per-system charge/spin embedding and records the inputs it sees."""

    def __init__(self, *args, **kwargs):
        from types import SimpleNamespace

        super().__init__(*args, **kwargs)
        self.program = SimpleNamespace(meta={"embedding": {"features": [
            {"name": "total_charge", "per": "graph"}, {"name": "total_spin", "per": "graph"}]}})
        self.seen = []

    def compute(self, atoms_list, **kw):
        self.seen += [(len(a), a.info.get("total_charge"), a.info.get("total_spin")) for a in atoms_list]
        return super().compute(atoms_list, **kw)


def test_replicated_phonons_of_an_embedding_model_run_with_the_extensive_supercell():
    model = _EmbeddingLattice()
    cell = lattice_cell(model)
    cell.info.update(total_charge=1.0, total_spin=2.0)
    result = Phonons(model, supercell=(2, 2, 1), max_atoms=1000).run(cell)
    assert not result.failed
    n = len(cell)
    assert (n, 1.0, 2.0) in model.seen  # the reference cell keeps its own values
    assert set(s for s in model.seen if s[0] == 4 * n) == {(4 * n, 4.0, 5.0)}  # every supercell: 4 q, 4 (M - 1) + 1
    labels = dict(_phonon_geometries(cell, (2, 2, 1), 0.01))
    assert labels["eq"].info == {"total_charge": 4.0, "total_spin": 5.0}


class _Comm:
    """One rank of a thread-backed group: ``sum`` is an in-place all-reduce over the group's threads."""

    def __init__(self, rank, group):
        self.rank, self.group = rank, group
        self.size = group["size"]

    def sum(self, a):
        g = self.group
        g["parts"][self.rank] = a.copy()
        g["barrier"].wait()
        a[...] = np.sum(g["parts"], axis=0)
        g["barrier"].wait()


def _ranks(size, run):
    group = {"size": size, "parts": [None] * size, "barrier": threading.Barrier(size)}
    out, errors = [None] * size, []

    def target(r):
        try:
            out[r] = run(_Comm(r, group))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
            group["barrier"].abort()

    threads = [threading.Thread(target=target, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


@pytest.mark.parametrize("size", [2, 3])
def test_ranks_split_vibrations_and_each_returns_the_full_result(size):
    atoms = molecule()
    one = Vibrations(HarmonicModel(quartic=0.3)).run(atoms)
    models = [HarmonicModel(quartic=0.3) for _ in range(size)]
    results = _ranks(size, lambda comm: run_displacements(Vibrations(models[comm.rank]), atoms.copy(),
                                                           kind="vibrations", _comm=comm))
    for res in results:
        np.testing.assert_allclose(res.get_frequencies(), one.get_frequencies(), rtol=1e-12, atol=1e-12)
        assert res.energy == one.energy
    counts = [m.evaluations for m in models]
    assert sum(counts) == 6 * len(atoms) + 1 and max(counts) - min(counts) <= 1  # each rank its share


@pytest.mark.parametrize("symmetry", [False, True])
def test_ranks_split_phonons_and_a_failure_reaches_every_rank(symmetry):
    model = SpringLatticeModel()
    cell = lattice_cell(model, basis=2)
    options = dict(supercell=(2, 2, 2), max_atoms=1000)
    one = Phonons(SpringLatticeModel(), **options).run(cell)
    models = [SpringLatticeModel() for _ in range(2)]
    results = _ranks(2, lambda comm: run_displacements(
        Phonons(models[comm.rank], symmetry=symmetry, **options), cell.copy(), kind="phonons", _comm=comm))
    for res in results:
        assert not res.failed
        np.testing.assert_allclose(res.get_force_constants(), one.get_force_constants(), rtol=1e-12, atol=1e-12)
    # the two atoms are equivalent and alternate along x: that axis and one across it, or 12 displacements, and two
    # undisplaced cells
    assert sum(m.evaluations for m in models) == (4 if symmetry else 14)
    models = [SpringLatticeModel() for _ in range(2)]
    models[1].nan_element = int(cell.numbers[0])  # rank 1's share comes back as NaN
    results = _ranks(2, lambda comm: run_displacements(
        Phonons(models[comm.rank], symmetry=symmetry, **options), cell.copy(), kind="phonons", _comm=comm))
    assert all(res.failed for res in results)


def test_four_point_crystal_vibrations_share_only_the_distinct_displacements():
    from ase.build import bulk
    from support.vibration_helpers import MorsePairs

    atoms = bulk("Si", "diamond", a=5.43)
    reference = Vibrations(MorsePairs(), nfree=4).run(atoms)
    models = [MorsePairs(), MorsePairs()]
    results = _ranks(2, lambda comm: run_displacements(
        Vibrations(models[comm.rank], nfree=4, symmetry=True), atoms.copy(), kind="vibrations", _comm=comm))
    assert [m.evaluations for m in models] == [2, 1]  # equilibrium and two radii
    for result in results:
        np.testing.assert_allclose(result.to_ase().get_hessian_2d(), reference.to_ase().get_hessian_2d(),
                                   rtol=0, atol=1e-10)


def test_checkpoints_with_several_ranks_are_refused(tmp_path):
    with pytest.raises(NotImplementedError, match="several MPI ranks"):
        _ranks(2, lambda comm: run_displacements(Vibrations(HarmonicModel()), molecule(), kind="vibrations",
                                                 checkpoint_dir=tmp_path, _comm=comm))


@pytest.mark.cuda
def test_multigpu_model_matches_one_device():
    import torch

    from turbomace import MultiGPU, load
    from turbomace._testing import make_model
    from turbomace.export import export_model

    skip_unless_cuda()
    program = export_model(make_model())
    atoms = ase_molecule("CH3OH")
    one = Vibrations(load(program, device="cuda:0")).run(atoms)
    devices = [f"cuda:{k}" for k in range(torch.cuda.device_count())]
    multi = MultiGPU([load(program, device=d) for d in devices])
    res, stats = Vibrations(multi, max_atoms=3 * len(atoms)).run(atoms, return_stats=True)
    assert stats.batches > 1  # several batches of several geometries, each split over the devices
    np.testing.assert_allclose(res.get_frequencies(), one.get_frequencies(), rtol=1e-7, atol=1e-7)
