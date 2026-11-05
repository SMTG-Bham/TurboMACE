"""CPU engine-owned graph (prepare_graph, integer image shifts with cells) and workspace release (#23).

The CPU twin of the CUDA API: after ``prepare_graph`` a ``compute_torch`` call may pass
``sender = receiver = shifts = None`` with the current ``cells``; int32 image indices with ``cells`` work
without it too. Results must match the Cartesian-shift path to rounding of the shift vectors.
"""

import numpy as np
import pytest
import torch

from helpers import sample_structures
from turbomace import load
from turbomace._graph_version import next_graph_version
from turbomace.neighbors import batched_neighbor_list, image_shifts


def _close(a, b, rel=1e-12):
    for k in ("energy", "forces", "dE_dstrain"):
        x, y = a[k].numpy(), b[k].numpy()
        assert np.abs(x - y).max() <= rel * max(1.0, np.abs(x).max()), k


def _batch(tm, atoms, cutoff):
    pos = torch.as_tensor(np.concatenate([a.positions for a in atoms]))
    cell = torch.as_tensor(np.stack([np.asarray(a.cell) for a in atoms]))
    pbc = torch.as_tensor(np.stack([a.pbc for a in atoms]))
    counts = [len(a) for a in atoms]
    system = torch.repeat_interleave(torch.arange(len(atoms)), torch.as_tensor(counts))
    species = torch.as_tensor(tm.species_of(np.concatenate([a.numbers for a in atoms])))
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, cutoff, system, len(atoms), compact=True)
    return pos, cell, system.to(torch.int32), species, snd, rcv, esys, sh


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "att"])
def test_owned_graph_matches_cartesian_shifts(variant_cases, precision, name):
    (prog, _), *_ = variant_cases(name)
    tm = load(prog, precision=precision)
    atoms = sample_structures()
    pos, cell, sys32, species, snd, rcv, esys, sh = _batch(tm, atoms, tm.r_max + 0.5)
    S = len(atoms)
    v0 = next_graph_version()
    ref = tm.compute_torch(pos, species, sys32, snd, rcv, image_shifts(sh, cell, esys), S, v0)
    # int32 image indices with cells, edge arrays from the caller
    ish = sh.to(torch.int32).contiguous()
    v1 = next_graph_version()
    via_images = tm.compute_torch(pos, species, sys32, snd, rcv, ish, S, v1, cells=cell.contiguous())
    _close(ref, via_images)
    # the engine-owned graph: no edge arrays at all
    v2 = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, ish, S, v2)
    assert tm.engine.owned_version == v2
    owned = tm.compute_torch(pos, species, sys32, None, None, None, S, v2, cells=cell.contiguous())
    _close(ref, owned)
    # same formula for the shift: bit identical to the int32 path
    for k in ("energy", "forces", "dE_dstrain"):
        assert torch.equal(owned[k], via_images[k]), k
    # a strained cell (NpT): the owned graph forms the new shifts from the kept image indices
    strain = torch.eye(3, dtype=torch.float64) + 0.01 * torch.tensor([[1.0, 0.2, 0.0], [0.0, -0.5, 0.1],
                                                                      [0.0, 0.0, 0.7]])
    cell2 = (cell @ strain).contiguous()
    pos2 = (pos @ strain).contiguous()
    ref2 = tm.compute_torch(pos2, species, sys32, snd, rcv, image_shifts(sh, cell2, esys), S, next_graph_version())
    tm.prepare_graph(species, sys32, snd, rcv, ish, S, v2)  # the call above replaced the owned graph
    owned2 = tm.compute_torch(pos2, species, sys32, None, None, None, S, v2, cells=cell2)
    _close(ref2, owned2)


def test_owned_graph_packing_modes():
    """Image indices beyond [-1, 1] (int8) and beyond int8 (int32) on a tiny cell."""
    from helpers import make_model
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model()))
    rng = np.random.default_rng(1)
    N, E = 6, 40
    pos = torch.as_tensor(rng.uniform(0, 3, size=(N, 3)))
    cell = torch.as_tensor(np.eye(3) * 0.01 + 0.001 * rng.normal(size=(3, 3)))[None].contiguous()
    species = torch.zeros(N, dtype=torch.int32)
    sys32 = torch.zeros(N, dtype=torch.int32)
    snd = torch.as_tensor(rng.integers(0, N, E), dtype=torch.int32)
    rcv = torch.as_tensor((snd.numpy() + rng.integers(1, N, E)) % N, dtype=torch.int32)
    for span in (1, 100, 400):  # packed bytes, int8, int32
        ish = torch.as_tensor(rng.integers(-span, span + 1, size=(E, 3)), dtype=torch.int32)
        shifts = (ish.to(torch.float64) @ cell[0]).contiguous()
        ref = tm.compute_torch(pos, species, sys32, snd, rcv, shifts, 1, next_graph_version())
        v = next_graph_version()
        tm.prepare_graph(species, sys32, snd, rcv, ish, 1, v)
        mem = tm.engine.memory_report()
        assert mem["graph_shifts"] >= (1 if span == 1 else 3 if span == 100 else 12) * E
        owned = tm.compute_torch(pos, species, sys32, None, None, None, 1, v, cells=cell)
        _close(ref, owned)


def test_owned_graph_contract(variant_cases):
    (prog, _), = variant_cases()
    tm = load(prog)
    atoms = sample_structures()
    pos, cell, sys32, species, snd, rcv, esys, sh = _batch(tm, atoms, tm.r_max)
    S = len(atoms)
    with pytest.raises(ValueError, match="prepare_graph"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, 5, cells=cell)
    v = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, sh.to(torch.int32).contiguous(), S, v)
    with pytest.raises(ValueError, match="prepare_graph"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, v + 1, cells=cell)
    with pytest.raises(ValueError, match="cells"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, v)
    with pytest.raises(ValueError, match="int32"):
        tm.prepare_graph(species, sys32, snd, rcv, sh, S, v)  # float64 indices
    bad = cell.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite cell"):
        tm.compute_torch(pos, species, sys32, None, None, None, S, v, cells=bad)
    # a call with edge arrays replaces the owned graph
    tm.compute_torch(pos, species, sys32, snd, rcv, image_shifts(sh, cell, esys), S, next_graph_version())
    assert tm.engine.owned_version == -1


def test_binding_integer_shifts_are_never_cartesian(variant_cases):
    """engine.compute converts any integer image-index array (int64, non-contiguous int32) with cells to
    int32 indices; an integer array without cells or a float array with cells is an error, never a
    silent reinterpretation of image indices as Cartesian shifts in Angstrom."""
    (prog, _), = variant_cases()
    tm = load(prog)
    atoms = sample_structures()
    pos, cell, sys32, species, snd, rcv, esys, sh = _batch(tm, atoms, tm.r_max)
    S = len(atoms)
    assert (sh != 0).any()
    cells = np.ascontiguousarray(cell.numpy())

    def run(shifts, cells_arg):
        energy = np.zeros(S)
        tm.engine.compute(pos.numpy(), species.numpy(), sys32.numpy(), snd.numpy(), rcv.numpy(), shifts, S,
                          next_graph_version(), False, False, energy, None, None, None, cells=cells_arg)
        return energy

    ref = run(np.ascontiguousarray(image_shifts(sh, cell, esys).numpy()), None)
    i32 = np.ascontiguousarray(sh.numpy().astype(np.int32))
    np.testing.assert_allclose(run(i32, cells), ref, rtol=1e-12, atol=1e-12)
    for other in (i32.astype(np.int64), np.asfortranarray(i32), i32.astype(np.int16)):
        np.testing.assert_allclose(run(other, cells), ref, rtol=1e-12, atol=1e-12)
    for ints in (i32, i32.astype(np.int64)):
        with pytest.raises(ValueError, match="need cells"):
            run(ints, None)
    with pytest.raises(ValueError, match="float shifts"):
        run(i32.astype(np.float64), cells)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_release_workspace_and_memory_report(variant_cases, precision):
    (prog, o), = variant_cases("att")
    tm = load(prog, precision=precision)
    atoms = sample_structures()
    a = tm.compute(atoms)
    mem = tm.engine.memory_report()
    assert mem["node_values"] > 0 and mem["edge_values"] > 0 and mem["graph"] > 0
    assert mem["op_workspaces"] > 0  # the attention block's edge MLP keeps its activations
    assert any(k.startswith("value ") for k in mem)
    tm.engine.release_workspace()
    after = tm.engine.memory_report()
    assert after["node_values"] == 0 and after["edge_values"] == 0 and after["op_workspaces"] == 0
    assert after["graph"] == mem["graph"]  # the graph is kept
    b = tm.compute(atoms)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k


def test_md_and_relax_use_owned_graph_on_cpu(variant_cases, monkeypatch):
    """The md (NpT: the cell changes every step) and relax drivers take the engine-owned path on a CPU model
    and agree with the path that recomputes Cartesian shifts in Python."""
    from turbomace.md import NPT, CRescale, Langevin, md
    from turbomace.model import TurboMACE
    from turbomace.relax import relax

    (prog, _), = variant_cases()
    tm = load(prog)
    atoms = sample_structures()[:2]
    calls = []
    orig = TurboMACE.prepare_graph

    def spy(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    def run():
        dyn = md(atoms, tm, ensemble=NPT(Langevin(), CRescale()), timestep=0.5, steps=8, temperature=300.0, seed=3,
                 log_interval=4)
        rel = relax([a.copy() for a in atoms], tm, steps=5)
        return dyn, rel

    monkeypatch.setattr(TurboMACE, "prepare_graph", spy)
    dyn, rel = run()
    assert len(calls) >= 2
    monkeypatch.setattr("turbomace.relax.driver._image_shift_engine", lambda tm, s: False)
    monkeypatch.setattr("turbomace.md.driver._image_shift_engine", lambda tm, s: False)
    calls.clear()
    dyn_ref, rel_ref = run()
    assert not calls
    for x, y in zip(dyn, dyn_ref):
        np.testing.assert_allclose(x.atoms.positions, y.atoms.positions, rtol=0, atol=1e-9)
        np.testing.assert_allclose(np.asarray(x.atoms.cell), np.asarray(y.atoms.cell), rtol=0, atol=1e-9)
    for x, y in zip(rel, rel_ref):
        np.testing.assert_allclose(x.atoms.positions, y.atoms.positions, rtol=0, atol=1e-9)
