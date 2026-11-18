"""Metal device graph (#391): engine-owned graphs (prepare_graph, prepare_graph_search) and the GPU cell-list
search, against the host graph path."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from turbomace import _core, load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import batched_neighbor_list, metal_neighbor_list

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device"),
              pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")]

R_MAX = 4.5


@pytest.fixture(scope="module")
def tm():
    from support.helpers import make_model

    return load(export_model(make_model(r_max=R_MAX)), device="metal", precision="fp32")


def _structures():
    rng = np.random.default_rng(1)
    bulk_c = bulk("C", "diamond", a=3.57, cubic=True).repeat((2, 2, 2))  # periodic, 64 atoms
    small = bulk("C", "diamond", a=3.57)  # 2 atoms, cell shorter than the cutoff
    slab = bulk("C", "diamond", a=3.57, cubic=True).repeat((2, 2, 1))
    slab.pbc = (True, True, False)
    slab.cell[2] = [0.3, 0.2, 9.0]  # non-orthogonal along the open axis
    mol = molecule("CH3CH2OH")
    mol.pbc = False
    tri = Atoms("CHO" * 6, positions=rng.uniform(0, 5.5, (18, 3)), cell=[[5.5, 0, 0], [1.2, 5.0, 0], [0.4, 0.7, 6.0]],
                pbc=True)
    out = []
    for a in (bulk_c, small, slab, mol, tri):
        a = a.copy()
        a.positions += rng.normal(scale=0.08, size=a.positions.shape)
        z = a.numbers.copy()
        z[::3] = 8
        z[1::4] = 1
        a.numbers = z
        out.append(a)
    return out


def _batch(atoms_list):
    pos = np.concatenate([a.positions for a in atoms_list])
    cell = np.stack([np.asarray(a.cell.array) for a in atoms_list])
    pbc = np.stack([np.asarray(a.pbc, dtype=bool) for a in atoms_list])
    system = np.concatenate([np.full(len(a), k) for k, a in enumerate(atoms_list)]).astype(np.int64)
    numbers = np.concatenate([a.numbers for a in atoms_list])
    return pos, cell, pbc, system, numbers


def _edge_set(snd, rcv, shift, pos, cell, system, cutoff, margin):
    """Edges whose length is not within ``margin`` of the cutoff (float32 may decide those either way)."""
    snd, rcv, shift = (np.asarray(x.cpu() if torch.is_tensor(x) else x).astype(np.int64) for x in (snd, rcv, shift))
    vec = pos[rcv] - pos[snd] + np.einsum("ej,ejk->ek", shift, cell[system[rcv]])
    r = np.linalg.norm(vec, axis=1)
    keep = np.abs(r - cutoff) > margin
    return {(int(a), int(b), *map(int, s)) for a, b, s in zip(snd[keep], rcv[keep], shift[keep])}, r


@pytest.mark.parametrize("where", ["mps", "cpu"])
def test_metal_search_matches_host_list(where):
    atoms = _structures()
    pos, cell, pbc, system, _ = _batch(atoms)
    cutoff = 5.0
    p = torch.tensor(pos, dtype=torch.float32 if where == "mps" else torch.float64, device=where)
    mapping, sys_map, shifts = metal_neighbor_list(p, torch.tensor(cell), torch.tensor(pbc), cutoff,
                                                   torch.tensor(system))
    assert mapping.device.type == where
    hs, hr, _, hsh = batched_neighbor_list(torch.tensor(pos), torch.tensor(cell), torch.tensor(pbc), cutoff,
                                           torch.tensor(system), len(atoms))
    got, r = _edge_set(mapping[0], mapping[1], shifts, pos, cell, system, cutoff, 1e-4)
    want, _ = _edge_set(hs, hr, hsh.to(torch.int64), pos, cell, system, cutoff, 1e-4)
    assert got == want
    assert (r < cutoff + 1e-4).all()
    assert np.array_equal(sys_map.cpu().numpy(), system[mapping[0].cpu().numpy()])
    # deterministic: the same edges in the same order
    again = metal_neighbor_list(p, torch.tensor(cell), torch.tensor(pbc), cutoff, torch.tensor(system))
    assert torch.equal(again[0].cpu(), mapping.cpu()) and torch.equal(again[2].cpu(), shifts.cpu())
    # the order does not depend on the bins: atoms moved across bin borders keep the order of the common edges
    moved = p + torch.as_tensor(np.random.default_rng(3).normal(scale=0.03, size=pos.shape), dtype=p.dtype,
                                device=where)
    m2, _, s2 = metal_neighbor_list(moved, torch.tensor(cell), torch.tensor(pbc), cutoff, torch.tensor(system))
    key = lambda m, s: [tuple(e) for e in torch.cat([m.T, s], 1).cpu().tolist()]  # noqa: E731
    a, b = key(mapping, shifts), key(m2, s2)
    common = set(a) & set(b)
    assert len(common) > 0.95 * len(a)
    assert [e for e in a if e in common] == [e for e in b if e in common]


def test_metal_search_rejects_bad_input():
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0, 0]], device="mps", dtype=torch.float32)
    cell, pbc, system = torch.eye(3) * 10, torch.tensor([True, True, True]), torch.zeros(3, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="coincident atoms 0 and 1"):
        metal_neighbor_list(pos, cell, pbc, 3.0, system)
    pos[2, 0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite position"):
        metal_neighbor_list(pos, cell, torch.tensor([False] * 3), 3.0, system)
    with pytest.raises(RuntimeError, match="singular cell"):
        metal_neighbor_list(pos[:1], torch.zeros(3, 3), pbc, 3.0, system[:1])
    with pytest.raises(ValueError, match="system_idx"):
        metal_neighbor_list(pos[:1], cell, pbc, 3.0, torch.ones(1, dtype=torch.int64))


def _inputs(tm, atoms, where):
    pos, cell, pbc, system, numbers = _batch(atoms)
    real = torch.float32 if where == "mps" else torch.float64
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=where)  # noqa: E731
    sp = t(tm.species_of(numbers), torch.int32)
    sy = t(system, torch.int32)
    snd, rcv, esys, img = batched_neighbor_list(torch.tensor(pos), torch.tensor(cell), torch.tensor(pbc), tm.r_max,
                                                torch.tensor(system), len(atoms))
    shifts = torch.einsum("ej,ejk->ek", img, torch.tensor(cell)[esys])
    return dict(pos=t(pos, real), species=sp, system=sy, sender=snd.to(where), receiver=rcv.to(where),
                shifts=shifts.to(dtype=real, device=where), images=img.to(torch.int32).to(where),
                cells=torch.tensor(cell), pbc=torch.tensor(pbc), S=len(atoms))


def _compare(a, b, rtol):
    for k in ("energy", "forces", "dE_dstrain"):
        x, y = a[k].cpu().double().numpy(), b[k].cpu().double().numpy()
        scale = max(1.0, np.abs(y).max())
        assert np.abs(x - y).max() <= rtol * scale, (k, np.abs(x - y).max())


def _explicit(tm, d, version):
    return tm.compute_torch(d["pos"], d["species"], d["system"], d["sender"], d["receiver"], d["shifts"], d["S"],
                            version)


def _owned(tm, d, version, cells=None):
    return tm.compute_torch(d["pos"], d["species"], d["system"], None, None, None, d["S"], version,
                            cells=d["cells"] if cells is None else cells)


@pytest.mark.parametrize("where", ["mps", "cpu"])
def test_metal_prepare_graph_matches_explicit_edges(tm, where):
    d = _inputs(tm, _structures(), where)
    ref = _explicit(tm, d, -1)
    v = next_graph_version()
    tm.prepare_graph(d["species"], d["system"], d["sender"], d["receiver"], d["images"], d["S"], v)
    a = _owned(tm, d, v)
    b = _owned(tm, d, v)
    _compare(a, ref, 1e-5 if where == "mps" else 1e-10)
    assert torch.equal(a["forces"].cpu(), b["forces"].cpu())
    if where == "mps":  # float32 cells on the device
        _compare(_owned(tm, d, v, cells=d["cells"].to(torch.float32).to("mps")), ref, 1e-5)


@pytest.mark.parametrize("where", ["mps", "cpu"])
def test_metal_prepare_graph_search_matches_host_graph(tm, where):
    d = _inputs(tm, _structures(), where)
    ref = _explicit(tm, d, -1)
    v = next_graph_version()
    E = tm.prepare_graph_search(d["pos"], d["species"], d["system"], d["cells"], d["pbc"], d["S"], v)
    assert abs(E - d["sender"].shape[0]) <= 4  # pairs at the cutoff may round either way in float32
    a = _owned(tm, d, v)
    b = _owned(tm, d, v)
    _compare(a, ref, 2e-5)
    assert torch.equal(a["forces"].cpu(), b["forces"].cpu()) and torch.equal(a["energy"].cpu(), b["energy"].cpu())
    # new positions within the skin: the same graph, current geometry (vs. a fresh host list)
    d2 = dict(d, pos=d["pos"] + 0.01)
    _compare(_owned(tm, d2, v), _explicit(tm, d2, -1), 2e-5)


def test_metal_search_graph_node_energy_and_polar_fallback_path(tm):
    """Host-path consumers of a GPU-built graph (node energies through compute_owned) see its edges."""
    d = _inputs(tm, _structures()[:2], "cpu")
    v = next_graph_version()
    tm.prepare_graph_search(d["pos"], d["species"], d["system"], d["cells"], d["pbc"], d["S"], v)
    a = tm.compute_torch(d["pos"], d["species"], d["system"], None, None, None, d["S"], v, cells=d["cells"],
                         node_energy=True)
    ref = tm.compute_torch(d["pos"], d["species"], d["system"], d["sender"], d["receiver"], d["shifts"], d["S"], -1,
                           node_energy=True)
    _compare(a, ref, 2e-5)
    np.testing.assert_allclose(a["node_energy"].numpy(), ref["node_energy"].numpy(), atol=2e-5)


def test_metal_owned_graph_contracts(tm):
    d = _inputs(tm, _structures()[:1], "mps")
    v = next_graph_version()
    tm.prepare_graph(d["species"], d["system"], d["sender"], d["receiver"], d["images"], d["S"], v)
    with pytest.raises(ValueError, match="last prepare_graph"):
        _owned(tm, d, v + 1)
    with pytest.raises(ValueError, match="cells"):
        tm.compute_torch(d["pos"], d["species"], d["system"], None, None, None, d["S"], v)
    _explicit(tm, d, v)  # explicit edges drop the ownership
    with pytest.raises(ValueError, match="last prepare_graph"):
        _owned(tm, d, v)
    with pytest.raises(NotImplementedError, match="counts-only"):
        tm.prepare_graph_counts(d["species"], d["system"], {}, d["S"], v)
    with pytest.raises(NotImplementedError, match="cell list"):
        tm.set_cell_list({})
    with pytest.raises(ValueError, match="int32"):
        tm.prepare_graph(d["species"].long(), d["system"], d["sender"], d["receiver"], d["images"], d["S"], v)


@pytest.mark.parametrize("where", ["mps", "cpu"])
def test_metal_owned_graph_validates_geometry(tm, where):
    d = _inputs(tm, _structures()[:1], where)
    v = next_graph_version()
    tm.prepare_graph_search(d["pos"], d["species"], d["system"], d["cells"], d["pbc"], d["S"], v)
    pos = d["pos"].clone()
    pos[5] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite position for atom 5"):
        _owned(tm, dict(d, pos=pos), v)
    s, r = 0, int(torch.nonzero(torch.linalg.norm(d["pos"].cpu() - d["pos"].cpu()[0], dim=1) < 2.0)[1])
    pos = d["pos"].clone()
    pos[r] = pos[s]
    with pytest.raises(RuntimeError, match="coincident atoms|too small"):
        _owned(tm, dict(d, pos=pos), v)
    _compare(_owned(tm, d, v), _explicit(tm, d, -1), 2e-5)  # usable again after the error


def test_metal_relax_driver_uses_device_graph(tm, monkeypatch):
    """The relax driver builds its skin graph with the GPU search and gives it to the engine."""
    from turbomace.relax import FIRE, Relaxation

    atoms = _structures()[0]
    calls = []
    orig = type(tm).prepare_graph_search

    def spy(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(type(tm), "prepare_graph_search", spy)
    ours = Relaxation(tm, optimizer=FIRE()).run(atoms.copy(), fmax=1e-6, steps=8)
    assert calls
    monkeypatch.setenv("TM_METAL_GRAPH", "0")
    host = Relaxation(tm, optimizer=FIRE()).run(atoms.copy(), fmax=1e-6, steps=8)
    np.testing.assert_allclose(ours.atoms.positions, host.atoms.positions, atol=1e-4)
    assert abs(ours.energy - host.energy) < 1e-3
