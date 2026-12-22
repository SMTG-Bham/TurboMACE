"""The drivers' neighbour-list rebuild on CUDA (round 2): each change gives the bits of the path it replaces.

- ``TM_SKIN_TABLE``: the skin reference keeps views of the search's bin table instead of copies.
- ``TM_GRAPH_CHECK``: the device graph build reads its index check with its final copies (one synchronisation)."""

import numpy as np
import pytest
import torch
from ase.build import bulk

from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

DEV = "cuda"


@pytest.fixture(scope="module")
def model():
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(seed=3)), device="cuda", precision="fp64")


def _cells(n, seed=0, pbc=True):
    """``n`` strained, rattled H/C/O diamond cells of 8 and 16 atoms."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = bulk("C", "diamond", a=3.57, cubic=True) * (1 + k % 2, 1, 1)
        a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
        a.set_cell(a.cell.array @ (np.eye(3) + rng.normal(0.0, 0.02, (3, 3))), scale_atoms=True)
        a.rattle(0.05, seed=k)
        a.pbc = pbc
        out.append(a)
    return out


def _tensors(ats):
    pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), device=DEV)
    cell = torch.as_tensor(np.stack([a.cell.array for a in ats]), device=DEV)
    pbc = torch.as_tensor(np.stack([a.pbc for a in ats]), device=DEV)
    sysidx = torch.as_tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats]), device=DEV)
    return pos, cell, pbc, sysidx


def test_skin_reference_reads_the_search_table(model, monkeypatch):
    """With the search's table the reference holds views of its frames and inverses (no copies, no upload): the same
    cells, inverses and fractional positions bit for bit as the copies (``TM_SKIN_TABLE=0``), so the same skin bounds;
    a batch that is not fully periodic copies as before."""
    from turbomace._driver_graph import build_graph
    from turbomace.neighbors import skin_bound

    pos, cell, pbc, sysidx = _tensors(_cells(6, seed=2))
    monkeypatch.setenv("TM_SKIN_TABLE", "0")
    old = build_graph(model, pos, cell, pbc, sysidx, 6, 5.0, ws={})["ref"]
    monkeypatch.delenv("TM_SKIN_TABLE")
    ws = {}
    new = build_graph(model, pos, cell, pbc, sysidx, 6, 5.0, ws=ws)["ref"]
    assert new["mode"] == old["mode"] == "strain"
    assert new["pos"] is None and old["pos"] is not None
    assert new["cell"].untyped_storage().data_ptr() == ws["tab_out"].untyped_storage().data_ptr()
    for k in ("cell", "cinv", "frac"):
        assert torch.equal(new[k], old[k]), k
    gen = torch.Generator(device=DEV).manual_seed(4)
    moved = pos + 0.05 * torch.randn(pos.shape, generator=gen, device=DEV, dtype=pos.dtype)
    strained = cell @ (torch.eye(3, device=DEV, dtype=cell.dtype) + 0.01 * torch.randn((6, 3, 3), generator=gen,
                                                                                         device=DEV, dtype=cell.dtype))
    for c, fixed in ((cell, True), (cell, False), (strained, False)):
        a = skin_bound(moved, c, dict(new), 5.0, fixed_cell=fixed)
        b = skin_bound(moved, c, dict(old), 5.0, fixed_cell=fixed)
        assert torch.equal(a, b), fixed
    ats = _cells(3, seed=3)
    ats[1].pbc = [True, False, True]
    pos, cell, pbc, sysidx = _tensors(ats)
    ref = build_graph(model, pos, cell, pbc, sysidx, 3, 5.0, ws={})["ref"]
    assert ref["mode"] == "strain" and ref["pos"] is not None


GRAPH_SCRIPT = r'''
import sys
import numpy as np
import torch
from support.helpers import make_model
from turbomace import load
from turbomace._driver_graph import build_graph
from turbomace._graph_version import next_graph_version
from turbomace.export.mace_export import export_model
from ase.build import bulk

tm = load(export_model(make_model(seed=3)), device="cuda", precision=sys.argv[2])
rng = np.random.default_rng(0)
ats = []
for k in range(10):
    a = bulk("C", "diamond", a=3.57, cubic=True) * (1 + k % 2, 1, 1)
    a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
    a.rattle(0.05, seed=k)
    ats.append(a)
pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), device="cuda")
cell = torch.as_tensor(np.stack([a.cell.array for a in ats]), device="cuda")
pbc = torch.as_tensor(np.stack([a.pbc for a in ats]), device="cuda")
sysidx = torch.as_tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats]), device="cuda")
species = torch.as_tensor(tm.species_of(np.concatenate([a.numbers for a in ats])), device="cuda")
sys32 = sysidx.to(torch.int32)
g = build_graph(tm, pos, cell, pbc, sysidx, len(ats), tm.r_max + 0.5)
snd, rcv, ish = g["sender"], g["receiver"], g["shifts_idx"]
assert len(snd) >= 256  # the device build
out, errs = {}, []
v = next_graph_version()
tm.prepare_graph(species, sys32, snd, rcv, ish, len(ats), v)
for k, t in tm.compute_torch(pos, species, sys32, None, None, None, len(ats), v, cells=cell).items():
    if torch.is_tensor(t):
        out["valid/" + k] = t.cpu().numpy()
for name in ("receiver", "system", "species"):  # an invalid graph: the host path's error, then a valid one again
    s2, r2, sp2 = snd.clone(), rcv.clone(), species.clone()
    if name == "receiver":
        r2[7] = len(pos) + 5
    elif name == "system":
        r2[3] = int((sysidx != sysidx[snd[3]]).nonzero()[0])
    else:
        sp2[2] = 99
    try:
        tm.prepare_graph(sp2, sys32, s2, r2, ish, len(ats), next_graph_version())
        errs.append("no error")
    except Exception as exc:
        errs.append(type(exc).__name__ + ": " + str(exc))
    assert tm._prepared is None
    v = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, ish, len(ats), v)
    for k, t in tm.compute_torch(pos, species, sys32, None, None, None, len(ats), v, cells=cell).items():
        if torch.is_tensor(t):
            assert np.array_equal(t.cpu().numpy(), out["valid/" + k]), (name, k)
np.savez(sys.argv[1], errs=np.array(errs), **out)
'''


def _run(tmp_path, tag, precision, overrides):
    from support.process_helpers import ROOT, python_env, run_python

    path = tmp_path / f"{tag}-{precision}.npz"
    run_python(GRAPH_SCRIPT, path, precision, cwd=ROOT, env=python_env(overrides), timeout=600)
    return dict(np.load(path))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_graph_check_read_with_the_build(tmp_path, precision):
    """The device build that reads its index check at its end gives the graph, energies and forces of the build that
    reads it first (``TM_GRAPH_CHECK=0``) bit for bit, and an invalid graph (receiver out of range, an edge across two
    systems, an unknown species) the same error; a valid graph prepared afterwards gives the same results again."""
    new = _run(tmp_path, "fold", precision, {"TM_GRAPH_CHECK": "1", "TM_GRAPH_SCRATCH": "1", "TM_SORTED_OFFSETS": "1"})
    if precision == "fp32":
        counted = _run(tmp_path, "counted", precision, {"TM_GRAPH_CHECK": "1", "TM_GRAPH_SCRATCH": "1",
                                                         "TM_SORTED_OFFSETS": "0"})
        for k in new:
            np.testing.assert_array_equal(counted[k], new[k], err_msg=k)
    old = _run(tmp_path, "first", precision, {"TM_GRAPH_CHECK": "0"})
    assert new.keys() == old.keys()
    for k in new:
        assert np.array_equal(new[k], old[k]), k
    assert not any(e == "no error" for e in new["errs"])
