"""Stored and counts-only lists, changing system count and requesting virials lazily."""
import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_CHILD = r"""
import numpy as np
import torch
import sys
from ase.build import bulk
from support.helpers import make_model
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import batched_neighbor_list

model = load(export_model(make_model(seed=3)), device="cuda", precision=sys.argv[2])
model.engine.tile_rows = 0
model.engine.regen_edges = 0
out = {}


def system(z, seed):
    a = bulk("C", "diamond", a=3.57, cubic=True) * (1, 1, z)
    a.set_atomic_numbers(np.resize([8, 1, 6, 6, 1], len(a)))
    a.rattle(.05, seed=seed)
    a.cell[1, 0] += .11 * seed
    a.positions[0] += a.cell[1]
    return a


# The same number of atoms, with interleaved species and overlapping systems.
a, b, single = system(2, 1), system(2, 2), system(4, 3)
steps = ([a, b], [single], [b, a])


def evaluate(ats, counts):
    ns = len(ats)
    pos = torch.as_tensor(np.concatenate([s.positions for s in ats]), device="cuda")
    cell = torch.as_tensor(np.stack([s.cell.array for s in ats]), device="cuda")
    pbc = torch.as_tensor(np.stack([s.pbc for s in ats]), device="cuda")
    species = torch.as_tensor(model.species_of(np.concatenate([s.numbers for s in ats])), device="cuda")
    idx = torch.as_tensor(np.repeat(np.arange(ns), [len(s) for s in ats]), device="cuda")
    sys32 = idx.int()
    cells = {} if counts else None
    edges = batched_neighbor_list(pos, cell, pbc, model.r_max + .5, idx, ns, compact=True,
                                  cells=cells, counts_only=counts)
    version = next_graph_version()
    if counts:
        assert all(edge is None for edge in edges)
        ne = cells["n_edges"]
        model.prepare_graph_counts(species, sys32, cells, ns, version)
    else:
        sender, receiver, _, shifts = edges
        ne = len(sender)
        model.prepare_graph(species, sys32, sender, receiver, shifts, ns, version)
    assert 0 < ne <= 1 << 19
    rep = model.engine.memory_report()
    assert rep["n_edges"] == ne and rep["graph_counts_only"] == int(counts)
    seen = {}
    # The first call omits the virial. The second has to construct sys_edges.
    for virial in (False, True, True, False):
        result = model.compute_torch(pos, species, sys32, None, None, None, ns, version,
                                     cells=cell, forces=True, virial=virial, node_energy=True)
        assert ("dE_dstrain" in result) == virial
        assert {"forces", "energy", "node_energy"} <= result.keys()
        assert result["energy"].numel() == ns
        for key, t in result.items():
            val = t.cpu().numpy()
            assert np.isfinite(val).all(), key
            label = ("virial/" if virial else "forces/") + key
            if label in seen:
                np.testing.assert_array_equal(val, seen[label], err_msg=label)
            seen[label] = val
    rep = model.engine.memory_report()
    assert rep["tile_rows_active"] == 0 and rep["graph_counts_only"] == 0
    assert np.any(seen["virial/dE_dstrain"])
    return seen


for counts in (False, True):
    for step, ats in enumerate(steps):
        for key, value in evaluate(ats, counts).items():
            tag = f"{step}/{key}"
            if counts:
                np.testing.assert_array_equal(value, out[tag], err_msg=tag)
            else:
                out[tag] = value

# Authentic domain graph and mask from the existing one-rank halo test.
# Its helper resets the halo and owned-row mask before the next batch.
from backends.cuda.test_cuda_halo import _run
from support.halo_helpers import _cell, _graphs

_, domain = _graphs(_cell(), model.r_max, model.species_of)
got, calls = _run(model, domain, next_graph_version(), halo=True)
assert calls and domain["N"] > domain["n_own"]
for key, value in got.items():
    if key == "node_energy":
        value = value[:domain["n_own"]]
    assert np.isfinite(value).all()
    out[f"domain/{key}"] = value
for key, value in evaluate(steps[0], False).items():
    np.testing.assert_array_equal(value, out[f"0/{key}"], err_msg=f"after halo/{key}")
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["mixed", "fp64"])
def test_lazy_single_system_transition(tmp_path, precision):
    """Compare the per-call scratch path with the retained-scratch identity shortcut."""
    answers = []
    for keep in ("0", "1"):
        path = tmp_path / f"graph-{keep}.npz"
        # Force the virial reduction to consume sys_edges even at small S=1.
        env = python_env({"TM_DEVICE_GRAPH_EDGES": "1", "TM_GRAPH_SCRATCH": keep,
                          "TM_DVEC_VIR": "0", "TM_TAIL_SMALL": "0", "TM_FORCES_WARP": "0",
                          "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_HALO_OVERLAP": "2"})
        run_python(_CHILD, path, precision, cwd=ROOT, env=env, timeout=600)
        with np.load(path) as results:
            answers.append(dict(results))
    assert answers[0].keys() == answers[1].keys()
    for key in answers[0]:
        np.testing.assert_array_equal(answers[0][key], answers[1][key], err_msg=key)


_WIDE = r"""
import os
import sys
import numpy as np
import torch
from ase.build import bulk
from support.helpers import make_model
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import batched_neighbor_list

keep = os.environ["TM_GRAPH_SCRATCH"] == "1"
program = export_model(make_model(seed=3))
model = load(program, device="cuda", precision="mixed")
model.engine.tile_rows = 0
model.engine.regen_edges = 0
atoms = bulk("C", "diamond", a=3.57, cubic=True) * 10
atoms.set_atomic_numbers(np.resize([8, 1, 6, 6, 1], len(atoms)))
atoms.rattle(.01, seed=3)
pos = torch.as_tensor(atoms.positions, device="cuda")
cell = torch.as_tensor(atoms.cell.array[None], device="cuda")
pbc = torch.as_tensor(atoms.pbc[None], device="cuda")
sp = torch.as_tensor(model.species_of(atoms.numbers), device="cuda")
idx = torch.zeros(len(atoms), dtype=torch.int64, device="cuda")
sy = idx.int()
args = pos, cell, pbc, model.r_max + .3, idx, 1
sn, rc, _, sh = batched_neighbor_list(*args, compact=True)
assert 1 << 19 < len(sn) <= 1 << 23


def check(tm, ne, wide=False):
    rep = tm.engine.memory_report()
    assert rep["n_edges"] == ne and rep["graph_scratch_wide"] == int(wide)
    if wide or (keep and ne <= 1 << 19):
        # The retained device sort has two int32 arrays at least as long as the list.
        assert rep["graph_scratch"] >= 8 * ne
    else:
        assert rep["graph_scratch"] == 0


out = {}
for stream in (torch.cuda.current_stream(), torch.cuda.Stream()):
    with torch.cuda.stream(stream):
        v = next_graph_version()
        model.prepare_graph(sp, sy, sn, rc, sh, 1, v, positions=pos)
        check(model, len(sn), keep)
        result = model.compute_torch(pos, sp, sy, None, None, None, 1, v, cells=cell,
                                     forces=True, virial=True)
        for key in ("energy", "forces", "dE_dstrain"):
            value = result[key].cpu().numpy()
            assert np.isfinite(value).all()
            if key in out:
                np.testing.assert_array_equal(value, out[key], err_msg=key)
            out[key] = value
        check(model, len(sn), keep)

# The same list as counts only must relinquish the wide buffers.
cells = {}
batched_neighbor_list(*args, compact=True, cells=cells, counts_only=True)
# Rejection after the scan must invalidate the preceding stored graph.
try:
    model.prepare_graph_counts(sp, sy, dict(cells, n_edges=len(sn) + 1), 1, next_graph_version(), positions=pos)
except ValueError as exc:
    assert "degrees sum" in str(exc)
else:
    raise AssertionError("inconsistent count accepted")
assert model._prepared is None and not model._prepared_counts
model.prepare_graph_counts(sp, sy, cells, 1, next_graph_version(), positions=pos)
assert model.engine.memory_report()["graph_counts_only"]
check(model, len(sn))
model.prepare_graph(sp, sy, sn, rc, sh, 1, next_graph_version(), positions=pos)
check(model, len(sn), keep)
model.engine.release_workspace()
check(model, len(sn))
np.savez(sys.argv[1], **out)

if keep:
    # Exercise the dispatch limits without evaluating a large artificial graph.
    del model
    tm = load(program, device="cuda", precision="fp32")

    def probe(n, e, wide=False, systems=1):
        species = torch.zeros(n, dtype=torch.int32, device="cuda")
        system = torch.arange(n, dtype=torch.int32, device="cuda") % systems
        i = torch.arange(e, dtype=torch.int32, device="cuda")
        receiver = i % n
        sender = (receiver + (i // n + 1) * systems) % n
        shifts = torch.zeros((e, 3), dtype=torch.int32, device="cuda")
        tm.prepare_graph(species, system, sender, receiver, shifts, systems, next_graph_version())
        check(tm, e, wide)

    low, high = 1 << 19, 1 << 23
    probe(2048, low)
    probe(2048, low + 1, wide=True)
    # Simulate pressure without exhausting the GPU or changing the graph shape.
    tm.engine.reserve_external = torch.cuda.mem_get_info(0)[1]
    probe(2048, low + 1)
    tm.engine.reserve_external = 0
    probe(2048, low + 1, wide=True)
    probe(2047, low + 1)
    probe(65536, high, wide=True)
    probe(65536, high + 1)
    probe(65537, low + 1)
    probe(4096, low + 1, wide=True)
    probe(4096, low + 1, systems=2)
    tm = load(program, device="cuda", precision="fp64")
    probe(2048, low + 1)
"""


def test_wide_graph_scratch(tmp_path):
    """Check the retained SM80 and SM100 build buffers and compare a real rebuild with per-call scratch."""
    import torch

    if torch.cuda.get_device_capability(0) not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100")
    if torch.cuda.mem_get_info(0)[0] < 4 << 30:
        pytest.skip("needs 4 GiB free for the largest graph and the scratch retention margin")
    answers = []
    for keep in ("0", "1"):
        path = tmp_path / f"wide-{keep}.npz"
        env = python_env({"TM_DEVICE_GRAPH_EDGES": "1", "TM_GRAPH_SCRATCH": keep, "TM_MORTON": "1",
                          "TM_DVEC_VIR": "0", "TM_TAIL_SMALL": "0", "TM_FORCES_WARP": "0",
                          "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_EDGE_SHARE": "0"})
        run_python(_WIDE, path, cwd=ROOT, env=env, timeout=600)
        with np.load(path) as values:
            answers.append(dict(values))
    for key in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(answers[0][key], answers[1][key], err_msg=key)
