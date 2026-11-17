"""Out-of-memory handling around the CUDA engine and the GPU neighbour list.

torch-sim's autobatchers find their batch size by growing it until torch.cuda.OutOfMemoryError, so an
OOM must have that type and must leave nothing behind for the next, smaller call. A failed cudaMalloc
used to stay recorded as the CUDA runtime's last error: the next neighbour-list launch check reported
it as "neighbour list (assign): out of memory" (a plain RuntimeError, which torch-sim does not back
off on), and the engine's own post-launch check reported it again on the next successful call.
"""

import numpy as np
import pytest
import torch
from ase.build import bulk

import turbomace._core as core
from turbomace import neighbors

needs_cuda = pytest.mark.skipif(not (core.has_cuda and torch.cuda.is_available()),
                                reason="needs CUDA build and device")


@pytest.mark.cuda
@needs_cuda
def test_neighbor_list_and_engine_work_after_engine_oom():
    """The torch-sim memory probe in miniature: the engine runs out of memory on a large batch, memory
    is freed, and the next neighbour list and engine call on a small system give the same results as
    before the OOM.

    What the engine guarantees after the failure (#371): the next call chooses its plan (tile rows,
    host offload, checkpointing, kept tiles, tiled geometry, the conv gH buffer) from the memory free
    at that call, as a freshly loaded engine does, not the plan chosen while memory was short. With the
    same plan the results are bit-identical; different plans agree only to rounding (the 1024-row
    tiles the failed call chose moved forces by up to 3e-16 eV/A and the virial by 9e-15 eV, energy
    unchanged, at 2.6 times the time per call). So the graph version that failed is run again with
    memory free and must use the plan a fresh engine uses and give its results bit for bit. The fresh
    engine runs first and is deleted before that call, so both see the same free memory, whatever the
    card's size (the memory held during the failure is sized from the free memory too)."""
    from support.helpers import make_model
    from turbomace import load, next_graph_version
    from turbomace.export.mace_export import export_model

    dev = torch.device("cuda")
    program = export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))
    pbc = torch.ones((1, 3), dtype=torch.bool)

    def graph(atoms):
        pos = torch.as_tensor(atoms.positions, device=dev)
        cell = torch.as_tensor(np.array(atoms.cell), device=dev)[None]
        sysi = torch.zeros(len(atoms), dtype=torch.int64, device=dev)
        mapping, _, sh = neighbors.cuda_neighbor_list(pos, cell, pbc, 4.5, sysi)
        species = torch.ones(len(atoms), dtype=torch.int32, device=dev)  # all carbon (index 1)
        shifts = (sh.to(torch.float64) @ cell[0]).contiguous()
        return mapping, (pos, species, sysi.to(torch.int32), mapping[0].to(torch.int32).contiguous(),
                         mapping[1].to(torch.int32).contiguous(), shifts, 1)

    small = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    small.rattle(0.05, seed=1)
    big = bulk("C", "diamond", a=3.57, cubic=True) * (14, 14, 14)
    big.rattle(0.05, seed=0)
    tm = load(program, device="cuda")
    map_ref, args = graph(small)
    ref = tm.compute_torch(*args, version=next_graph_version())
    _, big_args = graph(big)
    torch.cuda.synchronize()

    free, _ = torch.cuda.mem_get_info()
    hog = torch.empty(int(free - (32 << 20)), dtype=torch.uint8, device=dev)  # leave 32 MB
    failed = next_graph_version()
    try:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            tm.compute_torch(*big_args, version=failed)
            torch.cuda.synchronize()
    finally:
        del hog
        torch.cuda.empty_cache()

    mapping, args = graph(small)  # used to fail: "neighbour list (assign): out of memory"
    assert torch.equal(mapping, map_ref)

    def plan(model):
        e = model.engine
        return (e.memory_report()["tile_rows_active"], e.host_offload_active, e.checkpoint_active,
                e.tile_lists_lazy, e.geometry_tiled, e.conv_ghbuf_active)

    fresh_model = load(program, device="cuda")
    fresh = fresh_model.compute_torch(*big_args, version=next_graph_version())
    fresh_plan = plan(fresh_model)
    del fresh_model
    torch.cuda.empty_cache()
    again = tm.compute_torch(*big_args, version=failed)
    # (tile rows, host offload, checkpoint, lazy tile lists, tiled geometry, gH buffer): before #371 the
    # recovered engine kept (1024, True, ...) from the failed call
    assert plan(tm) == fresh_plan
    for key in ("energy", "forces", "dE_dstrain"):
        assert torch.equal(again[key], fresh[key]), key
    out = tm.compute_torch(*args, version=next_graph_version())
    for key in ("energy", "forces", "dE_dstrain"):
        assert torch.allclose(out[key], ref[key], rtol=0, atol=1e-10), key
