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
    before the OOM. The graph version that failed then gives a fresh engine's results bit for bit: the
    failure drops every memory choice made while memory was short (tiles, host offload, the dE/dH buffer),
    so the next call plans as a freshly loaded engine with the memory now free (#371; before, the tiled
    host-offload plan stayed and forces differed at 1e-16 eV/A)."""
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
    again = tm.compute_torch(*big_args, version=failed)
    fresh_tm = load(program, device="cuda")
    fresh = fresh_tm.compute_torch(*big_args, version=next_graph_version())
    for prop in ("host_offload_active", "conv_ghbuf_active", "geometry_tiled", "checkpoint_active"):
        assert getattr(tm.engine, prop) == getattr(fresh_tm.engine, prop), prop
    for key in ("energy", "forces", "dE_dstrain"):
        assert torch.equal(again[key], fresh[key]), key
    out = tm.compute_torch(*args, version=next_graph_version())
    for key in ("energy", "forces", "dE_dstrain"):
        assert torch.allclose(out[key], ref[key], rtol=0, atol=1e-10), key
