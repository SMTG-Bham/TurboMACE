"""extent_check.py -- the multi-block extent kernel (TM_NL_EXTENT_MB) on batches above 4096 atoms against the torch
chain (TM_NL_EXTENT_KERNEL=0): the same search edges. Run under compute-sanitizer (racecheck, memcheck)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from turbomace.neighbors import batched_neighbor_list

dev = torch.device("cuda")
for ats in ([c60() for _ in range(80)], [cluster((6, 6, 6)) for _ in range(5)], [slab((4, 4, 4)) for _ in range(14)]):
    counts = np.array([len(a) for a in ats])
    pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), dtype=torch.float64, device=dev).contiguous()
    cells = np.ascontiguousarray(np.stack([a.cell.array for a in ats]), dtype=np.float64)
    pbc = np.stack([a.pbc for a in ats]).astype(bool)
    system = torch.as_tensor(np.repeat(np.arange(len(ats)), counts), device=dev)
    f = lambda: batched_neighbor_list(pos, cells, pbc, 6.0, system, len(ats), compact=True, trusted_system=True,
                                      with_system=False)
    a = f()
    os.environ["TM_NL_EXTENT_KERNEL"] = "0"
    b = f()
    del os.environ["TM_NL_EXTENT_KERNEL"]
    same = all(torch.equal(x, y) for x, y in zip((a[0], a[1], a[3]), (b[0], b[1], b[3])))
    print(f"{int(counts.sum())} atoms, {len(ats)} systems: edges equal {same}", flush=True)
    assert same
