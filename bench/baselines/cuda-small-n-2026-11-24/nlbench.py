"""nlbench.py (from cuda-host-calls-2026-11-16; #502: above 4096 atoms "kernel" is the multi-block extent kernel,
TM_NL_EXTENT_MB, against the torch chain main runs there) -- the GPU neighbour search as the relax/MD drivers call it on a rebuild (positions on the device, host
cells, trusted system index), for batches with a non-periodic axis: ms per search with the extent kernel
(TM_NL_EXTENT_KERNEL unset) and with the torch chain (=0), interleaved rounds. Edges are compared once."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from turbomace.neighbors import batched_neighbor_list

dev = torch.device("cuda")
CUT = 6.5  # MACE-OMAT-0 medium's 6.0 A plus a 0.5 A skin
BATCHES = {
    "16 x 40-atom cluster": [cluster((2, 2, 2)) for _ in range(16)],
    "64 x C60": [c60() for _ in range(64)],
    "256 x C60": [c60() for _ in range(256)],
    "1080-atom cluster": [cluster((6, 6, 6))],
    "8 x 320-atom slab": [slab((4, 4, 4)) for _ in range(8)],
    "1024 x C60": [c60() for _ in range(1024)],
    "16 x 1080-atom cluster": [cluster((6, 6, 6)) for _ in range(16)],
    "64 x 1080-atom cluster": [cluster((6, 6, 6)) for _ in range(64)],
}
ROUNDS, NCALL = 9, 40
for name, ats in BATCHES.items():
    counts = np.array([len(a) for a in ats])
    pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), dtype=torch.float64, device=dev).contiguous()
    cells = np.ascontiguousarray(np.stack([a.cell.array for a in ats]), dtype=np.float64)
    pbc = np.stack([a.pbc for a in ats]).astype(bool)
    system = torch.as_tensor(np.repeat(np.arange(len(ats)), counts), device=dev)

    def search():
        return batched_neighbor_list(pos, cells, pbc, CUT, system, len(ats), compact=True, trusted_system=True,
                                     with_system=False)

    def off():
        os.environ["TM_NL_EXTENT_KERNEL"] = "0"
        try:
            return search()
        finally:
            del os.environ["TM_NL_EXTENT_KERNEL"]

    a, b = search(), off()
    same = all(torch.equal(x, y) for x, y in zip((a[0], a[1], a[3]), (b[0], b[1], b[3])))
    del a, b
    V = {"kernel": search, "torch": off}
    for f in V.values():
        for _ in range(20):
            f()
    R = {k: [] for k in V}
    for _ in range(ROUNDS):
        for k, f in V.items():
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(NCALL):
                f()
            torch.cuda.synchronize()
            R[k].append(1e3 * (time.perf_counter() - t) / NCALL)
    k, t = statistics.median(R["kernel"]), statistics.median(R["torch"])
    print("NLB " + json.dumps(dict(batch=name, atoms=int(counts.sum()), systems=len(ats), torch_ms=t, kernel_ms=k,
                                   change_pct=100 * (k / t - 1), edges_equal=bool(same))), flush=True)
os._exit(0)
