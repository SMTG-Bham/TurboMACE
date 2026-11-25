"""graphsync.py KIND REP -- one profiler range (nsys --capture-range=cudaProfilerApi) around NCALL graph builds of a
SrTiO3 REP^3 supercell: KIND ``stored`` (prepare_graph from a GPU list) or ``counts`` (prepare_graph_counts from a
counts-only search, the regen plans' graph). The host syncs and copies inside the range are those of the build; the
wall time per build is printed (synchronised)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import turbomace
from turbomace.neighbors import batched_neighbor_list
from turbomace._graph_version import next_graph_version

kind, rep = sys.argv[1], int(sys.argv[2])
NCALL = int(os.environ.get("NCALL", "5"))
tm = turbomace.load(TMACE, device="cuda", precision="fp32")
dev = torch.device("cuda")
at = sto((rep, rep, rep))
N = len(at)
pos = torch.as_tensor(at.positions, dtype=torch.float64, device=dev).contiguous()
cell = np.ascontiguousarray(at.cell.array[None], dtype=np.float64)
pbc = np.ones((1, 3), dtype=bool)
system = torch.zeros(N, dtype=torch.int64, device=dev)
sys32 = system.to(torch.int32)
species = torch.as_tensor(tm.species_of(at.numbers), device=dev)
cells = {} if kind == "counts" else None
snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, 1, compact=True, cells=cells,
                                       counts_only=kind == "counts", with_system=False)


def build():
    v = next_graph_version()
    if kind == "counts":
        tm.prepare_graph_counts(species, sys32, cells, 1, v, positions=pos)
    else:
        tm.prepare_graph(species, sys32, snd, rcv, sh, 1, v, positions=pos)


for _ in range(3):
    build()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(NCALL):
    build()
torch.cuda.synchronize()
ne = cells["n_edges"] if kind == "counts" else int(snd.numel())
print(f"{kind} {N} atoms {ne} edges: {1e3 * (time.perf_counter() - t) / NCALL:.3f} ms per build", flush=True)
torch.cuda.cudart().cudaProfilerStart()
for _ in range(NCALL):
    build()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
os._exit(0)
