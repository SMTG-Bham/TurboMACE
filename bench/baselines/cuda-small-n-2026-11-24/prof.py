"""prof.py MODE PREC CASES -- profile ranges for nsys (``--capture-range=cudaProfilerApi --cuda-graph-trace=node``).

MODE ``engine``: ``compute_torch`` on a prepared graph (graph replay after warm-up), NCALL calls per case inside one
profiler range. MODE ``compute``: ``tm.compute(atoms)`` (host neighbour list or GPU list as the defaults pick), NCALL
calls. MODE ``stages``: no profiler range, ``TM_PROFILE=1`` stage marks of ``compute`` (printed by the model)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import turbomace
from turbomace.neighbors import batched_neighbor_list
from turbomace._graph_version import next_graph_version

mode, prec = sys.argv[1], sys.argv[2]
sizes = sys.argv[3].split(",")
NCALL = int(os.environ.get("NCALL", "50"))
tm = turbomace.load(TMACE, device="cuda", precision=prec)
dev = torch.device("cuda")
cudart = torch.cuda.cudart()
for n in sizes:
    at = case(n)
    N = len(at)
    if mode == "engine":
        f64 = dict(dtype=torch.float64, device=dev)
        pos = torch.as_tensor(at.positions, **f64).contiguous()
        cell = torch.as_tensor(at.cell.array[None], **f64).contiguous()
        pbc = torch.as_tensor(at.pbc[None], dtype=torch.bool, device=dev)
        system = torch.zeros(N, dtype=torch.int64, device=dev)
        sys32 = system.to(torch.int32)
        species = torch.as_tensor(tm.species_of(at.numbers), device=dev)
        snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, 1, compact=True)
        ver = next_graph_version()
        tm.prepare_graph(species, sys32, snd, rcv, sh.to(torch.int32).contiguous(), 1, ver)
        f = lambda: tm.compute_torch(pos, species, sys32, None, None, None, 1, ver, forces=True, virial=True,
                                     cells=cell)
        print(f"case {n}: {N} atoms, {int(snd.numel())} edges", flush=True)
    else:
        f = lambda: tm.compute(at, forces=True, stress=True)
    for _ in range(20):
        f()
    torch.cuda.synchronize()
    if mode == "stages":  # median wall time of each host stage of the GPU-list path (synchronised marks), us
        import turbomace.model as M
        M._CUDA_NL_MIN_ATOMS = 0
        rows = []
        M._StageMarks.report = lambda self: rows.append(self.rows)
        os.environ["TM_PROFILE"] = "1"
        for _ in range(NCALL):
            f()
        del os.environ["TM_PROFILE"]
        names = [r[0] for r in rows[0]]
        med = {k: statistics.median(r[i][1] for r in rows) * 1e6 for i, k in enumerate(names)}
        print(f"stages {n} ({N} atoms, GPU list): "
              + ", ".join(f"{k} {v:.0f}" for k, v in med.items()) + f"; sum {sum(med.values()):.0f} us", flush=True)
        continue
    cudart.cudaProfilerStart()
    torch.cuda.nvtx.range_push(f"{mode}-{n}")
    for _ in range(NCALL):
        f()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    cudart.cudaProfilerStop()
os._exit(0)
