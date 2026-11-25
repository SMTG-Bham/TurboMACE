"""nlprof.py CASES -- where the host time of the GPU-list compute() goes (cProfile over NCALL calls, GPU list forced),
for periodic cells against structures with a non-periodic axis (the search prepares their bin table on every call)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import cProfile, pstats, io
import turbomace, turbomace.model as M

NCALL = int(os.environ.get("NCALL", "300"))
tm = turbomace.load(TMACE, device="cuda", precision=os.environ.get("PREC", "fp32"))
M._CUDA_NL_MIN_ATOMS = 0
for n in sys.argv[1].split(","):
    at = case(n)
    f = lambda: tm.compute(at, forces=True, stress=True)
    for _ in range(30):
        f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(NCALL):
        f()
    torch.cuda.synchronize()
    wall = 1e3 * (time.perf_counter() - t) / NCALL
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(NCALL):
        f()
    torch.cuda.synchronize()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
    print(f"=== {n}: {len(at)} atoms, {wall:.3f} ms per call (unprofiled)\n" + s.getvalue(), flush=True)
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats("neighbors.py|model.py", 14)
    print(s.getvalue(), flush=True)
os._exit(0)
