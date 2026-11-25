"""meas.py TAG PREC CASES (copied from cuda-host-calls-2026-11-16; prints MEAS_JSON lines only) -- per-call ms, variants interleaved over rounds (median and min of rounds).
compute(atoms) default / forced GPU list / forced host list; ASE calculate (reset, unchanged atoms), ASE moved (rattle
1e-3 per call, skin list reused), ASE through atoms.get_forces() (ASE's own caching, moved atoms), ASE skin=0; each
A/B switch of #104 as a variant with the switch off; the engine alone (prepared graph, event timed).
ONLY=a,b limits the variants; ROUNDS and NCALL set the repeats. A case that is a list of structures times compute() only."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import turbomace, turbomace.model as M
from turbomace.neighbors import batched_neighbor_list
from turbomace._graph_version import next_graph_version
from turbomace.ase import TurboMACECalculator

tag, prec = sys.argv[1], sys.argv[2]
sizes = sys.argv[3].split(",")
ROUNDS = int(os.environ.get("ROUNDS", "9"))
NCALL = int(os.environ.get("NCALL", "60"))
ONLY = [v for v in os.environ.get("ONLY", "").split(",") if v]
tm = turbomace.load(TMACE, device="cuda", precision=prec)
dev = torch.device("cuda")
res = []
PROPS = ["energy", "forces", "stress"]


def with_thr(thr, f):
    def g():
        old = M._CUDA_NL_MIN_ATOMS
        M._CUDA_NL_MIN_ATOMS = thr
        try:
            f()
        finally:
            M._CUDA_NL_MIN_ATOMS = old
    return g


def with_env(name, value, f):  # an A/B switch read on every call
    def g():
        os.environ[name] = value
        try:
            f()
        finally:
            del os.environ[name]
    return g


for n in sizes:
    at = case(n)
    single = not isinstance(at, list)
    N = len(at) if single else sum(len(x) for x in at)
    out = dict(tag=tag, prec=prec, atoms=N, case=str(n))
    V = {}
    fc = lambda: tm.compute(at, forces=True, stress=True)
    V["compute"] = fc
    V["compute_gpunl"] = with_thr(0, fc)
    V["compute_cpunl"] = with_thr(10 ** 9, fc)
    # the same call with an unrelated variable set and removed: what the switches' own bookkeeping costs
    V["compute_envctl"] = with_env("TM_E2E104_CONTROL", "0", fc)
    V["compute_noviews"] = with_env("TM_IO_VIEWS", "0", fc)
    V["compute_gpunl_noext"] = with_env("TM_NL_HOST_EXTENT", "0", V["compute_gpunl"])
    if single:
        calc = TurboMACECalculator(tm)

        def ase_same():
            calc.reset()
            calc.calculate(at, properties=PROPS)
        V["ase"] = ase_same
        V["ase_envctl"] = with_env("TM_E2E104_CONTROL", "0", ase_same)
        V["ase_nosnap"] = with_env("TM_ASE_SNAPSHOT", "0", ase_same)
        V["ase_noviews"] = with_env("TM_IO_VIEWS", "0", ase_same)
        calc2 = TurboMACECalculator(tm)
        at2 = at.copy()
        rng = np.random.default_rng(0)
        base = at.positions.copy()

        def ase_moved():
            at2.positions = base + rng.normal(scale=1e-3, size=base.shape)
            calc2.reset()
            calc2.calculate(at2, properties=PROPS)
        V["ase_moved"] = ase_moved
        calc4 = TurboMACECalculator(tm)
        at4 = at.copy()
        at4.calc = calc4

        def ase_getf():  # what an ASE optimiser or MD step does
            at4.positions = base + rng.normal(scale=1e-3, size=base.shape)
            at4.get_potential_energy()
            at4.get_forces()
        V["ase_getf"] = ase_getf
        V["ase_getf_envctl"] = with_env("TM_E2E104_CONTROL", "0", ase_getf)
        V["ase_getf_nosnap"] = with_env("TM_ASE_SNAPSHOT", "0", ase_getf)
        calc3 = TurboMACECalculator(tm, skin=0.0)

        def ase_skin0():
            calc3.reset()
            calc3.calculate(at, properties=PROPS)
        V["ase_skin0"] = ase_skin0
    if ONLY:
        V = {k: f for k, f in V.items() if k in ONLY}
    for f in V.values():
        for _ in range(15):
            f()
    torch.cuda.synchronize()
    R = {k: [] for k in V}
    for r in range(ROUNDS):
        for k, f in V.items():
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(NCALL):
                f()
            torch.cuda.synchronize()
            R[k].append(1e3 * (time.perf_counter() - t) / NCALL)
    for k in V:
        out[k] = statistics.median(R[k])
        out[k + "_min"] = min(R[k])
    if single:  # engine alone, prepared graph, GPU time from events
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
        call = lambda: tm.compute_torch(pos, species, sys32, None, None, None, 1, ver, forces=True, virial=True, cells=cell)
        for _ in range(20):
            call()
        torch.cuda.synchronize()
        g = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            torch.cuda._sleep(int(3e8))
            e0.record()
            for _ in range(200):
                call()
            e1.record()
            torch.cuda.synchronize()
            g.append(e0.elapsed_time(e1) / 200)
        out["engine"] = statistics.median(g)
        for k_ in ("compute", "ase"):
            if k_ in out:
                out["gap_" + k_] = out[k_] / out["engine"]
    print("MEAS_JSON " + json.dumps(out), flush=True)
    res.append(out)
# (ab.sh collects the MEAS_JSON lines)
os._exit(0)
