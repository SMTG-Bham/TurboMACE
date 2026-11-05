"""A/B of the embedding front-end/engine changes (#23). Parent alternates variants in rounds (subprocesses).

python ab.py [rounds] [variant_model]          (parent)
python ab.py child <variant_model> <reps>      (child: prints one line per case "case ms")
"""
import json, os, subprocess, sys, time, statistics as st
AFF = os.sched_getaffinity(0)  # saved before numpy/torch load OpenMP (children get the full set)
if len(sys.argv) > 1 and sys.argv[1] == "child":  # the module environment resets it to 1
    os.environ["OMP_NUM_THREADS"] = os.environ.get("AB_THREADS", "16")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base"
RUN = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh"


def child(variant, reps):
    print("threads", os.environ["OMP_NUM_THREADS"], "affinity", len(os.sched_getaffinity(0)), file=sys.stderr)
    print(f"aff/{len(os.sched_getaffinity(0))} 0", flush=True)
    import torch
    from ase.build import bulk
    import turbomace
    from turbomace.neighbors import build_graph
    from turbomace.ase import TurboMACECalculator
    OTHER = {"omat": "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace",
             "off": "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/models/off_small.tmace"}
    path = OTHER.get(variant) or os.path.join(HERE, f"{variant}_prod.tmace")
    cases = os.environ.get("CASES", "cpu/fp64/512,cpu/fp32/512,cuda/fp64/64,cuda/fp32/64,cuda/fp64/3000,cuda/fp32/3000")

    def structure(n, seed=0):
        if variant == "omat":
            sys.path.insert(0, os.path.join(WT, "bench"))
            from memory_breakdown import perovskite
            return perovskite(round((n / 5) ** (1 / 3)), seed)
        if variant == "off":
            from ase import Atoms
            k = max(1, round((n / 3) ** (1 / 3)))
            w = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=np.eye(3) * 3.1, pbc=True)
            a = w * (k, k, k)
            a.rattle(0.05, seed=seed)
            return a
        a0 = bulk("C", "diamond", a=3.57, cubic=True)
        k = max(1, round((n / 8) ** (1 / 3)))
        a = a0 * (k, k, max(1, round(n / (8 * k * k))))
        rng = np.random.default_rng(seed)
        a.set_atomic_numbers(rng.choice([1, 6, 7, 8], size=len(a)))
        a.rattle(0.05, seed=seed)
        a.info["charge"] = 1
        a.info["spin"] = 2
        return a

    def med(f, warm=5):
        for _ in range(warm):
            f()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
        return st.median(ts) * 1e3

    for case in cases.split(","):
        dev, prec, n = case.split("/")
        model = turbomace.load(path, device=dev, precision=prec)
        at = structure(int(n))
        g = build_graph([at], model.r_max, model.species_of)[0]
        g.version = turbomace.next_graph_version()
        feats = {"total_charge": np.array([1.0]), "total_spin": np.array([2.0])} if variant not in OTHER else None
        if dev == "cuda":
            T = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device="cuda").contiguous()  # noqa: E731
            pos, sp, sy = T(g.positions, torch.float64), T(g.species, torch.int32), T(g.system, torch.int32)
            snd, rcv, sh = T(g.sender, torch.int32), T(g.receiver, torch.int32), T(g.shifts, torch.float64)
            ft = {k: torch.as_tensor(v) for k, v in feats.items()} if feats else None

            def call():
                model.compute_torch(pos, sp, sy, snd, rcv, sh, 1, g.version, True, True, ft)
                torch.cuda.synchronize()
            print(f"{case}/torch {med(call):.4f}", flush=True)
        else:
            print(f"{case}/graph {med(lambda: model.compute_graph(g, True, True, features=feats)):.4f}", flush=True)
        if int(n) <= 600:
            at.calc = TurboMACECalculator(model)
            rng = np.random.default_rng(1)

            def step():
                at.positions += 1e-4 * rng.standard_normal((len(at), 3))
                at.get_forces(); at.get_stress()
            print(f"{case}/ase {med(step):.4f}", flush=True)


VARIANTS = {
    "base": (BASE, {}),
    "new": (WT, {}),
    "new-noemb": (WT, {"TM_EMB_SYSTEM": "0"}),
    "new-nograph": (WT, {"TM_INPUT_GRAPH": "0"}),
}

if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], int(sys.argv[3]))
        sys.exit()
    rounds = int(sys.argv[1]); variant = sys.argv[2] if len(sys.argv) > 2 else "embedding"
    reps = os.environ.get("REPS", "20")
    names = os.environ.get("VARS", ",".join(VARIANTS)).split(",")
    res = {}
    for r in range(rounds):
        for name in (names if r % 2 == 0 else names[::-1]):
            tree, env = VARIANTS[name]
            out = subprocess.run(["bash", RUN, tree, "python", os.path.abspath(__file__), "child", variant, reps],
                                 env={**os.environ, **env}, capture_output=True, text=True,
                                 preexec_fn=lambda: os.sched_setaffinity(0, AFF))
            for line in out.stdout.splitlines():
                parts = line.split()
                if len(parts) == 2 and "/" in parts[0]:
                    res.setdefault(parts[0], {}).setdefault(name, []).append(float(parts[1]))
            if out.returncode:
                print(name, "FAILED", out.stderr[-2000:], flush=True)
        print(f"round {r} done", flush=True)
    print(f"{'case':28s}" + "".join(f"{n:>14s}" for n in names))
    for case, d in res.items():
        print(f"{case:28s}" + "".join(f"{st.median(d[n]) if n in d else float('nan'):14.3f}" for n in names))
    print(json.dumps(res))
