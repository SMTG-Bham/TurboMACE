"""Child process of tests/backends/cpu/test_cpu_halo.py: each model at each precision with a domain halo, run after a
larger periodic call has left stale data in a new engine's arena (nothing may rely on zeroed memory), then a second
time on the same graph. Prints a JSON line with, per "<name>/<precision>", the SHA-256 of the outputs' bytes
(energy, forces, virial, per-atom energies, both calls) and their deviation from the same engine on the periodic
graph.

    python halo_digest.py '{"models": [[name, path], ...], "precisions": [...], "ghost_edge": [name, ...]}'

The models in "ghost_edge" also run, as "<name>/<precision>/ghost_edge", with one extra edge that gives a ghost row
an incoming edge (the reverse of the first edge with a ghost sender), which the halo contract does not allow; the
outputs then differ from the periodic graph, and only the bytes and the engine's notices matter. The engine's
switches (TM_HALO_PAR, TM_HALO_OVW, TM_SKIP_GHOSTS, OMP_NUM_THREADS, TM_ISA) come from the environment and are read
once per process, which is why this runs in its own process."""

import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:  # as support.ab_runner.IMPORT_TURBOMACE: torch only where turbomace needs its cuBLAS
    import turbomace  # noqa: F401
except ImportError as exc:
    if ".so" not in str(exc):
        raise
    import torch  # noqa: F401
from support.halo_helpers import _cell, _graphs  # noqa: E402


def run(eng, g, version):
    N = g["N"]
    out = [np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)]
    eng.compute(g["pos"], g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                version, True, True, *out)
    return out


def digest(path, precision, ghost_edge):
    import turbomace
    from ase.build import bulk

    tm = turbomace.load(path, device="cpu", precision=precision)
    if os.environ.get("TM_DIGEST_THREADS"):  # the model's own thread count instead of OMP_NUM_THREADS
        tm.num_threads = int(os.environ["TM_DIGEST_THREADS"])
    eng = tm.engine
    # a larger periodic call first: its values stay in the arena the halo call reuses
    big = bulk("C", "diamond", a=3.57, cubic=True) * (4, 4, 4)
    big.set_atomic_numbers(np.random.default_rng(1).choice((1, 6, 8), size=len(big)))
    big.rattle(0.05, seed=2)
    pbig, _ = _graphs(big, tm.r_max, tm.species_of)
    run(eng, pbig, 1)
    atoms = _cell()
    periodic, dom = _graphs(atoms, tm.r_max, tm.species_of)
    ref = run(eng, periodic, 2)
    if ghost_edge:
        e = int(np.flatnonzero(dom["sender"] >= dom["n_own"])[0])
        dom = dict(dom, sender=np.append(dom["sender"], dom["receiver"][e]).astype(np.int32),
                   receiver=np.append(dom["receiver"], dom["sender"][e]).astype(np.int32),
                   shifts=np.zeros((len(dom["sender"]) + 1, 3)))
    tasks = [0]  # threads of the process, seen inside the exchange (Linux): the OpenMP team the call used

    def exchange(reverse, cols, send, recv):
        recv[:] = send
        if os.path.isdir("/proc/self/task"):
            tasks[0] = max(tasks[0], len(os.listdir("/proc/self/task")))

    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 7, exchange)
    h = hashlib.sha256()
    outs = []
    for call in range(2):
        outs = run(eng, dom, 3)
        for a in outs:
            h.update(np.ascontiguousarray(a).tobytes())
    owned = int(eng.owned_rows)
    eng.clear_halo()
    n = dom["n_own"]
    f = outs[1][:n].copy()
    np.add.at(f, dom["owner"], outs[1][n:])
    dev = {"energy": abs(float(outs[3][:n].sum()) - float(ref[0][0])), "forces": float(np.abs(f - ref[1]).max()),
           "virial": float(np.abs(outs[2] - ref[2]).max())}
    return {"sha": h.hexdigest(), "owned_rows": owned, "dev": dev, "fmax": float(np.abs(ref[1]).max()),
            "notices": list(getattr(eng, "notices", ()) or ()), "tasks": tasks[0]}


def main():
    spec = json.loads(sys.argv[1])
    out = {}
    for precision in spec["precisions"]:
        for name, path in spec["models"]:
            out[f"{name}/{precision}"] = digest(path, precision, False)
            if name in spec.get("ghost_edge", ()):
                out[f"{name}/{precision}/ghost_edge"] = digest(path, precision, True)
    print("DIGEST " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
