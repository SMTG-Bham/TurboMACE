"""Compare three installed builds of TurboMACE in alternating order on one GPU."""

import argparse
import itertools
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


def worker(model):
    from ase.build import bulk
    import numpy as np
    import turbomace
    from turbomace.neighbors import build_graph

    print(turbomace._core.__file__, file=sys.stderr)
    model = turbomace.load(model, device="cuda", precision="mixed")
    for label in ("normal", "contact"):
        cell = bulk("Si", "diamond", a=5.43 if label == "normal" else 4.2, cubic=True) * 4
        cell.rattle(.02, seed=917)
        if label == "contact":
            delta = cell.positions[1] - cell.positions[0]
            cell.positions[1] = cell.positions[0] + delta * 1.30 / np.linalg.norm(delta)
        g, *_ = build_graph([cell], model.r_max + .015, model.species_of)
        dg = model.device_graph(g)
        frames = cell.positions + np.random.default_rng(83).uniform(-.003, .003, (135, 512, 3))
        for line in sys.stdin:
            if line.strip() == "next":
                break
            assert line.strip() == label
            samples = []
            for frame in frames:
                dg.positions = frame
                t = perf_counter_ns()
                out = model.compute_graph(dg, forces=True, node_energy=True, virial=True)
                samples.append((perf_counter_ns() - t) / 1000)
            assert all(np.isfinite(v).all() for v in out.values())
            print(median(samples[35:]), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


def compare(paths, model):
    workers = []
    try:
        for path in paths:
            env = dict(os.environ, PYTHONPATH=str(path.resolve()) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            workers.append(subprocess.Popen([sys.executable, __file__, model], env=env, text=True,
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        for case in ("normal", "contact"):
            times = [[] for _ in paths]
            rss = [0 for _ in paths]
            for order in [(0, 1, 2)] + list(itertools.permutations(range(3))) * 3:
                for i in order:
                    p = workers[i]
                    print(case, file=p.stdin, flush=True)
                    us, kib = p.stdout.readline().split()
                    times[i].append(float(us))
                    rss[i] = max(rss[i], int(kib))
            for i, p in enumerate(workers):
                print(json.dumps(dict(case=case, path=str(paths[i]), us=times[i][1:],
                                      median=median(times[i][1:]), peak_mib=rss[i]/1024)), flush=True)
                print("next", file=p.stdin, flush=True)
    finally:
        for p in workers:
            p.stdin.close()
            p.wait()
        assert all(p.returncode == 0 for p in workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("--paths", type=Path, nargs=3, help="Three Python roots containing turbomace")
    args = cli.parse_args()
    if args.paths:
        compare(args.paths, args.model)
    else:
        worker(args.model)
