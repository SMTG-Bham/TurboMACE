"""Cost of a CUDA calibration cache hit in a fresh process, by cache directory (#1023).

``autotune`` reads a cached schedule only after fingerprinting the model and the native extension, which it hashes
once per process. This study populates one cache per directory, then times cache hits in fresh processes: the
extension digest, the model fingerprint, the first ``autotune`` hit and a second hit in the same process. Compare a
directory on a shared filesystem with one on node-local storage.

    python -m bench.tune_cache MODEL.tmace --dirs ~/.cache/tm-tune-shared $TMPDIR/tm-tune-local --processes 8
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time


def structure():
    from ase.build import bulk

    return bulk("Si", "diamond", a=5.43, cubic=True) * 4  # 512 atoms


def child(model_path, cache_dir):
    import torch  # noqa: F401  (import order under CUDA)
    from turbomace import _core, load
    from turbomace import _cuda_tune as tune
    from turbomace.ase import TurboMACECalculator

    out = {}
    t0 = time.perf_counter()
    model = load(model_path, device="cuda", precision="fp32")
    out["load_s"] = time.perf_counter() - t0
    st = os.stat(_core.__file__)
    stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    t0 = time.perf_counter()
    tune._binary_digest(_core.__file__, stamp)  # what the first hit pays (lru_cache: later calls are free)
    out["digest_s"] = time.perf_counter() - t0
    out["extension_MB"] = st.st_size / 1e6
    tune._binary_digest.cache_clear()
    t0 = time.perf_counter()
    tune._fingerprint(model.program)
    out["fingerprint_first_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    tune._fingerprint(model.program)
    out["fingerprint_again_s"] = time.perf_counter() - t0
    tune._binary_digest.cache_clear()  # the autotune hit below starts as a fresh process would
    atoms = structure()
    atoms.calc = TurboMACECalculator(model, skin="auto")
    atoms.get_forces()
    for name in ("first", "second"):
        t0 = time.perf_counter()
        report = atoms.calc.autotune(atoms, cache_dir=cache_dir)
        out[f"{name}_hit_s"] = time.perf_counter() - t0
        out[f"{name}_report_s"] = report["seconds"]
        out[f"{name}_cached"] = bool(report["cached"])
    out["schedule"] = report["schedule"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--dirs", nargs="+", default=[])
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(child(*args.child)))
        return 0
    if not args.model or not args.dirs:
        ap.error("model and --dirs are required")
    result = {"model": os.path.basename(args.model), "dirs": {}}
    for d in args.dirs:
        os.makedirs(d, exist_ok=True)
        runs = []
        for i in range(args.processes + 1):  # the first populates the cache (a full calibration)
            p = subprocess.run([sys.executable, "-m", "bench.tune_cache", "--child", args.model, d],
                               capture_output=True, text=True)
            if p.returncode:
                print(p.stderr[-2000:], file=sys.stderr)
                return 1
            r = json.loads(p.stdout.strip().splitlines()[-1])
            r["populate"] = i == 0
            runs.append(r)
            print(d, i, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        hits = [r for r in runs if not r["populate"]]
        summary = {k: statistics.median(r[k] for r in hits)
                   for k in ("digest_s", "fingerprint_first_s", "fingerprint_again_s", "first_hit_s", "second_hit_s",
                             "first_report_s", "second_report_s")}
        summary["all_cached"] = all(r["first_cached"] and r["second_cached"] for r in hits)
        result["dirs"][d] = {"runs": runs, "median": summary}
        print(d, "median", summary, flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
