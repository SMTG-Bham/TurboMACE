"""One process per capacity arm. Sample total CUDA memory, including native allocations."""
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import traceback

import numpy as np
import torch
from ase.build import bulk
from ase.stress import full_3x3_to_voigt_6_stress
from bench.ase_overhead import srtio3
import turbomace as tm
from turbomace.ase import TurboMACECalculator

mode, n, tile = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if mode not in {"ase", "zero", "counts", "oxide"} or n <= 0 or tile <= 0:
    raise ValueError("Expected ase/zero/counts/oxide and positive cell and tile counts")
stream = int(os.environ["TM_H_STREAM_FWD"])
small = n < 100
si = mode != "oxide"
ref = Path(os.environ["CAP_REF"])
gpu = torch.cuda.get_device_name()
free, total = torch.cuda.mem_get_info()
print("CAP_CORE", tm._core.__file__, gpu, free, total, flush=True)
assert "A100" in gpu and total > 75 * 2**30
meta = dict(mode=mode, cells=n, stream=stream, tile=tile, device=gpu, total_bytes=total,
            initial_free_bytes=free, status="error", sampled_peak_bytes=total-free, samples=0)
done = threading.Event()


def sample():
    try:
        while not done.wait(0.01):
            free, total = torch.cuda.mem_get_info()
            meta["sampled_peak_bytes"] = max(meta["sampled_peak_bytes"], total - free)
            meta["samples"] += 1
    except Exception as exc:
        meta["sampler_error"] = repr(exc)


def run():
    a = bulk("Si", "diamond", a=5.43, cubic=True)*n if si else srtio3(n)
    meta["atoms"] = len(a)
    model = tm.load(str(Path(os.environ["MODEL_DIR"])/"mp0_medium.tmace"),
                    device="cuda", precision="fp32", spline_tol=1.e-7)
    eng = model.engine
    settings = dict(host_offload=1, regen_edges=1, tile_geometry=1, keep_tiles=0,
                    lazy_tile_lists=1, node_virial=0, tile_rows=tile, regrow_tiles=0)
    for k, v in settings.items():
        setattr(eng, k, type(getattr(eng, k))(v))
    torch.cuda.reset_peak_memory_stats()
    for step in range(2 if small and not si else 1):
        if not si:
            a.positions[0, 1] += .0005
        t = time.monotonic()
        if mode in ("ase", "zero"):
            a.calc = TurboMACECalculator(model, skin="auto" if mode == "ase" else 0.)
            if os.getenv("STORED_ASE") == "1":
                a.calc._large_cuda_search = lambda n: False
            out = dict(forces=a.get_forces(), stress=a.get_stress(), energy=np.asarray(a.get_potential_energy()))
        else:
            out = dict(model.compute(a, forces=True, stress=True, max_atoms=len(a)))
            if si:
                out = dict(energy=np.asarray(out["energy"]), forces=out["forces"],
                           stress=full_3x3_to_voigt_6_stress(out["stress"]))
        torch.cuda.synchronize()
        dt = time.monotonic()-t
        report = dict(eng.memory_report())
        meta.update(step=step, elapsed=dt, atom_s=len(a)/dt,
                    report={k:report[k] for k in ("node_arena_used", "host_offload_pinned",
                    "host_offload_streamed", "device_used", "graph_counts_only", "regen_active",
                    "tile_rows_active", "graph", "n_edges", "cell_list", "graph_edges_kept")})
        meta["sampled_peak_bytes"] = max(meta["sampled_peak_bytes"], report["device_used"])
        assert all(np.isfinite(v).all() for v in out.values())
        meta.update(energy=float(np.asarray(out["energy"]).item()), stress=np.asarray(out["stress"]).tolist(),
                    force_abs_max=max(abs(float(np.min(out["forces"]))), abs(float(np.max(out["forces"])))))
        assert np.shape(out["forces"]) == (len(a), 3)
        print("MEM_REPORT", json.dumps(report),flush=True)
        if os.getenv("STORED_ASE") != "1":
            assert report["graph_counts_only"] == report["regen_active"] == 1 and eng.host_offload_active
        if stream:
            assert report["host_offload_streamed"] > 0
        if si:
            assert meta["force_abs_max"] < 1.e-4
        if small:
            f = ref / f"{'si' if si else 'oxide'}-{n}-{step}.npz"
            if mode == "counts" or (not si and not stream):
                np.savez(f, **out)
            else:
                with np.load(f) as baseline:
                    assert set(out) == set(baseline.files)
                    for k, v in out.items():
                        np.testing.assert_array_equal(v, baseline[k])
                print("CAP_EXACT", mode, step, flush=True)
    meta["status"] = "ok"


worker = threading.Thread(target=sample, daemon=True)
worker.start()
t0 = time.monotonic()
try:
    run()
except Exception as exc:
    meta["error"] = repr(exc)
    if any(s in str(exc).lower() for s in ("out of memory", "oom", "allocation failed")):
        meta["status"] = "oom"
    traceback.print_exc()
finally:
    done.set()
    worker.join(timeout=1)
    meta.update(total_s=time.monotonic()-t0, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch_peak_bytes=torch.cuda.max_memory_allocated(), torch_reserved_peak_bytes=torch.cuda.max_memory_reserved())
    print("CAP_RESULT", json.dumps(meta), flush=True)
sys.exit(0 if meta["status"] == "ok" else 1)
