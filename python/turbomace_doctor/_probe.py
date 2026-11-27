"""Probes that import the ``turbomace`` extension. ``turbomace doctor`` runs each in its own subprocess, so a crash,
a hang or a missing driver in one backend is reported and does not stop the others.

    python -m turbomace_doctor._probe ext
    python -m turbomace_doctor._probe metal
    python -m turbomace_doctor._probe hip
    python -m turbomace_doctor._probe smoke DEVICE PRECISION     (DEVICE: cpu, cuda, metal, hip:0)

Each prints one JSON object on the last line of standard output."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from importlib.util import find_spec

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def ext() -> dict:
    out: dict = {}
    import turbomace
    from turbomace import _core, _isa

    out["version"] = turbomace.__version__
    out["cpu_module"] = _isa.cpu.__name__
    out["cpu_isa"] = _isa.name
    out["cpu_modules_built"] = [n for n in ("_core", "_core_v3", "_core_v4") if find_spec("turbomace." + n) is not None]
    out["has_cuda"] = bool(_core.has_cuda)
    out["has_metal"] = bool(_core.has_metal)
    out["has_dispersion"] = bool(_core.has_dispersion)
    out["has_host_dispersion"] = bool(getattr(_core, "has_host_dispersion", False))
    out["num_threads"] = int(_core.num_threads())
    out["blas"] = dict(_core.blas_info())
    out["hip_module"] = find_spec("turbomace._hip") is not None
    if _core.has_cuda:
        for key, fn in (("kernel_cache_dir", "_kernel_cache_dir"), ("nvrtc_library", "_nvrtc_library")):
            try:
                out[key] = getattr(_core, fn)()
            except Exception as e:  # noqa: BLE001 - report, do not stop
                out[key] = f"unavailable: {e}"
        try:
            import torch  # only to count the devices the process sees when torch is installed

            out["cuda_devices_torch"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            pass
    return out


class _Cell:
    def __init__(self, array):
        self.array = array


class _Atoms:
    """The few attributes build_graph reads: no ASE needed."""

    def __init__(self, numbers, positions, cell, pbc):
        import numpy as np

        self.numbers = np.asarray(numbers)
        self.positions = np.asarray(positions, dtype=np.float64)
        self.cell = _Cell(np.asarray(cell, dtype=np.float64))
        self.pbc = np.asarray(pbc, dtype=bool)

    def __len__(self):
        return len(self.numbers)


def smoke(device: str, precision: str) -> dict:
    import numpy as np

    model = os.path.join(DATA, "doctor.tmace")
    ref = os.path.join(DATA, "doctor.json")
    if not (os.path.exists(model) and os.path.exists(ref)):
        return {"status": "skip", "detail": "the smoke-test model is not in this installation"}
    with open(ref) as f:
        case = json.load(f)
    from turbomace import load
    from turbomace.neighbors import build_graph

    t0 = time.perf_counter()
    tm = load(model, device=device, precision=precision)
    at = _Atoms(case["numbers"], case["positions"], case["cell"], case["pbc"])
    g, _cells, _pbcs = build_graph([at], tm.r_max, tm.species_of)
    res = tm.compute_graph(g, forces=True, virial=False)
    t1 = time.perf_counter()
    res2 = tm.compute_graph(g, forces=True, virial=False)  # a second call: the warm one
    t2 = time.perf_counter()
    e = float(np.sum(res["energy"]))
    f = np.asarray(res["forces"], dtype=np.float64).reshape(-1, 3)
    return {"status": "ran", "energy": e, "forces": f.tolist(), "first_call_s": t1 - t0, "second_call_s": t2 - t1,
            "repeatable": bool(np.array_equal(np.asarray(res2["forces"]), np.asarray(res["forces"])))}


def main(argv) -> int:
    try:
        if argv[0] == "ext":
            out = ext()
        elif argv[0] == "metal":
            from turbomace import _core

            out = {"devices": _core.metal_devices()}
        elif argv[0] == "hip":
            from turbomace._hip_backend import load_backend

            backend = load_backend()  # use the same Torch-first runtime loading order as inference
            out = {"runtime_version": backend.runtime_version(),
                   "devices": [backend.device_info(i) for i in range(backend.device_count())]}
        elif argv[0] == "smoke":
            out = smoke(argv[1], argv[2])
        else:
            raise SystemExit(f"unknown probe {argv[0]}")
    except Exception as e:  # noqa: BLE001 - the parent reports it
        out = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    sys.stdout.flush()
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(code)  # a CUDA process can wait for NVRTC threads at exit: the result is already printed
