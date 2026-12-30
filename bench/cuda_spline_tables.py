"""CUDA spline-table choices, growth and host builds, one fresh process per case (#970, #971, #972).

Studies on a random-alloy cell (MACE-MPA-0 or MACE-OMAT-0 medium, fixed element sets):

* ``select`` (#970): the automatic choice against forced cubic (``TM_CUDA_QUINTIC=0`` with a budget that fits),
  forced B-spline (``TM_BSPLINE=1``), forced quintic (``TM_CUDA_QUINTIC=1``) and ``radial="exact"``. The default
  budget is kept for ``auto``. ``--arms`` runs some of them.
  ``--verify-selection`` checks the observed mode and all three outputs against CPU fp64 exact after timing.
* ``grow`` (#971): prepare the first ``n-1`` elements of a set, then call a cell that adds the last one. Incremental
  device reuse (default) against ``TM_TABLE_INCR=0``, with the reused and rebuilt pair counts from ``TM_PROFILE``.
  ``--verify-growth`` checks logical tables and outputs against both a rebuild and a fresh engine before timing.
  Add ``--bspline`` to require B-splines before and after the addition.
* ``host`` (#972): the host builder (``TM_TABLE_DEVICE=0``) against the default device builder, for fresh builds and
  for one added element. Host RSS is reported separately from device memory.
* ``layout`` (#972): compare the parallel host interleave and direct fp32 rows. Check logical table hashes and
  deterministic outputs in separate processes before timing each pair in ABBA order. fp64 is an unchanged control.
* ``grid`` (#1024, following #807): ``TM_GRID_STEPS=3`` against the default interval search on single-element
  crystals (``--structures si64 al256 c512 ...``), in ABBA order with one fresh process per arm.

Each case runs in a child process after a cache warm-up. Verified selection warms each possible receiver. The child reports
load, first-call and steady-state times; the parent samples device memory through NVML (or ``nvidia-smi``; the job's
GPU must not be shared) and parses the table choice, coefficient bytes and build timings from the child's ``TM_PROFILE`` output.

    python -m bench.cuda_spline_tables select MODEL.tmace --verify-selection --sets 2 8 12 30 --precision fp32 fp64 --output OUT.json
    python -m bench.cuda_spline_tables grow MODEL.tmace --sets 8 12 30 --precision fp32 fp64 --output OUT.json
    python -m bench.cuda_spline_tables grow OMAT.tmace --sets 8 --add 3 --output OUT.json   # 7 elements, then Li
    python -m bench.cuda_spline_tables layout MODEL.tmace --sets 2 8 --precision fp32 fp64 --output OUT.json
    python -m bench.cuda_spline_tables host MODEL.tmace --sets 8 12 30 --precision fp32 fp64 --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from uuid import UUID

if __package__:
    from . import cuda_spline_growth as growth
    from . import cuda_spline_layout as layout
    from . import cuda_spline_policy as policy
else:
    import cuda_spline_growth as growth
    import cuda_spline_layout as layout
    import cuda_spline_policy as policy

# Fixed element sets. 8 is the perovskite set of default_spline_budget's docstring; the rest extend it.
SETS = {
    2: (14, 8),                                                   # Si, O: a small cubic case
    8: (38, 56, 20, 22, 40, 72, 41, 8),                           # (Sr,Ba,Ca)(Ti,Zr,Hf,Nb)O3
    12: (38, 56, 20, 22, 40, 72, 41, 8, 12, 13, 14, 26),          # + Mg, Al, Si, Fe
    30: (38, 56, 20, 22, 40, 72, 41, 8, 12, 13, 14, 26,
         1, 3, 5, 6, 7, 9, 11, 15, 16, 17, 19, 24, 25, 27, 28, 29, 30, 50),
}
ARMS = ("auto", "cubic", "bspline", "quintic", "exact")
BIG = 64 << 30  # a budget every table fits in (forced cubic, B-spline and quintic)
HOLD = 0.3      # seconds the child waits after each phase, longer than the sampling interval

_RADIAL = re.compile(r"CUDA radial: (\w+), (\d+) coefficient bytes")
_PAIRS = re.compile(r"spline tables \(device\): (\d+) pair(?:s|\(s\)) \((\d+) reused, (\d+) built\)")
_BSPLINE = re.compile(r"B-spline tables \(device\): .*search ([\d.]+) ms \(\d+ MLP rows\), fill ([\d.]+) ms")
_SEARCH = re.compile(r"spline tables \(device\): (\d+) pair\(s\), (\d+) intervals, (\d+) columns: colmax ([\d.]+) ms, "
                     r"search ([\d.]+) ms, fill ([\d.]+) ms")
_DEVICE = re.compile(r"DEVICE_TABLE (\w+) rows (\d+) bytes (\d+) pairs (\d+) reused (\d+) err (\S+)")
_HOST_TABLE = re.compile(r"HOST_TABLE (\w+) rows (\d+) columns (\d+) bytes (\d+) capacity (\d+) direct ([01])")
_HASH = re.compile(r"TABLE_HASH (\w+) rows (\d+) tables (\d+) err (\S+)")
_LAYOUT = re.compile(r"spline tables: host layout ([\d.]+) ms, upload ([\d.]+) ms")
_HOST = re.compile(r"spline tables: (\d+) pair\(s\) \((\d+) reused, (\d+) segments redone\), (\d+) intervals")
_UPLOAD = re.compile(r"spline tables: (direct fp32 upload|device layout \+ upload) ([\d.]+) ms \((\d+) MB\)")


def cell(numbers, atoms=1536, a=4.1, seed=0):
    """A rattled fcc cell (8 x 8 x 6 conventional cells) with the elements assigned at random, every one present."""
    import numpy as np
    from ase.build import bulk

    reps = {1536: (8, 8, 6), 864: (6, 6, 6), 256: (4, 4, 4)}[atoms]
    at = bulk("Cu", "fcc", a=a, cubic=True) * reps
    rng = np.random.default_rng(seed)
    z = np.array(list(numbers) * (len(at) // len(numbers) + 1))[: len(at)]
    rng.shuffle(z)
    at.set_atomic_numbers(z)
    at.rattle(0.05, seed=seed + 1)
    return at


SINGLE = {"si": ("Si", "diamond", 5.43), "al": ("Al", "fcc", 4.05), "c": ("C", "diamond", 3.567)}


def single(name, seed=0):
    """A rattled single-element crystal named like ``si216`` (diamond Si, fcc Al or diamond C, by atom count)."""
    from ase.build import bulk

    key = name.rstrip("0123456789")
    n = int(name[len(key):])
    symbol, lattice, a = SINGLE[key]
    per = 8 if lattice == "diamond" else 4
    reps = round((n / per) ** (1 / 3))
    if per * reps ** 3 != n:
        raise ValueError(f"{name}: {n} atoms is not a cubic supercell of {lattice} {symbol}")
    at = bulk(symbol, lattice, a=a, cubic=True) * (reps, reps, reps)
    at.rattle(0.02, seed=seed + 1)
    return at


def parse_profile(err: str) -> dict:
    """Table facts from a child's stderr (the last preparation wins; ``tables`` lists every one)."""
    tables = [{"radial": m[1], "bytes": int(m[2])} for m in _RADIAL.finditer(err)]
    out = {"tables": tables}
    if tables:
        out.update(tables[-1])
    pairs = [tuple(int(x) for x in m.groups()) for m in _PAIRS.finditer(err)]
    if pairs:
        out["pairs"], out["reused"], out["built"] = pairs[-1]
    searches = [m.groups() for m in _SEARCH.finditer(err)]
    if searches:
        out["search_ms"] = [float(s[4]) for s in searches]
        out["fill_ms"] = [float(s[5]) for s in searches]
        out["colmax_ms"] = [float(s[3]) for s in searches]
        out["intervals"] = int(searches[-1][1])
    for search, fill in _BSPLINE.findall(err):
        out.setdefault("search_ms", []).append(float(search))
        out.setdefault("fill_ms", []).append(float(fill))
    ups = [m.groups() for m in _UPLOAD.finditer(err)]
    if ups:
        out["upload"] = [{"kind": u[0], "ms": float(u[1]), "MB": int(u[2])} for u in ups]
    if host := _HOST.findall(err):
        out["pairs"], out["reused"], out["segments_redone"], out["intervals"] = map(int, host[-1])
    if layouts := _LAYOUT.findall(err):
        out["conversion"] = [{"layout_ms": float(a), "upload_ms": float(b)} for a, b in layouts]
    if uploads := _HOST_TABLE.findall(err):
        out["host_tables"] = [{"radial": k, "rows": int(r), "columns": int(c), "bytes": int(b),
                               "capacity": int(n), "direct": int(d)} for k, r, c, b, n, d in uploads]
    if hashes := _HASH.findall(err):
        out["table_hashes"] = [{"hash": h, "rows": int(r), "tables": int(t), "error": float(e)}
                               for h, r, t, e in hashes]
    if device := _DEVICE.findall(err):
        out["device_tables"] = [{"radial": k, "rows": int(r), "bytes": int(b), "pairs": int(p),
                                 "reused": int(u), "error": float(e)} for k, r, b, p, u, e in device]
    out["device_build"] = bool(device) or "spline tables (device)" in err
    return out


def _rss_mb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def _peak_rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fingerprints(outputs, atoms):
    """Compare deterministic results including signed zero without copying large force arrays to JSON."""
    import hashlib
    import numpy as np

    result = {}
    for key, shape in growth.output_shapes(atoms).items():
        a = np.ascontiguousarray(outputs.get(key))
        if list(a.shape) != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"invalid {key} in spline verification")
        result[key] = [a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
    return result


def child(spec: dict) -> dict:
    """Run one case in this process (``--child JSON``): times and RSS, phase stamps for the memory sampler."""
    import numpy as np
    import torch  # before the extension under CUDA, see build_tools/README.md
    from turbomace import load

    stamps = {"start": time.time()}
    kw = {"device": "cuda", "precision": spec["precision"]}
    if spec.get("exact"):
        kw["radial"] = "exact"
    if spec.get("budget") is not None:
        kw["spline_mem_budget"] = int(spec["budget"])
    if spec.get("prepare"):
        kw["elements"] = list(spec["prepare"])
    t0 = time.perf_counter()
    tm = load(spec["model"], **kw)
    t_load = time.perf_counter() - t0
    rss_load = _rss_mb()
    stamps["loaded"] = time.time()
    time.sleep(HOLD)  # the sampler sees the retained memory of each phase
    at = single(spec["structure"]) if spec.get("structure") else cell(spec["numbers"], spec["atoms"])
    t0 = time.perf_counter()
    first = tm.compute(at, forces=True, stress=True)
    t_first = time.perf_counter() - t0
    stamps["first"] = time.time()
    rss_first, peak_rss = _rss_mb(), _peak_rss_mb()
    paired = spec.get("growth_arm") or spec.get("layout_arm") or spec.get("selection_arm")
    signatures = _fingerprints(first, len(at)) if spec.get("verify") or paired else None
    time.sleep(HOLD)
    times = []
    for i in range(spec["warmup"] + spec["calls"]):
        t0 = time.perf_counter()
        r = tm.compute(at, forces=True, stress=True)
        np.asarray(r["forces"])
        if i >= spec["warmup"]:
            times.append(time.perf_counter() - t0)
        if spec.get("verify") and _fingerprints(r, len(at)) != signatures:
            raise ValueError("spline verification changed on a repeated call")
    stamps["steady"] = time.time()
    time.sleep(HOLD)
    stamps["end"] = time.time()
    med = statistics.median(times)
    extra = {}
    if paired:
        extra["rss_steady_mb"] = _rss_mb()
        peak_rss = _peak_rss_mb()
        if not spec.get("verify") and _fingerprints(r, len(at)) != signatures:
            raise ValueError("spline outputs changed between first and final timed calls")
        # Hash in the worker, after both the time and memory observations.
        from turbomace import _core
        from bench.suite import _file_hash

        props = torch.cuda.get_device_properties(0)
        extra["source"] = {"model_sha256": _file_hash(spec["model"]), "extension_sha256": _file_hash(_core.__file__),
                           "gpu_uuid": _gpu_uuid(props.uuid), "torch": str(torch.__version__), "cuda": torch.version.cuda}
        if spec.get("selection_arm"):
            extra.update(policy.selection_reference(tm, at, r, props.total_memory))
            extra["accuracy"]["repeat_bitwise_equal"] = True
    return {**extra, "load_s": t_load, "first_s": t_first, "median_ms": 1e3 * med,
            "min_ms": 1e3 * min(times), "max_ms": 1e3 * max(times), "atom_steps_per_s": len(at) / med,
            "energy": float(first["energy"]), "forces": np.asarray(first["forces"]).tolist() if spec.get("keep") else None,
            "rss_load_mb": rss_load, "rss_after_first_mb": rss_first, "peak_rss_mb": peak_rss,
            "atoms": len(at), "stamps": stamps, **({"outputs": signatures} if signatures else {})}


def _gpu_uuid(value):
    """Resolve CUDA ordinal zero to the same physical board for NVML and nvidia-smi."""
    try:
        if isinstance(value, bytes):
            uid = UUID(bytes=value)
        else:
            uid = UUID(str(value).removeprefix("GPU-"))
    except ValueError as exc:
        raise ValueError("cannot identify CUDA device 0 by its GPU UUID") from exc
    if not uid.int:
        raise ValueError("CUDA device 0 has a zero GPU UUID")
    return f"GPU-{uid}"


class Sampler:
    """Device memory used (MiB, with timestamps) every ``ms`` milliseconds: NVML through ctypes when the library
    loads (about 1 ms), else ``nvidia-smi -lms`` (20 ms, which misses short transients)."""

    def __init__(self, ms=1):
        import torch

        # Driver order, scheduler masks and CUDA ordinals need not agree with
        # NVML indices. Never substitute a physical index on a lookup failure.
        props = torch.cuda.get_device_properties(0)
        self.uuid = _gpu_uuid(getattr(props, "uuid", None))
        self.name = props.name
        self.samples = []
        self._stop = threading.Event()
        try:
            self._nvml_init()
            self.method = f"nvml-{ms}ms"
            self.t = threading.Thread(target=self._poll, args=(ms / 1000.0,), daemon=True)
            self.p = None
        except OSError:
            self.method = "nvidia-smi-20ms"
            self.p = subprocess.Popen(["nvidia-smi", "-i", self.uuid, "--query-gpu=timestamp,memory.used",
                                       "--format=csv,noheader,nounits", "-lms=20"],
                                      stdout=subprocess.PIPE, text=True)
            self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _nvml_init(self):
        import ctypes

        class Memory(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        lib = ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            raise OSError("nvmlInit failed")
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByUUID(self.uuid.encode("ascii"), ctypes.byref(handle)) != 0:
            lib.nvmlShutdown()
            raise OSError(f"no NVML device for {self.uuid}")
        self._lib, self._handle, self._mem = lib, handle, Memory()

    def _poll(self, dt):
        import ctypes

        while not self._stop.is_set():
            if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(self._mem)) == 0:
                self.samples.append((time.time(), self._mem.used / 2**20))
            time.sleep(dt)

    def _read(self):
        for line in self.p.stdout:
            try:
                ts, mib = line.split(",")
                t = datetime.strptime(ts.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                self.samples.append((t, float(mib)))
            except ValueError:
                pass

    def stop(self):
        self._stop.set()
        if self.p is not None:
            self.p.terminate()
            self.p.wait()
        self.t.join()
        if self.p is None:
            self._lib.nvmlShutdown()

    def peak(self, t0, t1):
        vals = [m for t, m in self.samples if t0 <= t <= t1]
        return max(vals) if vals else None


def run_case(spec: dict, env: dict, sampler: Sampler, base_mib: float) -> dict:
    e = dict(os.environ)
    for k in ("TM_BSPLINE", "TM_CUDA_QUINTIC", "TM_TABLE_INCR", "TM_TABLE_DEVICE", "TM_TABLE_CACHE", "TM_DEBUG",
              "TM_TABLE_DIRECT", "TM_TABLE_PAR", "TM_TABLE_HASH", "TM_TABLE_TRACE"):
        e.pop(k, None)
    if spec.get("selection_arm") or spec.get("selection_warmup"):
        for k in policy.SWITCHES:
            e.pop(k, None)
    if spec.get("structure") or spec.get("growth_arm") or spec.get("layout_arm"):
        e.pop("TM_GRID_STEPS", None)
    e.update({k: str(v) for k, v in env.items()})
    e["TM_PROFILE"] = str(env.get("TM_PROFILE", 1))
    p = subprocess.run([sys.executable, "-m", "bench.cuda_spline_tables", "--child", json.dumps(spec)],
                       env=e, capture_output=True, text=True)
    if p.returncode:
        return {"error": p.stderr[-2000:], **spec, "env": env}
    res = json.loads(p.stdout.strip().splitlines()[-1])
    time.sleep(0.1)  # let the sampler catch up
    st = res.pop("stamps")
    # phases: start | load | loaded + HOLD | first call | first + HOLD | steady calls | steady + HOLD = end
    edges = {"load": (st["start"], st["loaded"] + HOLD), "first": (st["loaded"] + HOLD, st["first"] + HOLD),
             "steady": (st["first"] + HOLD, st["end"]), "total": (st["start"], st["end"])}
    for name, (t0, t1) in edges.items():
        pk = sampler.peak(t0, t1)
        res[f"peak_vram_{name}_mib"] = None if pk is None else pk - base_mib
    for name in ("loaded", "first", "steady"):  # the last sample of each hold: what the phase kept
        vals = [m for t, m in sampler.samples if st[name] <= t <= st[name] + HOLD]
        res[f"retained_vram_{name}_mib"] = vals[-1] - base_mib if vals else None
    if res["peak_vram_total_mib"] is None or res["retained_vram_steady_mib"] is None:
        res["error"] = "missing GPU memory samples for this case"
    res.update(parse_profile(p.stderr))
    res["spec"] = {k: v for k, v in spec.items() if k != "model"}
    res["env"] = env
    return res


def cases(study, sets, precisions, args):
    """(label, spec, env) for each case of a study."""
    common = {"model": args.model, "atoms": args.atoms, "warmup": args.warmup, "calls": args.calls}
    if study == "grid":  # TM_GRID_STEPS=3 against the default search, ABBA in fresh processes (#807, #1024)
        for p in precisions:
            for name in args.structures:
                spec = {**common, "precision": p, "structure": name, "numbers": ()}
                for steps in (None, 3, 3, None):
                    yield (f"{p} {name} {'steps=3' if steps else 'default'}", spec,
                           {"TM_GRID_STEPS": steps} if steps else {})
        return
    for p in precisions:
        for n in sets:
            nums = SETS[n]
            if study != "select" and args.add is not None:
                if args.add in nums[:-1]:
                    raise ValueError("the added element is already in the starting set")
                nums = nums[:-1] + (args.add,)
            if study == "select":
                spec = {**common, "precision": p, "numbers": nums}
                for arm in args.arms:
                    extra, env = {"auto": ({}, {}), "cubic": ({"budget": BIG}, {"TM_CUDA_QUINTIC": 0}),
                                  "bspline": ({"budget": BIG}, {"TM_BSPLINE": 1}),
                                  "quintic": ({"budget": BIG}, {"TM_CUDA_QUINTIC": 1}), "exact": ({"exact": True}, {})}[arm]
                    yield f"{p} {n} {arm}", {**spec, **extra}, env
            elif study == "grow":
                for incr in (1, 0):
                    yield (f"{p} {n - 1}->{n} incr={incr}",
                           {**common, "precision": p, "numbers": nums, "prepare": nums[:-1], "budget": args.budget},
                           {"TM_TABLE_INCR": incr})
                yield (f"{p} {n} fresh", {**common, "precision": p, "numbers": nums, "budget": args.budget}, {})
            elif study == "layout":
                for grow in (False, True):
                    size = f"{len(nums) - 1}->{len(nums)}" if grow else str(len(nums))
                    spec = {**common, "precision": p, "numbers": nums, "budget": args.budget}
                    if grow:
                        spec["prepare"] = nums[:-1]
                    for verify, order in ((True, (0, 1)), (False, (0, 1, 1, 0) * args.repeats)):
                        for direct in order:
                            env = {"TM_TABLE_DEVICE": 0, "TM_TABLE_PAR": 1, "TM_TABLE_DIRECT": direct,
                                   "TM_TABLE_INCR": 1, "TM_TABLE_TRACE": 1, "TM_PROFILE": int(verify),
                                   "TM_TABLE_HASH": int(verify), "TM_DETERMINISTIC": 1, "TM_CONV_ATOMIC": 0}
                            if args.quintic:
                                env["TM_CUDA_QUINTIC"] = 1
                            run = dict(spec, layout_arm="B" if direct else "A")
                            if verify:
                                run.update(verify=True, calls=1, warmup=0)
                            yield f"{p} {size} direct={direct}", run, env
            elif study == "host":
                for dev in (1, 0):
                    yield (f"{p} {n} fresh device={dev}",
                           {**common, "precision": p, "numbers": nums, "budget": args.budget}, {"TM_TABLE_DEVICE": dev})
                    yield (f"{p} {n - 1}->{n} device={dev}",
                           {**common, "precision": p, "numbers": nums, "prepare": nums[:-1], "budget": args.budget},
                           {"TM_TABLE_DEVICE": dev})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("study", nargs="?", choices=("select", "grow", "host", "layout", "grid"))
    ap.add_argument("model", nargs="?")
    ap.add_argument("--sets", type=int, nargs="+", default=[8, 12, 30], choices=sorted(SETS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS, help="select: the tables to compare")
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp64"], choices=("fp32", "fp64", "mixed"))
    ap.add_argument("--atoms", type=int, default=1536, choices=(256, 864, 1536))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--budget", type=int, default=None,
                    help="spline_mem_budget in bytes for grow, host and layout (default: the device default)")
    ap.add_argument("--add", type=int, default=None,
                    help="grow, host and layout: the element added to the first n-1 of each set (default: the set's last)")
    ap.add_argument("--repeats", type=int, default=2,
                    help="processes per case, or ABBA blocks for layout")
    ap.add_argument("--verify-selection", action="store_true",
                    help="select only, verify table modes, repeats and CPU fp64 exact energy, forces and stress")
    ap.add_argument("--verify-growth", action="store_true",
                    help="grow only, check cold device builds before paired timings (even number of repeats)")
    ap.add_argument("--bspline", action="store_true", help="require B-spline tables throughout --verify-growth")
    ap.add_argument("--quintic", action="store_true", help="force quintic tables in the layout study")
    ap.add_argument("--no-grid-cache", action="store_true",
                    help="TM_TABLE_CACHE=0 in every case: cold interval searches (kernels stay cached)")
    ap.add_argument("--structures", nargs="+", default=["si64", "si216", "si512", "al108", "al256", "al500", "c64", "c216", "c512"],
                    help="grid: single-element crystals (si/al/c and an atom count)")
    ap.add_argument("--output", required=False)
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
        return 0
    if not args.study or not args.model:
        ap.error("study and model are required")
    if args.calls < 1 or args.repeats < 1 or args.warmup < 0:
        ap.error("calls and repeats must be positive and warmup nonnegative")
    if args.verify_selection:
        if args.study != "select" or "mixed" in args.precision:
            ap.error("--verify-selection requires select and fp32 or fp64")
        if args.repeats < 2:
            ap.error("--verify-selection needs at least two processes per case")
        if len(set(args.precision)) != len(args.precision) or len(set(args.sets)) != len(args.sets):
            ap.error("--verify-selection needs distinct precisions and element sets")
        if len(set(args.arms)) != len(args.arms):
            ap.error("--verify-selection needs distinct table choices")
    if args.bspline and not args.verify_growth:
        ap.error("--bspline needs grow with --verify-growth")
    if args.verify_growth:
        if args.study != "grow" or args.repeats % 2 or "mixed" in args.precision:
            ap.error("--verify-growth requires grow, even repeats and fp32 or fp64")
        if len(set(args.precision)) != len(args.precision) or len(set(args.sets)) != len(args.sets):
            ap.error("--verify-growth needs distinct precisions and element sets")
        args.no_grid_cache = True
    if args.quintic and args.study != "layout":
        ap.error("--quintic is specific to layout")
    if args.study == "layout":
        if "mixed" in args.precision:
            ap.error("layout compares fp32 with an unchanged fp64 control")
        if len(set(args.precision)) != len(args.precision) or len(set(args.sets)) != len(args.sets):
            ap.error("layout needs distinct precisions and element sets")
    if args.add is not None:
        if args.study in ("select", "grid") or not 1 <= args.add <= 118:
            ap.error("--add needs a valid atomic number for grow, host or layout")
        if any(args.add in SETS[n][:-1] for n in args.sets):
            ap.error("the added element is already in a requested starting set")
    if args.budget is not None and (args.budget < 0 or args.study in ("select", "grid")):
        ap.error("--budget needs a nonnegative byte count for grow, host or layout")
    sampler = Sampler()
    try:
        return _study(args, sampler)
    finally:
        sampler.stop()


def _warmups(args):
    """Compile the receiver variants on a two-element cell before measuring first-call latency."""
    if args.verify_selection:
        # A cubic warm-up alone misses the NVRTC program compiled with TM_BSPLINE_ROWS=1.
        # The automatic policy can take any of the four paths.
        modes = [a for a in ARMS if a != "auto"] if "auto" in args.arms else args.arms
        control = argparse.Namespace(model=args.model, atoms=args.atoms, warmup=0, calls=1, arms=modes)
        for label, spec, env in cases("select", [2], args.precision, control):
            yield label, {**spec, "selection_warmup": True}, env
    else:
        for p in args.precision:
            spec = dict(model=args.model, atoms=args.atoms, warmup=0, calls=1, precision=p, numbers=SETS[2])
            yield p, spec, {"TM_BSPLINE": 1} if args.bspline else {}


def _study(args, sampler):
    time.sleep(0.5)
    if not sampler.samples:
        raise RuntimeError(f"no GPU memory samples for {sampler.uuid} from {sampler.method}")
    base = min(m for _, m in sampler.samples)
    selection_flags = dict(TM_DETERMINISTIC=1, TM_CONV_ATOMIC=0, TM_PROFILE=1)
    for label, spec, env in _warmups(args):
        first = run_case(spec, {**env, **selection_flags} if args.verify_selection else env, sampler, base)
        if "error" in first:
            print(f"cache warm-up failed for {label} {first['error'][-300:]}", file=sys.stderr)
            return 1
        if args.verify_selection and first.get("radial") != label.split()[-1]:
            print(f"cache warm-up for {label} used {first.get('radial', 'an unknown path')}", file=sys.stderr)
            return 1
    out = {"study": args.study, "model": os.path.basename(args.model), "base_vram_mib": base, "cases": [],
           "vram_sampler": sampler.method, "device": sampler.name, "gpu_uuid": sampler.uuid}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    out["revision"] = revision.stdout.strip() or None
    out["grid_cache"] = not args.no_grid_cache

    def save():
        if args.output:
            with open(args.output, "w") as f:
                json.dump(out, f, indent=1)

    checks, seen = {}, {}
    jobs = cases(args.study, args.sets, args.precision, args)
    paired = args.study == "layout" or args.verify_growth
    validating = paired or args.verify_selection
    if validating:
        from bench.suite import _file_hash

        comparison = policy if args.verify_selection else growth if args.verify_growth else layout
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True)
        out.update(status="incomplete", dirty=bool(dirty.stdout) if not dirty.returncode else None,
                   runner_sha256=_file_hash(__file__), comparison_sha256=_file_hash(comparison.__file__))
        if not args.verify_growth:
            out["growth_sha256"] = _file_hash(growth.__file__)
        if paired:
            out.update(verify_growth=args.verify_growth, threshold_fraction=growth.THRESHOLD, verification=[])
            if args.verify_growth:
                jobs = growth.plan(jobs, args.repeats, bspline=args.bspline)
        else:
            from bench import suite

            out.update(verify_selection=True, suite_sha256=_file_hash(suite.__file__))
    for label, spec, env in jobs:
        if args.verify_selection:
            spec = dict(spec, selection_arm=label.split()[-1])
            env = {**env, **selection_flags}
        if args.no_grid_cache:
            env = {**env, "TM_TABLE_CACHE": 0}
        for rep in range(1 if paired or args.study == "grid" else args.repeats):
            r = run_case(spec, env, sampler, base)
            group = "verification" if spec.get("verify") else "cases"
            if validating:
                comparison.check(r, spec, sampler.uuid, checks)
                if "error" in r:
                    out["status"] = "error"
            if paired:
                rep = seen.get((group, label), 0)
                seen[group, label] = rep + 1
            r["label"], r["repeat"] = label, rep
            out[group].append(r)
            save()
            if "error" in r:
                print(f"{label:28s} ERROR {r['error'][-300:]}", flush=True)
                if validating:
                    return 1
                continue
            if spec.get("verify"):
                print(f"{label:28s} verified", flush=True)
                continue
            print(f"{label:28s} {r.get('radial', '?'):8s} {r.get('bytes', 0) / 2**20:8.1f} MiB  "
                  f"first {r['first_s']:6.2f} s  median {r['median_ms']:8.2f} ms  "
                  f"VRAM peak {r['peak_vram_total_mib'] or 0:7.0f} kept {r['retained_vram_steady_mib'] or 0:7.0f} MiB  "
                  f"RSS {r['peak_rss_mb']:6.0f} MB  pairs {r.get('reused', '-')}/{r.get('pairs', '-')} reused",
                  flush=True)
    if args.verify_selection:
        out["status"] = "verified"
        save()
    if paired:
        out["summary"] = comparison.summarize(out["cases"])
        verdicts = {c["status"] for s in out["summary"] for c in s["comparisons"].values()}
        out["status"] = ("regression" if "regression" in verdicts else
                         "inconclusive" if "inconclusive" in verdicts else "pass")
        print(f"{'growth' if args.verify_growth else 'layout'} comparison {out['status']}")
        save()
        return int(out["status"] != "pass")
    return int(any("error" in r for r in out["cases"]))


if __name__ == "__main__":
    sys.exit(main())
