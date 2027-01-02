"""The ``turbomace`` command: ``version``, ``doctor`` and ``bench <name>`` (benchmarks.py has the names).

``version`` and the first half of ``doctor`` use only the standard library (see :mod:`turbomace_doctor.info`), so
they work when ``import turbomace`` fails. The probes that load the extension each run in a subprocess.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from . import info

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"


def _probe(args: List[str], timeout: float) -> Dict[str, Any]:
    """Run ``python -m turbomace_doctor._probe ...`` and return its JSON (or an error record)."""
    try:
        r = subprocess.run([sys.executable, "-m", "turbomace_doctor._probe", *args], capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout:.0f} s"}
    except OSError as e:
        return {"error": str(e)}
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode != 0 or not lines:
        tail = (r.stderr or r.stdout).strip().splitlines()[-6:]
        return {"error": f"the probe exited with code {r.returncode}", "trace": "\n".join(tail)}
    try:
        return json.loads(lines[-1])
    except ValueError:
        return {"error": "the probe printed no JSON", "trace": r.stdout[-500:]}


def _tolerances(precision: str):
    return (1e-6, 1e-5) if precision == "fp64" else (2e-4, 2e-3)  # energy (relative), forces (relative to the largest)


def _compare(res, reference, natoms, precision):
    import numpy as np
    from ._probe import _output_array

    te, tf = _tolerances(precision)
    e = float(_output_array(res, "energy", ()))
    ref_e = float(_output_array(reference, "energy", ()))
    f = _output_array(res, "forces", (natoms, 3)).astype(np.float64, copy=False)
    rf = _output_array(reference, "forces", (natoms, 3)).astype(np.float64, copy=False)
    de = abs(e - ref_e) / max(1.0, abs(ref_e))
    df = float(np.abs(f - rf).max()) / max(1.0, float(np.abs(rf).max()))
    return de, df, de <= te and df <= tf


def _run_smoke_tests(report, check, timeout, require_smoke):
    try:
        with open(os.path.join(DATA, "doctor.json"), encoding="utf-8") as stream:
            reference = json.load(stream)
        natoms = len(reference["numbers"])
        if not natoms:
            raise ValueError("the smoke-test structure has no atoms")
    except FileNotFoundError:
        check("smoke", FAIL if require_smoke else SKIP, "the bundled doctor.json reference is missing")
        return
    except (OSError, KeyError, TypeError, ValueError) as exc:
        check("smoke", FAIL, f"cannot read the bundled doctor.json reference: {exc}")
        return

    targets = [("cpu", "fp64"), ("cpu", "fp32")]
    if report["extension"]["has_cuda"]:
        targets += [("cuda", "fp64"), ("cuda", "fp32")]
    if report.get("metal", {}).get("devices"):
        targets.append(("metal", "fp32"))
    if report.get("hip", {}).get("devices"):
        targets += [("hip:0", "fp64"), ("hip:0", "fp32")]

    against = "the stored mace-torch result"
    for device, precision in targets:
        name = f"smoke {device} {precision}"
        result = _probe(["smoke", device, precision], timeout)
        report["smoke"].append(dict(device=device, precision=precision, **result))
        if result.get("status") != "ran":
            headless = device == "cuda" and not report["gpus"]["devices"]
            check(name, WARN if headless else FAIL, result.get("error") or result.get("detail") or "did not run")
            continue
        try:
            de, df, good = _compare(result, reference, natoms, precision)
            detail = (f"against {against}: relative energy error {de:.1e}, force error {df:.1e}; "
                      f"first call {result['first_call_s']:.2f} s, second {result['second_call_s'] * 1e3:.1f} ms")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            detail = f"invalid smoke-test result: {exc}"
            report["smoke"][-1] = {"device": device, "precision": precision, "error": detail}
            check(name, FAIL, detail)
            continue
        if not result.get("repeatable"):
            detail += "; two calls gave different outputs"
        check(name, OK if good else FAIL, detail)
        if (device, precision) == ("cpu", "fp64") and good:
            reference, against = result, "the CPU fp64 result"


def _cuda_target_warning(device, targets):
    # nvidia-smi may list GPUs outside CUDA_VISIBLE_DEVICES. An incompatible
    # device merits a warning even if the smoke test passes on another one.
    try:
        cc = float(device.get("compute_capability"))
    except (TypeError, ValueError):
        return None
    if cc < 7.5:
        return f"{device['name']} has compute capability {cc:g}. TurboMACE requires at least 7.5."
    arches = {a.strip().split("-")[0] for a in (targets or "").replace(";", ",").split(",") if a.strip()}
    if cc != 7.5:
        if arches and all(a.isdigit() and int(a) < 80 for a in arches):
            return (f"This build only has an SM75 target, so linear layers are slower than they could be on "
                    f"{device['name']}. Rebuild with -Ccmake.define.CMAKE_CUDA_ARCHITECTURES={cc * 10:.0f}.")
        return None
    sm75 = f"{device['name']} (SM75)"
    if "75" in arches:
        return f"{sm75} uses experimental source support. Verify energy, forces and stress before production."
    message = ("This build has no SM75 target." if arches and all(a.isdigit() for a in arches)
               else "Could not confirm an SM75 target in this build.")
    return (f"{sm75} requires a source build. {message} The wheels require SM80 or newer. "
            "For experimental support rebuild with -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=75.")


def run_doctor(smoke: bool = True, timeout: float = 180.0, *, require_smoke: bool = False) -> Dict[str, Any]:
    """Collect everything and return the report (``ok`` false if any check failed)."""
    if require_smoke and not smoke:
        raise ValueError("require_smoke requires smoke=True")
    checks: List[Dict[str, str]] = []

    def check(name: str, status: str, detail: str = "") -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    prov = info.provenance()
    report: Dict[str, Any] = {"provenance": prov, "cpu": info.cpu(), "gpus": info.gpus(),
                              "packages": info.python_packages(), "environment": info.environment_variables()}
    if not prov.get("installed"):
        check("install", FAIL, "the turbomace package is not installed in this Python")
        report.update(checks=checks, ok=False)
        return report
    check("install", OK, f"turbomace {prov.get('version')} at {prov['package_dir']}")
    for w in prov.get("warnings", []):
        check("consistency", WARN, w)
    if not prov.get("warnings"):
        check("consistency", OK, "extension files and package agree")

    ext = _probe(["ext"], timeout)
    report["extension"] = ext
    if "error" in ext:
        check("import", FAIL, ext["error"] + ("\n" + ext["trace"] if ext.get("trace") else ""))
        report.update(checks=checks, ok=False)
        return report
    target = ", ".join([ext["cpu_isa"], *ext.get("cpu_compile_features", ())])
    check("import", OK, f"turbomace {ext['version']}, CPU module {ext['cpu_module']} ({target})")
    built = ext["cpu_modules_built"]
    cpu = report["cpu"]
    best = "v4" if cpu.get("x86_64_v4") else "v3" if cpu.get("x86_64_v3") else "base"
    if cpu.get("x86_64_v3") is not None:
        status = OK if ext["cpu_isa"] == best or ("_core_" + best) not in built else WARN
        check("cpu isa", status, f"modules built: {', '.join(built)}; this CPU supports {best}; using {ext['cpu_isa']}"
              + ("" if status == OK else " (TM_ISA forces a choice)"))
    blas = ext["blas"]
    check("blas", OK if blas.get("name") else WARN,
          f"{blas.get('name') or 'not identified'} {blas.get('version') or ''} {blas.get('path') or ''}".strip())
    omp = prov.get("build", {}) and prov["build"].get("openmp")
    images = ext.get("openmp_images", [])
    if len(images) > 1:
        check("openmp", FAIL, "multiple OpenMP runtimes loaded: " + ", ".join(images))
    else:
        check("openmp", OK if omp or ext["num_threads"] > 1 else WARN,
              f"{ext['num_threads']} thread(s) by default" + ("" if omp else "; built without OpenMP"))
    check("dispersion", OK if ext["has_host_dispersion"] else WARN,
          "host D3/D4 built" if ext["has_host_dispersion"] else "dispersion not built (TURBOMACE_DISPERSION=OFF)")
    gpu = report["gpus"]
    if ext["has_cuda"]:
        dev = gpu["devices"]
        # The provenance of the module that was loaded: in the wheels, _core_cuda13 or the add-on's _core_cuda12
        build = (info.read_build_info(ext["core_file"]) if ext.get("core_file") else None) or prov.get("build") or {}
        check("cuda build", OK, "built with CUDA " + str(build.get("cuda_toolkit", ""))
              + (f" ({ext['core_module']})" if ext.get("core_module", "turbomace._core") != "turbomace._core" else ""))
        if dev:
            check("cuda device", OK, "; ".join(f"{d['name']} (driver {d['driver']}, {d['memory']}, "
                                               f"cc {d['compute_capability']})" for d in dev))
            for device in dev:
                warning = _cuda_target_warning(device, build.get("cuda_architectures"))
                if warning:
                    check("cuda target", WARN, warning)
        else:
            check("cuda device", WARN, gpu.get("error") or "no NVIDIA GPU found (nvidia-smi missing or empty)")
        # _nvrtc_library() loads libnvrtc: empty means none could be, and the engine runs its generic kernels
        nv = ext.get("nvrtc_library")
        cache = f"kernel cache: {ext.get('kernel_cache_dir') or 'disabled'}"
        if nv and "unavailable" not in str(nv):
            check("nvrtc", OK, f"library: {nv}; {cache}")
        elif os.environ.get("TM_NVRTC_LIBRARY") in ("0", "none"):
            check("nvrtc", WARN, f"disabled by TM_NVRTC_LIBRARY: the CUDA engine uses its generic kernels; {cache}")
        else:
            # several times slower than the JIT kernels: a failure when the run must be as installed
            check("nvrtc", FAIL if require_smoke else WARN,
                  f"{nv or 'no libnvrtc could be loaded'}: the CUDA engine uses its generic kernels, several times "
                  "slower (set TM_NVRTC_LIBRARY to the path of libnvrtc.so.<CUDA major>); " + cache)
    elif ext.get("cuda_unavailable_reason"):
        reason = ext["cuda_unavailable_reason"]
        check("cuda build", SKIP if "driver" in reason or "TM_CUDA_MODULE" in reason else WARN,
              "the CUDA module is installed but was not loaded: " + reason)
    else:
        check("cuda build", SKIP, "this installation has no CUDA backend")
    if ext["has_metal"]:
        check("metal build", OK, "built with Metal")
        metal = _probe(["metal"], timeout)
        report["metal"] = metal
        if "error" in metal:
            check("metal device", FAIL, metal["error"])
        elif metal["devices"]:
            check("metal device", OK, ", ".join(metal["devices"]))
        else:
            check("metal device", WARN, "no Metal device visible")
    if ext["hip_module"]:
        hip = _probe(["hip"], timeout)
        report["hip"] = hip
        if "error" in hip:
            check("hip", FAIL, hip["error"])
        else:
            devices = ", ".join(f"hip:{d['index']} {d['name']} ({d['architecture']}, wave{d['wave_size']})"
                                for d in hip["devices"])
            check("hip", OK if devices else WARN,
                  f"HIP runtime {hip['runtime_version']}; " + (devices or "no AMD device visible"))
    else:
        check("hip", SKIP, "no HIP module (opt-in build)")

    report["smoke"] = []
    if smoke:
        _run_smoke_tests(report, check, timeout, require_smoke)
    report["checks"] = checks
    report["ok"] = not any(c["status"] == FAIL for c in checks)
    return report


def format_report(rep: Dict[str, Any]) -> str:
    lines = [info.describe(rep["provenance"]), ""]
    cpu = rep["cpu"]
    lines.append(f"CPU: {cpu.get('model', cpu.get('machine'))}, {cpu.get('cores')} logical cores")
    for d in rep["gpus"].get("devices", []):
        lines.append(f"GPU: {d['name']}, driver {d['driver']}, {d['memory']}, compute capability {d['compute_capability']}")
    pk = ", ".join(f"{k} {v}" for k, v in rep["packages"].items() if v)
    lines.append("packages: " + (pk or "none of the optional ones"))
    if rep["environment"]:
        lines.append("environment: " + " ".join(f"{k}={v}" for k, v in sorted(rep["environment"].items())
                                                if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")))
    lines.append("")
    mark = {OK: "ok  ", WARN: "WARN", FAIL: "FAIL", SKIP: "skip"}
    for c in rep["checks"]:
        first, *rest = (c["detail"] or "").splitlines() or [""]
        lines.append(f"[{mark[c['status']]}] {c['name']}: {first}")
        lines.extend("       " + r for r in rest)
    lines.append("")
    lines.append("all checks passed" if rep["ok"] else "some checks FAILED (run `turbomace doctor --json` for a bug report)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- bench
def _srtio3(n: int):
    """A rattled n x n x n SrTiO3 perovskite supercell (a = 3.905 A): numbers, positions, cell."""
    import numpy as np

    a = 3.905
    basis = [(38, (0, 0, 0)), (22, (.5, .5, .5)), (8, (.5, .5, 0)), (8, (.5, 0, .5)), (8, (0, .5, .5))]
    nums, pos = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for z, f in basis:
                    nums.append(z)
                    pos.append((np.array([i, j, k]) + np.array(f)) * a)
    rng = np.random.default_rng(1)
    pos = np.array(pos) + rng.normal(scale=0.02, size=(len(pos), 3))
    return np.array(nums), pos, np.eye(3) * a * n


def _check_bench_result(result, natoms):
    """Validate the single periodic system before calculating parity errors or reporting timings."""
    from ._probe import _output_array

    try:
        for key, expected in (("energy", (1,)), ("forces", (natoms, 3)), ("dE_dstrain", (1, 3, 3))):
            _output_array(result, key, expected)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"benchmark {exc}") from exc


def _bench_parity(checkpoint, atoms, tm, result, precision, skip_if_unavailable=False):
    """Check the timed outputs against the matching checkpoint, once and outside the timed regions.

    With ``skip_if_unavailable`` (``--check``) a missing mace-torch, torch or ASE returns ``{"skipped": reason}``
    instead of stopping the benchmark.
    """
    import numpy as np

    # Some optional dependencies print their startup banners to stdout, including during model loading.
    with redirect_stdout(sys.stderr):
        try:
            import torch
            from ase import Atoms
            from mace.calculators import MACECalculator
        except ImportError as exc:
            if skip_if_unavailable:
                return {"skipped": f"mace-torch, torch and ase must be importable for the parity check ({exc})"}
            raise SystemExit(f"--reference requires the TurboMACE export extra ({exc})") from exc
        reference = torch.load(checkpoint, map_location="cpu", weights_only=False)
        head = tm.head
        heads = list(getattr(reference, "heads", None) or ["Default"])
        if head not in heads:
            raise SystemExit(f"the benchmark model uses head {head!r}, but the reference has {heads}")
        at = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell.array, pbc=atoms.pbc)
        at.calc = MACECalculator(models=reference.double().eval(), device="cpu", default_dtype="float64", head=head,
                                 model_type="PolarMACE" if tm.is_polar else "MACE")
        energy = at.get_potential_energy()
        forces = at.get_forces()
        stress = at.get_stress(voigt=False)
    errors = {
        "energy_eV_per_atom": abs(float(np.sum(result["energy"]) - energy)) / len(at),
        "max_force_eV_per_A": float(np.abs(result["forces"] - forces).max()),
        "max_stress_eV_per_A3": float(np.abs(result["dE_dstrain"][0] / at.get_volume() - stress).max()),
    }
    # The precision-specific SrTiO3 fidelity gates of bench/plan/common.py.
    limits = dict(zip(errors, (1e-6, 1e-6, 1e-6) if precision == "fp64" else (1e-3, 5e-3, 5e-4)))
    return {"checkpoint": checkpoint, "device": "cpu", "precision": "fp64", "head": head,
            "errors": errors, "limits": limits, "ok": all(err <= limits[k] for k, err in errors.items())}


def run_bench(model: str, cells: int, device: str, precision: str, repeats: int,
              reference: Optional[str] = None, head: Optional[str] = None, check: bool = False) -> Dict[str, Any]:
    import numpy as np

    from turbomace import load
    from turbomace.neighbors import build_graph

    from ._probe import _Atoms

    if device == "auto":
        from turbomace import _core

        if _core.has_cuda and info.gpus()["devices"]:
            device = "cuda"
        elif _core.has_metal and precision == "fp32" and _core.metal_devices():
            device = "metal"
        else:
            device = "cpu"
    if model.endswith(".model"):
        raise SystemExit("turbomace bench engine takes a .tmace file; export the mace-torch checkpoint first: "
                         "turbomace-export MODEL.model -o MODEL.tmace")
    if reference is not None and not os.path.isfile(reference):
        raise SystemExit(f"--reference requires a local mace-torch checkpoint file: {reference}")
    tm = load(model, device=device, precision=precision, head=head)
    nums, pos, cell = _srtio3(cells)
    at = _Atoms(nums, pos, cell, [True] * 3)
    try:
        g, graph_cells, graph_pbc = build_graph([at], tm.r_max, tm.species_of)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"the model does not cover Sr, Ti and O: {e}")
    tm.compute_graph(g, forces=True, virial=True, cells=graph_cells, pbc=graph_pbc)  # warm up: spline tables, kernels
    times = []
    for _ in range(max(1, repeats)):
        t = time.perf_counter()
        res = tm.compute_graph(g, forces=True, virial=True, cells=graph_cells, pbc=graph_pbc)
        times.append(time.perf_counter() - t)
    _check_bench_result(res, len(at))
    t_nl = []
    for _ in range(max(1, repeats)):
        t = time.perf_counter()
        build_graph([at], tm.r_max, tm.species_of)
        t_nl.append(time.perf_counter() - t)
    report = {
        "case": f"SrTiO3 {cells}x{cells}x{cells}", "atoms": len(at), "edges": int(g.sender.size), "device": device,
        "precision": precision, "head": tm.head, "engine_ms": 1e3 * float(np.median(times)), "engine_ms_min": 1e3 * min(times),
        "neighbour_list_ms": 1e3 * float(np.median(t_nl)), "energy": float(np.sum(res["energy"])), "repeats": len(times),
    }
    if reference is not None:
        parity = _bench_parity(reference, at, tm, res, precision, skip_if_unavailable=check)
        if "skipped" in parity:
            report["parity_skipped"] = parity["skipped"]
        else:
            report["parity"] = parity
    return report


# ---------------------------------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["bench"]:  # everything after the name belongs to the benchmark (argparse would claim --help)
        return bench_main(argv[1:])
    p = argparse.ArgumentParser(prog="turbomace", description="Diagnostics for a TurboMACE installation.")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("version", help="version, source commit and build options (works without loading the extension)")
    v.add_argument("--json", action="store_true", help="machine-readable output")
    d = sub.add_parser("doctor", help="check the installation: backends, devices, runtimes and a parity smoke test")
    d.add_argument("--json", action="store_true", help="machine-readable output, for bug reports")
    smoke = d.add_mutually_exclusive_group()
    smoke.add_argument("--no-smoke", action="store_true", help="probe available runtimes and devices without loading a model")
    smoke.add_argument("--require-smoke", action="store_true", help="fail if the bundled parity test is missing or the CUDA engine has no "
                       "NVRTC (generic kernels)")
    d.add_argument("--timeout", type=float, default=180.0, help="seconds allowed to each probe (default 180)")
    b = sub.add_parser("bench", add_help=False, help="run a benchmark by name: 'turbomace bench --list' lists them, "
                       "'turbomace bench engine MODEL.tmace' times the engine on a SrTiO3 supercell")
    b.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.cmd == "version":
        prov = info.provenance()
        print(json.dumps(prov, indent=2) if a.json else info.describe(prov))
        return 0 if prov.get("installed") else 1
    if a.cmd == "doctor":
        rep = run_doctor(smoke=not a.no_smoke, timeout=a.timeout, require_smoke=a.require_smoke)
        print(json.dumps(rep, indent=2) if a.json else format_report(rep))
        return 0 if rep["ok"] else 1
    return bench_main(a.rest)


def bench_main(rest: List[str]) -> int:
    """``turbomace bench <name> [options]`` (turbomace_doctor.benchmarks has the names)."""
    from . import benchmarks

    if not rest or rest[0] in ("-h", "--help", "--list", "list"):
        print(benchmarks.listing())
        return 0
    name, args = rest[0], rest[1:]
    if name == "engine":
        return engine_main(args)
    if name not in benchmarks.BENCHMARKS:
        hint = (" (the engine timing is now 'turbomace bench engine MODEL.tmace')"
                if name.endswith((".tmace", ".model")) or os.path.exists(name) else "")
        sys.stderr.write(f"turbomace bench: unknown benchmark {name!r}{hint}; 'turbomace bench --list' lists them\n")
        return 2
    return benchmarks.run(name, args)


def engine_main(argv: List[str]) -> int:
    b = argparse.ArgumentParser(prog="turbomace bench engine",
                                description="Time the engine on a SrTiO3 supercell with a model you provide.")
    b.add_argument("model", help="a .tmace file (MACE-OMAT-0 medium for comparable numbers)")
    b.add_argument("--cells", type=int, default=4, help="supercell repeats per direction (default 4: 320 atoms)")
    b.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "metal"])
    b.add_argument("--precision", default="fp32", choices=["fp32", "fp64"])
    b.add_argument("--repeats", type=int, default=10)
    b.add_argument("--head", help="evaluate this named head of the exported model")
    b.add_argument("--reference", metavar="CHECKPOINT", help="check energy, forces and stress against the trusted local "
                   "mace-torch checkpoint used to export MODEL, in fp64 on CPU")
    b.add_argument("--check", action="store_true", help="opt-in mace-torch parity check (needs --reference): when "
                   "mace-torch, torch or ase cannot be imported the check is skipped with the reason and the exit "
                   "status stays 0, where --reference alone stops with an error")
    b.add_argument("--json", action="store_true")
    a = b.parse_args(argv)
    if a.check and a.reference is None:
        b.error("--check compares with a mace-torch checkpoint: add --reference CHECKPOINT")
    res = run_bench(a.model, a.cells, a.device, a.precision, a.repeats, a.reference, a.head, a.check)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"{res['case']}: {res['atoms']} atoms, {res['edges']} edges, {res['device']} {res['precision']}: "
              f"engine {res['engine_ms']:.2f} ms per call (best {res['engine_ms_min']:.2f}), neighbour list "
              f"{res['neighbour_list_ms']:.2f} ms, median of {res['repeats']}")
        if "parity_skipped" in res:
            print(f"mace-torch parity check skipped: {res['parity_skipped']}")
        if "parity" in res:
            check = res["parity"]
            print(f"mace-torch CPU fp64 parity {'passed' if check['ok'] else 'FAILED'} (head {check['head']})")
            for name, error in check["errors"].items():
                print(f"  {name}: {error:.3g} (limit {check['limits'][name]:.3g})")
    return 0 if "parity" not in res or res["parity"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
