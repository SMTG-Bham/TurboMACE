"""Shared helpers: CUDA kernel aggregates by name from torch.profiler."""
import json, os


def agg(prof_fn):
    """Run prof_fn() under torch.profiler (CUDA activity); return ({name: [count, ms]}, sum of device activity ms, span ms)."""
    from torch.profiler import profile, ProfilerActivity
    import torch
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        prof_fn(); torch.cuda.synchronize()
    path = os.environ.get("TMPDIR", "/tmp") + f"/kp-{os.getpid()}.json"
    p.export_chrome_trace(path)
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    os.remove(path)
    by = {}
    for e in ev:
        n = e["name"]
        for pre in ("(anonymous namespace)::", "void ", "turbomace::f32::(anonymous namespace)::", "turbomace::d64::(anonymous namespace)::"):
            n = n.replace(pre, "")
        if e.get("cat") == "kernel":
            n0 = n; n = n.split("(")[0][:90]
            if not n: n = "?" + n0[:110]
            if os.environ.get("KGRID"): n += " g=" + "x".join(str(v) for v in e.get("args", {}).get("grid", []))
        else:
            n = "[" + e["cat"] + "] " + n[:80]
        b = by.setdefault(n, [0, 0.0]); b[0] += 1; b[1] += e["dur"] / 1e3
    if ev:
        ev.sort(key=lambda e: e["ts"])
        span = (ev[-1]["ts"] + ev[-1]["dur"] - ev[0]["ts"]) / 1e3
    else:
        span = 0.0
    return by, sum(v[1] for v in by.values()), span
