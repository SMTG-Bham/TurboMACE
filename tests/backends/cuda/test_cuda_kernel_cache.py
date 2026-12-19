"""On-disk cache of the NVRTC cubins (TM_KERNEL_CACHE, ``cuda_kernel_cache.hpp``): a cache hit gives bit-identical
results to a cold compile, corrupt or unloadable entries are recompiled and overwritten, ``TM_KERNEL_CACHE=0``
disables it, and different sources, architectures or options never share an entry."""

import glob
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

import turbomace._core as core
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

from support.helpers import make_model, sample_structures  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402

HEADER = struct.Struct("<8sIIQ32s32s")  # magic, format, reserved, payload size, key, payload SHA-256


@pytest.fixture(scope="module")
def prog():
    return export_model(make_model())


def _run(prog, precision):
    tm = load(prog, device="cuda", precision=precision)
    res = tm.compute(sample_structures())
    return {k: np.asarray(res[k]).copy() for k in ("energy", "forces", "stress")}


def _same(a, b):
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def _entries(path):
    return sorted(p for p in os.listdir(path) if p.endswith(".cubin")) if os.path.isdir(path) else []


def _stats():
    return dict(core._kernel_cache_stats())


def _delta(before):
    after = _stats()
    return {k: after[k] - before[k] for k in after}


@pytest.mark.parametrize("precision", ["fp32"])
def test_cache_hit_is_bit_identical_to_cold_compile(prog, tmp_path, monkeypatch, precision):
    cache = str(tmp_path / "kernels")
    monkeypatch.setenv("TM_KERNEL_CACHE", "0")
    s = _stats()
    nocache = _run(prog, precision)
    assert _delta(s)["hits"] == 0 and not os.path.exists(cache)

    monkeypatch.setenv("TM_KERNEL_CACHE", cache)
    s = _stats()
    cold = _run(prog, precision)
    d = _delta(s)
    files = _entries(cache)
    n = d["compiles"] + d["hits"]  # NVRTC programs (a repeated source hits the entry its first copy stored)
    assert d["compiles"] == d["stores"] == len(files) > 0
    assert not [p for p in os.listdir(cache) if ".tmp." in p]
    assert os.stat(cache).st_mode & 0o777 == 0o700  # (a setgid bit inherited from the parent may remain)
    s = _stats()
    warm = _run(prog, precision)
    d = _delta(s)
    assert d["hits"] == n and d["compiles"] == 0 and d["stores"] == 0
    assert _entries(cache) == files
    _same(cold, nocache)
    _same(warm, cold)


def test_damaged_entries_are_recompiled(prog, tmp_path, monkeypatch):
    """Corrupt entries (truncated, payload bit flip, garbage header, empty file) and a file whose checksum matches but
    whose cubin cuModuleLoadData rejects: each is recompiled once and overwritten."""
    cache = str(tmp_path)
    monkeypatch.setenv("TM_KERNEL_CACHE", cache)
    s = _stats()
    cold = _run(prog, "fp32")
    d = _delta(s)
    n = d["compiles"] + d["hits"]
    files = _entries(cache)
    assert len(files) >= 2
    good = {f: open(os.path.join(cache, f), "rb").read() for f in files}
    *corrupt, unloadable = files
    for i, f in enumerate(corrupt):
        b = bytearray(good[f])
        b = [b[: len(b) // 2], b[:-1] + bytes([b[-1] ^ 1]), b"x" * len(b), b""][i % 4]
        open(os.path.join(cache, f), "wb").write(bytes(b))
    magic, fmt, res, size, key, _ = HEADER.unpack_from(good[unloadable])
    junk = b"\x7fELF\x02\x01\x01" + b"\xff" * 1024  # not a loadable ELF image
    open(os.path.join(cache, unloadable), "wb").write(
        HEADER.pack(magic, fmt, res, len(junk), key, hashlib.sha256(junk).digest()) + junk)
    s = _stats()
    _same(_run(prog, "fp32"), cold)
    d = _delta(s)
    # each damaged entry is recompiled and stored once (the unloadable one is read as a hit and reloaded); a repeated
    # source then hits the repaired entry
    assert d["compiles"] == d["stores"] == len(files) and d["reloads"] == 1
    assert d["hits"] == n - len(corrupt)
    assert {f: open(os.path.join(cache, f), "rb").read() for f in files} == good  # overwritten with the cubins


def test_unwritable_cache_does_not_fail(prog, tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    monkeypatch.setenv("TM_KERNEL_CACHE", str(blocker))  # a file, not a directory
    ref = _run(prog, "fp32")
    monkeypatch.setenv("TM_KERNEL_CACHE", "0")
    _same(ref, _run(prog, "fp32"))


def test_default_location(tmp_path, monkeypatch):
    monkeypatch.delenv("TM_KERNEL_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert core._kernel_cache_dir() == f"{tmp_path}/turbomace/kernels"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert core._kernel_cache_dir() == f"{tmp_path}/home/.cache/turbomace/kernels"
    monkeypatch.setenv("TM_KERNEL_CACHE", str(tmp_path / "x"))
    assert core._kernel_cache_dir() == str(tmp_path / "x")
    monkeypatch.setenv("TM_KERNEL_CACHE", "0")
    assert core._kernel_cache_dir() == ""


def test_keys_separate_source_architecture_options_and_headers():
    key = core._kernel_cache_key
    base = key("extern \"C\" __global__ void k() {}", "a.cu", "--gpu-architecture=sm_80", "", "")
    assert len(base) == 64 and base == key("extern \"C\" __global__ void k() {}", "a.cu",
                                           "--gpu-architecture=sm_80", "", "")
    others = [
        key("extern \"C\" __global__ void k() { }", "a.cu", "--gpu-architecture=sm_80", "", ""),
        key("extern \"C\" __global__ void k() {}", "b.cu", "--gpu-architecture=sm_80", "", ""),
        key("extern \"C\" __global__ void k() {}", "a.cu", "--gpu-architecture=sm_90", "", ""),
        key("extern \"C\" __global__ void k() {}", "a.cu", "--gpu-architecture=sm_80", "h.cuh", ""),
        key("extern \"C\" __global__ void k() {}", "a.cu", "--gpu-architecture=sm_80", "h.cuh", "#define X"),
        key("extern \"C\" __global__ void k() {}", "a.cu", "--gpu-architecture=sm_80", "", "", ["-G"]),
        # field boundaries are length-prefixed: moving a character across them changes the key
        key("extern \"C\" __global__ void k() {}a", ".cu", "--gpu-architecture=sm_80", "", ""),
    ]
    assert len(set(others + [base])) == len(others) + 1


def test_precisions_and_models_use_separate_entries(prog, tmp_path, monkeypatch):
    monkeypatch.setenv("TM_KERNEL_CACHE", str(tmp_path))
    _run(prog, "fp32")
    n32 = set(_entries(tmp_path))
    _run(prog, "fp64")
    n64 = set(_entries(tmp_path)) - n32
    assert n64  # the fp64 kernels are other sources
    other = export_model(make_model(max_ell=2, correlation=2))  # other paths and monomials: other sources
    s = _stats()
    _run(other, "fp32")
    assert _delta(s)["compiles"] >= 1


def test_concurrent_processes_share_one_cache(tmp_path):
    """Two fresh processes compiling into one empty cache at once (as MPI ranks would)."""
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(f"""
        import sys, numpy as np
        sys.path.insert(0, {os.path.join(os.path.dirname(__file__), '..', '..')!r})
        from support.helpers import make_model, sample_structures
        from turbomace import load
        from turbomace.export.mace_export import export_model
        import torch
        torch.manual_seed(0)
        r = load(export_model(make_model()), device="cuda", precision="fp32").compute(sample_structures())
        np.save(sys.argv[1], np.concatenate([np.ravel(r[k]) for k in ("energy", "forces", "stress")]))
    """))
    cache = tmp_path / "kernels"
    env = dict(os.environ, TM_KERNEL_CACHE=str(cache))
    procs = [subprocess.Popen([sys.executable, str(script), str(tmp_path / f"r{i}.npy")], env=env)
             for i in range(2)]
    assert all(p.wait(timeout=600) == 0 for p in procs)
    outs = [np.load(tmp_path / f"r{i}.npy") for i in range(2)]
    assert np.array_equal(outs[1], outs[0])
    assert _entries(cache) and not [p for p in os.listdir(cache) if ".tmp." in p]


_PREFETCH_WORKER = textwrap.dedent("""
    import os, sys, time, numpy as np
    sys.path.insert(0, {tests!r})
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    import torch
    torch.manual_seed(0)
    tm = load(export_model(make_model()), device="cuda", precision=sys.argv[2])
    def call():
        r = tm.compute(sample_structures())
        return np.concatenate([np.ravel(np.asarray(r[k])) for k in ("energy", "forces", "stress")])
    cache = os.environ["TM_KERNEL_CACHE"]
    def entries():
        return len([p for p in os.listdir(cache) if p.endswith(".cubin")]) if os.path.isdir(cache) else 0
    first = call()
    deadline = time.time() + float(sys.argv[3])
    while time.time() < deadline and entries() < int(sys.argv[4]):  # wait for the background compiles
        time.sleep(0.5)
        call()
    time.sleep(1.0)
    last = call()  # takes up the multi-node kernels, when they are finished
    np.save(sys.argv[1] + ".first.npy", first)
    np.save(sys.argv[1] + ".last.npy", last)
""")


def _worker(tmp_path, name, cache, precision, wait_entries=0, **env):
    script = tmp_path / "prefetch_worker.py"
    script.write_text(_PREFETCH_WORKER.format(tests=os.path.join(os.path.dirname(__file__), "..", "..")))
    e = dict(os.environ, TM_KERNEL_CACHE=str(cache), **env)
    p = subprocess.run([sys.executable, str(script), str(tmp_path / name), precision, "300", str(wait_entries)],
                       env=e, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr
    return np.load(tmp_path / f"{name}.first.npy"), np.load(tmp_path / f"{name}.last.npy"), p.stderr


@pytest.mark.parametrize("precision", ["fp32"])
def test_prefetched_compiles_give_the_same_cache_and_bits(tmp_path, precision):
    """The programs compiled ahead on several threads (default) are the ones the ops would compile themselves:
    cache entries with the same keys and the same results as TM_NVRTC_THREADS=1 (everything in order, as before)."""
    ref_dir, new_dir = tmp_path / "ref", tmp_path / "new"
    ref, _, _ = _worker(tmp_path, "ref", ref_dir, precision, TM_NVRTC_THREADS="1")
    new, _, err = _worker(tmp_path, "new", new_dir, precision, TM_NVRTC_THREADS="4", TM_PROFILE="1")
    assert np.array_equal(ref, new)
    # (the multi-node walk kernels of TM_SYMCON_TREE=0 are only compiled when a call needs them, the eager build has
    # them too; the default coupling-tree kernels have no multi-node set)
    assert set(_entries(new_dir)) <= set(_entries(ref_dir)) and _entries(new_dir)
    # every program was taken from the prefetch: none was compiled a second time by the op
    assert "waited for the prefetch" in err
    assert len(re.findall(r"ms  compiled \(", err)) == len(_entries(new_dir))


def test_multi_node_kernels_are_compiled_late_and_agree(tmp_path):
    """A call of at least TM_SYMCON_ATOMS_N nodes runs the one-node kernels while the multi-node set compiles on
    background threads; a later call takes them up. Same bits before and after, and the same cache entries as the
    eager TM_NVRTC_THREADS=1 build. (The multi-node kernels are those of the depth-first walk, TM_SYMCON_TREE=0.)"""
    ref_dir, new_dir = tmp_path / "ref", tmp_path / "new"
    ref, _, _ = _worker(tmp_path, "ref", ref_dir, "fp32", TM_NVRTC_THREADS="1", TM_SYMCON_ATOMS_N="1",
                        TM_SYMCON_TREE="0")
    first, last, err = _worker(tmp_path, "new", new_dir, "fp32", len(_entries(ref_dir)), TM_NVRTC_THREADS="4",
                               TM_SYMCON_ATOMS_N="1", TM_PROFILE="1", TM_SYMCON_TREE="0")
    assert np.array_equal(ref, first) and np.array_equal(first, last)
    assert _entries(ref_dir) == _entries(new_dir)
    assert "multi-node kernels adopted" in err


_EXIT_WORKER = textwrap.dedent("""
    import json, sys, time, numpy as np
    sys.path.insert(0, {tests!r})
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    import turbomace._core as core
    import torch
    torch.manual_seed(0)
    tm = load(export_model(make_model()), device="cuda", precision="fp32")
    outs = []
    for i in range(int(sys.argv[2])):
        if i:
            time.sleep(float(sys.argv[3]))
        r = tm.compute(sample_structures())
        outs.append(np.concatenate([np.ravel(np.asarray(r[k])) for k in ("energy", "forces", "stress")]))
    np.save(sys.argv[1], np.stack(outs))
    print("STATS " + json.dumps(dict(core._kernel_cache_stats())), flush=True)
""")


def _exit_worker(tmp_path, name, cache, calls, sleep=0.0, **env):
    """A fresh process that makes `calls` calls large enough for the multi-node kernels (TM_SYMCON_ATOMS_N=1, those of
    the depth-first walk: TM_SYMCON_TREE=0), `sleep` seconds apart, and exits at once: its results, kernel-cache
    counters and standard error."""
    script = tmp_path / "exit_worker.py"
    script.write_text(_EXIT_WORKER.format(tests=os.path.join(os.path.dirname(__file__), "..", "..")))
    e = dict(os.environ, TM_KERNEL_CACHE=str(cache), TM_SYMCON_ATOMS_N="1", TM_SYMCON_TREE="0", **env)
    p = subprocess.run([sys.executable, str(script), str(tmp_path / f"{name}.npy"), str(calls), str(sleep)],
                       env=e,
                       capture_output=True, text=True, timeout=900)  # (a helper must not hold the output pipes)
    assert p.returncode == 0, p.stderr
    stats = json.loads(re.search(r"^STATS (.*)$", p.stdout, re.M).group(1))
    return np.load(tmp_path / f"{name}.npy"), stats, p.stderr


def _settled(cache, want, timeout=300):
    """Wait until the cache holds the entries `want` and no job or temporary file (a helper finishing)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        names = os.listdir(cache) if os.path.isdir(cache) else []
        if set(want) <= set(_entries(cache)) and not [p for p in names if ".tmp." in p or p.startswith("nvrtc-job.")]:
            return
        time.sleep(0.5)
    raise AssertionError(f"cache did not settle: {sorted(os.listdir(cache))}")


def test_helper_process_compiles_the_background_programs(tmp_path):
    """The multi-node kernels a second large call asks for are compiled by turbomace-nvrtc-helper (TM_NVRTC_HELPER),
    not by the process, which exits without waiting for them: the helper fills the cache with the entries the
    in-process path (TM_NVRTC_HELPER=0) writes, and the next process compiles nothing and takes the multi-node kernels
    from the cache at its first call. Same bits throughout."""
    ref_dir, new_dir = tmp_path / "ref", tmp_path / "new"
    ref, s, _ = _exit_worker(tmp_path, "ref", ref_dir, 2, TM_NVRTC_HELPER="0")
    assert s["helpers"] == 0
    new, s, _ = _exit_worker(tmp_path, "new", new_dir, 2)
    assert s["helpers"] >= 1  # (one per symmetric-contraction op)
    assert np.array_equal(new, ref)
    _settled(new_dir, _entries(ref_dir))
    assert _entries(new_dir) == _entries(ref_dir)
    nxt, s, err = _exit_worker(tmp_path, "next", new_dir, 1, TM_PROFILE="1")
    assert s["compiles"] == 0 and s["helpers"] == 0
    assert "multi-node kernels adopted" in err
    assert np.array_equal(nxt[0], ref[0])


@pytest.mark.parametrize("env,helpers", [({"TM_NVRTC_HELPER": "/nonexistent/turbomace-nvrtc-helper"}, 0),
                                         ({"OMPI_COMM_WORLD_SIZE": "2"}, 0),
                                         ({"TM_NVRTC_HELPER": "/bin/false"}, 1)], ids=["missing", "mpi", "fails"])
def test_without_the_helper_the_process_compiles_them(tmp_path, env, helpers):
    """A helper that cannot start, several MPI ranks, or a helper that starts and exits without the cubins (seen by
    the third call): the process compiles the programs itself (and waits for them at exit), as before; no job file is
    left, and the next process finds them all."""
    cache = tmp_path / "kc"
    first, s, _ = _exit_worker(tmp_path, "first", cache, 3, 0.5, **env)
    assert (s["helpers"] >= 1) if helpers else (s["helpers"] == 0)
    assert not [p for p in os.listdir(cache) if p.startswith("nvrtc-job.")]
    nxt, s, err = _exit_worker(tmp_path, "next", cache, 1, TM_NVRTC_HELPER="0", TM_PROFILE="1")
    assert s["compiles"] == 0 and "multi-node kernels adopted" in err
    assert np.array_equal(nxt[0], first[0])


def _job_file(directory, nvrtc, programs, threads=2):
    """The job file cuda_nvrtc_helper.hpp writes (encode): magic, cache directory, libnvrtc, threads, programs."""
    def s(v):
        v = v.encode() if isinstance(v, str) else v
        return struct.pack("<Q", len(v)) + v
    out = b"TMNVJOB1" + s(directory) + s(nvrtc) + struct.pack("<QQ", threads, len(programs))
    for name, src, arch, key in programs:
        out += s(name) + s(src) + s(arch) + struct.pack("<Q", 0) + s("") + s("") + bytes.fromhex(key)
    return out


def test_nvrtc_library_is_the_loaded_file():
    """_nvrtc_library() names the file this process loaded (a path), not the name it was opened by: a soname resolves
    through the library path of whichever process opens it, which may find another libnvrtc (#821)."""
    nvrtc = core._nvrtc_library()
    assert nvrtc and os.path.isabs(nvrtc) and os.path.exists(nvrtc), nvrtc
    maps = open("/proc/self/maps").read() if os.path.exists("/proc/self/maps") else ""
    if maps:
        assert os.path.realpath(nvrtc) in {os.path.realpath(ln.split()[-1]) for ln in maps.splitlines() if "/" in ln}


def test_helper_finds_the_builtins_beside_its_libnvrtc(tmp_path):
    """libnvrtc opens libnvrtc-builtins.so.<major>.<minor> by name when it compiles; a pip wheel's libnvrtc has no
    RUNPATH, so the helper loads the copy beside the job's libnvrtc first. With no builtins on the library path the job
    still compiles (before, every program failed: "failed to open libnvrtc-builtins.so.13.0") (#821)."""
    exe = os.path.join(os.path.dirname(core.__file__), "turbomace-nvrtc-helper")
    nvrtc = core._nvrtc_library()
    cache = tmp_path / "kc"
    src = 'extern "C" __global__ void k(float* x) { x[threadIdx.x] += 1.0f; }'
    arch = "--gpu-architecture=sm_80"
    key = core._kernel_cache_key(src, "k.cu", arch, "", "")
    job = tmp_path / "job"
    job.write_bytes(_job_file(str(cache), nvrtc, [("k.cu", src, arch, key)]))
    # the library path without any libnvrtc-builtins (a toolkit's would be another version's in this test's setting)
    path = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if d and not glob.glob(os.path.join(d, "libnvrtc-builtins*"))]
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(path), TM_DEBUG="1")
    p = subprocess.run([exe, str(job)], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr
    assert _entries(cache) == [key + ".cubin"]


def test_helper_executable(tmp_path):
    """turbomace-nvrtc-helper (installed beside _core) on its own: a job compiles into a valid cache entry, a program
    whose key does not match its inputs is refused, the job file is deleted, a bad job fails cleanly."""
    exe = os.path.join(os.path.dirname(core.__file__), "turbomace-nvrtc-helper")
    assert os.access(exe, os.X_OK)
    # The NVRTC version is part of the cache key: the job names the file this process loaded (#821).
    nvrtc = core._nvrtc_library()
    assert nvrtc
    cache = tmp_path / "kc"
    src = 'extern "C" __global__ void k(float* x) { x[threadIdx.x] *= 2.0f; }'
    arch = "--gpu-architecture=sm_80"
    good = core._kernel_cache_key(src, "k.cu", arch, "", "")
    job = tmp_path / "job"
    job.write_bytes(_job_file(str(cache), nvrtc, [("k.cu", src, arch, good), ("k2.cu", src, arch, "00" * 32)]))
    p = subprocess.run([exe, str(job)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 1 and "key mismatch" in p.stderr, p.stderr
    assert not job.exists()
    assert _entries(cache) == [good + ".cubin"] and not [n for n in os.listdir(cache) if ".tmp." in n]
    data = (cache / (good + ".cubin")).read_bytes()
    magic, fmt, _, size, key, sha = HEADER.unpack_from(data)
    assert magic == b"TMKCUBN\0" and key.hex() == good and size == len(data) - HEADER.size > 0
    assert hashlib.sha256(data[HEADER.size:]).digest() == sha
    job.write_bytes(_job_file(str(cache), nvrtc, [("k.cu", src, arch, good)]))  # on disk already
    assert subprocess.run([exe, str(job)], timeout=300).returncode == 0
    assert (cache / (good + ".cubin")).read_bytes() == data
    job.write_bytes(b"not a job")
    assert subprocess.run([exe, str(job)], capture_output=True, timeout=60).returncode == 2 and not job.exists()
    assert subprocess.run([exe], capture_output=True, timeout=60).returncode == 2
