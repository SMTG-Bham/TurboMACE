"""On-disk cache of the NVRTC cubins (TM_KERNEL_CACHE, ``cuda_kernel_cache.hpp``): a cache hit gives bit-identical
results to a cold compile, corrupt or unloadable entries are recompiled and overwritten, ``TM_KERNEL_CACHE=0``
disables it, and different sources, architectures or options never share an entry."""

import hashlib
import os
import struct
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import turbomace._core as core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (core.has_cuda and torch.cuda.is_available()), reason="needs CUDA build and device")]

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


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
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


def test_corrupt_entries_are_recompiled(prog, tmp_path, monkeypatch):
    cache = str(tmp_path)
    monkeypatch.setenv("TM_KERNEL_CACHE", cache)
    s = _stats()
    cold = _run(prog, "fp32")
    d = _delta(s)
    n = d["compiles"] + d["hits"]
    files = _entries(cache)
    assert len(files) >= 2
    good = {f: open(os.path.join(cache, f), "rb").read() for f in files}
    # truncated, payload bit flip (checksum mismatch), garbage header, empty file
    for i, f in enumerate(files):
        b = bytearray(good[f])
        b = [b[: len(b) // 2], b[:-1] + bytes([b[-1] ^ 1]), b"x" * len(b), b""][i % 4]
        open(os.path.join(cache, f), "wb").write(bytes(b))
    s = _stats()
    _same(_run(prog, "fp32"), cold)
    d = _delta(s)
    # each damaged entry is recompiled and stored once; a repeated source then hits the repaired entry
    assert d["compiles"] == d["stores"] == len(files) and d["hits"] == n - len(files)
    assert {f: open(os.path.join(cache, f), "rb").read() for f in files} == good  # overwritten with the cubins


def test_valid_entry_that_does_not_load_is_recompiled(prog, tmp_path, monkeypatch):
    """A file whose checksum matches but whose cubin cuModuleLoadData rejects: the caller recompiles once
    and overwrites it."""
    cache = str(tmp_path)
    monkeypatch.setenv("TM_KERNEL_CACHE", cache)
    s = _stats()
    cold = _run(prog, "fp32")
    d = _delta(s)
    n = d["compiles"] + d["hits"]
    files = _entries(cache)
    good = {f: open(os.path.join(cache, f), "rb").read() for f in files}
    for f in files:
        magic, fmt, res, size, key, _ = HEADER.unpack_from(good[f])
        junk = b"\x7fELF\x02\x01\x01" + b"\xff" * 1024  # not a loadable ELF image
        open(os.path.join(cache, f), "wb").write(
            HEADER.pack(magic, fmt, res, len(junk), key, hashlib.sha256(junk).digest()) + junk)
    s = _stats()
    _same(_run(prog, "fp32"), cold)
    d = _delta(s)
    assert d["reloads"] == d["compiles"] == d["stores"] == len(files) and d["hits"] == n
    assert {f: open(os.path.join(cache, f), "rb").read() for f in files} == good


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
    ref = _run(other, "fp32")
    assert _delta(s)["compiles"] >= 1
    monkeypatch.setenv("TM_KERNEL_CACHE", "0")
    _same(ref, _run(other, "fp32"))


def test_concurrent_processes_share_one_cache(tmp_path):
    """Several fresh processes compiling into one empty cache at once (as MPI ranks would)."""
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
             for i in range(3)]
    assert all(p.wait(timeout=600) == 0 for p in procs)
    outs = [np.load(tmp_path / f"r{i}.npy") for i in range(3)]
    for o in outs[1:]:
        assert np.array_equal(o, outs[0])
    assert _entries(cache) and not [p for p in os.listdir(cache) if ".tmp." in p]
    # a further process hits every entry and agrees bit for bit
    subprocess.run([sys.executable, str(script), str(tmp_path / "warm.npy")], env=env, check=True, timeout=600)
    assert np.array_equal(np.load(tmp_path / "warm.npy"), outs[0])
