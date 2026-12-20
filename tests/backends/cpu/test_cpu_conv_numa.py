"""NUMA-split schedule of the CPU conv node loops (TM_CONV_NUMA, `cpp/src/cpu/conv_numa.hpp`).

Each NUMA node's threads take the chunks of their own share of the rows first and then help with the others'
shares. Which thread computes a row never changes the row, so the results must be bit-identical to one shared
counter (TM_CONV_NUMA=0). TM_CONV_NUMA=2 forces two shares by thread number on any machine, so this test exercises
the shares and the stealing without a two-socket node. The switches are read once per process: each setting runs in
its own child (`support/ab_runner.py`), with both models and both precisions inside it. Energy, forces, stress and
per-atom energies are compared byte for byte.

The child runner itself is tested first, on this file's models and structures, so its two-share child is the one the
schedule test reuses: one child per environment, the in-process bits, models built in float64, and ``mismatches``.
"""
import functools
import os
import sys

import numpy as np
import pytest

from support import ab_runner
from support.ab_runner import mismatches, run_child
from support.helpers import sample_structures

MODELS = ["residual", "att_mixed"]


@functools.cache
def structures():
    structs = sample_structures()
    return structs + [structs[0] * (3, 3, 3)]  # 432 atoms: many chunks per thread


def run(env):
    return run_child(env, MODELS, structures())


def test_runner_starts_one_child_per_environment_with_the_bits_of_an_in_process_run():
    """Two models and both precisions in one child: the child sees the switches it was given, the same environment and
    batch start no second child, another environment does, and the child's arrays are the bytes of the same programs
    loaded in this process (the saved file and the child change nothing). The other environment is the schedule test's
    two shares, so that test reuses the child."""
    from turbomace import load

    ref = run({})
    n = len(ab_runner.spawned)
    assert run({}) is ref and len(ab_runner.spawned) == n
    two = run({"OMP_NUM_THREADS": "16", "TM_CONV_FUSE": "1", "TM_CONV_NUMA": "2"})
    assert two is not ref and run({"OMP_NUM_THREADS": "16", "TM_CONV_FUSE": "1", "TM_CONV_NUMA": "2"}) is two
    assert len(set(ab_runner.spawned)) == len(ab_runner.spawned)  # no environment started twice
    assert two.switches["TM_CONV_NUMA"] == "2" and "TM_CONV_NUMA" not in ref.switches
    assert sorted(ref) == sorted((m, p, o) for m in MODELS for p in ("fp64", "fp32") for o in ab_runner.OUTPUTS)

    for m in MODELS:
        for precision in ("fp64", "fp32"):
            tm = load(ab_runner.model_file(m), precision=precision)
            for i, at in enumerate(structures()):
                r = tm.compute(at, forces=True, stress=True, node_energy=True)
                for o in ab_runner.OUTPUTS:
                    x = np.asarray(r[o])
                    assert x.dtype == ref[m, precision, o][i].dtype and x.tobytes() == ref[m, precision, o][i].tobytes()


def test_runner_builds_models_in_float64_whatever_the_default_dtype():
    """make_model draws its weights in torch's default dtype, so a model exported under float32 is another model:
    model_file builds every model under float64, as the children that exported their own models did (their
    support.helpers import made it the default)."""
    import torch

    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model
    from turbomace.program import Program

    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        got = Program.load(ab_runner.model_file(("residual_f32_default", dict(VARIANTS["residual"]))))
        assert torch.get_default_dtype() == torch.float32  # put back
        torch.set_default_dtype(torch.float64)
        ref = export_model(make_model(**VARIANTS["residual"]))
    finally:
        torch.set_default_dtype(default)
    assert got.tensors.keys() == ref.tensors.keys()
    for k in ref.tensors:
        assert np.asarray(got.tensors[k]).tobytes() == np.asarray(ref.tensors[k]).tobytes(), k


def test_runner_mismatches_sees_one_ulp_and_a_dtype():
    a = {("m", "fp64", "forces"): [np.linspace(0.0, 1.0, 6).reshape(2, 3)]}
    b = {k: [v[0].copy()] for k, v in a.items()}
    assert not mismatches(a, b)
    b["m", "fp64", "forces"][0][1, 2] = np.nextafter(b["m", "fp64", "forces"][0][1, 2], 2.0)
    assert mismatches(a, b) == [("m", "fp64", "forces", 0)]
    c = {k: [v[0].astype(np.float32).astype(np.float64)] for k, v in a.items()}
    assert mismatches(a, c)  # fp32-rounded values
    d = {k: [v[0].view(np.int64)] for k, v in a.items()}
    assert mismatches(a, d)  # same bytes, other dtype
    assert mismatches(a, {}) == [("m", "fp64", "forces")]


def spans_numa_nodes():
    """Whether this process may run on more than one NUMA node, as `affinity_spans_nodes()` decides: then the
    default (TM_CONV_NUMA unset) splits the rows by node; otherwise it is TM_CONV_NUMA=0. With OMP_PLACES set the
    engine reads the places instead of the affinity mask: True, so the default run is kept."""
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("OMP_PLACES"):
        return True
    cpus, nodes = os.sched_getaffinity(0), 0
    root = "/sys/devices/system/node"
    for name in os.listdir(root) if os.path.isdir(root) else ():
        if not (name.startswith("node") and name[4:].isdigit()):
            continue
        with open(os.path.join(root, name, "cpulist")) as f:
            ids = set()
            for part in f.read().strip().split(","):
                if part:
                    a, _, b = part.partition("-")
                    ids.update(range(int(a), int(b or a) + 1))
        nodes += bool(ids & cpus)
    return nodes > 1


@pytest.mark.parametrize("fuse", ["1", "0"])
def test_numa_split_schedule_bit_identical(fuse):
    """Two shares (TM_CONV_NUMA=2) against one shared counter (TM_CONV_NUMA=0) on 16 threads, with the fused receiver
    pass (default) and with the separate sender pass (TM_CONV_FUSE=0). The default, a split by NUMA node, runs only
    where this process spans NUMA nodes (on one node it is TM_CONV_NUMA=0); there it also runs on one thread, which
    then takes every share. TM_CONV_NUMA=2 on one thread is a single share, so it is not run."""
    base = {"OMP_NUM_THREADS": "16", "TM_CONV_FUSE": fuse}
    ref = run({**base, "TM_CONV_NUMA": "0"})
    assert not mismatches(run({**base, "TM_CONV_NUMA": "2"}), ref)
    if spans_numa_nodes():
        assert not mismatches(run(base), ref)
        one = {"OMP_NUM_THREADS": "1", "TM_CONV_FUSE": fuse}
        assert not mismatches(run(one), run({**one, "TM_CONV_NUMA": "0"}))


def test_numa_split_with_tiled_forward_bit_identical():
    """The edge-tiled forward kernel (TM_CONV_TILE=1, bit-identical to the per-edge kernel) runs its node loop on the
    same schedule: TM_CONV_NUMA=2 (and the default where this process spans NUMA nodes) with TM_CONV_TILE=0 and 1
    against TM_CONV_TILE=0 with TM_CONV_NUMA=0, 16 threads, all the same bytes. TM_CONV_TILE=1 against 0 on one
    shared counter is test_cpu_conv_tile_bit_identical's (#740)."""
    numas = ("2", None) if spans_numa_nodes() else ("2",)
    ref = run({"OMP_NUM_THREADS": "16", "TM_CONV_TILE": "0", "TM_CONV_NUMA": "0"})
    for tile in ("0", "1"):
        for numa in numas:
            env = {"OMP_NUM_THREADS": "16", "TM_CONV_TILE": tile}
            if numa is not None:
                env["TM_CONV_NUMA"] = numa
            assert not mismatches(run(env), ref), (tile, numa)
