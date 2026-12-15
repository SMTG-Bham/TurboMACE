"""NUMA-split schedule of the CPU conv node loops (TM_CONV_NUMA, `cpp/src/cpu/conv_numa.hpp`).

Each NUMA node's threads take the chunks of their own share of the rows first and then help with the others'
shares. Which thread computes a row never changes the row, so the results must be bit-identical to one shared
counter (TM_CONV_NUMA=0). TM_CONV_NUMA=2 forces two shares by thread number on any machine, so this test exercises
the shares and the stealing without a two-socket node. The switches are read once per process: each setting runs in
its own child (`support/ab_runner.py`), with both models and both precisions inside it. Energy, forces, stress and
per-atom energies are compared byte for byte.
"""
import functools
import os
import sys

import pytest

from support.ab_runner import mismatches, run_child
from support.helpers import sample_structures

MODELS = ["residual", "att_mixed"]


@functools.cache
def structures():
    structs = sample_structures()
    return structs + [structs[0] * (3, 3, 3)]  # 432 atoms: many chunks per thread


def run(env):
    return run_child(env, MODELS, structures())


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
