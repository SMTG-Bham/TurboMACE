"""NUMA-split schedule of the CPU conv node loops (#298, TM_CONV_NUMA, `cpp/src/cpu/conv_numa.hpp`).

Each NUMA node's threads take the chunks of their own share of the rows first and then help with the others'
shares. Which thread computes a row never changes the row, so the results must be bit-identical to one shared
counter (TM_CONV_NUMA=0). TM_CONV_NUMA=2 forces two shares by thread number on any machine, so this test exercises
the shares and the stealing without a two-socket node. The switch is read once per process: each variant runs in
its own subprocess. Energy, forces, stress and per-atom energies are compared byte for byte.
"""
import json

import pytest

from support.process_helpers import python_env, run_python

CHILD = r"""
import hashlib, json, warnings
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
warnings.simplefilter("ignore")
kw = dict(VARIANTS[%(variant)r]); zs = kw.get("zs", (1, 6, 8))
tm = load(export_model(make_model(**kw)), precision=%(precision)r)
structs = sample_structures(zs)
structs.append(structs[0] * (3, 3, 3))  # 432 atoms: many chunks per thread
out = []
for at in structs:
    r = tm.compute(at, forces=True, stress=True, node_energy=True)
    h = hashlib.sha256()
    for k in ("energy", "forces", "stress", "node_energy"):
        h.update(np.ascontiguousarray(np.asarray(r[k])).tobytes())
    out.append(h.hexdigest())
print("RESULT" + json.dumps(out))
"""


def run(variant, precision, env):
    p = run_python(CHILD % {"variant": variant, "precision": precision}, env=python_env(env))
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0]
    return json.loads(line[6:])


@pytest.mark.parametrize("threads", ["1", "16"])
@pytest.mark.parametrize("fuse", ["1", "0"])
@pytest.mark.parametrize("variant", ["residual", "att_mixed"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_numa_split_schedule_bit_identical(variant, precision, fuse, threads):
    """Two shares (TM_CONV_NUMA=2) against one shared counter (TM_CONV_NUMA=0), with the fused receiver pass
    (default) and with the separate sender pass (TM_CONV_FUSE=0), on 1 and 16 threads."""
    base = {"OMP_NUM_THREADS": threads, "TM_CONV_FUSE": fuse}
    ref = run(variant, precision, {**base, "TM_CONV_NUMA": "0"})
    assert run(variant, precision, {**base, "TM_CONV_NUMA": "2"}) == ref
    assert run(variant, precision, base) == ref  # the default (split only over several NUMA nodes)


@pytest.mark.parametrize("variant", ["residual", "att_mixed"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_numa_split_with_tiled_forward_bit_identical(variant, precision):
    """The edge-tiled forward kernel (#316, TM_CONV_TILE=1, bit-identical to the per-edge kernel) runs its node loop
    on the same schedule: TM_CONV_TILE=0/1 crossed with TM_CONV_NUMA=0/default/2, 16 threads, all the same bytes."""
    out = {}
    for tile in ("0", "1"):
        for numa in ("0", None, "2"):
            env = {"OMP_NUM_THREADS": "16", "TM_CONV_TILE": tile}
            if numa is not None:
                env["TM_CONV_NUMA"] = numa
            out[(tile, numa)] = run(variant, precision, env)
    ref = out[("0", "0")]
    for k, v in out.items():
        assert v == ref, k
