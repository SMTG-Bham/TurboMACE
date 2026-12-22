"""Native short-list schedules must follow the evaluated graph."""

import os
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.mark.parametrize("precision,n", [("fp32", 240), ("mixed", 240), ("fp32", 288)])
def test_native_schedule(tmp_path, precision, n):
    import torch

    sm = torch.cuda.get_device_properties(0)
    if (sm.major, sm.minor, sm.multi_processor_count) not in ((8, 0, 108), (10, 0, 148)):
        pytest.skip("requires a full A100 or B200")
    if sm.major == 10 and precision != "mixed":
        pytest.skip("no short fp32 tuning on B200")
    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("needs the medium MPA-0 export")
    # Other CUDA tests use deterministic reductions in the parent. Both
    # short schedules need floating atomics, chosen on first use.
    env = python_env({"TM_DETERMINISTIC": "0", "TM_SHORT_CONV": "1"})
    run_python("import sys\nfrom backends.cuda.test_cuda_native_autotune import _check\n"
               "_check(sys.argv[1], sys.argv[2], int(sys.argv[3]))", tmp_path, precision, str(n), cwd=ROOT, env=env,
               options=("-S",) if sys.flags.no_site else ())


def _check(tmp_path, precision, n):
    from ase.build import bulk

    import turbomace as tm
    from turbomace import _cuda_tune as tune

    dims = (3, 3, 4) if n == 288 else (2, 3, 5)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * dims
    assert len(a) == n
    modes = tune._short_modes(precision, n)
    a.rattle(.008, seed=582)
    b = a.copy()
    del b[-1]
    original = a.positions.copy()
    m = tm.load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=precision)
    first = m.autotune(a, cache_dir=tmp_path)
    assert not first["cached"] and set(first["samples_us"]) == set(modes)
    again = m.autotune(a, cache_dir=tmp_path)
    assert again["cached"] and again["schedule"] == first["schedule"]
    np.testing.assert_array_equal(original, a.positions)
    eng = m.engine
    info = eng._forward_schedule_info
    assert info()["applied"] == modes[again["schedule"]]
    eng._set_forward_schedule(0)
    baseline = {k: np.array(v, copy=True) for k, v in m.compute(a).items()}
    for mode in (*[v for v in modes.values() if v], 0):
        eng._set_forward_schedule(mode)
        for _ in range(8):
            z = m.compute(a)
            assert tune._short_matches(z, baseline, len(a))
        assert info()["applied"] == mode
        m.compute(b)
        assert info()["applied"] == 0
        for _ in range(8):
            m.compute(a)
        assert info()["applied"] == mode

    if precision == "fp32" and n == 240:
        # Changing composition in an already prepared element set must
        # disarm the schedule even if the positions and edge count agree.
        mixed = tm.load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=precision, elements=[14, 32])
        c = a.copy()
        c.numbers[0] = 32
        mixed.compute(a)
        mode = next(v for v in modes.values() if v)
        mixed.engine._set_forward_schedule(mode)
        for frame, expected in ((a, mode), (c, 0), (a, mode)):
            for _ in range(8):
                mixed.compute(frame)
            assert mixed.engine._forward_schedule_info()["applied"] == expected
