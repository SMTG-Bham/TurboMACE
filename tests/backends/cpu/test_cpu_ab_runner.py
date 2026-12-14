"""The child runner of the CPU A/B bit-identity tests (`support/ab_runner.py`)."""
import numpy as np

from support import ab_runner
from support.helpers import sample_structures

MODELS = ["residual", "att_mixed"]


def test_one_child_per_environment_and_the_bits_of_an_in_process_run():
    """Two models and both precisions in one child: the child sees the switches it was given, the same environment and
    batch start no second child, another environment does, and the child's arrays are the bytes of the same programs
    loaded in this process (the saved file and the child change nothing)."""
    from turbomace import load

    structs = sample_structures()[:2]
    before = len(ab_runner.spawned)
    ref = ab_runner.run_child({}, MODELS, structs)
    assert ab_runner.run_child({}, MODELS, structs) is ref
    two = ab_runner.run_child({"TM_CONV_NUMA": "2"}, MODELS, structs)
    assert len(ab_runner.spawned) - before == 2
    assert two.switches["TM_CONV_NUMA"] == "2" and "TM_CONV_NUMA" not in ref.switches
    assert sorted(ref) == sorted((m, p, o) for m in MODELS for p in ("fp64", "fp32") for o in ab_runner.OUTPUTS)
    assert not ab_runner.mismatches(two, ref)  # (the split schedule's own test covers more)

    for m in MODELS:
        for precision in ("fp64", "fp32"):
            tm = load(ab_runner.model_file(m), precision=precision)
            for i, at in enumerate(structs):
                r = tm.compute(at, forces=True, stress=True, node_energy=True)
                for o in ab_runner.OUTPUTS:
                    x = np.asarray(r[o])
                    assert x.dtype == ref[m, precision, o][i].dtype and x.tobytes() == ref[m, precision, o][i].tobytes()


def test_mismatches_sees_one_ulp_and_a_dtype():
    a = {("m", "fp64", "forces"): [np.linspace(0.0, 1.0, 6).reshape(2, 3)]}
    b = {k: [v[0].copy()] for k, v in a.items()}
    assert not ab_runner.mismatches(a, b)
    b["m", "fp64", "forces"][0][1, 2] = np.nextafter(b["m", "fp64", "forces"][0][1, 2], 2.0)
    assert ab_runner.mismatches(a, b) == [("m", "fp64", "forces", 0)]
    c = {k: [v[0].astype(np.float32).astype(np.float64)] for k, v in a.items()}
    assert ab_runner.mismatches(a, c)  # fp32-rounded values
    d = {k: [v[0].view(np.int64)] for k, v in a.items()}
    assert ab_runner.mismatches(a, d)  # same bytes, other dtype
    assert ab_runner.mismatches(a, {}) == [("m", "fp64", "forces")]
