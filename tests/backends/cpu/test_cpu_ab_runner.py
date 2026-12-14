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


def test_models_are_built_in_float64_whatever_the_default_dtype():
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
