"""CUDA readouts (readout): hidden MLP widths (24, 40, 64) of the NonLinear and NonLinearBias readouts against
the CPU engine. The other readout variants (every head of a multihead model, one and three interaction layers, no
scale/shift, the embedding readout added outside scale/shift) are q1 variants: tests/qualification/test_q1_parity.py
compares them with the CPU engine and mace-torch.
"""

import numpy as np
import pytest

from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

CASES = {
    "mlp24": dict(mlp="24x0e"),
    "mlp40_bias": dict(mlp="40x0e", readout="NonLinearBiasReadoutBlock"),
    "mlp64_bias": dict(mlp="64x0e", readout="NonLinearBiasReadoutBlock"),
}


def _close(got, ref, tol, what):
    for k in ("energy", "forces", "stress"):
        rel = np.abs(got[k] - ref[k]).max() / max(1.0, np.abs(ref[k]).max())
        assert rel <= tol, (what, k, rel)


@pytest.mark.parametrize("name", list(CASES))
def test_cuda_readout_matches_cpu(name):
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model(seed=5, **CASES[name]))
    structs = sample_structures(seed=2)
    cpu = load(prog).compute(structs)
    _close(load(prog, device="cuda").compute(structs), cpu, 1e-9, (name, "fp64"))
    _close(load(prog, device="cuda", precision="fp32").compute(structs), cpu, 2e-4, (name, "fp32"))


@pytest.mark.parametrize("direction,block", [
    ("weights", 1), ("coordinates", 1), ("timed", 1),
    ("weights", 3), ("coordinates", 3), ("timed", 3),
])
def test_captured_feature_rows_outlive_replays_and_changing_structures(direction, block):
    import torch

    from support.helpers import sample_structures
    from support.model_cases import variant_export
    from turbomace.readout_fit import readout_features

    model = variant_export("residual")
    batch = sample_structures()[:2]
    changed = [a.copy() for a in batch]
    for atom in changed:
        atom.rattle(.04, seed=5)
    structures = batch + changed + [batch[1]]
    kw = dict(device="cuda", batch_size=2, stress=True, dtype=torch.float64)
    reference = readout_features(model, structures, orientation="weights", **kw)
    actual = readout_features(model, structures, orientation=direction, seed_block=block, capture=True, **kw)
    # A winning second probe supplies a recording for its own batch only.
    # All other batches must still record a fresh derivative graph.
    reused = sum(plan["reused"] for plan in actual.sweep_timings)
    if direction == "timed":
        assert actual.sweep_timings
        for plan in actual.sweep_timings:
            assert all(cost["record_seconds"] > 0 for cost in plan["costs"].values()), plan
    if reused == 3:
        assert actual.record_seconds == 0
    else:
        assert actual.record_seconds > 0
    assert sum(actual.orientation.values()) == 3
    # A subsequent call may have reused the allocator's storage and the original stream.
    readout_features(model, changed, orientation="coordinates", capture=True, **kw)
    for key in ("energy", "forces", "phi", "jac", "stress", "sjac"):
        np.testing.assert_allclose(getattr(actual, key), getattr(reference, key), atol=1.e-10, rtol=1.e-10,
                                   err_msg=f"{key}, {direction=}, {block=}, timings={actual.sweep_timings}")


@pytest.mark.parametrize("direction", ["weights", "coordinates"])
def test_seed_blocks_survive_the_scripted_warmup(direction):
    """TorchScript replaces the harmonics' backward after a few calls. The fused kernel broke seed blocks (#1314)."""
    import torch

    from support.helpers import sample_structures
    from support.model_cases import variant_export
    from turbomace.readout_fit import readout_features

    model, batch = variant_export("residual"), sample_structures()[:2]
    kw = dict(device="cuda", batch_size=2, stress=True, dtype=torch.float64, orientation=direction)
    reference = readout_features(model, batch, **kw)
    for call in range(4):
        actual = readout_features(model, batch, seed_block=3, **kw)
        for key in ("forces", "jac", "sjac"):
            np.testing.assert_allclose(getattr(actual, key), getattr(reference, key), atol=1.e-10, rtol=1.e-10,
                                       err_msg=f"{key}, call {call + 1}")
