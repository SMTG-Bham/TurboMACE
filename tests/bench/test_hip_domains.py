"""Check domain benchmark accounting and correctness gates on the CPU."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench import hip_domains as bench


@pytest.fixture
def group(monkeypatch):
    import torch.distributed as dist
    from turbomace import load
    from turbomace.domain_decomposition import Comm

    monkeypatch.setenv("TM_DD_SHM", "0")
    if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("needs a fresh Gloo process group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        model = Path(__file__).resolve().parents[2] / "python/turbomace_doctor/data/doctor.tmace"
        yield Comm(), load(model, device="cpu"), model
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["evaluate", "nve", "langevin", "fire", "lbfgs", "lbfgs-cell"])
def test_domain_report(group, mode):
    comm, model, path = group
    original = type(comm).exchange
    args = SimpleNamespace(mode=mode, reps=1, skin=0.3, grid=(1, 1, 1), model=path, precision="fp64",
                           samples=2, steps=2, halo_buffer_mb=0.01, balance=None, weak=True, timestep=0.05)
    measure = bench._evaluate if mode == "evaluate" else bench._simulation
    report = measure(args, comm, "cpu", model)
    json.dumps(report, allow_nan=False)
    assert report["atoms"] == 8 and len(report["ranks"]) == 1
    assert report["timing"]["atom_steps_per_second"] > 0
    assert max(report["max_absolute_error"].values()) < 1e-8
    assert type(comm).exchange is original
    if mode != "evaluate":
        assert report["scaling"] == "weak"
        for row in report["ranks"][0]["samples"]:
            assert 0 <= row["feature_exchange_seconds"] <= row["compute_seconds"] <= row["wall_seconds"]
            assert row["evaluations"] > 0 and row["allreduce_seconds"] > 0 and row["rebuilds"] >= 1


def test_domain_reference_guard():
    ref = dict(positions=np.zeros((1, 3)))
    for values in ({}, {"positions": np.zeros(3)}, {"positions": np.full((1, 3), np.nan)},
                   {"positions": np.ones((1, 3))}):
        with pytest.raises(ValueError):
            bench._check(values, ref, "fp32")
