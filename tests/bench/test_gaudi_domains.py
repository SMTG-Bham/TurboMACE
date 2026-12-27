"""Checks of the paired Gaudi halo qualification driver, on two CPU threads (#433)."""
import json
from types import SimpleNamespace

import pytest
import torch

from bench.gaudi import ab
from support.thread_comm import run_ok, run_ranks


def _pair(rank, comm, fault):
    wire = SimpleNamespace(calls=0)
    modes = []

    def compute():
        direct = dom._hccl is wire
        modes.append(int(direct))
        if direct and not (rank == 1 and fault == "fallback"):
            wire.calls += 2
        delta = ({"round": 1.e-6, "parity": 1.e-2, "nan": float("nan")}.get(fault, 0.)
                 if direct and rank == 1 else 0.)
        out = dict(energy=2., forces=torch.full((rank * 3, 3), delta, dtype=torch.float64),
                   stress=torch.eye(3, dtype=torch.float64))
        if fault == "changed calls" and len(modes) == 3:
            wire.calls += 1
        if rank == 1:
            if fault == "host shape" and not direct:
                out["forces"] = out["forces"][:1]
            if direct and len(modes) == 3:  # first timed pair, after a healthy warm-up
                if fault == "one force":
                    out["forces"] = out["forces"][:1]
                elif fault == "empty":
                    out["forces"] = out["forces"][:0]
                elif fault == "one stress row":
                    out["stress"] = out["stress"][0]
                elif fault == "missing stress":
                    del out["stress"]
                elif fault == "dtype":
                    out["forces"] = out["forces"].long()
                elif fault == "vector energy":
                    out["energy"] = torch.tensor([2.])
                elif fault == "uneven calls":
                    wire.calls -= 1
        return out

    dom = SimpleNamespace(_hccl=wire, compute=compute, n_own=rank * 3)
    try:
        row = ab._halo_pairs(dom, comm, 3, warmup=1, calls=3, threshold=.03)
    finally:
        assert dom._hccl is wire
    assert modes == [0, 1, 1, 0, 0, 1, 1, 0]
    return json.loads(json.dumps(row, allow_nan=False))


@pytest.mark.parametrize("fault,passed", [("round", True), ("parity", False)])
def test_paired_results_use_the_worst_rank(fault, passed):
    a, b = run_ok(2, _pair, fault)
    assert a == b and a["parity"] is passed
    assert a["force_diff"] > 0
    assert a["pairs"] == 3 and a["ranks"] == 2 and a["hccl_exchanges_per_call"] == 2
    for label in ("host", "hccl"):
        assert a[label + "_ms"] * a[label + "_atom_steps_s"] == pytest.approx(3000.)


@pytest.mark.parametrize("fault", ["nan", "fallback", "host shape", "one force", "empty", "one stress row",
                                   "missing stress", "dtype", "vector energy", "uneven calls", "changed calls"])
def test_bad_halo_observation_rejects_the_pair_everywhere(fault):
    _, errors = run_ranks(2, _pair, fault)
    assert set(errors) == {0, 1}
    assert all("active HCCL" in str(e) for e in errors.values())


def test_halo_ownership_must_cover_the_input():
    def simulate(rank, comm):
        return ab._halo_pairs(SimpleNamespace(_hccl=None, n_own=rank), comm, 3, 0, 2, .03)

    _, errors = run_ranks(2, simulate)
    assert set(errors) == {0, 1}
    assert all("owned atoms" in str(e) for e in errors.values())


def test_halo_pairing_needs_torchrun(monkeypatch, capsys):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with pytest.raises(SystemExit) as exc:
        ab.main(["--halo-cells", "32", "64"])
    assert exc.value.code == 2 and "requires torchrun" in capsys.readouterr().err


def test_halo_stats_include_each_rank_once():
    def simulate(rank, comm, local_size, fault=None):
        buffers = {"model/halo_send": 128, "model/halo_recv": 256}
        module = (rank % local_size) + 3
        if rank == 1:
            if fault == "reused module":
                module = 3
            elif fault == "no buffer":
                buffers.clear()
        model = SimpleNamespace(rt=SimpleNamespace(module=module),
                                memory_report=lambda: {"total": 4096, "buffers": buffers})
        dom = SimpleNamespace(tm=model, n_own=rank, n_gh=rank + 1)
        return ab._halo_ranks(dom, comm, local_size)

    # Module IDs can repeat across hosts.
    for local_size in (2, 4):
        rows = run_ok(4, simulate, local_size)
        assert all(row == rows[0] for row in rows)
        assert [x["owned"] for x in rows[0]] == [0, 1, 2, 3]
        assert rows[0][1] == dict(module=4, owned=1, ghosts=2, retained_bytes=4096, send_bytes=128, receive_bytes=256)
    for fault in ("reused module", "no buffer"):
        _, errors = run_ranks(2, simulate, 2, fault)
        assert set(errors) == {0, 1}
        assert all("distinct Gaudi modules" in str(e) for e in errors.values())


@pytest.mark.parametrize("lo,hi,verdict", [(.94, .96, "faster"), (.99, 1.02, "same"),
                                            (1.02, 1.05, "inconclusive"), (1.04, 1.05, "slower")])
def test_halo_reports_paired_samples_and_uncertain_decisions(monkeypatch, lo, hi, verdict):
    monkeypatch.setattr(ab, "ratio_interval", lambda a, b: ((hi + lo) / 2, lo, hi))
    a, b = run_ok(2, _pair, "round")
    assert a == b and a["verdict"] == verdict
    assert a["threshold"] == .03 and a["warmup"] == 1
    assert len(a["host_seconds"]) == len(a["hccl_seconds"]) == a["pairs"]
    assert all(t > 0 for t in a["host_seconds"] + a["hccl_seconds"])


@pytest.mark.parametrize("option", ["--threshold", "--halo-buffer-mb", "--rattle"])
@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_halo_refuses_invalid_measurements(option, value, capsys):
    with pytest.raises(SystemExit) as exc:
        ab.main(["--halo-cells", "32", option, value])
    assert exc.value.code == 2 and "finite nonnegative" in capsys.readouterr().err


def test_halo_pairing_needs_at_least_two_ranks(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(SystemExit) as exc:
        ab.main(["--halo-cells", "32"])
    assert exc.value.code == 2 and "at least two ranks" in capsys.readouterr().err
