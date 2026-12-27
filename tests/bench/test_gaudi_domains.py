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
