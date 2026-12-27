"""Optional GPU integration and timing with TM_EXPANDED_MODEL pointing at OFF23-small."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.devices import requires_cuda
from support.molecules import water_lattice
from turbomace.md import MD, MultiThermal, OPESExpanded

pytestmark = [
    pytest.mark.cuda,
    requires_cuda,
    pytest.mark.skipif(not os.getenv("TM_EXPANDED_MODEL"), reason="set TM_EXPANDED_MODEL to OFF23-small"),
]


def test_graphs(monkeypatch):
    md = MD(
        os.environ["TM_EXPANDED_MODEL"],
        device="cuda",
        noise="hash",
        log_interval=1,
        timestep=0.5,
    )
    atoms = water_lattice(3)
    reference = None
    for sync, graph in [(1, 0), (16, 0), (16, 1)]:
        monkeypatch.setenv("TM_MD_SYNC", str(sync))
        monkeypatch.setenv("TM_MD_GRAPH", str(graph))
        spec = OPESExpanded(MultiThermal(300.0, [290.0, 300.0, 310.0]), 4, 3)
        out, stats = md.run(atoms, steps=120, bias=spec, return_stats=True)
        print(sync, graph, stats, flush=True)
        if graph:
            assert stats.graph_chunks
        if reference is None:
            reference = out
            expected = spec.rows[0][1]
        else:
            for key, value in expected.items():
                np.testing.assert_array_equal(spec.rows[0][1][key], value, err_msg=key)
            for key in out.log.dtype.names:
                np.testing.assert_array_equal(
                    out.log[key], reference.log[key], err_msg=key
                )
            np.testing.assert_array_equal(
                out.atoms.positions, reference.atoms.positions
            )


def test_timing(monkeypatch):
    monkeypatch.setenv("TM_MD_SYNC", "16")
    monkeypatch.setenv("TM_MD_GRAPH", "1")
    md = MD(
        os.environ["TM_EXPANDED_MODEL"],
        device="cuda",
        noise="hash",
        log_interval=100,
        timestep=0.5,
    )
    atoms = water_lattice(7)
    spec = OPESExpanded(MultiThermal(300.0, [295.0, 300.0, 305.0]), 10, 1)
    cases = {"baseline": None, "expanded": spec}
    samples = {name: [] for name in cases}
    for bias in cases.values():
        md.run(atoms, steps=50, bias=bias)
    # Alternate order so warm-up and changing GPU clocks affect both cases.
    for i in range(6):
        for name in reversed(cases) if i % 2 else cases:
            _, stats = md.run(atoms, steps=600, bias=cases[name], return_stats=True)
            assert stats.steps == 600 and stats.graph_chunks
            samples[name].append(1000 * stats.wall / stats.steps)
    for name, times in samples.items():
        print(name, np.median(times), "ms/step", times, flush=True)
    ratio = np.median(samples["expanded"]) / np.median(samples["baseline"])
    print(f"expanded overhead {100 * (ratio - 1):.2f}%", flush=True)


def test_thermal_update():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires Ampere or newer")
    spec = OPESExpanded(MultiThermal(300.0, [290.0, 300.0, 310.0]), 4, 1)
    spec.start(2, 0, 32, 0.5)
    batch = SimpleNamespace(
        S=2,
        items=[SimpleNamespace(index=i) for i in range(2)],
        pos=torch.zeros((2, 3), dtype=torch.float64, device="cuda"),
    )
    state = spec.init_state(batch)
    batch.comp_state = [state]
    fast, ref = spec.bind(batch), spec.bind(batch)
    for bound in (fast, ref):
        bound.obs[:, 0, 0] = batch.pos.new_tensor([-12000.0, -20.0])
        bound.initialize(batch)
    assert fast.fused is not None
    ref.fused = None
    ref.skip_deposit = False
    expected = {k: v.clone() for k, v in state.items()}
    for i in range(1, 33):
        u = batch.pos.new_tensor([-12000.0 + i / 4, -20.0 - i / 8])
        fast.update(state, torch.tensor(i, device="cuda"), u, None)
        ref.update(expected, i, u, None)
        for key in state:
            torch.testing.assert_close(
                state[key], expected[key], atol=1e-11, rtol=1e-12
            )
