"""Compare explicit ghost rows against a periodic graph on one AMD device."""
import numpy as np
import pytest
import torch

from bench.hip_halo import check
from support.halo_helpers import _cell, _graphs
from turbomace import load


@pytest.fixture
def device():
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    from turbomace import _hip

    assert _hip.has_experimental_halo
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("tile_rows", [0, 32])
def test_explicit_ghosts(device, variant_cases, precision, tile_rows):
    from support.model_cases import VARIANTS

    for name in VARIANTS:
        for program, _ in variant_cases(name):
            model = load(program, device=f"hip:{device.index}", precision=precision, radial="exact")
            try:
                with torch.cuda.stream(torch.cuda.Stream(device)):
                    result = check(model, tile_rows=tile_rows, columns=7)
                assert result["peers"] > 1 and result["ghosts"] > 0
                assert result["halo"]["memory"]["halo_index_bytes"] > 0
            except Exception as error:
                raise AssertionError(f"halo {name} {precision} tile_rows={tile_rows}") from error


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_spline_sender_halo_with_offload(device, variant_cases, precision):
    program, _ = variant_cases("att")[0]
    model = load(program, device=f"hip:{device.index}", precision=precision, radial="spline")
    model.engine.host_offload = 1
    result = check(model, tile_rows=32, columns=11)
    assert result["halo"]["calls"]


@pytest.mark.hip
def test_halo_setup_and_callback_recovery(device, variant_cases):
    program, _ = variant_cases("three_layers")[0]
    model = load(program, device=f"hip:{device.index}", radial="exact")
    engine = model.engine
    _, graph = _graphs(_cell(reps=1), model.r_max, model.species_of)
    n, owned = graph["N"], graph["n_own"]
    tensor = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=device)
    xyz, species = tensor(graph["pos"]), tensor(graph["species"])
    system = torch.zeros(n, dtype=torch.int32, device=device)
    snd, rcv = tensor(graph["sender"]), tensor(graph["receiver"])
    shifts = torch.zeros((snd.numel(), 3), dtype=torch.int32, device=device)
    send, recv = tensor(graph["send_rows"]), tensor(graph["recv_rows"])
    columns = 3
    a = torch.empty(columns * len(recv), dtype=torch.float64, device=device)
    b = torch.empty_like(a)
    stream = torch.cuda.current_stream()
    per_peer = graph["off"]

    def install(indices, callback, cap=a.numel()):
        engine.set_halo(per_peer, send.data_ptr(), per_peer, indices.data_ptr(), a.data_ptr(), b.data_ptr(),
                        cap, callback, stream.cuda_stream)

    def reject(kind, width):
        raise RuntimeError("injected exchange failure")

    engine.set_owned_rows(owned, n)
    try:
        invalid = rcv.clone()
        invalid[0] = owned
        with pytest.raises(ValueError, match="owned receivers"):
            model.prepare_graph(species, system, snd, invalid, shifts, 1, 42)
        model.prepare_graph(species, system, snd, rcv, shifts, 1, 42)
        duplicate = recv.clone()
        duplicate[0] = duplicate[-1]
        with pytest.raises(ValueError, match="duplicate"):
            install(duplicate, reject)
        with pytest.raises(ValueError, match="capacity"):
            install(recv, reject, len(recv) - 1)
        install(recv, reject)
        cells = torch.eye(3, device=device, dtype=torch.float64)[None]
        with pytest.raises(RuntimeError, match="injected exchange failure"):
            model.compute_torch(xyz, species, system, None, None, None, 1, 42, cells=cells)
    finally:
        engine.clear_halo()
        engine.set_owned_rows(-1, -1)
    assert check(model, reps=1, columns=columns)["halo"]["calls"]


@pytest.mark.parametrize("name,precision", [("one_layer", "fp64"), ("att", "fp32"), ("three_layers", "fp64")])
def test_halo_benchmark_controls(variant_cases, name, precision):
    model = load(variant_cases(name)[0][0], device="cpu", precision=precision, radial="exact")
    result = check(model, reps=1, columns=3)
    assert result["device"] == "cpu" and result["peers"] > 1
    assert result["owned"] == 8 and result["ghosts"] > 0
    assert bool(result["halo"]["calls"]) == (name != "one_layer")
    assert all(0 < width <= 3 for _, width in result["halo"]["calls"])
    for key in ("periodic", "halo"):
        assert len(result[key]["timing"]["samples_seconds"]) == 2
        assert result[key]["timing"]["atom_steps_per_second"] > 0
