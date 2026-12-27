from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bench import hip_regen as bench
from support.hip_drivers import CHECKPOINT


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_reference_units_and_output_shapes(precision):
    from turbomace import load
    from turbomace.neighbors import batched_neighbor_list

    atoms = bench._cell(reps=1)
    atoms.cell[0, 1] += .17
    model = load(CHECKPOINT, device="cpu", precision=precision)
    ref = model.compute(atoms, node_energy=True)
    pos = torch.from_numpy(atoms.positions)
    cell = torch.from_numpy(atoms.cell.array)[None]
    sp = torch.as_tensor(model.species_of(atoms.numbers), dtype=torch.int32)
    sy = torch.zeros_like(sp)
    pbc = torch.ones((1, 3), dtype=torch.bool)
    i, j, _, images = batched_neighbor_list(pos, cell, pbc, model.r_max + .4, sy.long(), 1, compact=True)
    model.prepare_graph(sp, sy, i, j, images.int(), 1, 42)
    out = model.compute_torch(pos, sp, sy, None, None, None, 1, 42, cells=cell, node_energy=True)
    values = {k: v.numpy() for k, v in out.items()}
    state = bench._spline_state(model)
    assert state["methods"] and state["table_bytes"] == sum(state["methods"].values()) > 0
    assert state["sampled_error"] == model.spline_error and state["notices"] == list(model.notices)
    assert state["within_tolerance"] == (model.spline_error <= model.spline_tol)
    vol = atoms.get_volume()
    assert bench._errors(values, ref, vol, precision).keys() == ref.keys()
    with pytest.raises(ValueError, match="dimensions"):
        bench._errors(dict(values, forces=values["forces"].T), ref, vol, precision)
    for key in ("dE_dstrain", "energy"):
        extra = {**values, key: np.repeat(values[key], 2, axis=0)}
        with pytest.raises(ValueError, match="dimensions"):
            bench._errors(extra, ref, vol, precision)
        with pytest.raises(ValueError, match="invalid repeated"):
            bench._check_repeat({**values, key: values[key][0]}, values)
    bench._check_repeat(values, values)
    with pytest.raises(ValueError, match="stress error"):
        bench._errors(dict(values, dE_dstrain=values["dE_dstrain"] + np.nan), ref, vol, precision)


@pytest.mark.parametrize("mode", ["stored", "attached", "counts"])
@pytest.mark.parametrize("rows", [0, 8])
def test_report_rejects_silent_fallback(mode, rows):
    build = dict(graph_counts_only=int(mode == "counts"))
    run = dict(regen_active=int(mode != "stored" and rows != 0))
    bench._policy(mode, rows, build, run)
    with pytest.raises(RuntimeError, match="construction"):
        bench._policy(mode, rows, dict(graph_counts_only=1 - build["graph_counts_only"]), run)
    with pytest.raises(RuntimeError, match="policy"):
        bench._policy(mode, rows, build, dict(regen_active=1 - run["regen_active"]))


@pytest.mark.hip
@pytest.mark.parametrize("mode", ["stored", "attached", "counts"])
def test_regen_measurement_on_amd(mode):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD device")
    args = SimpleNamespace(model=CHECKPOINT, mode=mode, precision="fp64", tile_rows=8, reps=2,
                           samples=2, device=torch.cuda.current_device())
    result = bench.measure(args)
    assert result["edges"] > 0
    assert result["timing"]["atom_steps_per_second"] > 0
    assert result["steady"]["torch_peak"] >= result["steady"]["torch_allocated"] > 0
    assert result["rebuild"]["engine"]["regen_active"] == int(mode != "stored")
