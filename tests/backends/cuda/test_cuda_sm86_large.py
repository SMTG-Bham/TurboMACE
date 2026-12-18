"""Check forward and receiver scheduling on a partial tile and graph replay on SM86."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import sys
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
sto = sys.argv[2] == "sto"
program = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(8, 22, 38) if sto else (14,),
                                  r_max=6.0, radial_MLP=(64, 64, 64)))
model = load(program, device="cuda", precision=sys.argv[3])
if sto:
    unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
                 scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
else:
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
isolated = Atoms("O" if sto else "Si", cell=[24, 24, 24])
outputs = {}
# A partial receiver tile, then a lower density and wider skin lists. Reuse
# the model so a shape-only dispatch or stale graph capture is visible.
large = 12 if sto else 11
repeats = (4, large, large, large, large, 5 if sto else 4, 6, 5 if sto else 4)
if not sto:
    repeats += (4,)
for index, repeat in enumerate(repeats):
    atoms = unit * repeat
    # The isolated atom brings Si to 511, then 512 on the return from large graphs.
    if index == 0 and not sto:
        del atoms[-2:]
    if index == 8:
        del atoms[-3:]  # 510 rows including the isolated atom, denser shell
    if index in (5, 6):
        del atoms[-1]
    if index == 2:
        atoms.set_cell(atoms.cell * 1.3, scale_atoms=True)
        del atoms[-1]  # distinct size for checking the sparse dispatch
    # Include distinct distances within the same spline interval, then
    # less regular distances. Reusing a weight instead of its coefficients
    # would give the wrong energy even when the row address is unchanged.
    thermal_si = not sto and index in (3, 4)
    if thermal_si:
        atoms.set_cell(atoms.cell * (0.98 if index == 3 else 0.96), scale_atoms=True)
    atoms.rattle(0.08 if thermal_si else 0.0001 if index == 1 else 0.03, seed=9)
    skin = {5: 1.0, 6: 0.5, 7: 1.5, 8: 1.0}.get(index, 0.02)
    if index in (3, 4):
        # Thermal lists just inside and outside the per-species density limit.
        del atoms[-(index - 1):]
        skin = 0.50 if thermal_si else 0.48 if index == 3 else 0.60
    # Exercise full and partial 16-edge loads. The central atom of each
    # cluster has exactly the specified degree. Keep the same odd total
    # size so the last warp also contains a padded receiver.
    clusters = []
    if index == 1:
        for count in (15, 16, 17, 31, 32, 33):
            angle = 2 * np.pi * np.arange(count) / count
            shell = np.column_stack((4.5 * np.cos(angle), 4.5 * np.sin(angle), np.zeros(count)))
            cluster = Atoms(numbers=[8 if sto else 14] * (count + 1),
                            positions=np.vstack((np.zeros(3), shell)), cell=[24] * 3)
            clusters.append(cluster)
            del atoms[-len(cluster):]
    graph, _, _ = build_graph([atoms, *clusters, isolated], model.r_max + skin, model.species_of)
    if index == 8:
        assert 48 < len(graph.sender) / len(graph.positions) <= 74
    if clusters:
        counts = np.bincount(graph.receiver, minlength=len(graph.positions))
        start = len(atoms)
        for cluster in clusters:
            assert counts[start] == len(cluster) - 1
            start += len(cluster)
    if index in (3, 4):
        degree = len(graph.sender) / len(graph.positions)
        lower, upper = (96, 100) if sto else (52, 64)
        assert lower < degree <= upper if index == 3 else degree > upper
    if index in (5, 6, 7):
        degree = len(graph.sender) / len(graph.positions)
        limit = 116 if sto else 74
        if index == 5:
            assert (100 if sto else 64) < degree <= limit
        elif index == 7:
            assert degree > limit
    dg = model.device_graph(graph)
    for step in range(3):
        x = graph.positions.copy()
        x[0, 0] += step * 0.0001
        dg.positions = x
        out = model.compute_graph(dg, forces=True, virial=True)
        np.testing.assert_array_equal(out["forces"][-1], np.zeros(3))
        for key, value in out.items():
            assert np.isfinite(value).all()
            outputs[f"{index}/{step}/{key}"] = value
np.savez(sys.argv[1], **outputs)
"""


@pytest.mark.parametrize("material,large,small", [("si", 10649, 511), ("sto", 8641, 321)])
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm86_large_replay(tmp_path, material, large, small, precision):
    import torch

    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires SM86")

    def evaluate(name, override):
        env = python_env(
            {"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **override},
            remove=[k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT",
                                                          "TM_SPLINE_PLANES", "TM_MX_H16"))],
        )
        return run_python(_RUN, tmp_path / f"{name}.npz", material, precision, cwd=ROOT, env=env).stderr

    slabs = "SM86 receiver slabs"
    ordered = "SM86 ordered receiver"
    channels = 64 if material == "sto" else 32
    # An explicit compact table keeps both original mixed schedules.
    linear = {"TM_MX_H16": "2"} if precision == "mixed" else {"TM_FWD_CPT": "1", "TM_RECV_STAGE": "32"}
    for name, override in [("auto", {}), ("linear", linear)]:
        log = evaluate(name, override)
        medium = (625, 1080) if material == "sto" else (512, 1728)
        small_auto = material == "si" and precision == "fp32" and name == "auto"
        for schedule in ("SM86 slab grid", "SM86 split receiver", "SM86 spline row reuse", slabs, ordered):
            for n in (large, large - 2):
                assert (f"{schedule}, N={n}" in log) == (name == "auto"), log
            for n in medium:
                assert (f"{schedule}, N={n}," in log or f"{schedule}, N={n}\n" in log) == (
                    name == "auto" and precision == "fp32"
                ), log
            # The 511-row Si graph uses a single edge group in fp32.
            # The 321-row oxide and both mixed cases keep the fallback.
            assert (f"{schedule}, N={small}" in log) == (small_auto and schedule != "SM86 split receiver"), log
            for n in (large - 1, large - 3, medium[0] + 1):
                assert f"{schedule}, N={n}" not in log
        assert (f"SM86 unsplit receiver, N={small}" in log) == small_auto, log
        assert ("SM86 split receiver, N=510" in log) == small_auto, log
        assert "SM86 unsplit receiver, N=510" not in log
        assert f"SM86 unsplit receiver, N={medium[0]}" not in log
        if name == "auto":
            assert f"SM86 spline row reuse, N={large}, channels=16" in log
            assert f"{slabs}, N={large - 2}, channels={channels}" in log

    if precision == "mixed":
        # A forward override must leave the ordered backward pass available.
        compact = evaluate("compact", {"TM_FWD_CPT": "2"})
        assert "SM86 slab grid" not in compact and "SM86 spline row reuse" not in compact
        assert f"{ordered}, N={large}" in compact

    # Without the permutation, only three-species graphs still group channels.
    fallback = evaluate("fallback", {"TM_CONV_ORDER": "0"})
    assert (f"{slabs}, N={large - 2}" in fallback) == (material == "sto")
    assert f"SM86 split receiver, N={large - 2}" in fallback
    assert "SM86 unsplit receiver" not in fallback
    assert ordered not in fallback
    assert "SM86 spline row reuse" not in fallback

    with np.load(tmp_path / "linear.npz") as ref, np.load(tmp_path / "auto.npz") as got:
        assert got.files == ref.files
        for key in ref.files:
            if key.endswith("/energy") or key.endswith("/node_energy"):
                # Only the two eligible mixed shapes switch from compact
                # midpoint coefficients to the receiver's fp32 coefficients.
                if precision == "mixed" and key.startswith(("1/", "3/")):
                    np.testing.assert_allclose(got[key], ref[key], rtol=2e-6, atol=2e-6, err_msg=key)
                else:
                    np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                # Atomic gradient updates may arrive in a different order.
                scale = max(1.0, np.abs(ref[key]).max())
                assert np.abs(got[key] - ref[key]).max() <= 2e-5 * scale, key
