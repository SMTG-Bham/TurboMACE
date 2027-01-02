"""Mid-sized CUDA linears on complete and partial species ranges."""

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
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
program = export_model(make_model(seed=12, hidden="128x0e+128x1o", zs=(6, 14), r_max=6.0, radial_MLP=(64, 64, 64)))
outputs = {}
crossover = sys.argv[2:] == ["crossover"]
for prec in (("fp32", "fp64") if crossover else ("fp32", "fp64", "mixed")):
    model = load(program, device="cuda", precision=prec, elements=[6, 14])
    counts = (511, 512, 513, 768, 769, 648)
    if sys.argv[2:] == ["split"]:
        counts = (1024, 1025, 4096)
    elif sys.argv[2:] == ["tcgen05"]:
        counts = (511, 512, 1025, 4096)
    elif sys.argv[2:] == ["sm80"]:
        counts = (255, 256, 257, 431, 432, 511, 512, 513, 640, 648, 767, 768, 769, 1296, 1297)
    elif crossover:
        counts = (768, 769, 1000, 1023, 1024, 1025)
    elif prec == "fp32":
        # Full SIMT tiles with one and two species, then a partial final range.
        # Small full tiles with different K splits, plus a partial species range.
        counts += (896, 1024, 1025, 64, 128, 256, 640, 641)
        # Mask final row counts around a tile boundary in the 128-channel fp32 kernels.
        counts += (1151, 1152, 1153, 4095)
    elif prec == "fp64":
        counts += (1025, 1151, 1152, 1153, 4095)  # references of the split products of an A100
    for count in counts:
        a = bulk("Si", "diamond", a=5.43, cubic=True) * (4, 4, (count + 127) // 128)
        del a[count:]
        if count in (640, 1024):
            a.numbers[::2] = 6
        elif count == 648 or count % 2:
            a.numbers[::3] = 6
        a.rattle(0.03, seed=8)
        graph, _, _ = build_graph([a], model.r_max + 0.1, model.species_of)
        dg = model.device_graph(graph)
        for step in range(3):
            dg.positions = graph.positions.copy()
            dg.positions[0, 0] += step * 0.002
            result = model.compute_graph(dg, forces=True, virial=True)
            for key, value in result.items():
                assert np.isfinite(value).all()
                outputs[f"{prec}/{count}/{step}/{key}"] = value
np.savez(sys.argv[1], **outputs)
"""


def test_mid_linear_dispatch(tmp_path):
    """Keep reduction order in full precision, and mixed output and the split products of an A100 within tolerance."""
    import torch

    split = torch.cuda.get_device_capability() == (8, 0) and \
        torch.cuda.get_device_properties(0).multi_processor_count == 108  # (TM_LIN_BIG_BN turns these off)
    for name, switches in (("auto", {}), ("original", {"TM_LIN_SMALL_CTA": "2", "TM_LIN_BIG_BN": "64"})):
        env = python_env(
            {"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", "TM_LIN_TC5": "0", **switches},  # (the other kernels)
            remove=("TM_LIN_SMALL", "TM_LIN_SMALL_N", "TM_LIN_SMALL_CTA", "TM_LIN_SMALL_KCD",
                    "TM_LIN_SMALL_SK", "TM_LIN_SMALL_RM", "TM_LIN_SMALL_DB", "TM_MX_LIN", "TM_LIN_TC",
                    "TM_LIN_BIG_BN", "TM_LIN_BIG", "TM_LIN_BIG_N"),
        )
        run_python(_RUN, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
    with np.load(tmp_path / "original.npz") as ref, np.load(tmp_path / "auto.npz") as got:
        assert ref.files == got.files
        for key in ref.files:
            prec, index, _, output = key.split("/")
            # 648 nodes split into two partial species ranges of 216 and 432.
            count = int(index)
            if prec == "fp64" and count > 1024:  # only the reference of fp32
                continue
            if not (512 <= count <= 768 if prec == "mixed" else split and prec == "fp32" and count > 1024):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                fp64 = ref[key.replace(f"{prec}/", "fp64/")]
                if output == "energy":
                    assert abs(got[key][0] - fp64[0]) / count < 1e-6
                else:
                    error = np.linalg.norm(got[key] - fp64) / max(1e-12, np.linalg.norm(fp64))
                    assert error < 2e-5, (key, error)


def test_fp32_small_linear_crossover(tmp_path):
    """Check the automatic fp32 schedule against double precision on both sides of its size limits."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    env = python_env(
        {"TM_GRAPH": "1", "TM_DETERMINISTIC": "0"},
        remove=("TM_LIN_SMALL", "TM_LIN_SMALL_N", "TM_LIN_SMALL_CTA", "TM_LIN_SMALL_KCD",
                "TM_LIN_SMALL_SK", "TM_LIN_SMALL_RM", "TM_LIN_SMALL_DB", "TM_MX_LIN", "TM_LIN_TC",
                "TM_LIN_BIG_BN", "TM_LIN_BIG", "TM_LIN_BIG_N", "TM_LIN_BIG_SUM", "TM_CONV_ATOMIC"),
    )
    path = tmp_path / "crossover.npz"
    run_python(_RUN, path, "crossover", cwd=ROOT, env=env)
    with np.load(path) as results:
        for key in results.files:
            prec, count, _, output = key.split("/")
            if prec != "fp32":
                continue
            x, ref = results[key], results[key.replace("fp32/", "fp64/")]
            if output == "energy":
                assert abs(x[0] - ref[0]) / int(count) < 1e-6, key
            else:
                error = np.linalg.norm(x - ref) / max(1e-12, np.linalg.norm(ref))
                assert error < 2e-5, (key, error)


def test_sm80_small_graph_accuracy(tmp_path):
    """Check A100 fp32 tiles, receiver splits and mixed linears with changing positions."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80")
    env = python_env(
        {"TM_GRAPH": "1", "TM_DETERMINISTIC": "0"},
        remove=("TM_CONV_ATOMIC", "TM_RECV_STAGE", "TM_RECV_RB", "TM_RECV_CPT", "TM_LIN_SMALL",
                "TM_LIN_SMALL_N", "TM_LIN_SMALL_CTA", "TM_LIN_SMALL_DB", "TM_LIN_TC", "TM_MX_LIN",
                "TM_LIN_SMALL_RM", "TM_LIN_SMALL_KCD", "TM_LIN_SMALL_SK", "TM_LIN_BIG", "TM_LIN_BIG_N",
                "TM_LIN_BIG_BN", "TM_LIN_BIG_SUM", "TM_LIN_NARROW", "TM_LIN_WT", "TM_LIN_TC_CHAIN",
                "TM_LIN_TC2", "TM_LIN_TC2_N", "TM_MX_BN", "TM_MX_FIX", "TM_MX_K32"),
    )
    path = tmp_path / "ampere.npz"
    run_python(_RUN, path, "sm80", cwd=ROOT, env=env)
    with np.load(path) as results:
        for key in results.files:
            prec, count, _, output = key.split("/")
            if prec == "fp64":
                continue
            x, ref = results[key], results[key.replace(prec + "/", "fp64/")]
            if output == "energy":
                assert abs(x[0] - ref[0]) / int(count) < 1e-6, key
            else:
                error = np.linalg.norm(x - ref) / max(1e-12, np.linalg.norm(ref))
                assert error < 2e-5, (key, error)


def test_split_fp32_linear_crossover(tmp_path):
    """Split products should affect only eligible fp32 calls, including graph replay. A whole A100 takes them by default,
    and TM_LIN_TC=0 turns them off."""
    import torch

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100")
    a100 = torch.cuda.get_device_capability() == (8, 0) and \
        torch.cuda.get_device_properties(0).multi_processor_count == 108
    remove = tuple(k for k in os.environ if k.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_")))
    for name, mode in (("default", {"TM_LIN_TC5": "0"}), ("split", {"TM_LIN_TC": "3"}), ("off", {"TM_LIN_TC": "0"})):
        env = python_env({"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", **mode}, remove=remove)
        run_python(_RUN, tmp_path / f"{name}.npz", "split", cwd=ROOT, env=env)
    changed = False
    with (np.load(tmp_path / "default.npz") as ref, np.load(tmp_path / "split.npz") as got,
          np.load(tmp_path / "off.npz") as off):
        assert got.files == ref.files == off.files
        for key in ref.files:
            precision, n, _, output = key.split("/")
            if precision != "fp32" or int(n) <= 1024:
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
                continue
            if a100:
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            changed |= not np.array_equal(got[key], off[key] if a100 else ref[key])
            fp64 = ref[key.replace("fp32/", "fp64/")]
            if output == "energy":
                assert abs(got[key][0] - fp64[0]) / int(n) < 1e-6, key
            else:
                error = np.linalg.norm(got[key] - fp64) / max(1e-12, np.linalg.norm(fp64))
                assert error < 2e-5, (key, error)
    assert changed, "split-fp16 path did not change any eligible fp32 outputs"


def test_tcgen05_linears(tmp_path):
    """On data-centre Blackwell large fp32 calls take the tcgen05 products: no further from fp64 than the other fp32
    kernels, and only where they are meant to run."""
    import torch

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires tcgen05 (SM100 or SM103)")
    remove = tuple(k for k in os.environ if k.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_")))
    for name, mode in (("default", {}), ("off", {"TM_LIN_TC5": "0"})):
        env = python_env({"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", **mode}, remove=remove)
        run_python(_RUN, tmp_path / f"{name}.npz", "tcgen05", cwd=ROOT, env=env)
    errors = {"default": [], "off": []}
    with np.load(tmp_path / "default.npz") as got, np.load(tmp_path / "off.npz") as off:
        for key in off.files:
            precision, n, _, output = key.split("/")
            if precision != "fp32" or int(n) < 512:
                np.testing.assert_array_equal(got[key], off[key], err_msg=key)
            elif output == "forces":
                fp64 = off[key.replace("fp32/", "fp64/")]
                for name, results in (("default", got), ("off", off)):
                    errors[name].append(np.linalg.norm(results[key] - fp64) / np.linalg.norm(fp64))
    assert np.mean(errors["default"]) < np.mean(errors["off"]), errors
