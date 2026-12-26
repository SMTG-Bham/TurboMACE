"""Guard the port at the boundary with the pinned dispersion sources."""
from pathlib import Path
import re

import pytest

from build_tools import hip_dispersion


ROOT = Path(__file__).resolve().parents[2]


def test_generated_hip_dispersion_sources(tmp_path):
    hip_dispersion.generate(ROOT, tmp_path)
    gpu = tmp_path / "src/hip"
    original = ROOT / "cpp/dispersion/src/cuda"
    assert {x.stem for x in gpu.glob("*.hip")} == {x.stem for x in original.glob("*.cu")}
    for source in tmp_path.rglob("*"):
        if source.is_file():
            assert not re.search(r"\bcuda[A-Z]|::cuda\b|__syncwarp|__shfl|__ballot|__ldcg|<cub/|<cuda_runtime",
                                 source.read_text()), source
    assert "HipDispersionContext" in (tmp_path / "bridge.hip").read_text()
    assert "hip/hip_runtime.h" in (tmp_path / "src/common/d3_math.hpp").read_text()
    atm = (gpu / "k_atm.hip").read_text()
    assert "kWarpsPerBlock" not in atm and "kWarpBlock" not in atm
    assert atm.count("<<<blocks, kWarpSize,") == 3
    assert atm.count("__syncthreads();") == 3
    solver = (gpu / "k_eeq_solver.hip").read_text()
    assert "kSmallThreads = kWarpSize" in solver
    assert "<<<1, kWarpSize," in solver and "hipLaunchCooperativeKernel" in solver
    assert "hipDeviceAttributeMaxSharedMemoryPerBlock" in solver
    assert (gpu / "neighbor.hip").read_text().count("subgroup::ballot32") == 4
    scan = (gpu / "cub_primitives.hip").read_text()
    assert "rocprim::exclusive_scan" in scan and "hipcub::DeviceRadixSort" in scan


@pytest.mark.parametrize("op", ["__syncwarp();", "__shfl_down_sync(mask, v, 2);", "__ballot_sync(mask, x);"])
def test_unreviewed_subgroups_fail_generation(op):
    with pytest.raises(ValueError, match="unaudited"):
        hip_dispersion.adapt("future.cu", op)
    with pytest.raises(ValueError, match="recheck"):
        hip_dispersion.adapt("k_atm.cu", op)
