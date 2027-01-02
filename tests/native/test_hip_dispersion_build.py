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
    assert "(void)hipMemPoolDestroy(" in (gpu / "resources.cuh").read_text()
    assert "hip/hip_runtime.h" in (tmp_path / "src/common/d3_math.hpp").read_text()
    atm = (gpu / "k_atm.hip").read_text()
    assert "kWarpsPerBlock" not in atm and "kWarpBlock" not in atm
    assert "kAtmWarps = 1, kAtmBlock = kAtmWarps * kWarpSize;" in atm
    assert atm.count("<<<blocks, kWarpSize,") == 2 and atm.count("<<<blocks, threads, warps * bytes,") == 1
    assert atm.count("__syncthreads();") == 3
    pencils = (gpu / "k_pencils.hip").read_text()
    assert "kWarpsPerBlock" not in pencils and "kWarpBlock" not in pencils
    assert pencils.count("<<<blocks, kWarpSize,") == 5 and pencils.count("__syncthreads();") == 2
    assert (tmp_path / "src/common/pencils.hpp").is_file()  # (beside the d3_math.hpp that it includes)
    solver = (gpu / "k_eeq_solver.hip").read_text()
    assert "DispersionProfile::charge(result.eeq)" in (gpu / "d4_context.hip").read_text()
    for stage in ("context", "d4_context"):
        assert "DispersionProfile::stages(timer, stream)" in (gpu / f"{stage}.hip").read_text()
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


def test_generated_context_failure_cleanup(tmp_path):
    """Compile the same injected stream failures against the generated HIP lifecycle."""
    import os
    from support.process_helpers import run_native_test

    include = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "include"
    if not (include / "hip/hip_runtime.h").is_file():
        pytest.skip("needs HIP headers only")
    hip_dispersion.generate(ROOT, tmp_path)
    test = ROOT / "tests/native/dispersion_lifecycle_test.cpp"
    body = hip_dispersion.adapt(test.name, test.read_text())
    source = tmp_path / test.name
    source.write_text(body.replace("namespace cuda {", "namespace amd {"))
    run_native_test(tmp_path, source, flags=("-D__HIP_PLATFORM_AMD__", "-pthread"),
                    includes=(include, "cpp/dispersion/include", "cpp/dispersion/src", tmp_path / "src/hip"))
