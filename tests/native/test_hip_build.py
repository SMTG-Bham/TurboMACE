"""HIP opt-in configuration failures without requiring a ROCm installation."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]


def configure_hip(tmp_path, *, enabled, system="Linux", architectures=None):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("CMake is required for the HIP configuration checks")
    # Script mode is intentional: OFF must not inspect compilers, packages or
    # hardware, and invalid ON requests must fail before toolchain discovery.
    settings = ["cmake_minimum_required(VERSION 3.24)",
                f"set(TURBOMACE_HIP {'ON' if enabled else 'OFF'})",
                f'set(CMAKE_SYSTEM_NAME "{system}")']
    if architectures is not None:
        settings.append(f'set(CMAKE_HIP_ARCHITECTURES "{architectures}")')
    settings.append(f'include("{ROOT.as_posix()}/build_tools/hip_backend.cmake")')
    script = tmp_path / "check.cmake"
    script.write_text("\n".join(settings), encoding="utf-8")
    return subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("system", ["Linux"])
def test_disabled_hip_does_not_probe_toolchain(tmp_path, system):
    result = configure_hip(tmp_path, enabled=False, system=system)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("system", ["Darwin"])
def test_enabled_hip_rejects_unimplemented_platform(tmp_path, system):
    result = configure_hip(tmp_path, enabled=True, system=system, architectures="gfx942")
    assert result.returncode != 0
    assert "currently requires Linux" in result.stderr


@pytest.mark.parametrize("architectures", [None, "gfx942;native", "all", "sm_80", "gfx90a,gfx1100", "gfx90a;", "gfx90a:xnack"])
def test_enabled_hip_requires_explicit_architectures(tmp_path, architectures):
    result = configure_hip(tmp_path, enabled=True, architectures=architectures)
    assert result.returncode != 0
    assert "set CMAKE_HIP_ARCHITECTURES to explicit gfx targets" in result.stderr


@pytest.mark.parametrize("architectures", ["gfx90a:sramecc+:xnack-;gfx1100", "gfx9-4-generic"])
def test_explicit_target_ids_reach_compiler_discovery(tmp_path, architectures):
    # In script mode this is the intentional stopping point, before looking for ROCm.
    result = configure_hip(tmp_path, enabled=True, architectures=architectures)
    assert result.returncode != 0
    assert "enable_language" in result.stderr
