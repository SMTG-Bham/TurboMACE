"""CUDA host code without a CUDA toolkit or GPU: NVRTC source compilation and failure cleanup, how the engine finds
libnvrtc, device-buffer failure invariants, and the shared CUDA/JIT arithmetic and by-value argument layout."""

import os
import shutil
import subprocess
import sys

import pytest

from support.process_helpers import DL_LIBS, TESTS, run_native_test

_INCLUDES = ("tests/native", "cpp/src/cuda", "cpp/include")


def test_nvrtc_compilation_and_cleanup(tmp_path):
    run_native_test(tmp_path, "cuda_compile_test.cpp", flags=("-Wall", "-Wextra", "-Werror"), includes=_INCLUDES,
                    libs=DL_LIBS)


def test_versioned_nvrtc_name_does_not_depend_on_include_order(tmp_path):
    # cuda_kernel_cache.cu and cuda_symcon.cu reach cuda_nvrtc.hpp before any <cuda.h>; the CUDA 13 wheel linked such
    # a copy of the inline loader, which tried only libnvrtc.so
    run_native_test(tmp_path, "cuda_nvrtc_load_test.cpp", flags=("-Wall", "-Wextra", "-Werror"), includes=_INCLUDES,
                    libs=DL_LIBS)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="loading by ELF soname")
def test_engine_finds_the_preloaded_pip_libnvrtc_by_soname(tmp_path):
    # NVIDIA's pip packages ship only libnvrtc.so.13 (nvidia/cu13/lib, off the library path); turbomace._core_loader
    # preloads it by path, and the engine's dlopen("libnvrtc.so.13") must find that copy
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        pytest.skip("a C compiler is required for the stub libnvrtc")
    lib = tmp_path / "pip" / "nvidia" / "cu13" / "lib" / "libnvrtc.so.13"
    lib.parent.mkdir(parents=True)
    subprocess.run([compiler, "-shared", "-fPIC", "-Wl,-soname,libnvrtc.so.13", "-o", str(lib),
                    str(TESTS / "native" / "nvrtc_stub_library.c")], check=True, capture_output=True, timeout=60)
    run_native_test(tmp_path, "cuda_nvrtc_load_test.cpp", flags=("-Wall", "-Wextra", "-Werror"), includes=_INCLUDES,
                    libs=DL_LIBS, args=(lib,))


def test_cuda_buffer_allocation_failure_and_overflow(tmp_path):
    run_native_test(tmp_path, "cuda_buffer_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native", "cpp/src/cuda"))


def test_shared_cuda_layout_and_arithmetic(tmp_path):
    run_native_test(tmp_path, "cuda_math_test.cpp", flags=("-O2", "-Wall", "-Wextra", "-Werror"),
                    includes=("cpp/src/cuda",))


@pytest.mark.parametrize(("targets", "ampere_only"), [
    (None, 0), ("750", 0), ("750,800", 0), ("800,900,1000", 1),
])
def test_cuda_device_and_selected_image(tmp_path, targets, ampere_only):
    flags = ["-Wall", "-Wextra", "-Werror", f"-DAMPERE_ONLY={ampere_only}"]
    if targets:
        flags.append(f"-D__CUDA_ARCH_LIST__={targets}")
    run_native_test(tmp_path, "cuda_target_test.cpp", flags=flags, includes=_INCLUDES)


def test_cuda_convolution_shared_memory_dispatch(tmp_path):
    run_native_test(tmp_path, "cuda_conv_launch_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("cpp/src/cuda",))


def test_projection_weight_rounding(tmp_path):
    run_native_test(tmp_path, "projection_precision_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("cpp/include",))


@pytest.mark.parametrize(("native", "toolkit", "expected"), [
    ("100-real", "80-real;90-real;100-real;121", "native"),
    ("80-real;90-real", "75-real;80-real;90", "native"),
    ("No CUDA devices found.-real", "75-real;80-real;90-real;100-real;121", "80-real;86-real;89-real;90;100-real"),
    ("", "52-real;80-real;90", "80-real;86-real;89-real;90"),
])
def test_native_build_without_a_gpu_covers_the_supported_cards(tmp_path, native, toolkit, expected):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("needs CMake")
    script = tmp_path / "check.cmake"
    script.write_text("cmake_minimum_required(VERSION 3.24)\n"
                      f'include("{(TESTS.parent / "build_tools/cuda_architectures.cmake").as_posix()}")\n'
                      f'turbomace_native_architectures(archs "{native}" "{toolkit}")\nmessage(STATUS "got <${{archs}}>")\n')
    result = subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert f"got <{expected}>" in result.stdout
    assert ("No NVIDIA GPU" in result.stderr) == (expected != "native")
