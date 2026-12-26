"""Check the actual emitted HIP convolution programs with a CPU workgroup."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "tests/native"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="HIP preparation requires Linux")


@pytest.fixture(scope="module")
def emitter(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("C++ compiler required")
    path = tmp_path_factory.mktemp("hip-conv")
    subprocess.run([sys.executable, str(ROOT / "build_tools/hip_transpile.py"), "--root", str(ROOT),
                    "--output", str(path)], check=True, timeout=60)
    source = (path / "hip_conv.hip").read_text()
    literal = source.split("static constexpr char hip_conv_math[] = ", 1)[1].split(')TM_MATH";', 1)[0]
    (path / "conv_types.inc").write_text(literal + ')TM_MATH"')
    program = path / "emit"
    subprocess.run([compiler, "-std=c++20", "-I", str(path), "-I", str(ROOT / "cpp/src/hip"),
                    str(NATIVE / "hip_conv_emit.cpp"), "-o", str(program)], timeout=60, check=True)
    return compiler, program


@pytest.mark.parametrize("precision,channels", [("fp32", 5), ("fp64", 65)])
@pytest.mark.parametrize("locations", [False, True])
def test_hip_convolution_partitions(emitter, tmp_path, precision, channels, locations):
    compiler, program = emitter
    options = ["locations"] if locations else []
    source = subprocess.check_output([program, precision, str(channels), *options], text=True, timeout=10)
    assert ("loc_q" in source) == locations
    source, *reverse = source.split("// reverse\n")
    assert len(reverse) == (0 if locations else 2)
    source, *buffered = source.split("// buffered\n")
    assert len(buffered) == 2
    forward, *receivers = source.split("// receiver\n")
    assert len(receivers) == 2
    parts = forward.split("// part\n")[1:]
    assert len(parts) == 2
    tables = "__device__ __constant__ int offsets"
    header = parts[0][:parts[0].index(tables)]
    code = [header]
    if locations:
        code.append("const int* cached_q = nullptr; const fp* cached_t = nullptr;")
    for i, part in enumerate(parts):
        assert part.startswith(header)
        assert part.count("__syncthreads()") == 2
        assert part.index("__syncthreads()") < part.index("if (u<C)")
        body = part[len(header):].replace("tm_conv_fwd(", f"forward_{i}(")
        code.append(f"namespace part{i} {{\n{body}}}\n")
    code.append("template<class... Args> void run_forward(Args... args) {\n"
                "  part0::forward_0(args...); __syncthreads(); part1::forward_1(args...);\n}")
    for i, part in enumerate(receivers):
        assert part.startswith(header) and "__shfl_down(v,d,32)" in part
        code.append(part[len(header):].replace("tm_conv_recv(", f"receiver_{i}("))
    code.append("template<class... Args> void run_receiver(Args... args) {\n"
                "  receiver_0(args...); __syncthreads(); receiver_1(args...);\n}")
    for i, part in enumerate(buffered):
        assert part.startswith(header) and "edge_grad[" in part
        code.append(part[len(header):].replace("tm_conv_recv(", f"buffered_{i}("))
    code.append("template<class... Args> void run_buffered(Args... args) {\n"
                "  buffered_0(args...); __syncthreads(); buffered_1(args...);\n}")
    if reverse:
        for i, part in enumerate(reverse):
            assert part.startswith(header) and "partial[" in part and "edge_grad" not in part
            code.append(part[len(header):].replace("tm_conv_recv(", f"reverse_{i}("))
        code.append("template<class... Args> void run_reverse(Args... args) {\n"
                    "  reverse_0(args...); __syncthreads(); reverse_1(args...);\n}")
    generated = "\n".join(code)
    if locations:
        generated = generated.replace("(args...)", "(cached_q,cached_t,args...)")
    (tmp_path / "kernels.inc").write_text(generated)
    replay = tmp_path / "replay"
    subprocess.run([compiler, "-std=c++20", "-pthread", "-I", str(tmp_path), f"-DTEST_CHANNELS={channels}",
                    "-I", str(ROOT / "cpp/src/hip"), f"-DTEST_LOCATIONS={int(locations)}",
                    str(NATIVE / "hip_conv_replay.cpp"), "-o", str(replay)], timeout=60, check=True)
    subprocess.run([replay], timeout=60, check=True)
