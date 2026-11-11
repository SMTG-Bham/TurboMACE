"""Fail closed when canonical GPU changes outgrow the reviewed HIP adaptation."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import re
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def translator():
    spec = spec_from_file_location("tm_hip_transpile", ROOT / "build_tools/hip_transpile.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.insert(0, str(ROOT / "build_tools"))
    try:
        yield module
    finally:
        sys.path.remove(str(ROOT / "build_tools"))


def test_generated_engine_has_no_nvidia_execution_paths(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    compiled = "\n".join(path.read_text() for path in tmp_path.glob("*.hip"))
    compiled = re.sub(r"//[^\n]*|/\*.*?\*/", "", compiled, flags=re.S)
    # These cannot merely be disabled at runtime: NVIDIA assembly, driver/JIT
    # calls and ambiguous-width collectives must not reach the AMD compiler.
    assert not re.search(r"\basm\s*(?:volatile\s*)?\(|\bcuLaunchKernel\b|\bCUfunction\b|\bcompile_nvrtc\b", compiled)
    assert "__syncwarp" not in compiled
    assert not re.search(r"\b__shfl\w*_sync\b", compiled)
    assert "hipGraphLaunch(" not in compiled
    node = (tmp_path / "hip_node_ops.hip").read_text()
    assert "E.gemm(" in node and "lsm::" not in node
    assert "k_conv_bwd_send_blk" in (tmp_path / "hip_conv.hip").read_text()
    manifest = json.loads((tmp_path / "source-manifest.json").read_text())
    assert len(manifest) == len(translator.STAGES) * 2 + 5
    assert all(len(value) == 64 for value in manifest.values())


def test_generic_port_preserves_all_operator_factories(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    source = "\n".join((ROOT / f"cpp/src/cuda/cuda_{stage}.cu").read_text() for stage in translator.STAGES)
    target = "\n".join((tmp_path / f"hip_{stage}.hip").read_text() for stage in translator.STAGES)
    # Factory dispatch is the actual lowered op contract, including fused ops.
    kinds = lambda text: set(re.findall(r'kind\s*==\s*"([a-z_]+)"', text))
    assert kinds(source) and kinds(source) == kinds(target)


def test_structural_source_changes_require_port_review(translator):
    original = (ROOT / "cpp/src/cuda/cuda_node_ops.cu").read_text()
    changed = original.replace("// ---------------------------------------------------------------- small-row linear",
                               "// relocated NVIDIA linear kernel section")
    with pytest.raises(ValueError, match="anchors changed"):
        translator.adapt("cuda_node_ops.cu", changed)
