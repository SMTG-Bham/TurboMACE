"""Fail closed when canonical GPU changes outgrow the reviewed HIP adaptation."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import re
import sys
import os
import shutil
import subprocess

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


def test_opt_in_runtime_add_keeps_generic_backward_and_fallback(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    node = (tmp_path / "hip_node_ops.hip").read_text()
    add = node[node.index("struct CAdd : COp {"):node.index("struct CAct : COp {")]
    assert "!hip_detail::rtc::add_enabled()" in add
    assert "std::make_shared<hip_detail::rtc::AddContext>(E.device)" in add
    forward, backward = add.split("  void backward(")
    assert "rtc_add->launch(E.gv.N" in forward and "k_add<<<" in forward
    assert "rtc_add->launch" not in backward and "k_axpy<<<" in backward
    assert "rtc_add_launches" in (tmp_path / "hip_engine.hip").read_text()


def test_structural_source_changes_require_port_review(translator):
    original = (ROOT / "cpp/src/cuda/cuda_node_ops.cu").read_text()
    changed = original.replace("// ---------------------------------------------------------------- small-row linear",
                               "// relocated NVIDIA linear kernel section")
    with pytest.raises(ValueError, match="anchors changed"):
        translator.adapt("cuda_node_ops.cu", changed)


def test_generic_port_preserves_checkpoint_backward_reads_and_replay(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    # These declarations control which layer intermediates the planner must
    # keep or reproduce. Check the generic selection, not only factory names.
    for stage in ("conv", "symcon", "node_ops", "radial"):
        source = (ROOT / f"cpp/src/cuda/cuda_{stage}.cu").read_text()
        target = (tmp_path / f"hip_{stage}.hip").read_text()
        reads = lambda text: re.findall(r"void bwd_reads\([^)]*\) const override\s*\{[^}]*\}", text)
        assert reads(source) and reads(source) == reads(target), stage
    engine = (tmp_path / "hip_engine.hip").read_text()
    radial = (tmp_path / "hip_radial.hip").read_text()
    assert "E.ckpt_mode = 0" in engine  # no automatic change to the existing default
    assert "for (int j : E.replay_before[size_t(i)])" in engine
    assert "rop.forward(E)" in engine
    assert "if (!vb.nb || E.checkpoint ||" in radial  # density forward fusion must not hide a replayed read


def test_receiver_tiles_keep_only_qualified_generic_policies(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    engine = (tmp_path / "hip_engine.hip").read_text()
    plan = (tmp_path / "hip_plan.hip").read_text()
    conv = (tmp_path / "hip_conv.hip").read_text()
    radial = (tmp_path / "hip_radial.hip").read_text()
    for policy in ("E.auto_tile = false", "E.lazy_mode = 0", "E.narrow_keep = 0",
                   "E.recompute_inputs = false", "E.regrow_tiles = false", "E.grow_tiles = false",
                   "E.node_virial = 1"):
        assert policy in engine
    for field in ("tile_keep_mask", "tile_layer_count", "tile_lists_lazy", "tile_kept_value_bytes"):
        assert f'm["{field}"]' in engine
    # Stable receiver slices retain global edge identities and gather senders;
    # no divergent barrier/slab kernel is reintroduced by policy exposure.
    assert "k_conv_bwd_send_blk<<<" in conv and "k_conv_bwd_send<<<" not in conv
    assert "__syncwarp" not in conv and "E.gv" in conv
    assert "lazy_lists" in plan and "tile_keep" in plan
    # Exact radial weights remain full-graph; receiver tiling cannot budget
    # these as though they only covered the active receiver slice.
    assert "Wm" in radial and "dWm" in radial


def test_new_cuda_view_policies_cannot_enable_on_hip(tmp_path, translator):
    """Execute generated guards with both CUDA A/B variables explicitly enabled."""
    from hip_generic_ops import _function
    import hashlib
    canonical = [ROOT / f"cpp/src/cuda/cuda_{stage}.cu" for stage in ("radial", "graph", "conv")]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in canonical}
    translator.generate(ROOT, tmp_path / "generated")
    radial = (tmp_path / "generated/hip_radial.hip").read_text()
    graph = (tmp_path / "generated/hip_graph.hip").read_text()
    conv = (tmp_path / "generated/hip_conv.hip").read_text()
    assert "std::pair<int64_t, int64_t> w_cols() const" in conv
    assert "const auto [lo, hi] = w_cols();" in conv
    assert "HIP receiver tiling retains graph-sized exact weights" in radial
    engine = (tmp_path / "generated/hip_engine.hip").read_text()
    assert "HIP receiver tiling retains graph-sized exact weights" in engine
    assert "receiver tiling (which computes them per tile)" not in engine
    source = tmp_path / "guards.cpp"
    source.write_text(_function(radial, "bool rex_view_on()") + "\n" +
                      _function(graph, "static bool local_ids()") +
                      "\nint main() { return rex_view_on() || local_ids(); }\n")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler, "a host compiler is required for generated policy guards"
    executable = tmp_path / "guards"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(executable)], check=True)
    for value in ("0", "1"):
        subprocess.run([str(executable)], check=True,
                       env=os.environ | {"TM_REX_VIEW": value, "TM_TILE_LOCAL_IDS": value})
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in canonical}


@pytest.mark.parametrize("filename,anchor", [("cuda_radial.cu", "bool rex_view_on()"),
                                            ("cuda_graph.cu", "static bool local_ids()")])
def test_new_policy_anchor_changes_fail_closed(translator, filename, anchor):
    source = (ROOT / "cpp/src/cuda" / filename).read_text()
    with pytest.raises((ValueError, AssertionError)):
        translator.adapt(filename, source.replace(anchor, anchor.replace("()", "(int changed)")))
