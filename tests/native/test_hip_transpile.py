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


_CODE_NOISE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_NOT_FUNCTIONS = re.compile(r"(?:namespace|struct|class|union|enum|using|typedef|extern|static_assert|return)\b")


def _code(text):
    """Source without comments and string/character literals."""
    return _CODE_NOISE.sub(" ", text)


def _signatures(code):
    """(name, start, end, is_definition) of unqualified namespace-scope functions and kernels (column 0)."""
    for line in re.finditer(r"^[A-Za-z_][^\n]*", code, re.M):
        start = line.start()
        stop = min((i for i in (code.find("{", start), code.find(";", start)) if i >= 0), default=-1)
        if stop < 0:
            continue
        signature = re.sub(r"^template\s*<[^>]*>\s*", "", code[start:stop])
        signature = re.sub(r"\b(?:__launch_bounds__|__align__|alignas)\s*\([^)]*\)", " ", signature)
        if _NOT_FUNCTIONS.match(signature) or "(" not in signature:
            continue
        head = signature[:signature.index("(")]
        match, words = re.search(r"([A-Za-z_]\w*)\s*$", head), head.split()
        if not match or not words or "=" in head or "::" in words[-1]:  # member definitions: class names change
            continue
        if match.group(1) in ("operator", "if", "for", "while", "switch"):
            continue
        yield match.group(1), start, stop, code[stop] == "{"


def _free_functions(text):
    """(defined, declared) names, see _signatures."""
    defined, declared = set(), set()
    for name, _, _, is_definition in _signatures(_code(text)):
        (defined if is_definition else declared).add(name)
    return defined, declared


def _uses(text):
    """Code that can use a function: comments, literals and namespace-scope declarations removed."""
    code = _code(text)
    keep = [True] * len(code)
    for _, start, stop, is_definition in _signatures(code):
        if not is_definition:
            keep[start:stop + 1] = [False] * (stop + 1 - start)
    return "".join(c if k else " " for c, k in zip(code, keep))


def _referenced(name, code):
    """name is called, launched or instantiated (not a member access)."""
    return re.search(rf"(?<![\w.])(?<!->){re.escape(name)}\s*[(<]", code) is not None


# Polar operations are not part of the generic HIP port, but the generated engine still references their factory
# and long-range entry points (#355, defect 2, tracked separately). Remove names here as that gap is closed; any
# other reference to a CUDA definition the HIP build lacks fails below.
KNOWN_MISSING_HIP_DEFINITIONS = {"make_cuda_polar_op", "lr_begin", "lr_backward_begin", "lr_geom_bytes"}


def _generated(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    return {path.relative_to(tmp_path).as_posix(): path.read_text()
            for path in sorted(tmp_path.rglob("*")) if path.suffix in (".hip", ".cuh", ".hpp")}


def _missing_definitions(generated):
    """{name: generated files referencing it} for canonical CUDA definitions the HIP build lacks.

    Canonical: every namespace-scope function or kernel defined in a CUDA source, transpiled or not. HIP: the
    generated sources and the handwritten cpp/src/hip files.
    """
    canonical = set()
    for path in sorted((ROOT / "cpp/src/cuda").iterdir()):
        if path.suffix in (".cu", ".cuh", ".hpp"):
            canonical |= _free_functions(path.read_text())[0]
    available = set()
    for text in list(generated.values()) + [path.read_text() for path in sorted((ROOT / "cpp/src/hip").iterdir())]:
        available |= _free_functions(text)[0]
    assert "tc_gemm" in canonical and "k_lin_tc2" in canonical and "make_cuda_node_op" in available
    code = {name: _uses(text) for name, text in generated.items()}
    missing = {}
    for name in sorted(canonical - available):
        users = sorted(file for file, text in code.items() if _referenced(name, text))
        if users:
            missing[name] = users
    return missing


def test_generated_sources_reference_no_missing_definition(tmp_path, translator):
    """A call into a function whose definition transpilation removed (or never ported) fails here, not at link
    time on a ROCm host (#355: tc_gemm, defined in the removed NVIDIA linear region, called by the exact radial MLP)."""
    missing = _missing_definitions(_generated(tmp_path, translator))
    assert set(missing) <= KNOWN_MISSING_HIP_DEFINITIONS, missing


def test_missing_definition_check_detects_a_removed_callee(tmp_path, translator):
    """Negative control: generated HIP with the exact radial GEMM call put back is reported."""
    generated = _generated(tmp_path, translator)
    radial = generated["hip_radial.hip"]
    call = "    E.gemm(false, false, m, n, k, 1.0, A, k, B, n, 0.0, C, ldc);"
    assert radial.count(call) == 1 and "tc_gemm" not in _code(radial)
    assert "tc_gemm" not in _code(generated["hip_engine_impl.cuh"])
    generated["hip_radial.hip"] = radial.replace(call, "    if (!tc_gemm(E, m, n, k, A, B, C, ldc))" + call[3:])
    assert _missing_definitions(generated).get("tc_gemm") == ["hip_radial.hip"]


def test_exact_radial_gemm_anchor_change_fails_closed(translator):
    source = (ROOT / "cpp/src/cuda/cuda_radial.cu").read_text()
    changed = source.replace("if (!tc_gemm(E, m, n, k, A, B, C, ldc))", "if (!tc_gemm(E, m, n, k, A, B, C, ldc, 0))")
    assert changed != source
    with pytest.raises(ValueError, match="expected one occurrence"):
        translator.adapt("cuda_radial.cu", changed)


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
