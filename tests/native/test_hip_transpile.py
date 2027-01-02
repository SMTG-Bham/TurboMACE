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
    assert "sort_density_keys" not in compiled
    assert "k_edge_sum2_zbl<false, false, true," not in compiled
    assert not re.search(r"\b__shfl\w*_sync\b", compiled)
    assert "hipGraphLaunch(" not in compiled
    assert "preload_" not in compiled
    assert "k_geom_rows" not in compiled and "k_rows_" not in compiled  # (TM_SKIN_ROWS)
    assert "hipFuncGetAttributes(" not in compiled
    assert "hipDevAttr" not in compiled  # HIP spells device attributes hipDeviceAttribute*
    node = (tmp_path / "hip_node_ops.hip").read_text()
    assert "E.gemm(" in node and "lsm::" not in node
    assert "k_conv_bwd_send_blk" in (tmp_path / "hip_conv.hip").read_text()
    manifest = json.loads((tmp_path / "source-manifest.json").read_text())
    assert len(manifest) == len(translator.STAGES) * 2 + 9
    assert "cpp/src/cuda/cuda_neighbors.cu" in manifest
    assert all(len(value) == 64 for value in manifest.values())


def test_hip_host_tables_do_not_depend_on_cuda_grid_pruning(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    radial = (tmp_path / "hip_radial.hip").read_text()
    assert "prepare_host(E, use_five);" in radial
    # Keep the qualified methods in scripts/hip/qualify_foundation.py and
    # the capability matrix in sync with the actual HIP preparation path.
    assert re.findall(r"\buse_five\s*=(?!=)\s*(\w+)", radial) == ["false"]
    assert "prepare_bspline(" not in radial and "prepare_xtable(" not in radial
    assert 'env_flag("TM_TABLE_TRACE")' in radial and "HOST_TABLE %s rows" in radial
    assert "prune && !use_five" not in radial
    assert "TM_CUDA_GRID_PRUNE" not in radial


def test_generic_port_preserves_all_operator_factories(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    source = "\n".join((ROOT / f"cpp/src/cuda/cuda_{stage}.cu").read_text() for stage in translator.STAGES)
    target = "\n".join((tmp_path / f"hip_{stage}.hip").read_text() for stage in translator.STAGES)
    # Factory dispatch is the actual lowered op contract, including fused ops.
    kinds = lambda text: set(re.findall(r'kind\s*==\s*"([a-z_]+)"', text))
    assert kinds(source) and kinds(source) == kinds(target)
    # The six experimental polar ops have native implementations. MACEField and MACELES stay rejected.
    polar = kinds((ROOT / "cpp/src/cuda/cuda_polar.cu").read_text())
    assert polar == set(translator.POLAR_KINDS)
    stage = (tmp_path / "hip_polar.hip").read_text()
    assert kinds(stage) == polar - set(translator.UNSUPPORTED_POLAR)
    assert not re.search(r"cufft|lesmesh|CFieldTp|CLrLes|k_mesh", stage, re.I)
    rejected = re.search(r"for \(const char\* polar : \{([^}]*)\}\)", (tmp_path / "hip_engine.hip").read_text())
    assert rejected and set(re.findall(r'"([a-z_]+)"', rejected.group(1))) == polar


_POLAR_FACTORY_HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
struct COp { virtual ~COp() = default; };
struct Params {};
std::unique_ptr<COp> make_cuda_node_op(const std::string& kind, const Params&) {
  return kind == "linear" ? std::make_unique<COp>() : nullptr;
}
std::unique_ptr<COp> make_cuda_radial_op(const std::string&, const Params&) { return nullptr; }
std::unique_ptr<COp> make_cuda_conv_op(const std::string&, const Params&) { return nullptr; }
std::unique_ptr<COp> make_cuda_symcon_op(const std::string&, const Params&) { return nullptr; }
std::unique_ptr<COp> make_cuda_polar_op(const std::string& kind, const Params&) {
  return kind == "not_an_op" ? nullptr : std::make_unique<COp>();
}
GENERATED_FACTORY
int main(int argc, char** argv) {
  if (argc != 2) return 9;
  try {
    return make_cuda_op(argv[1], Params{}) ? 0 : 8;
  } catch (const std::invalid_argument& e) {
    std::printf("invalid_argument: %s\n", e.what());
    return 2;
  } catch (const std::runtime_error& e) {
    std::printf("runtime_error: %s\n", e.what());
    return 3;
  }
}
"""


def test_generated_factory_gates_polar_ops_by_name(tmp_path, translator, monkeypatch):
    """The generated HIP factory requires an explicit opt-in for MACE-POLAR.

    The generated make_cuda_op is extracted and compiled with stub stage factories; not a HIP build."""
    from hip_generic_ops import _function
    translator.generate(ROOT, tmp_path / "generated")
    factory = _function((tmp_path / "generated/hip_engine.hip").read_text(),
                        "std::unique_ptr<COp> make_cuda_op(const std::string& kind, const Params& p)")
    source = tmp_path / "factory.cpp"
    source.write_text(_POLAR_FACTORY_HARNESS.replace("GENERATED_FACTORY", factory))
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a host C++ compiler is required")
    executable = tmp_path / "factory"
    subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(executable)],
                   check=True)
    run = lambda kind: subprocess.run([str(executable), kind], capture_output=True, text=True, timeout=10)
    monkeypatch.delenv("TM_HIP_POLAR", raising=False)
    for kind in translator.POLAR_KINDS:
        result = run(kind)
        assert result.returncode == 2, result.stdout + result.stderr
        assert "polar (long-range) models are not supported by the HIP backend" in result.stdout
        assert f"(op '{kind}')" in result.stdout
    monkeypatch.setenv("TM_HIP_POLAR", "0")
    assert run("fukui").returncode == 2
    monkeypatch.setenv("TM_HIP_POLAR", "1")
    for kind in translator.POLAR_KINDS:
        assert run(kind).returncode == (2 if kind in translator.UNSUPPORTED_POLAR else 0)
    assert run("linear").returncode == 0
    unknown = run("not_an_op")
    assert unknown.returncode == 3 and "unknown op 'not_an_op'" in unknown.stdout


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
    # Require a closing angle bracket so a comparison such as
    # "start < int(walk.size())" is not mistaken for a template call.
    return re.search(rf"(?<![\w.])(?<!->){re.escape(name)}\s*(?:\(|<(?=[^;{{}}]*>))", code) is not None


def test_reference_scanner_distinguishes_comparisons_and_instantiations():
    assert not _referenced("start", "if (start < int(walk.size())) parts.push_back({start, i});")
    assert _referenced("start", "auto kernel = start<fp>;")
    assert _referenced("start", "start<<<grid, block>>>(arg);")
    assert _referenced("start", "start(x);")
    assert not _referenced("start", "op.start(x); p->start(x);")


# Definitions from device paths outside the HIP build.
OMITTED_HIP_DEFINITIONS = ("tc_gemm", "k_mesh_spread", "k_mesh_grad", "les_mesh_buffers")
# also in the removed linear region, called only by CUDA code HIP does not port (the conv basis products, #763)
OMITTED_HIP_LINEAR = ("lin_gemms", "run_small", "use_small", "use_tc")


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
    time on a ROCm host (tc_gemm, defined in the removed NVIDIA linear region, called by the exact radial MLP)."""
    missing = _missing_definitions(_generated(tmp_path, translator))
    assert not missing, missing


def test_generated_sources_include_only_files_the_hip_build_has(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    # quoted includes: the generated directory, the public headers and src/hip (hip_backend.cmake); a CUDA header of
    # src/cuda that keeps its name is one HIP shares
    roots = [tmp_path, ROOT / "cpp/include", ROOT / "cpp/src/hip", ROOT / "cpp/src/cuda"]
    for path in [*tmp_path.glob("*.hip"), *tmp_path.glob("*.cuh"), *tmp_path.glob("turbomace/*.hpp")]:
        for name in re.findall(r'^\s*#include "([^"]+)"', path.read_text(), flags=re.M):
            assert any((root / name).is_file() for root in roots), f"{path.name} includes {name}"


def test_generated_sources_do_not_name_omitted_definitions(tmp_path, translator):
    """Not even a declaration: a call reintroduced by a canonical change must fail to compile, not to link."""
    generated = _generated(tmp_path, translator)
    for name in OMITTED_HIP_DEFINITIONS + OMITTED_HIP_LINEAR:
        users = sorted(file for file, text in generated.items() if re.search(rf"\b{name}\b", _code(text)))
        assert not users, (name, users)
    hip = "\n".join(path.read_text() for path in sorted((ROOT / "cpp/src/hip").iterdir()))
    assert not set(OMITTED_HIP_DEFINITIONS) & _free_functions(hip)[0]


def test_missing_definition_check_detects_a_removed_callee(tmp_path, translator):
    """Negative control: generated HIP with the exact radial GEMM call put back is reported."""
    generated = _generated(tmp_path, translator)
    radial = generated["hip_radial.hip"]
    call = "    E.gemm(false, false, m, n, k, 1.0, A, k, B, n, 0.0, C, ldc);"
    assert radial.count(call) == 1 and "tc_gemm" not in _code(radial)
    assert "tc_gemm" not in _code(generated["hip_engine_impl.cuh"])
    generated["hip_radial.hip"] = radial.replace(call, "    if (!tc_gemm(E, m, n, k, A, B, C, ldc))" + call[3:])
    assert _missing_definitions(generated).get("tc_gemm") == ["hip_radial.hip"]


def test_missing_definition_check_detects_polar_references(tmp_path, translator):
    """Missing the new stage must report its calls from the engine."""
    generated = _generated(tmp_path, translator)
    del generated["hip_polar.hip"]
    missing = _missing_definitions(generated)
    for name in ("make_cuda_polar_op", "lr_prepare", "lr_begin", "lr_backward_begin", "lr_geom_bytes"):
        assert missing[name] == ["hip_engine.hip"]


def test_polar_blocks_and_geometry(tmp_path, translator):
    from hip_generic_ops import _function

    generated = _generated(tmp_path, translator)
    engine = generated["hip_engine.hip"]
    assert engine.index("if (E.lr) lr_prepare(") < engine.index("const bool hip_graph_eligible")
    assert "hip_graphs && N > 0 && !E.lr" in engine
    assert "if (E.lr) lr_begin(E, (const double*)pos_p);" in engine
    assert "if (E.lr) lr_backward_begin(E);" in engine
    assert " + int64_t(lr_geom_bytes(E));" in engine
    body = generated["hip_polar.hip"]
    row = _function(body, "__global__ void k_mlp_row_bwd(")
    assert "const int64_t n = blockIdx.x;" in row
    assert "k_mlp_row_bwd<<<unsigned(N), 32, 0, E.stream>>>" in body
    assert row.count("__syncthreads();") == 2
    assert row.count("subgroup::shuffle_xor32(") == 3
    assert "hipMemcpyAsync(G.sys_ptr.data(), E.g.sys_node_ptr.p" in body
    assert "hipMemcpyDeviceToHost, E.stream));\n      CK(hipStreamSynchronize(E.stream));" in body
    assert "hip_polar.hip" in generated["hip_polar_f32.hip"]


@pytest.mark.parametrize("anchor", ["if (eps < 0) return;", "k_mlp_row_bwd<<<nblocks(N * 32, 128), 128,",
                                    "std::vector<LesMeshC> old_mesh"])
def test_polar_kernel_anchor_changes_fail_closed(translator, anchor):
    source = (ROOT / "cpp/src/cuda/cuda_polar.cu").read_text()
    assert source.count(anchor) == 1
    with pytest.raises(ValueError, match="HIP"):
        translator.adapt("cuda_polar.cu", source.replace(anchor, "changed"))


def test_exact_radial_gemm_anchor_change_fails_closed(translator):
    source = (ROOT / "cpp/src/cuda/cuda_radial.cu").read_text()
    changed = source.replace("if (!tc_gemm(E, m, n, k, A, B, C, ldc))", "if (!tc_gemm(E, m, n, k, A, B, C, ldc, 0))")
    assert changed != source
    with pytest.raises(ValueError, match="expected one occurrence"):
        translator.adapt("cuda_radial.cu", changed)


def test_opt_in_runtime_add_keeps_generic_backward_and_fallback(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    node = (tmp_path / "hip_node_ops.hip").read_text()
    add = node[node.index("struct CAdd : COp {"):node.index("struct CAct : COp {")]
    assert "!hip_detail::rtc::add_enabled()" in add
    assert "std::make_shared<hip_detail::rtc::AddContext>(E.device)" in add
    forward, backward = add.split("  void backward(")
    assert "rtc_add->launch(E.gv.N" in forward and "k_add<<<" in forward
    assert "rtc_add->launch" not in backward and "k_axpy_ow<<<" in backward
    assert "rtc_add_launches" in (tmp_path / "hip_engine.hip").read_text()


def test_experimental_graph_uses_staged_io_and_conservative_lifetime_hooks(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    engine = (tmp_path / "hip_engine.hip").read_text()
    impl = (tmp_path / "hip_engine_impl.cuh").read_text()
    plan = (tmp_path / "hip_plan.hip").read_text()
    assert "experimental_graph_enabled()" in engine
    for restriction in ("!E.halo.on", "!E.atom_vir_out", "E.inputs.empty()", "!prof.on", "E.active_tile_rows == 0",
                        "!E.geo_tiled", "!hip_detail::rtc::add_enabled()", "!E.rtc_add_context_tried"):
        assert restriction in engine
    assert "for (size_t i = 0; i < 9; ++i) hip_key[i] = uint64_t(raw_key[i]);" in engine
    for pointer in ("st_pos", "st_shift", "st_cells", "st_en", "st_fo", "st_vi", "st_ne"):
        assert f"uintptr_t(E.{pointer}.p)" in engine
    assert "hip_key[16] = uint64_t(E.graph_epoch)" in engine
    assert engine.index("E.hip_replay->run") < engine.index("hipMemcpyAsync((void*)energy, E.st_en.p")
    assert "E.stream != user) E.hip_graph_invalidate(false)" in engine
    assert "if (!dry) hip_graph_invalidate(false)" in plan
    assert "void release_workspace() {\n    hip_graph_invalidate(false);\n    hip_graph_invalidate(true);" in impl
    assert "hip_replay->callback_active()" in impl and "hip_graph_drop_deferred" in impl
    assert "hipGraphExecUpdateResultInfo" not in engine


def test_experimental_graph_drop_inside_callback_defers_helper_destruction(tmp_path, translator):
    from hip_generic_ops import _function
    translator.generate(ROOT, tmp_path / "generated")
    impl = (tmp_path / "generated/hip_engine_impl.cuh").read_text()
    invalidate = _function(impl, "  void hip_graph_invalidate(bool drop)")
    engine = (tmp_path / "generated/hip_engine.hip").read_text()
    drop = next(line for line in engine.splitlines() if "if (E.hip_graph_drop_deferred) {" in line)
    source = tmp_path / "deferred.cpp"
    source.write_text('#include <memory>\n#define main graph_native_test_main\n'
                      f'#include "{ROOT / "tests/native/hip_graph_test.cpp"}"\n#undef main\n'
                      'namespace hip_detail=turbomace::hip_detail;\n'
                      'struct Engine { enum { kFaultNone = 0, kFaultContext = 1 }; int fault = kFaultNone;\n'
                      'bool hip_graph_drop_deferred=false;\n'
                      'std::unique_ptr<GraphReplay> hip_replay;\n' + invalidate + '\n};\n'
                      'int main() { hip_test::current_device=0; hipStream_t user=nullptr;\n'
                      'assert(hipStreamCreateWithFlags(&user,hipStreamNonBlocking)==hipSuccess);\n'
                      'Engine E; E.hip_replay=std::make_unique<GraphReplay>(0,true); GraphReplay::Key key{};\n'
                      'int output=0; auto pipeline=[&](hipStream_t stream) {\n'
                      'if(stream!=user) { E.hip_graph_invalidate(true); assert(E.hip_replay); }\n'
                      'graph_test::enqueue(stream,[&]{ ++output; }); };\n'
                      'assert(E.hip_replay->run(key,user,pipeline)==Result::EagerWarmup);\n'
                      'assert(E.hip_replay->run(key,user,pipeline)==Result::EagerFallback);\n'
                      'assert(output==2 && E.hip_graph_drop_deferred && E.hip_replay);\n' + drop + '\n'
                      'assert(!E.hip_replay && !E.hip_graph_drop_deferred);\n'
                      'assert(graph_test::graph_count==0 && graph_test::exec_count==0);\n'
                      'E.hip_replay=std::make_unique<GraphReplay>(0,true);\n'
                      'auto stable=[&](hipStream_t stream){graph_test::enqueue(stream,[&]{++output;});};\n'
                      'assert(E.hip_replay->run(key,user,stable)==Result::EagerWarmup);\n'
                      'assert(E.hip_replay->run(key,user,stable)==Result::Captured);\n'
                      'hip_test::inject("hipStreamSynchronize"); bool failed=false;\n'
                      'try { E.hip_graph_invalidate(true); } catch(const RuntimeError&) { failed=true; }\n'
                      'assert(failed && E.fault == Engine::kFaultContext && E.hip_replay && graph_test::exec_count==1);\n'
                      'E.hip_replay.reset(); assert(graph_test::exec_count==0);\n'
                      'assert(hipStreamDestroy(user)==hipSuccess); }\n')
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler
    binary = tmp_path / "deferred"
    for command in ([compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                     f"-I{ROOT / 'tests/native/hip_stub'}", f"-I{ROOT / 'cpp/src/hip'}",
                     str(source), "-o", str(binary)], [str(binary)]):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr


def test_structural_source_changes_require_port_review(translator):
    original = (ROOT / "cpp/src/cuda/cuda_node_ops.cu").read_text()
    changed = original.replace("// ---------------------------------------------------------------- small-row linear",
                               "// relocated NVIDIA linear kernel section")
    with pytest.raises(ValueError, match="anchors changed"):
        translator.adapt("cuda_node_ops.cu", changed)


def test_hiprtc_convolution_shares_the_weight_view_and_disables_capture(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    conv = (tmp_path / "hip_conv.hip").read_text()
    fwd = conv.split("  void forward(", 1)[1].split("  void backward(", 1)[0]
    assert fwd.count("wsrc(E)") == 1
    assert fwd.index("E.halo_exchange") < fwd.index("rtc_conv.forward") < fwd.index("k_conv_fwd<<<")
    assert "hip_conv_math" in conv and "static constexpr char hip_conv_math[]" in conv
    recv = conv.split("  void backward(", 1)[1].split("    E.unmark();", 1)[0]
    assert recv.count("wsrc(E)") == 1
    assert recv.index("rtc_conv.receiver") < recv.index("++E.hip_conv_recv_generic") < recv.index("k_conv_bwd_recv<")
    assert "rtc_conv.prepare<fp>" in conv and "RadialOp::kSeg" in conv
    assert (conv.index("bool gather = false, reversed = false;") < conv.index("if (reversed ||")
            < conv.index("if (gather)") < conv.index("k_conv_gather<<<"))
    assert "hip_detail::reciprocal_spline" in conv and "if (!E.hip_symmetric" in conv
    assert conv.index("k_conv_gather<<<") < conv.index("auto send =")
    engine = (tmp_path / "hip_engine.hip").read_text()
    assert "!hip_detail::rtc::conv_fwd_enabled() && !E.rtc_conv_fwd.tried" in engine
    assert 'E.rtc_conv_fwd.report(m, "rtc_conv_fwd")' in engine
    assert "!hip_detail::rtc::conv_recv_enabled() && !E.rtc_conv_recv.tried" in engine
    assert 'E.rtc_conv_recv.report(m, "rtc_conv_recv")' in engine
    assert 'E.rtc_conv_buffer.report(m, "rtc_conv_buffer")' in engine
    assert 'E.rtc_conv_reverse.report(m, "rtc_conv_reverse")' in engine
    assert 'set_host_symmetric(bool on)' in engine
    assert 'conv_location_bytes<fp, CConv, HipRadial>' in conv
    assert 'k_hip_conv_locations<<<' in conv and 'weights.Wm' in conv
    assert engine.index("conv_loc_prepare(E, Ne,") < engine.index("E.plan(N, grads,")
    assert engine.index("E.plan(N, grads,") < engine.index("reserve_conv_locations<") < engine.index("++E.loc_seq")
    assert all(f'm["hip_loc_{key}"]' in engine for key in ("budget", "fills", "hits", "refusals"))
    assert 'm["hip_conv_ops"] = std::count_if(E.ops.begin()' in engine
    assert "hip_detail::plan_conv_buffer<fp>(E, N, Ne, grads)" in engine
    allocation = engine.split("if (E.gh_active && !E.gh_edge.p)", 1)[1].split("E.stale_graph()", 1)[0]
    assert allocation.index("check_prior_error") < allocation.index("try {") < allocation.index("ensure_exact")
    assert "catch (const hip_detail::OutOfMemory&)" in allocation and "std::exception" not in allocation
    math = (tmp_path / "hip_math.cuh").read_text()
    assert "pair_ab" not in translator.convolution_types(math)
    with pytest.raises(ValueError, match="conditional"):
        translator.convolution_types(math.replace("struct RowRange", "#error changed layout\\nstruct RowRange"))


def test_generic_symcon_keeps_a_separate_backward(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    symcon = (tmp_path / "hip_symcon.hip").read_text()
    # The generic forward has no NVRTC density fold. Declaring its extra read would refer to
    # a flag that is removed together with the CUDA tree kernels.
    assert "ndf_gen" not in symcon
    assert "fwd_by_consumer" not in symcon
    assert "static constexpr bool joint_fb() { return false; }" in symcon
    assert "fb_did" not in symcon
    assert "jit_joint" not in symcon
    assert symcon.count("__launch_bounds__(128) void symcon_") == 2
    assert "rtc_symcon.prepare(E, *this, sizeof(fp) == 4)" in symcon
    assert "rtc_symcon.launch(E, *this, true)" in symcon
    assert "rtc_symcon.launch(E, *this, false)" in symcon
    assert "return q == 0 && use_walk();" in symcon
    engine = (tmp_path / "hip_engine.hip").read_text()
    assert "!hip_detail::rtc::symcon_enabled() && !E.rtc_symcon.tried" in engine
    assert 'E.rtc_symcon.report(m, "rtc_symcon")' in engine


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
    for field in ("tile_keep_mask", "tile_layer_count", "tile_lists_lazy", "tile_kept_value_bytes",
                  "tile_replay_ops", "tile_input_replay_ops"):
        assert f'm["{field}"]' in engine
    # Stable receiver slices retain global edge identities and gather senders;
    # no divergent barrier/slab kernel is reintroduced by policy exposure.
    assert "k_conv_bwd_send_blk<<<" in conv and "k_conv_bwd_send<<<" not in conv
    assert "__syncwarp" not in conv and "E.gv" in conv
    assert "k_conv_bwd_send_wave<32><<<grid, 32" in conv
    assert "k_conv_bwd_send_wave<64><<<grid, 64" in conv
    assert "hipDeviceAttributeWarpSize" in engine and "hip_detail::supported_wave" in engine
    assert "for (const auto& ch : E.chunks)" in conv
    assert "E.c_sptr.p + ch.sptr_off, E.c_sedges.p, 0" in conv
    assert '!E.sender_chunk && !E.geo_tiled' in engine
    impl = (tmp_path / "hip_engine_impl.cuh").read_text()
    assert "chunk_key[0] == graph_epoch" in impl and "++hip_chunk_builds" in impl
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


def test_polar_kind_list_change_fails_closed(tmp_path, translator, monkeypatch):
    """A polar op added to (or removed from) make_cuda_polar_op requires an explicit HIP porting decision."""
    monkeypatch.setattr(translator, "POLAR_KINDS", translator.POLAR_KINDS[:-1])
    with pytest.raises(ValueError, match="make_cuda_polar_op kinds changed"):
        translator.generate(ROOT, tmp_path)


@pytest.mark.parametrize("scalar", ["float", "double"])
def test_hip_radial_storage_breakdown(translator, tmp_path, scalar):
    """Compile the generated accounting with unequal capacities and multiple operators."""
    from hip_generic_ops import _function

    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("requires a C++ compiler")
    translator.generate(ROOT, tmp_path)
    radial = (tmp_path / "hip_radial.hip").read_text()
    for name in ("Wm", "dWm", "staged final"):
        assert f'E.mark("  radial {name}");' in radial
    source = tmp_path / "storage.cpp"
    exe = tmp_path / "storage"
    source.write_text(r"""
#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>
using fp = SCALAR;
struct Buffer { size_t n = 0; };
struct COp { virtual ~COp() = default; };
struct CRadial : COp { struct { Buffer Wm, dWm, Vm, dVm; } R; };
struct HipNativeEngineImpl { Buffer rex_scratch; std::vector<std::unique_ptr<COp>> ops; };
""".replace("SCALAR", scalar) + _function(radial, "int64_t rex_held(") + r"""
int main() {
  HipNativeEngineImpl E;
  std::map<std::string, int64_t> m;
  assert(rex_held(E, &m) == 0);
  assert(m.size() == 4);
  E.rex_scratch.n = 17;
  E.ops.emplace_back(std::make_unique<COp>());
  for (int i = 1; i <= 2; ++i) {
    auto p = std::make_unique<CRadial>();
    p->R.Wm.n = i;
    p->R.dWm.n = 2 * i;
    p->R.Vm.n = 3 * i;
    p->R.dVm.n = 4 * i;
    E.ops.emplace_back(std::move(p));
  }
  const int64_t total = rex_held(E, &m);
  assert(rex_held(E, nullptr) == total && total == 47 * sizeof(fp));
  assert(m.at("radial_graph_weights") == 3 * sizeof(fp));
  assert(m.at("radial_graph_derivatives") == 6 * sizeof(fp));
  assert(m.at("radial_view_weights") == 9 * sizeof(fp));
  assert(m.at("radial_view_derivatives") == 12 * sizeof(fp));
}
""")
    subprocess.run([compiler, "-std=c++20", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_hip_profile_format_matches_benchmark_parser(translator, tmp_path):
    """Exercise the generated formatter including nested detail and repeated phase names."""
    from bench.hip import _event_table
    from hip_generic_ops import _function

    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("requires a C++ compiler")
    translator.generate(ROOT, tmp_path)
    text = (tmp_path / "hip_engine.hip").read_text()
    source = tmp_path / "events.cpp"
    exe = tmp_path / "events"
    source.write_text(r"""
#include <cstdio>
#include <map>
#include <string>
#include <vector>
using fp = double;
using hipEvent_t = void*;
using hipStream_t = void*;
bool profile_enabled() { return true; }
void hipEventCreate(hipEvent_t*) {}
void hipEventRecord(hipEvent_t, hipStream_t) {}
void hipStreamSynchronize(hipStream_t) {}
void hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) { *ms = 1.25f; }
void hipEventDestroy(hipEvent_t) {}
""" + _function(text, "struct HipProf {") + r""";
int main() {
  HipProf p(nullptr);
  for (int i = 0; i < 2; ++i) {
    p.begin("bwd conv");
    p.begin("  conv send pass");
    p.end();
    p.end();
  }
  p.begin("bwd final");
  p.end();
}
""")
    subprocess.run([compiler, "-std=c++20", str(source), "-o", str(exe)], check=True)
    output = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stderr
    sample, = _event_table("TM_HIP_EVENT_BEGIN 0\n" + output + "TM_HIP_EVENT_END 0\n", 1)["samples"]
    assert sample["ops_ms"] == {"bwd conv": 2.5, "bwd final": 1.25}
    assert sample["parts_ms"] == {"conv send pass": 2.5}


def test_tiled_virials_use_local_storage_and_ordered_reduction(translator, tmp_path):
    """Use the generated kernels on host threads with guarded tile buffers and a nonzero tile offset."""
    from hip_generic_ops import _function

    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("requires a C++ compiler")
    translator.generate(ROOT, tmp_path)
    engine = (tmp_path / "hip_engine.hip").read_text()
    assert "E.vir_per_sys ? E.tile_w.p : E.w_node.p" in engine
    kernels = "".join(_function(engine, marker) for marker in (
        "__global__ void k_tile_recv_forces(", "template <int NV>\n__device__ void block_reduce(",
        "__global__ void k_tile_sys_virial(", "__global__ void k_sys_virial_sym("))
    allocation = engine[engine.index("E.vir_per_sys = S <= "):engine.index("    }\n    if (E.tile_vec.p != v0)")]
    source = tmp_path / "tile_virial.cpp"
    exe = tmp_path / "tile_virial"
    source.write_text(r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <thread>
#include <vector>
#include "hip_block_barrier.hpp"
#include "hip_buffer.hpp"
#define __global__
#define __shared__
#define __device__
struct Id { int x; };
thread_local Id threadIdx, blockIdx;
constexpr int lanes = 8;
constexpr Id blockDim{lanes};
HipHostBarrier sync_point(lanes);
void __syncthreads() { sync_point.arrive_and_wait(); }
double sh[lanes * 9];
""" + kernels + r"""
template <class T> using DBuf = turbomace::hip_detail::DeviceBuffer<T>;
struct State {
  int64_t active_tile_rows = 7;
  int node_virial = 1;
  bool lazy_lists = false, vir_per_sys = false;
  DBuf<double> w_node, tile_w, vir_acc;
  size_t capacity() const { return w_node.bytes() + tile_w.bytes() + vir_acc.bytes(); }
};
void reserve(State& E, int64_t N, int64_t S) {
""" + allocation + r"""
}
int main() {
  // The test fixture has 16 sites in the first cell, then alternates two and four sites.
  for (int systems : {1, 64, 65}) {
    State e;
    const int n = 16 + 6 * ((systems - 1) / 2) + 2 * ((systems - 1) % 2);
    reserve(e, n, systems);
    const size_t full = e.capacity();
    assert(!e.vir_per_sys && full >= 72 * n);
    for (int mode : {0, -1, 1})
      for (bool lazy : {false, true}) {
        e.node_virial = mode;
        e.lazy_lists = lazy;
        reserve(e, n, systems);
        const bool per_sys = systems <= 64 && (mode == 0 || (mode == -1 && lazy));
        assert(e.vir_per_sys == per_sys);
        assert(bool(e.w_node.p) == !per_sys && bool(e.tile_w.p) == per_sys);
        if (per_sys) {
          assert(e.tile_w.bytes() == 72 * 7 && e.vir_acc.bytes() >= 72 * systems);
          assert(e.capacity() < full);
        } else assert(e.capacity() >= full);
      }
  }
  assert(hip_test::allocations.empty());
  constexpr int n0 = 5, nt = 19, n = n0 + nt;
  double v[3 * nt], dv[3 * nt], f[3 * n] = {}, atoms[9 * n] = {}, tile[9 * n + 2] = {};
  int64_t ptr[n + 1], perm[n];
  int32_t sys[n];
  for (int i = 0; i < n; ++i) {
    ptr[i] = i;
    perm[i] = n - 1 - i;
    sys[i] = i % 3;
  }
  ptr[n] = n;
  for (int i = 0; i < 3 * nt; ++i) { v[i] = i + 1; dv[i] = 3 - i; }
  for (double& value : tile) value = -1;
  for (int i = 0; i < nt; ++i) {
    threadIdx.x = i % lanes;
    blockIdx.x = i / lanes;
    k_tile_recv_forces(nt, n0, ptr, n0, v, dv, f, tile + 1, true, perm);
    k_tile_recv_forces(nt, n0, ptr, n0, v, dv, f, atoms, false, perm);
    k_tile_recv_forces(nt, n0, ptr, n0, v, dv, f, atoms, false, perm);
    for (int a = 0; a < 3; ++a) {
      assert(f[3 * perm[n0 + i] + a] == -3 * dv[3 * i + a]);
      for (int b = 0; b < 3; ++b) {
        const int k = 3 * a + b;
        assert(tile[1 + 9 * i + k] == v[3 * i + a] * dv[3 * i + b]);
        assert(atoms[9 * (n0 + i) + k] == 2 * tile[1 + 9 * i + k]);
      }
    }
  }
  assert(tile[0] == -1);
  for (int k = 9 * nt + 1; k < 9 * n + 2; ++k) assert(tile[k] == -1);
  for (int S : {1, 3, 64}) {
    // Include the last system, empty systems and multiple partial sums for the small batches.
    for (int i = 0; i < n; ++i) sys[i] = S - 1 - (i % S);
    double out[9 * 64] = {}, want[9 * 64] = {}, sym[9 * 64] = {};
    std::vector<std::thread> threads;
    for (int l = 0; l < lanes; ++l)
      threads.emplace_back([&, l] {
        threadIdx.x = l;
        for (int s = 0; s < S; ++s) {
          blockIdx.x = s;
          k_tile_sys_virial(7, n0, sys, tile + 1, out);
          __syncthreads();
          k_tile_sys_virial(nt - 7, n0 + 7, sys, tile + 1 + 9 * 7, out);
          __syncthreads();
        }
      });
    for (auto& t : threads) t.join();
    for (int i = 0; i < nt; ++i)
      for (int k = 0; k < 9; ++k) want[9 * sys[i + n0] + k] += tile[1 + 9 * i + k];
    for (int s = 0; s < S; ++s) {
      threadIdx.x = s % lanes;
      blockIdx.x = s / lanes;
      k_sys_virial_sym(S, out, sym);
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          const int k = 9 * s + 3 * a + b;
          assert(out[k] == want[k]);
          assert(sym[k] == .5 * (want[k] + want[9 * s + 3 * b + a]));
        }
    }
  }
}
""")
    subprocess.run([compiler, "-std=c++20", "-pthread", f"-I{ROOT / 'tests/native'}", f"-I{ROOT / 'tests/native/hip_stub'}",
                    f"-I{ROOT / 'cpp/src/hip'}", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=30)


def test_unversioned_graph_rebuild_sizes_tiles_and_sender_chunks(tmp_path, translator):
    """Run the host layout routines without a device. Only the list upload is replaced."""
    from hip_generic_ops import _function

    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("requires a C++ compiler")
    translator.generate(ROOT, tmp_path)
    graph = (tmp_path / "hip_graph.hip").read_text()
    impl = (tmp_path / "hip_engine_impl.cuh").read_text()
    plan = (tmp_path / "hip_plan.hip").read_text()
    offload = (tmp_path / "hip_offload.hip").read_text()
    assert "tr > 0 ? graph_epoch : version" in plan
    assert "h_nsnd_key[0] != graph_epoch" in offload
    source = tmp_path / "layout.cpp"
    exe = tmp_path / "layout"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
struct Op { std::string tag; };
template<class T> struct DBuf { T* p = nullptr; };
struct Tile { int64_t n0, n1, so, ns, sp; };
struct HipNativeEngineImpl {
  int64_t version = -1, graph_epoch = 1, tile_max_edges = 0, active_tile_rows = 2;
  int64_t tile_key[4] = {-1,-1,-1,-1}, chunk_key[2] = {-1,-1}, hip_chunk_builds = 0;
  bool lazy_lists = true, geo_off = false, tile_ga = false;
  std::vector<Tile> tiles;
  std::vector<Op*> ops;
  DBuf<int32_t> t_snodes, t_sedges, c_snodes, c_sedges;
  DBuf<int64_t> t_sptr, c_sptr;
  std::vector<int64_t> row_ptr_h = {0,1,3,4,5}, chunks;
  struct { int64_t E = 5, N = 4; bool has_transpose = false; DBuf<int32_t> send_edges32; } g;
  int64_t tile_cover() { return 4; }
  void build_tiles();
  void build_sender_lists(int64_t, const std::vector<int64_t>& offsets, std::vector<int64_t>& dest,
                          DBuf<int32_t>, DBuf<int64_t>, DBuf<int32_t>, int64_t, const int32_t*) { dest = offsets; }
  void build_sender_lists(int64_t, const std::vector<int64_t>&, std::vector<Tile>&,
                          DBuf<int32_t>, DBuf<int64_t>, DBuf<int32_t>, int64_t) { assert(false); }
""" + _function(impl, "  void build_chunks(") + r"""
};
bool conv_whole_all(const HipNativeEngineImpl&) { return false; }
""" + _function(graph, "void HipNativeEngineImpl::build_tiles()") + r"""
int main() {
  HipNativeEngineImpl e;
  e.build_tiles();
  e.build_chunks(2);
  e.build_chunks(2);
  assert(e.tile_max_edges == 3 && e.chunks[1] == 3 && e.hip_chunk_builds == 1);
  e.row_ptr_h = {0,0,0,2,5};
  ++e.graph_epoch;
  e.build_tiles();
  e.build_chunks(2);
  assert(e.tile_max_edges == 5 && e.chunks[1] == 0 && e.hip_chunk_builds == 2);
}
""")
    subprocess.run([compiler, "-std=c++20", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_hip_tile_budget_under_external_pressure(translator, tmp_path):
    from hip_generic_ops import _function
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    plan = (tmp_path / "hip_plan.hip").read_text()
    (tmp_path / "tile_chooser.inc").write_text(_function(plan, "int64_t HipNativeEngineImpl::choose_tile_rows("))
    run_native_test(tmp_path, "hip_tile_budget_test.cpp", includes=("cpp/src/hip", tmp_path))


@pytest.mark.parametrize("single", [False, True])
def test_offload_registration_fallback_and_prefetch(translator, tmp_path, single):
    from hip_generic_ops import _function
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    source = (tmp_path / "hip_offload.hip").read_text()
    assert "hipDeviceAttributeCanUseHostPointerForRegisteredMem" not in source
    kernels = source[source.index("constexpr int kHBlocks"):source.index("// distinct senders of one tile")]
    kernels += "".join(_function(source, "__global__ void k_hc_" + name + "(")
                       for name in ("mark", "free", "flist", "assign", "copy", "remap"))
    alloc = _function(source, "void* hk_pinned_alloc(size_t bytes, int device, unsigned flags) {")
    alloc += "".join(_function(source, name + "(") for name in (
        "void HipNativeEngineImpl::h_release_pinned", "void HipNativeEngineImpl::h_free_host",
        "bool HipNativeEngineImpl::h_ensure_host"))
    (tmp_path / "hip_offload.inc").write_text(alloc + kernels)
    flags = ["-O2", "-pthread", "-fno-strict-aliasing"] + (["-DSINGLE"] if single else [])
    run_native_test(tmp_path, "hip_offload_test.cpp", flags=flags, includes=("cpp/src/hip", tmp_path))


def test_partial_host_keep_and_registration_lifetime(translator, tmp_path):
    from hip_generic_ops import _function
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    source = (tmp_path / "hip_offload.hip").read_text()
    body = "".join(_function(source, name + "(") for name in (
        "void HipNativeEngineImpl::hk_select", "void HipNativeEngineImpl::hk_join",
        "void HipNativeEngineImpl::hk_free_host", "bool HipNativeEngineImpl::hk_ensure_host",
        "void HipNativeEngineImpl::hk_wait", "void HipNativeEngineImpl::hk_copy"))
    (tmp_path / "host_keep.inc").write_text(body)
    run_native_test(tmp_path, "hip_host_keep_test.cpp", flags=("-O2", "-pthread"),
                    includes=("cpp/src/hip", tmp_path), timeout=30)


def test_generated_direct_hip_graph_io(tmp_path, translator):
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    engine = (tmp_path / "hip_engine.hip").read_text()
    start = engine.index("  // Only resident compute_ptr opts in.")
    end = engine.index("  } catch (const hip_detail::OutOfMemory&)", start)
    (tmp_path / "direct_io.inc").write_text(engine[start:end])
    run_native_test(tmp_path, "hip_direct_io_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native/hip_stub", "cpp/src/hip", tmp_path))


def test_generated_device_graph_arrays_against_host(tmp_path, translator):
    """Exercise the translated kernels, buffer selection and both offset algorithms."""
    from support.process_helpers import run_native_test
    from hip_generic_ops import _function

    translator.generate(ROOT, tmp_path)
    impl = (tmp_path / "hip_engine_impl.cuh").read_text()
    graph = (tmp_path / "hip_graph.hip").read_text()
    engine = (tmp_path / "hip_engine.hip").read_text()
    assert "hip_policy.eligible(N, Ne, S, E.n_elements)" in engine
    assert engine.index("verify_device_graph(E,") < engine.index("g.sys_edges.upload(se_list)")
    code = impl[impl.index("struct DGraph {"):impl.index("// The rows the ops work on:")]
    code += """
struct HipNativeEngineImpl {
  hipStream_t stream = nullptr;
  int n_elements = 0, hx = 0, owned_rows = 0;
  bool sm80 = false, sm100 = false;
  int64_t version = -1;
  DGraph g;
  turbomace::Graph hg;
  std::vector<int64_t> row_ptr_h, node_perm, node_inv, edge_perm;
  bool split_rows(int64_t) const { return false; }
};
template <class F> void launch(int blocks, F f) {
  for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) f();
}
bool morton_wanted(const HipNativeEngineImpl&, int64_t) { return false; }
bool edge_share_env() { return false; }
template <class... T> void morton_order(T&&...) { assert(false); }
"""
    code += _function(graph, "void require_int32_edges(")
    code += graph[graph.index("__global__ void k_graph_check("):graph.index("__global__ void k_block_of(")]
    code += graph[graph.index("int key_bits("):graph.index("}  // namespace", graph.index("int key_bits("))]
    code += graph[graph.index("static __global__ void k_split_key("):graph.index("// ---- spatial node order")]
    for name in ("bool build_graph_device(", "void ensure_transpose(", "void ensure_sys_edges("):
        code += _function(graph, name)
    code = re.sub(r"(\w+)<<<(nblocks\(.*?\)), 256, 0, [\w.]+>>>\((.*?)\);",
                  r"launch(\2, [&]{ \1(\3); });", code, flags=re.S)
    assert "<<<" not in code
    (tmp_path / "generated-device-graph.hpp").write_text(code)
    run_native_test(tmp_path, "hip_device_graph_test.cpp", includes=(tmp_path, "tests/native/hip_stub",
                    "cpp/include", "cpp/src/hip"), sources=("cpp/src/common/graph.cpp",))
    subprocess.run([tmp_path / "hip_device_graph_test", "local-scratch-and-scan"], check=True, timeout=30)


def test_neighbor_buffers_and_logical_lane_order(tmp_path, translator):
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    source = (tmp_path / "hip_neighbors.hip").read_text()
    assert "hip_detail::subgroup::shuffle_up32" in source
    assert "constexpr int kPairsBlock = 32;" in source
    assert "supports_pair_buffer" not in source and "k_nl_prep_small" not in source
    run_native_test(tmp_path, "hip_neighbor_buffers_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=(tmp_path, "tests/native/hip_stub", "cpp/src/hip", "cpp/include"))


@pytest.mark.parametrize("precision", ["float", "double"])
def test_generated_halo_exchange_on_host(tmp_path, translator, precision):
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    source = (tmp_path / "hip_graph.hip").read_text()
    start = source.index("struct HaloBlocks {")
    kernels = source[start:source.index("static __global__ void k_mark_ghost", start)]
    (tmp_path / "generated-halo-kernels.hpp").write_text(kernels)
    method = source[source.index("void HipNativeEngineImpl::halo_exchange("):]
    loop = (method[method.index("  const int64_t ns = halo.send_off.back()"):method.index("  // The host waits")] +
            method[method.index("  fp* const v_data = "):method.index("  if (during && !ran)")])
    # Replace only the launch syntax. Include a tail lane for the kernels' bounds checks.
    loop, count = re.subn(r"(k_halo_(?:un)?pack)<<<nblocks\((\w+) \* cw, 256\), 256, 0, stream>>>",
                          r"for (threadIdx.x = 0; threadIdx.x <= \2 * cw; ++threadIdx.x) \1", loop)
    assert count == 4
    (tmp_path / "generated-halo-loop.hpp").write_text(loop)
    engine = (tmp_path / "hip_engine.hip").read_text()
    assert "E.halo.on && E.owned_total == N ? E.owned_rows" in engine
    assert "E.row_ptr_h.at(size_t(E.owned_rows)) != Ne" in engine
    assert 'getenv("TM_HALO_OVERLAP")' not in engine
    run_native_test(tmp_path, "hip_halo_host.cpp", includes=(tmp_path,),
                    flags=("-O2", "-Wall", "-Wextra", "-Werror", f"-DHIP_TEST_FEATURE={precision}"))


def test_generated_md_on_host(tmp_path, translator):
    """Run both integrator halves with real block barriers and a logical 32-lane shuffle on the host."""
    from support.process_helpers import run_native_test

    translator.generate(ROOT, tmp_path)
    source = (tmp_path / "hip_md.hip").read_text()
    assert source.count("hip_detail::subgroup::shuffle_xor32(") == 3
    assert "hipcub::DeviceSegmentedReduce::Reduce(" in source
    kernels = source[source.index("__global__ void k_md_begin"):source.index("// A failed launch")]
    (tmp_path / "generated-md.hpp").write_text(kernels)
    run_native_test(tmp_path, "hip_md_host.cpp", includes=(tmp_path, ROOT / "cpp/include"),
                    flags=("-O2", "-pthread", "-ffp-contract=off"))


def test_generated_neighbor_search_on_host(tmp_path, translator, monkeypatch):
    """Use the Python search driver and generated geometry with CPU tensors and a serial prefix."""
    import ctypes as ct
    from contextlib import nullcontext
    from types import SimpleNamespace
    from ase import Atoms
    import numpy as np
    import torch
    from turbomace import _hip_backend, neighbors

    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("native tests require a C++ compiler")
    translator.generate(ROOT, tmp_path)
    src = (tmp_path / "hip_neighbors.hip").read_text()
    code = (src[src.index("__device__ __forceinline__ int floor_div"):src.index("__global__ void k_nl_assign")] +
            src[src.index("constexpr int kPairsBlock"):src.index("template <bool FILL,")])
    (tmp_path / "generated-neighbor-search.hpp").write_text(code)
    graph = (tmp_path / "hip_graph.hip").read_text()
    start = graph.index("template <bool WRITE>\nstatic __device__ int64_t regen_lane")
    (tmp_path / "generated-regeneration.hpp").write_text(graph[start:graph.index("// one warp per receiver", start)])
    so = tmp_path / "search.so"
    subprocess.run([compiler, "-std=c++20", "-shared", "-fPIC", "-ffp-contract=off", "-I", tmp_path,
                    ROOT / "tests/native/hip_neighbor_search_host.cpp", "-o", so], check=True, timeout=60)
    kernels = ct.CDLL(str(so))
    kernels.host_assign.argtypes = [ct.c_int64] + [ct.c_void_p] * 8 + [ct.c_int64]
    kernels.host_pairs.argtypes = ([ct.c_bool, ct.c_int64] + [ct.c_void_p] * 8 + [ct.c_double, ct.c_bool] +
                                   [ct.c_void_p] * 7 + [ct.c_int64] * 4 + [ct.c_bool])
    kernels.host_regenerate.argtypes = ([ct.c_int64] + [ct.c_void_p] * 7 + [ct.c_int64, ct.c_double, ct.c_bool,
                                       ct.c_void_p, ct.c_int64] + [ct.c_void_p] * 3)
    kernels.host_assign.restype = kernels.host_pairs.restype = kernels.host_regenerate.restype = None
    shim = SimpleNamespace(has_experimental_neighbors=True, _nl_assign=kernels.host_assign,
                           _nl_pairs=lambda *args: kernels.host_pairs(*args, False),
                           _nl_receiver_counts=lambda *args: kernels.host_pairs(*args, True))
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: shim)
    monkeypatch.setattr(_hip_backend, "check_tensor_runtime", lambda *args: None)
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d: SimpleNamespace(cuda_stream=0, record_event=object))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)

    def run(x, cell, pbc, sysidx, cutoff, limit=-1, self=False, retained=None):
        return neighbors._cuda_nl_core(torch.as_tensor(x, dtype=torch.float64), np.asarray(cell, dtype=float),
                                       np.asarray(pbc, dtype=bool), cutoff, torch.as_tensor(sysidx, dtype=torch.int64),
                                       self_interaction=self, receiver_limit=limit,
                                       cells=retained, counts_only=retained is not None)

    def regenerate(data, stored):
        result = [torch.empty_like(value) for value in stored]
        keys = ("system", "tab", "bin_id", "wrap", "xw", "order", "bin_start")
        kernels.host_regenerate(len(data["system"]), *(data[k].data_ptr() for k in keys),
                                len(data["bin_start"]), data["cutoff"], data["self_interaction"],
                                data["counts"].data_ptr(), data["n_edges"], *(a.data_ptr() for a in result))
        perm = torch.argsort(stored[1], stable=True)
        for actual, original in zip(result, stored):
            assert torch.equal(actual, original[perm])

    def triples(edges):
        i, j, s = (v.tolist() for v in edges)
        return list(zip(i, j, map(tuple, s)))

    cells = np.array([[[3., .7, .1], [0., 2.6, .2], [0., 0., 3.1]],
                      [[2.5, 0., .2], [.4, 2.9, 0.], [0., 0., 0.]], np.zeros((3, 3))])
    pbc = [[1, 1, 1], [1, 1, 0], [0, 0, 0]]
    x = np.random.default_rng(42).uniform(-5., 5., (33, 3))
    systems = np.arange(len(x)) % 3
    for radius in (.4, 1.7, 3.7):
        ref = []
        for k in range(3):
            indices = np.flatnonzero(systems == k)
            atoms = Atoms(numbers=[1] * len(indices), positions=x[indices], cell=cells[k], pbc=pbc[k])
            i, j, s = neighbors._single_nl(atoms, radius, "native", images=True)
            ref.extend(triples((indices[i], indices[j], s)))
        args = x, cells, pbc, systems, radius
        actual = triples(run(*args))
        assert sorted(actual) == sorted(ref)
        assert actual == triples(run(*args))
        for limit in (-1, 11):
            for self in (False, True):
                retained = {}
                edges = run(*args, limit=limit, self=self)
                counted = run(*args, limit=limit, self=self, retained=retained)
                if not len(edges[0]):
                    assert all(not t.numel() for t in counted)
                    continue
                assert counted == (None, None, None)
                regenerate(retained, edges)
                assert retained["n_edges"] == len(edges[0])
                assert retained["receiver_limit"] == limit
                assert torch.equal(retained["counts"], torch.bincount(edges[1].long(), minlength=len(x)))
        assert [edge for edge in actual if edge[1] < 11] == triples(run(*args, limit=11))
        assert sorted(triples(run(*args, self=True))) == sorted(ref + [(i, i, (0, 0, 0)) for i in range(len(x))])
    # One direction rounds to exactly the cutoff. Counting outgoing pairs by atom would
    # give the reversed row lengths and leave one of the regenerated edges unwritten.
    asymmetric = [[.003, 0., 0.], [3.003, 0., 0.]], [np.eye(3) * 4], [[1, 0, 0]], [0, 0], 1.
    edges, records = run(*asymmetric), {}
    assert len(edges[0]) == 1
    assert run(*asymmetric, retained=records) == (None, None, None)
    regenerate(records, edges)
    assert torch.equal(records["counts"], torch.bincount(edges[1].long(), minlength=2))
    assert not torch.equal(records["counts"], torch.bincount(edges[0].long(), minlength=2))
    line = np.array([[0., 0., 0.], [1., 0., 0.]])
    spec = cells[2:], pbc[2:], [0, 0], 1.
    assert not triples(run(line, *spec))
    line[1, 0] = np.nextafter(1., 0.)
    assert len(triples(run(line, *spec))) == 2
    with pytest.raises(RuntimeError, match="coincident"):
        run(line * 0, *spec)
    with pytest.raises(ValueError, match="system_idx"):
        run(line, cells[2:], pbc[2:], [0, 1], 1.)
    line[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        run(line, *spec)


def test_linear_batches_preserve_bias_fold_and_hipblas_fallback(tmp_path, translator):
    translator.generate(ROOT, tmp_path)
    node = (tmp_path / "hip_node_ops.hip").read_text()
    linear = node[node.index("struct CLinear : COp {"):node.index("struct CAdd : COp {")]
    forward, backward = linear.split("  void backward(")
    call = "!grouped_linear<false>(E, x, y, false)) forward_blas(E, x, y);"
    assert forward.index(call) < forward.index("forward_bias(E, y);") < forward.index("fold->forward_inplace")
    assert forward.count("k_bias<<<") == forward.count("k_bias_elem<<<") == 1
    assert "small::grouped<Backward, fp><<<args.blocks, small::threads, 0, E.stream>>>" in forward
    assert "E.gemm(ta, tb, m, n, k" in forward
    assert forward.count("linear_product(E,") == backward.count("linear_product(E,") == 2
    assert backward.index("fold->backward(") < backward.index("if (!X.needs_grad) return;")
    assert backward.index("if (!X.needs_grad) return;") < backward.index("grouped_linear<true>(E, gy, gx, !ovw(0))")
    engine = (tmp_path / "hip_engine.hip").read_text()
    assert "hip_detail::linear::supported(device_info.gcnArchName, device_info.warpSize, TM_HIP_TARGETS)" in engine
    assert 'row_limit(std::getenv("TM_HIP_LINEAR_ROWS"))' in engine


def test_hip_reduction_launch_sites(tmp_path, translator):
    from hip_reduction_adapter import KEYS

    translator.generate(ROOT, tmp_path)
    bodies = {stage: (tmp_path / f"hip_{stage}.hip").read_text() for stage in ("node_ops", "engine", "radial")}
    slots = re.findall(r"E\.hip_reduction_stream\((\d+)\)>>>", "".join(bodies.values()))
    assert set(map(int, slots)) == set(range(len(KEYS)))
    assert len(KEYS) == len(set(KEYS))
    assert "++hip_reductions[slot]" in (tmp_path / "hip_engine_impl.cuh").read_text()
    assert 'm[std::string("hip_reduction/")' in bodies["engine"]
    assert 'm[std::string("hip_graph_reduction/")' in bodies["engine"]
    callback = bodies["engine"].split("auto hip_enqueue =")[1].split("E.hip_replay->run(")[0]
    assert callback.index("before = E.hip_reductions;") < callback.index("pipeline(")
    assert callback.rindex("pipeline(") < callback.index("hip_graph_reductions[i] = E.hip_reductions[i] - before[i]")
    # One separate CAdd site uses the same axpy kernel as CEnergy.
    assert "k_axpy_ow<<<nblocks(n, 256), 256, 0, E.stream>>>" in bodies["node_ops"]
    for kernel, key in (("kernel<<<grid, two_warps", "density_zbl_fwd"),
                        ("kernel<<<grid, lead->two_warps", "density_zbl_bwd")):
        assert f"E.hip_reduction_stream({KEYS.index(key)})" in bodies["radial"].split(kernel)[1].split(">>>")[0]


def test_hip_reduction_site_drift_fails_generation(translator):
    src = (ROOT / "cpp/src/cuda/cuda_engine.cu").read_text()
    with pytest.raises(ValueError, match="HIP reduction sites for virial_fin"):
        translator.adapt("cuda_engine.cu", src.replace("k_sys_virial_fin<<<", "changed<<<", 1))
