"""Build the generic HIP engine from TurboMACE's canonical GPU implementation.

Only this repository's own CUDA sources are inputs. This is a deliberately small,
checked adaptation, not a general CUDA translator. Structural edits fail closed
when their anchors change. Generated files live in the build directory; changes
to canonical GPU algorithms are therefore shared rather than copied indefinitely.
NVIDIA-only linear kernels and runtime compilation/replay are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


STAGES = ("engine", "plan", "graph", "offload", "node_ops", "radial", "conv", "symcon")
# Op kinds of make_cuda_polar_op (cuda_polar.cu). Polar (long-range) models are not part of the generic HIP port, so
# cuda_polar.cu is not a stage; the generated factory rejects these kinds by name. generate() checks this list
# against the canonical factory, so a new polar op cannot fall through to a less clear error.
POLAR_KINDS = ("fukui", "dot_uvu", "scale_uvu", "node_mlp", "lr_feat", "lr_energy")


def once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"HIP adaptation expected one occurrence of {old[:100]!r}, found {count}")
    return source.replace(old, new)


def region(source: str, begin: str, end: str, replacement: str) -> str:
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError(f"HIP adaptation anchors changed: {begin[:80]!r}, {end[:80]!r}")
    a, b = source.index(begin), source.index(end)
    if b <= a:
        raise ValueError("HIP adaptation region is reversed")
    return source[:a] + replacement + source[b:]


def adapt(name: str, source: str) -> str:
    # These edits are intentionally before API/name translation so their anchors
    # are directly reviewable against the canonical CUDA files.
    from hip_generic_ops import transform, _function
    source = transform(name, source)
    if name == "cuda_graph.cu":
        # Large counts-only graphs and tile-local ids have separate HIP gates.
        source = once(source, _function(source, "static bool local_ids()"),
                      "static bool local_ids() { return false; }\n")
    if name == "cuda_node_ops.cu":
        source = region(source, "// ---------------------------------------------------------------- small-row linear",
                        "// ============================================================================ ops",
                        "// HIP generic linear uses strict hipBLAS S/Dgemm; no NVIDIA PTX.\n\n")
        a, b = source.index("struct CLinear : COp {"), source.index("struct CAdd : COp {")
        linear = source[a:b]
        linear = region(linear, "    // the small-row kernel needs every multiplicity",
                        "  void declare(CudaEngineImpl& E) override {", "  }\n")
        source = source[:a] + linear + source[b:]
        for backward in (False, True):
            x, y, acc = ("gy", "gx", "!ovw(0)") if backward else ("x", "y", "false")
            for path, extra in (("tc", ", true"), ("small", "")):
                source = once(source,
                    f"    if (N > 0 && use_{path}(E, {x}, {y})) {{\n"
                    f"      run_small(E, {'true' if backward else 'false'}, {x}, {y}, {acc}{extra});\n"
                    "      return;\n    }\n", "")
    if name == "cuda_engine.cu":
        source = once(source,
                      '               "%.2f GiB for %lld edges, with %.2f GiB available, and receiver tiling (which computes them per tile) is "\n'
                      '               "off. Let the spline "',
                      '               "%.2f GiB for %lld edges, with %.2f GiB available. HIP receiver tiling retains graph-sized exact weights. "\n'
                      '               "Let the spline "')
        source = region(source, "  // Graph replay removes per-kernel launch cost;",
                        "  } catch (const cuda_detail::OutOfMemory&)",
                        "  // Generic HIP execution is eager; capture/replay has a separate acceptance gate.\n"
                        "  pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, node_energy);\n"
                        "  CK(cudaGetLastError());\n")
        source = once(source, "  CB(cublasCreate(&E.blas));",
                      "  CB(cublasCreate(&E.blas));\n"
                      "  CB(hipblasSetPointerMode(E.blas, HIPBLAS_POINTER_MODE_HOST));\n"
                      "  CB(hipblasSetAtomicsMode(E.blas, HIPBLAS_ATOMICS_NOT_ALLOWED));\n"
                      "  E.auto_tile = false; E.ckpt_mode = 0; E.h_mode = 0; E.gh_mode = 0;\n"
                      "  E.regen_mode = 0; E.hk_mode = 0; E.geo_mode = 0;\n"
                      "  E.keep_mode = -1; E.lazy_mode = 0; E.narrow_keep = 0;\n"
                      "  E.recompute_inputs = false; E.regrow_tiles = false; E.grow_tiles = false;\n"
                      "  E.node_virial = 1;  // graph-sized geometry/virials; later HIP qualifications\n")
        source = once(source, '  m["tile_rows_active"] = E.active_tile_rows;',
                      '  m["tile_rows_active"] = E.active_tile_rows;\n'
                      '  m["tile_keep_mask"] = int64_t(E.tile_keep);\n'
                      '  m["tile_layer_count"] = int64_t(E.tsegs.size());\n'
                      '  m["tile_lists_lazy"] = E.lazy_lists ? 1 : 0;\n'
                      '  int64_t kept_bytes = 0;\n'
                      '  for (const auto& ts : E.tsegs)\n'
                      '    for (int v : ts.keep) kept_bytes += g.N * E.values[size_t(v)].width() * int64_t(sizeof(fp));\n'
                      '  m["tile_kept_value_bytes"] = kept_bytes;  // logical bytes, overlaps node_values\n')
        source = region(source, "  static const int64_t device_graph_edges = [] {",
                        "  bool built = false;",
                        "  const int64_t device_graph_edges = std::numeric_limits<int64_t>::max();\n")
        source = once(source, "  CB(cublasSetMathMode(E.blas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));",
                      '  if (on) throw std::invalid_argument("HIP TF32 is not implemented");')
        # cuda_polar.cu is not compiled for HIP: no reference to its definitions may remain (#355). Polar ops are
        # rejected when the model is loaded (add_op); E.lr, which only polar ops set, stays false, so the
        # long-range position/gradient set-up and its geometry bytes are dead code here. The text below passes the
        # renames that follow, so it does not name the NVIDIA backend.
        kinds = ", ".join(f'"{kind}"' for kind in POLAR_KINDS)
        source = once(source, "  if (auto op = make_cuda_polar_op(kind, p)) return op;\n",
                      f"  for (const char* polar : {{{kinds}}})\n"
                      "    if (kind == polar)\n"
                      "      throw std::invalid_argument(\"polar (long-range) models are not supported by the HIP backend (op '\" +\n"
                      "                                  kind + \"'); use the CPU backend\");\n")
        source = once(source, "  if (E.lr) lr_begin(E, (const double*)pos_p);  // positions of the long-range ops, internal order\n", "")
        source = once(source, "  if (E.lr) lr_backward_begin(E);\n", "")
        source = once(source, " + int64_t(lr_geom_bytes(E));", ";")
    if name == "cuda_radial.cu":
        # Preserve the qualified full-graph exact allocation even when the CUDA
        # A/B variable TM_REX_VIEW is set in the caller's environment.
        source = once(source, _function(source, "bool rex_view_on()"),
                      "bool rex_view_on() { return false; }\n")
        source = once(source,
                      '                 "derivatives of every edge on the GPU in an untiled call: %.1f KB per edge for this radial "\n'
                      '                 "function; tiled calls hold them for one tile at a time)",',
                      '                 "derivatives of every edge on the GPU: %.1f KB per edge for this radial "\n'
                      '                 "function; HIP receiver tiling retains graph-sized exact weights)",')
        # The 3xTF32 tensor-core GEMM (tc_gemm) is NVIDIA PTX in the small-row
        # linear region removed from cuda_node_ops.cu: the exact radial MLP's
        # GEMMs take hipBLAS, the path TM_REX_TC=0 selects on CUDA.
        source = once(source, "    if (!tc_gemm(E, m, n, k, A, B, C, ldc)) E.gemm(", "    E.gemm(")
    if name == "cuda_engine_impl.cuh":
        # No HIP definition exists; without the declaration a remaining call fails to compile.
        source = once(source,
                      "// cuda_node_ops.cu: C = A B (row-major, A [m, k], B [k, n], C row stride ldc) on the 3xTF32 kernel; false: not\n"
                      "// applicable (fp64, TM_REX_TC=0, shapes/alignment), use E.gemm (#113)\n"
                      "bool tc_gemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const fp* A, const fp* B, fp* C, int64_t ldc);\n",
                      "")
        # Polar ops and the long-range entry points are defined only in cuda_polar.cu, which HIP does not compile.
        source = once(source,
                      "std::unique_ptr<COp> make_cuda_polar_op(const std::string& kind, const Params& p);   // cuda_polar.cu\n"
                      "// cuda_polar.cu: positions of the call in internal order (forward), zeroed position / strain gradients (backward),\n"
                      "// bytes of the shared long-range geometry\n"
                      "void lr_prepare(CudaEngineImpl& E);\n"
                      "void lr_begin(CudaEngineImpl& E, const double* pos);\n"
                      "void lr_backward_begin(CudaEngineImpl& E);\n"
                      "size_t lr_geom_bytes(const CudaEngineImpl& E);\n",
                      "")
        source = region(source, "inline std::string nvrtc_architecture(int device)",
                        "using DSpline =", 'inline std::string nvrtc_architecture(int) { return "disabled"; }\n\n')
        source = source.replace('#include <cuda.h>\n', '').replace('#include <nvrtc.h>\n', '')
        source = once(source, '#include "cuda_resources.hpp"', '#include "hip_nojit.hpp"')
        source = once(source, '#include "cuda_compile.hpp"', '#include "hip_subgroup.hpp"')
        source = once(source, '#include "cuda_math_source.hpp"',
                      '')
        # hipCUB supplies the same public algorithms; it does not expose CUDA's
        # device/*.cuh implementation header paths.
        source = re.sub(r'#include <cub/device/[^>]+>\n', '', source)
        source = '#include <hipcub/hipcub.hpp>\n' + source
    # Preserve logical groups of 32 on wave32 and wave64. Never replace a
    # subgroup barrier by a block barrier: divergent edge loops would deadlock.
    for intrinsic, helper in (("__shfl_down_sync", "shuffle_down32"),
                               ("__shfl_up_sync", "shuffle_up32"),
                               ("__shfl_xor_sync", "shuffle_xor32"),
                               ("__shfl_sync", "shuffle32"),
                               ("__ballot_sync", "ballot32")):
        source = source.replace(intrinsic + "(0xffffffffu, ", "hip_detail::subgroup::" + helper + "(")
    if "__syncwarp(" in source:
        raise ValueError(f"Unreviewed subgroup memory barrier in {name}")
    source = source.replace("#ifdef __CUDACC__", "#if defined(__HIP__) || defined(__HIPCC__)")
    source = source.replace("cub::", "hipcub::")
    source = source.replace("CudaEngine", "HipNativeEngine").replace("Cuda", "Hip")
    source = source.replace("cuda_detail", "hip_detail")
    source = source.replace("throw_cuda_error", "throw_hip_error")
    # Filename replacements precede runtime identifiers.
    source = source.replace('"turbomace/cuda_engine.hpp"', '"turbomace/hip_native_engine.hpp"')
    source = source.replace('"turbomace/cuda_neighbors.hpp"', '"turbomace/hip_native_neighbors.hpp"')
    source = re.sub(r'"cuda_([^"/]+)"', r'"hip_\1"', source)
    source = source.replace(".cu\"", ".hip\"")
    source = source.replace("<cublas_v2.h>", "<hipblas/hipblas.h>")
    source = source.replace("<cuda_runtime.h>", "<hip/hip_runtime.h>")
    source = source.replace("cudaErrorMemoryAllocation", "hipErrorOutOfMemory")
    source = source.replace("cudaDevAttrMaxSharedMemoryPerBlockOptin", "hipDeviceAttributeMaxSharedMemoryPerBlock")
    source = source.replace("cudaDevAttrMultiProcessorCount", "hipDeviceAttributeMultiprocessorCount")
    source = re.sub(r'\bcublas([A-Za-z0-9_]+)', r'hipblas\1', source)
    source = source.replace("CUBLAS_", "HIPBLAS_")
    source = re.sub(r'\bcuda([A-Z][A-Za-z0-9_]*)', r'hip\1', source)
    # Diagnostics describe the executing backend; lowercase internal identifiers
    # are retained where they are neither API calls nor filenames.
    source = source.replace("CUDA", "HIP").replace("cuBLAS", "hipBLAS")
    source = source.replace('"cuda ', '"hip ')
    if re.search(r'\basm\s*(?:volatile\s*)?\(', source):
        raise ValueError(f"NVIDIA assembly remains in {name}")
    return source


def generate(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "turbomace").mkdir(exist_ok=True)
    inputs: dict[str, str] = {}
    def emit(src: Path, dest: str) -> None:
        raw = src.read_text(encoding="utf-8")
        inputs[src.relative_to(root).as_posix()] = hashlib.sha256(raw.encode()).hexdigest()
        body = adapt(src.name, raw)
        text = "// Build-generated from " + src.relative_to(root).as_posix() + "; see hip_transpile.py.\n" + body
        target = output / dest
        if not target.exists() or target.read_text(encoding="utf-8") != text:
            target.write_text(text, encoding="utf-8", newline="\n")
    polar = root / "cpp/src/cuda/cuda_polar.cu"
    polar_text = polar.read_text(encoding="utf-8")
    from hip_generic_ops import _function
    factory = _function(polar_text, "std::unique_ptr<COp> make_cuda_polar_op(")
    if tuple(re.findall(r'kind\s*==\s*"([a-z_]+)"', factory)) != POLAR_KINDS:
        raise ValueError("HIP adaptation: make_cuda_polar_op kinds changed; update POLAR_KINDS")
    inputs[polar.relative_to(root).as_posix()] = hashlib.sha256(polar_text.encode()).hexdigest()
    for stage in STAGES:
        for suffix in ("", "_f32"):
            emit(root / f"cpp/src/cuda/cuda_{stage}{suffix}.cu", f"hip_{stage}{suffix}.hip")
    for name in ("engine_impl.cuh", "kernels_common.cuh", "math.cuh"):
        emit(root / f"cpp/src/cuda/cuda_{name}", f"hip_{name}")
    emit(root / "cpp/include/turbomace/cuda_engine.hpp", "turbomace/hip_native_engine.hpp")
    emit(root / "cpp/include/turbomace/cuda_neighbors.hpp", "turbomace/hip_native_neighbors.hpp")
    (output / "source-manifest.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.root.resolve(), args.output.resolve())
