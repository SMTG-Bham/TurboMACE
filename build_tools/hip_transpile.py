"""Build the generic HIP engine from TurboMACE's canonical GPU implementation.

Only this repository's own CUDA sources are inputs. This is a deliberately small,
checked adaptation, not a general CUDA translator. Structural edits fail closed
when their anchors change. Generated files live in the build directory; changes
to canonical GPU algorithms are therefore shared rather than copied indefinitely.
NVIDIA-only linear kernels and runtime compilation/replay are excluded. Native
HIPRTC add, symmetric contraction and HIP graph replay are separately opt-in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


STAGES = ("engine", "plan", "graph", "offload", "node_ops", "radial", "conv", "symcon", "polar")
# A new polar op needs an explicit decision in the generated factory.
UNSUPPORTED_POLAR = ("field_tp", "lr_les")
POLAR_KINDS = ("fukui", "dot_uvu", "scale_uvu", "field_tp", "node_mlp", "lr_feat", "lr_energy", "lr_les")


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
    # The SM100 file-loader hint probes NVIDIA kernel entry points. Remove it
    # before selecting the portable operations, including in the fp32 wrappers.
    preload = {
        "cuda_engine.cu": "preload_engine()",
        "cuda_graph.cu": "preload_graph()",
        "cuda_conv.cu": "preload_conv()",
        "cuda_radial.cu": "preload_radial()",
        "cuda_node_ops.cu": "preload_modules(int device)",
    }.get(name)
    if preload:
        source = once(source, '#include "turbomace/cuda_preload.hpp"\n', "")
        source = once(source, _function(source, "void " + preload), "")
    source = transform(name, source)
    if name in ("cuda_md.cu", "cuda_md.hpp"):
        source = source.replace("cuda_md_", "hip_md_").replace("cuda_cv_", "hip_cv_")
        source = source.replace("MdPreArgs", "HipMdPreArgs")
    if name == "cuda_md.cu":
        source = region(source, "#include <cub/device/device_segmented_reduce.cuh>", "#include <algorithm>",
                        '#include <hipcub/hipcub.hpp>\n#include "hip_subgroup.hpp"\n\n')
        source = once(source, '"turbomace/cuda_md.hpp"', '"turbomace/hip_native_md.hpp"')
    if name == "cuda_neighbors.cu":
        # Use one full logical subgroup per atom on both wave sizes. Stable
        # sort, bin starts and the count scan are provided by ROCm PyTorch.
        source = region(source, "#include <cub/device/device_radix_sort.cuh>", "#include <algorithm>",
                        '#include "hip_subgroup.hpp"\n')
        source = once(source, '#include "cuda_row_edges.cuh"\n', "")
        source = region(source, "__global__ void k_nl_ids(", "__device__ __forceinline__ int64_t warp_prefix(", "")
        source = region(source, "// Exclusive offset of each thread", "constexpr int kLaneCapacity",
                        "constexpr int kPairsBlock = 32;\n")
        source = region(source, "bool supports_pair_buffer(", "template <class T>\ninline T* ptr(", "")
        source = region(source, "  if (fill && n_atoms >= 1536", "  else args(k_nl_pairs<false>);",
                        "  if (fill) args(k_nl_pairs<true>);\n"
                        "  else if (receiving) args(k_nl_pairs<false, false, true>);\n")
        # Count by receiver after the ordinary pass validated shifts and coordinates. Reverse the
        # bin displacement as well as the atom arguments so the cutoff decision has exactly the
        # stored edge's rounding, even with a skew cell and a pair at the cutoff.
        for kind in ("WRITE", "FILL"):
            source = once(source, f"template <bool {kind}, bool CACHE = false>",
                          f"template <bool {kind}, bool CACHE = false, bool RECEIVING = false>")
        source = once(source, "lane_pairs<false, CACHE>(", "lane_pairs<false, CACHE, RECEIVING>(")
        source = once(source, "if (j >= rcv_limit) continue;", "if ((RECEIVING ? i : j) >= rcv_limit) continue;")
        source = once(source, "if (!(nl_pair_r2(T, q0, q1, q2, xw + 3 * j, xiv) < rc2)) continue;",
                      "if (!((RECEIVING ? nl_pair_r2(T, -q0, -q1, -q2, xiv, xw + 3 * j) :\n"
                      "                        nl_pair_r2(T, q0, q1, q2, xw + 3 * j, xiv)) < rc2)) continue;")
        source = once(source, "      // shift for the unwrapped input positions",
                      "      if constexpr (RECEIVING) { ++cnt; continue; }\n"
                      "      // shift for the unwrapped input positions")
        source = once(source, "int64_t receiver_limit) {", "int64_t receiver_limit, bool receiving) {")
        source = region(source, "void cuda_nl_prep_small(", "}  // namespace turbomace", "")
        if "__shfl_up_sync(0xffffffffu, x, d)" not in source or "o += 32" not in source:
            raise ValueError("HIP neighbour search requires reviewed logical-32 prefix and lane order")
    if name == "cuda_neighbors.hpp":
        source = once(source, "int64_t receiver_limit = -1);",
                      "int64_t receiver_limit = -1, bool receiving = false);")
        source = region(source, "// Systems of up to 4096 atoms:", "#ifdef __CUDACC__", "")
    if name in ("cuda_neighbors.hpp", "cuda_neighbors.cu"):
        source = source.replace("cuda_nl_", "hip_nl_")
    if name in ("cuda_engine.hpp", "cuda_graph.cu"):
        source = once(source, "std::function<void(int, int64_t)> callback)",
                      "std::function<void(int, int64_t)> callback, uintptr_t exchange_stream)")
    if name == "cuda_engine.hpp":
        source = once(source, "  bool host_offload_active() const;", """  bool host_offload_active() const;
  void set_tile_host_keep(int mode);
  int tile_host_keep() const;
  void set_host_symmetric(bool on);""")
    if name == "cuda_graph.cu":
        # Installation may follow preparation on a different or already released stream.
        halo = _function(source, "void CudaEngineT<Impl>::set_halo(")
        source = once(source, halo, halo.replace("E.stream", "reinterpret_cast<hipStream_t>(exchange_stream)"))
        source = once(source, "int64_t, std::function<void(int, int64_t)>);",
                      "int64_t, std::function<void(int, int64_t)>, uintptr_t);")
        # Stream zero is a caller stream too. Do not borrow a possibly destroyed build stream.
        source = once(source, "cudaStream_t st = stream ? reinterpret_cast<cudaStream_t>(stream) : E.stream;",
                      "cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);")
        # A bounds-checked 31-bit sender followed by a lane and 26-bit lane offset.
        # The table permits as many as 2^31 - 1 offsets, including narrow periodic cells.
        source = once(source, "((unsigned long long)i << 21) | ((unsigned long long)(o_i & 31) << 16)",
                      "((unsigned long long)i << 31) | ((unsigned long long)(o_i & 31) << 26)")
        source = once(source, "const int bits = 21 + key_bits(g.N);", "const int bits = 31 + key_bits(g.N);")
        for axis in range(3):
            source = once(source, f"= -q{axis} - wrap[3 * j", f"= -int64_t(q{axis}) - wrap[3 * j")
        source = once(source, "  if (E.row_ptr_h[size_t(N)] != Ne)", """  if (!std::is_sorted(E.row_ptr_h.begin(), E.row_ptr_h.end()))
    throw std::invalid_argument("HIP graph degrees must be nonnegative");
  if (E.row_ptr_h[size_t(N)] != Ne)""")
        # If a degree mismatches, the error flag is read after the launch. The segmented
        # sort and gather must still see initialized, in-range ids until it is reported.
        source = once(source, "    if (lane == 0) atomicOr(err, 32);", """    if (lane == 0) atomicOr(err, 32);
    for (int64_t k = row_ptr[n] - e0 + lane; k < row_ptr[n + 1] - e0; k += 32) {
      key[k] = 0;
      val[k] = int32_t(k);
      osnd[k] = 0;
      osh[3 * k] = osh[3 * k + 1] = osh[3 * k + 2] = 0;
    }""")
        # Reject invalid keys before the partial-bit sort. Invalid high bits
        # could leave overlapping intervals in the sorted-offset kernel.
        source = region(source, "  // The check's flags are read with the host copies", "  int* err = nullptr;",
                        "  constexpr bool fold = false;  // validate before hipCUB reads the keys\n")
        # Keep requested workspace high-water marks even when the temporary
        # allocation is local and disappears before memory_report().
        source = once(source, "struct GS {", "struct GS {\n  DGraph* owner = nullptr;")
        source = once(source, "    n = std::max<size_t>(n, 1);", """    if (owner && slot == 7) owner->hip_sort_bytes = std::max(owner->hip_sort_bytes, n * sizeof(T));
    if (owner && slot == 9) owner->hip_scan_bytes = std::max(owner->hip_scan_bytes, n * sizeof(T));
    n = std::max<size_t>(n, 1);""")
        source = once(source, "return GS{};", "return GS{&g, nullptr};")
        source = once(source, "return GS{&g};", "return GS{&g, &g};")
        # Large counts-only graphs and tile-local ids have separate HIP gates.
        source = once(source, _function(source, "static bool local_ids()"),
                      "static bool local_ids() { return false; }\n")
    if name == "cuda_node_ops.cu":
        source = once(source, "struct CAdd : COp {", """struct CAdd : COp {
  bool rtc_attempted = false;
  std::unique_ptr<hip_detail::rtc::PreparedAdd> rtc_add;
  void prepare(CudaEngineImpl& E) override {
    if (rtc_attempted || !hip_detail::rtc::add_enabled()) return;
    hip_detail::rtc::check_prior_error(); // Outside every optional fallback catch.
    rtc_attempted = true;
    auto notice = [&](const std::string& reason) {
      if (!E.rtc_add_notice) {
        E.rtc_add_notice = true;
        E.notices.push_back("experimental HIPRTC add uses generic fallback: " + reason);
      }
    };
    if (!E.rtc_add_context_tried) {
      E.rtc_add_context_tried = true;
      try { E.rtc_add_context = std::make_shared<hip_detail::rtc::AddContext>(E.device); }
      catch (const std::exception& error) { notice(error.what()); }
    }
    if (!E.rtc_add_context) return;
    try {
      rtc_add = std::make_unique<hip_detail::rtc::PreparedAdd>(E.rtc_add_context, E.device,
                                                            E.val(out).width(), sizeof(fp) == 4);
    } catch (const std::exception& error) { notice(error.what()); }
  }
""")
        add_begin = source.index("struct CAdd : COp {")
        add_end = source.index("struct CAct : COp {")
        add = source[add_begin:add_end]
        forward = _function(add, "  void forward(")
        generated = once(forward, "    const int64_t n = size(E);", """    const int64_t n = size(E);
    if (rtc_add) {
      std::string diagnostic;
      if (rtc_add->launch(E.gv.N, E.val(in[0]).data.p, E.val(in[1]).data.p,
                          E.val(out).data.p, E.stream, diagnostic)) return;
      if (!diagnostic.empty() && !E.rtc_add_notice) {
        E.rtc_add_notice = true;
        E.notices.push_back("experimental HIPRTC add uses generic fallback: " + diagnostic);
      }
    }""")
        add = once(add, forward, generated)
        source = source[:add_begin] + add + source[add_end:]
        source = region(source, "// ---------------------------------------------------------------- small-row linear",
                        "// ============================================================================ ops",
                        "// HIP generic linear uses strict hipBLAS S/Dgemm; no NVIDIA PTX.\n\n")
        a, b = source.index("struct CLinear : COp {"), source.index("struct CAdd : COp {")
        linear = source[a:b]
        # HIP runs these projections independently through hipBLAS. The
        # CUDA sibling dispatch relies on the small-row descriptors.
        linear = region(linear, "  // The composed readout and the next interaction",
                        "  void forward(CudaEngineImpl& E) override {", "")
        for reverse in ("false", "true"):
            begin = f"    if (auto* u = sibling(E, {reverse})) {{"
            end = "      return;\n    }\n"
            i = linear.index(begin)
            j = linear.index(end, i) + len(end)
            linear = linear[:i] + linear[j:]
        linear = region(linear, "    // the small-row kernel needs every multiplicity",
                        "  void declare(CudaEngineImpl& E) override {", "  }\n")
        # Blocks of receivers (TM_CONV_BLOCKS) are CUDA-only: the plan never asks for them on HIP.
        linear = once(linear, """    if (block_rows) {  // the convolution had the products done
      const fp* x = E.val(in[0]).data.p;
      fp* y = E.val(out).data.p;
      if (fold && E.gv.N > 0 && !use_tc(E, x, y) && !use_small(E, x, y)) fold->forward_inplace(E, y);
      return;
    }
""", "")
        linear = once(linear, """    if (block_rows) {  // the products run in the convolution's backward
      rows_scaled = sc_rows;
      return;
    }
""", "")
        # Count actual submissions in a separate event profile. In particular,
        # empty species ranges produce no calls and every repeated path counts.
        if linear.count("E.gemm(") != 4:
            raise ValueError("HIP adaptation expected four dense and element-linear GEMM sites")
        linear = linear.replace("E.gemm(", "linear_product(E, ")
        linear = once(linear, "  void forward_blas(", """  void linear_product(CudaEngineImpl& E, bool ta, bool tb,
                      int64_t m, int64_t n, int64_t k, fp alpha, const fp* x, int64_t lda,
                      const fp* w, int64_t ldb, fp beta, fp* y, int64_t ldc) const {
    E.gemm(ta, tb, m, n, k, alpha, x, lda, w, ldb, beta, y, ldc);
    E.hip_linear_profile.product(per_elem, ta, tb, m, n, k, lda, ldb, ldc, beta != fp(0));
  }
  void forward_blas(""")
        for kind, name_bias in (("false", "k_bias"), ("true", "k_bias_elem")):
            linear = once(linear, f"      {name_bias}<<<",
                          f"      E.hip_linear_profile.bias({kind}, N, Bo.mul);\n      {name_bias}<<<")
        linear = once(linear, "    forward_blas(E, x, y);", """    if (!E.hip_linear_rows || !grouped_linear<false>(E, x, y, false)) forward_blas(E, x, y);
    forward_bias(E, y);""")
        linear = once(linear, "    for (auto& bb : bias) {", """  }
  void forward_bias(CudaEngineImpl& E, fp* y) {
    const Layout ly{E.gv.N, 0};
    const int64_t r0 = ly.r0, N = ly.rows;
    for (auto& bb : bias) {""")
        linear = once(linear, "    if (!X.needs_grad) return;", """    if (!X.needs_grad) return;
    if (E.hip_linear_rows && grouped_linear<true>(E, gy, gx, !ovw(0))) return;""")
        linear = once(linear, "  void linear_product(", """  template <bool Backward>
  bool grouped_linear(CudaEngineImpl& E, const fp* x, fp* y, bool accumulate) const {
    namespace small = hip_detail::linear;
    small::Batch<fp> args{};
    if (!small::plan<Backward>(args, *this, E.gv, E.n_elements, E.hip_linear_rows, x, y, accumulate)) {
      ++E.hip_linear_fallbacks;
      return false;
    }
    small::grouped<Backward, fp><<<args.blocks, small::threads, 0, E.stream>>>(args);
    CK(cudaGetLastError());
    ++(Backward ? E.hip_linear_backward : E.hip_linear_forward);
    E.hip_linear_products += args.term_count;
    return true;
  }
  void linear_product(""")
        source = source[:a] + linear + source[b:]
        source = once(source, '#include "cuda_engine_impl.cuh"',
                      '#include "cuda_engine_impl.cuh"\n#include "hip_linear.cuh"')
        for backward in (False, True):
            x, y, acc = ("gy", "gx", "!ovw(0)") if backward else ("x", "y", "false")
            for path in ("tc", "small", "narrow"):
                call = (f"use_{path}(E)" if path == "narrow" else
                        f"use_{path}(E, {x}, {y}{', true' if backward and path == 'tc' else ''})")
                # the call's trailing arguments (path flags, the folded density scale) are free
                pattern = (re.escape(f"    if (N > 0 && {call}) {{\n"
                                     f"      run_small(E, {'true' if backward else 'false'}, {x}, {y}, {acc}")
                           + r"[^;\n]*\);\n      (?:if \(fold\) fold->forward_inplace\(E, y\);\n      )?return;\n    \}\n")
                hits = re.findall(pattern, source)
                if len(hits) != 1:
                    raise ValueError(f"HIP adaptation expected one {path} linear path (backward={backward}), found {len(hits)}")
                source = re.sub(pattern, "", source)
        # The projected scalar readout is a CUDA JIT path with its own small-row checks.
        for signature in ("bool linear_readout_bind(", "bool linear_readout_args("):
            source = once(source, _function(source, signature), "")
        # the folded density scale rides on the small-row kernels only: HIP's generic linear scales separately
        source = once(source, "    const fp* rs = fold && !fold->fwd_by_consumer ? E.val(fold->rho).data.p : nullptr;\n", "")
        source = once(source,
                      "    const bool sc_rows = fold && !byc && rows_bwd && X.needs_grad && N > 0 && use_tc(E, gy, gx, true) && tc2_on(E);\n",
                      "    const bool sc_rows = false;\n    (void)rows_bwd;\n")
        # (compose_linears: the small-row eligibility it refreshes is CUDA-only)
        source = once(source, "        R->set_ok();\n", "")
        source = once(source, "    R->set_ok();  // (compose_div_linears)\n", "")
    if name == "cuda_engine.cu":
        # The synchronous Python callback can use a host-staged collective. Keep
        # peer order and never enter CUDA's concurrent callback path on HIP.
        source = region(source, "  {  // halo overlap, read per call:", '    const char* t = std::getenv("TM_HALO_TIME");',
                        "  {\n    E.hx = 0;\n")
        # HIP halos require ghosts after the owned rows. Exclude their energies
        # in the untiled case too, before summing or scattering the readout.
        source = once(source, "if (const int64_t na = E.active_tile_rows && !E.tiles.empty() ? E.tiles.back().n1 : N;",
                      "if (const int64_t na = E.halo.on && E.owned_total == N ? E.owned_rows :\n"
                      "          E.active_tile_rows && !E.tiles.empty() ? E.tiles.back().n1 : N;")
        # Both graph builders already have the sorted receiver offsets on the host.
        source = once(source, "  if (E.graph_only) {  // prepare_graph:", """  if (E.graph_only && E.split_rows(N) &&
      (g.owned_built != E.owned_rows || E.row_ptr_h.at(size_t(E.owned_rows)) != Ne))
    throw std::invalid_argument("HIP prepare_graph requires owned receivers and no edges into ghost rows");
  if (E.graph_only) {  // prepare_graph:""")
        source = once(source, '  E.blas_linears = arch == "--gpu-architecture=sm_75" || !ampere_linear_image();\n', "")
        # Moving a row's active edges to its front (TM_SKIN_ROWS) stages them with warp-local barriers and serves the
        # NVRTC receiver pass. HIP keeps the list order.
        source = region(source, "// The harmonics of a warp's active edges into consecutive rows of Y",
                        "// A block owns one receiver. Locate the first convolution's spline row", "")
        for signature, stub in (
            ("bool CudaEngineImpl::skin_rows_ready(",
             "bool CudaEngineImpl::skin_rows_ready(int64_t, int64_t, int64_t, uintptr_t, uintptr_t, uintptr_t, int64_t) "
             "{ return false; }\n"),
            ("static void geom_rows(", "static void geom_rows(CudaEngineImpl&, int) {}\n"),
        ):
            source = once(source, _function(source, signature), stub)
        source = once(source,
                      '               "%.2f GiB for %lld edges, with %.2f GiB available, and receiver tiling (which computes them per tile) is "\n'
                      '               "off. Let the spline "',
                      '               "%.2f GiB for %lld edges, with %.2f GiB available. HIP receiver tiling retains graph-sized exact weights. "\n'
                      '               "Let the spline "')
        from hip_graph_adapter import graph_pipeline
        source = region(source, "  // Graph replay removes per-kernel launch cost;",
                        "  } catch (const cuda_detail::OutOfMemory&)", graph_pipeline(source))
        source = once(source, "  CK(cudaSetDevice(E.device));\n  E.stream = user;",
                      "  if (hip_detail::experimental_graph_enabled())\n"
                      "    CK(cudaPeekAtLastError());  // do not hide a prior generic failure in optional capture\n"
                      "  CK(cudaSetDevice(E.device));\n"
                      "  if (E.hip_replay && E.stream != user) E.hip_graph_invalidate(false);\n"
                      "  E.stream = user;")
        source = once(source, "  impl->h_mode = mode;", "  impl->h_mode = mode;\n  impl->forget_choices();")
        source = once(source, "  impl->release_workspace();", """  impl->release_workspace();
  if (impl->h_host) impl->h_free_host();
  impl->h_list.clear();
  impl->hk_join();
  impl->hk_free_host();
  impl->hk_fail_n = 0;
  impl->hk_copied = 0;
  impl->hip_hk_pageable = 0;
  impl->forget_choices();""")
        source = once(source, "template <class Impl> void CudaEngineT<Impl>::set_host_offload(int mode) {",
                      """template <class Impl> void CudaEngineT<Impl>::set_tile_host_keep(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("tile_host_keep must be -1, 0 or 1");
  impl->hk_mode = mode;
  impl->forget_choices();
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::tile_host_keep() const { return impl->hk_mode; }
template <class Impl> void CudaEngineT<Impl>::set_host_offload(int mode) {""")
        source = once(source, '  m["tile_host_keep_pinned"] = int64_t(E.hk_host_n * sizeof(*E.hk_host));',
                      """  m["tile_host_keep_capacity"] = int64_t(E.hk_host_n * sizeof(*E.hk_host));
  m["tile_host_keep_pageable_transfers"] = E.hip_hk_pageable;
  m["tile_host_keep_pinned"] = E.hk_chunked ? int64_t(E.hip_hk_pinned.load()) : m["tile_host_keep_capacity"];""")
        source = once(source, "    E.hk_copied = 0;", "    E.hk_copied = 0; E.hip_hk_pageable = 0;")
        source = once(source, "template <class Impl> void CudaEngineT<Impl>::set_static_io(",
                      "template <class Impl> void CudaEngineT<Impl>::set_host_symmetric(bool on) { impl->hip_symmetric = on; }\n"
                      "template <class Impl> void CudaEngineT<Impl>::set_static_io(")
        source = once(source, "void CudaEngineT<Impl>::set_static_io(bool on) { impl->static_io = on; }",
                      "void CudaEngineT<Impl>::set_static_io(bool on) { if (on != impl->static_io) impl->drop_graph(); impl->static_io = on; }")
        source = once(source, "void CudaEngineT<Impl>::set_input_ptr(int id, uintptr_t ptr, int64_t n, bool per_system) {\n",
                      "void CudaEngineT<Impl>::set_input_ptr(int id, uintptr_t ptr, int64_t n, bool per_system) {\n"
                      "  impl->drop_graph();\n")
        source = once(source, "  CB(cublasCreate(&E.blas));", """  E.hip_linear_profile.enabled = profile_enabled();
  E.hip_linear_requested = hip_detail::linear::row_limit(std::getenv("TM_HIP_LINEAR_ROWS"));
#ifdef TM_HIP_TARGETS
  if (E.hip_linear_requested) {
    hipDeviceProp_t device_info{};
    CK(hipGetDeviceProperties(&device_info, E.device));
    if (hip_detail::linear::supported(device_info.gcnArchName, device_info.warpSize, TM_HIP_TARGETS))
      E.hip_linear_rows = E.hip_linear_requested;
  }
#endif
  if (const char* mode = std::getenv("TM_HIP_SENDER")) {
    if (!std::strcmp(mode, "wave")) {
      CK(hipDeviceGetAttribute(&E.hip_sender_width, hipDeviceAttributeWarpSize, E.device));
      if (!hip_detail::supported_wave(E.hip_sender_width))
        throw std::runtime_error("HIP wave sender requires 32 or 64 lanes");
    } else if (*mode && std::strcmp(mode, "block")) {
      throw std::invalid_argument("TM_HIP_SENDER must be block or wave");
    }
  }
  CB(cublasCreate(&E.blas));""")
        source = once(source, "  CB(cublasCreate(&E.blas));",
                      "  CB(cublasCreate(&E.blas));\n"
                      "  CB(hipblasSetPointerMode(E.blas, HIPBLAS_POINTER_MODE_HOST));\n"
                      "  CB(hipblasSetAtomicsMode(E.blas, HIPBLAS_ATOMICS_NOT_ALLOWED));\n"
                      "  E.auto_tile = false; E.ckpt_mode = 0; E.h_mode = 0; E.gh_mode = 0;\n"
                      "  E.regen_mode = 0; E.regen_once_mode = 0; E.hk_mode = 0; E.hk_dev_mode = 0; E.geo_mode = 0;\n"
                      "  E.keep_mode = -1; E.lazy_mode = 0; E.narrow_keep = 0;\n"
                      "  E.recompute_inputs = false; E.regrow_tiles = false; E.grow_tiles = false;\n"
                      "  E.node_virial = 1;  // graph-sized geometry/virials; later HIP qualifications\n")
        source = once(source, "  E.geometry_error.ensure(1);", """  E.geometry_error.ensure(1);
  if (E.hip_loc_rows && !E.loc_q.p) {
    hip_detail::rtc::check_prior_error();
    hip_detail::reserve_conv_locations<hip_detail::OutOfMemory>(E);
  }""")
        # The generated receiver owns full edge rows only. Re-evaluate the
        # budget before each call and release excess capacity after a shrink.
        source = once(source, "!(E.active_tile_rows && grads && conv_whole_all(E)) && E.choose_ghbuf(N, Ne, grads)",
                      "hip_detail::plan_conv_buffer<fp>(E, N, Ne, grads)")
        source = once(source, "E.gh_edge.n < gh_n", "E.gh_edge.n != gh_n")
        source = once(source, """    if (E.gh_active && !E.gh_edge.p) {
      try {
        E.gh_edge.ensure_exact(gh_n);
      } catch (const std::exception&) {  // no room after all: the sender kernels, as without the buffer
        (void)cudaGetLastError();""", """    if (E.gh_active && !E.gh_edge.p) {
      hip_detail::rtc::check_prior_error();
      try {
        E.gh_edge.ensure_exact(gh_n);
      } catch (const hip_detail::OutOfMemory&) {
        ++E.hip_gh_refusals;""")
        source = once(source, "  if (E.geo_tiled) {  // geometry per tile only",
                      "  E.vir_per_sys = false;  // clear the last mode on energy-only calls\n"
                      "  if (E.geo_tiled) {  // geometry per tile only")
        source = once(source, '  m["tile_rows_active"] = E.active_tile_rows;',
                      '  m["tile_rows_active"] = E.active_tile_rows;\n'
                      '  m["hip_sender_width"] = E.hip_sender_width;\n'
                      '  E.hip_linear_profile.report(m);\n'
                      '  m["hip_linear_requested"] = E.hip_linear_requested;\n'
                      '  m["hip_linear_rows"] = E.hip_linear_rows;\n'
                      '  m["hip_linear_forward"] = E.hip_linear_forward;\n'
                      '  m["hip_linear_backward"] = E.hip_linear_backward;\n'
                      '  m["hip_linear_products"] = E.hip_linear_products;\n'
                      '  m["hip_linear_fallbacks"] = E.hip_linear_fallbacks;\n'
                      '  m["tile_budget_checks"] = E.hip_tile_budget.checks;\n'
                      '  m["tile_budget_changes"] = E.hip_tile_budget.changes;\n'
                      '  m["tile_budget_free"] = E.hip_tile_budget.free_bytes;\n'
                      '  m["tile_budget_available"] = E.hip_tile_budget.available;\n'
                      '  m["tile_budget_reserved"] = E.reserve_ext;\n'
                      '  m["tile_regrow_checked"] = E.regrown;\n'
                      '  m["host_offload_refusals"] = E.hip_offload_refusals;\n'
                      '  m["geometry_tiled"] = E.geo_tiled;\n'
                      '  m["harmonics_tiled"] = E.y_tiled;\n'
                      '  m["tile_virial_per_system"] = E.geo_tiled && E.vir_per_sys;\n'
                      '  m["tile_virial_bytes"] = bytes(E.tile_w) + bytes(E.vir_acc) + bytes(E.w_node);\n'
                      '  m["halo_index_bytes"] = bytes(E.halo.send_idx) + bytes(E.halo.recv_idx) + bytes(E.halo.ghost);\n'
                      '  m["sender_chunks"] = int64_t(E.chunks.size());\n'
                      '  m["sender_chunk_bytes"] = bytes(E.c_snodes) + bytes(E.c_sptr) + bytes(E.c_sedges);\n'
                      '  m["sender_chunk_builds"] = E.hip_chunk_builds;\n'
                      '  m["rtc_add_preparations"] = E.rtc_add_context ? E.rtc_add_context->preparations.load() : 0;\n'
                      '  m["rtc_add_cache_hits"] = E.rtc_add_context ? E.rtc_add_context->cache_hits.load() : 0;\n'
                      '  m["rtc_add_memory_hits"] = E.rtc_add_context ? E.rtc_add_context->memory_hits.load() : 0;\n'
                      '  m["rtc_add_launches"] = E.rtc_add_context ? E.rtc_add_context->launches.load() : 0;\n'
                      '  m["rtc_add_fallbacks"] = E.rtc_add_context ? E.rtc_add_context->fallbacks.load() : 0;\n'
                      '  m["hip_conv_ops"] = std::count_if(E.ops.begin(), E.ops.end(), [](const auto& op) { return op->tag == "conv"; });\n'
                      '  m["hip_loc_budget"] = E.hip_loc_budget;\n'
                      '  m["hip_loc_fills"] = E.hip_loc_fills;\n'
                      '  m["hip_loc_hits"] = E.hip_loc_hits;\n'
                      '  m["hip_loc_refusals"] = E.hip_loc_refusals;\n'
                      '  E.rtc_conv_reverse.report(m, "rtc_conv_reverse");\n'
                      '  m["hip_conv_reverse_parts"] = E.hip_conv_reverse_parts;\n'
                      '  m["hip_reverse_ops"] = E.hip_reverse_ops;\n'
                      '  m["hip_reverse_passes"] = E.hip_reverse_passes;\n'
                      '  E.rtc_conv_buffer.report(m, "rtc_conv_buffer");\n'
                      '  m["hip_conv_buffer_parts"] = E.hip_conv_buffer_parts;\n'
                      '  m["hip_gh_gathers"] = E.hip_gh_gathers;\n'
                      '  m["hip_gh_refusals"] = E.hip_gh_refusals;\n'
                      '  m["hip_gh_budget"] = E.hip_gh_budget;\n'
                      '  m["hip_gh_cols"] = E.gh_cols;\n'
                      '  E.rtc_conv_recv.report(m, "rtc_conv_recv");\n'
                      '  m["hip_conv_recv_generic"] = E.hip_conv_recv_generic;\n'
                      '  m["hip_conv_recv_parts"] = E.hip_conv_recv_parts;\n'
                      '  E.rtc_conv_fwd.report(m, "rtc_conv_fwd");\n'
                      '  m["hip_conv_fwd_generic"] = E.hip_conv_fwd_generic;\n'
                      '  m["hip_conv_fwd_parts"] = E.hip_conv_fwd_parts;\n'
                      '  E.rtc_symcon.report(m, "rtc_symcon");\n'
                      '  m["rtc_symcon_nodes"] = E.hip_symcon_nodes;\n'
                      '  m["hip_symcon_walk"] = E.hip_symcon_walk;\n'
                      '  m["hip_symcon_block"] = E.hip_symcon_block;\n'
                      '  m["hip_device_graph_builds"] = E.hip_device_builds;\n'
                      '  m["hip_host_graph_builds"] = E.hip_host_builds;\n'
                      '  m["hip_device_graph_verified"] = E.hip_graph_verified;\n'
                      '  m["hip_device_graph_rejected"] = E.hip_graph_rejects;\n'
                      '  m["hip_sort_workspace_max_bytes"] = int64_t(g.hip_sort_bytes);\n'
                      '  m["hip_scan_workspace_max_bytes"] = int64_t(g.hip_scan_bytes);\n'
                      '  m["experimental_graph_warmups"] = E.hip_graph_warmups;\n'
                      '  m["experimental_graph_captures"] = E.hip_graph_captures;\n'
                      '  m["experimental_graph_updates"] = E.hip_graph_updates;\n'
                      '  m["experimental_graph_reinstantiates"] = E.hip_graph_reinstantiates;\n'
                      '  m["experimental_graph_replays"] = E.hip_graph_replays;\n'
                      '  m["experimental_graph_direct_calls"] = E.hip_graph_direct_calls;\n'
                      '  m["experimental_graph_direct_replays"] = E.hip_graph_direct_replays;\n'
                      '  m["experimental_graph_staging_bytes_avoided"] = E.hip_graph_direct_bytes;\n'
                      '  m["experimental_graph_staging_bytes"] = E.hip_graph_staged_bytes;\n'
                      '  m["experimental_graph_fallbacks"] = E.hip_graph_fallbacks;\n'
                      '  m["experimental_graph_unsupported"] = E.hip_graph_unsupported;\n'
                      '  m["tile_keep_mask"] = int64_t(E.tile_keep);\n'
                      '  m["tile_layer_count"] = int64_t(E.tsegs.size());\n'
                      '  m["tile_lists_lazy"] = E.lazy_lists ? 1 : 0;\n'
                      '  int64_t kept_bytes = 0, replay_ops = 0, input_ops = 0;\n'
                      '  for (const auto& ts : E.tsegs) {\n'
                      '    for (int v : ts.keep) kept_bytes += g.N * E.values[size_t(v)].width() * int64_t(sizeof(fp));\n'
                      '    replay_ops += int64_t(ts.replay.size());\n'
                      '    if (size_t(ts.last) < E.replay_before.size())\n'
                      '      input_ops += int64_t(E.replay_before[size_t(ts.last)].size());\n'
                      '  }\n'
                      '  m["tile_replay_ops"] = replay_ops;  // op slots per full sweep, before multiplying by tile count\n'
                      '  m["tile_input_replay_ops"] = input_ops;  // graph-sized input reconstruction\n'
                      '  m["tile_kept_value_bytes"] = kept_bytes;  // logical bytes, overlaps node_values\n')
        source = region(source, "  // graphs from TM_DEVICE_GRAPH_EDGES", "  bool built = false;", """
  const auto& hip_policy = hip_detail::DeviceGraphPolicy::environment();
  const bool hip_sort = rebuild && hip_policy.eligible(N, Ne, S, E.n_elements) &&
                        !E.split_rows(N) && !E.order_pos && !E.counts_in && !E.srch.built;
  const int64_t device_graph_edges = hip_sort ? hip_policy.threshold : std::numeric_limits<int64_t>::max();
""")
        source = once(source, "  if (built) {", """  const bool hip_check_build = built && hip_sort && hip_policy.verify;
  if (hip_sort && !built) ++E.hip_graph_rejects;
  if (built) {
    if (hip_sort) ++E.hip_device_builds;""")
        source = once(source, "  if (rebuild && !built) {", """  if (hip_check_build) E.version = std::numeric_limits<int64_t>::min();
  if (rebuild && (!built || hip_check_build)) {""")
        start = source.index("    g.N = N;", source.index("    // per-system node / edge lists"))
        end = source.index("  }\n  auto host_last", start)
        upload = source[start:end].rstrip().replace("\n", "\n  ")
        source = source[:start] + """    if (hip_check_build) {
      ensure_transpose(E);
      ensure_sys_edges(E);
      CK(cudaStreamSynchronize(E.stream));
      hip_detail::verify_device_graph(E, snp, sep, sn_list, se_list);
      ++E.hip_graph_verified;
      E.version = nl_version;
    } else {
      ++E.hip_host_builds;
  """ + upload + "\n    }\n" + source[end:]
        source = once(source, "  CB(cublasSetMathMode(E.blas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));",
                      '  if (on) throw std::invalid_argument("HIP TF32 is not implemented");')
        # Gate the first long-range op at load time. Models that did not
        # request the experiment retain their explicit diagnostic.
        kinds = ", ".join(f'"{kind}"' for kind in POLAR_KINDS)
        unsupported = " || ".join(f'kind == "{kind}"' for kind in UNSUPPORTED_POLAR)
        hook = "  if (auto op = make_cuda_polar_op(kind, p)) return op;\n"
        source = once(source, hook,
                      f"  for (const char* polar : {{{kinds}}}) {{\n"
                      "    if (kind != polar) continue;\n"
                      "    const char* flag = std::getenv(\"TM_HIP_POLAR\");\n"
                      f"    if ({unsupported} || !flag || std::string(flag) != \"1\")\n"
                      "      throw std::invalid_argument(\"polar (long-range) models are not supported by the HIP backend (op '\" +\n"
                      "                                  kind + \"'); use the CPU backend\");\n"
                      "    break;\n"
                      "  }\n" + hook)
    if name == "cuda_radial.cu":
        # Only SM100 packs the density columns. Exclude its warp-local
        # location writer and dispatch together. The barrier is unsafe to
        # widen to a block because some rows may already have returned.
        source = region(source, "// Rank the first and second half of a receiver",
                        "// Both density schedules", "")
        source = region(source, "    } else if constexpr (LOC) {\n      __syncwarp();",
                        "    s1 = warp_sum(s1);\n    s2 = warp_sum(s2);\n    sz = warp_sum(sz);", "    }\n")
        source = once(source, "    const bool joined = !bwd && fixed_packed(packed) && zp.pairs && zp.p == 5;",
                      "    const bool joined = false;")
        source = region(source, "          if (loc.q) {\n            if (single) return k_edge_sum2_zbl",
                        "          if (single) return k_edge_sum2_zbl<false, false, false, true, true, true>;", "")
        # The independent-grid writer uses the same warp-local ranking.
        source = region(source, "      if (second && loc.q) {",
                        "        auto kernel = density_kernel<false>(E, packed, loc);", "      {\n")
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
        # The GPU table builds (cuda_table_device.cuh, cuda_bspline_table.cuh) are CUDA only (cuBLAS DGEMMs and
        # device kernels): HIP always builds the tables on the host, and takes no B-spline tables.
        source = once(source, '#include "cuda_table_device.cuh"\n#include "cuda_bspline_table.cuh"\n\n', "")
        source = region(source, "    // The tables are built on the GPU by default",
                        "    // incremental", "    const bool dev = false;  // the GPU table build is CUDA only\n")
        # HIP retains its host-only search. CUDA's automatic fallbacks and the
        # local pruning decision are both removed by the region above.
        source = region(source, "    // incremental: preserve the previous host rows", "    quintic = use_five &&",
                        "    prepare_host(E, use_five);\n")
        source = region(source, "  // Quintic B-spline tables (common/bspline_grid.hpp) for the kernels",
                        "  int bs_prefix = 0;\n", "")
    if name == "cuda_engine_impl.cuh":
        # No HIP definition exists; without the declaration a remaining call fails to compile.
        source = once(source, "bool ampere_linear_image();\n", "")
        source = once(source,
                      "// cuda_node_ops.cu: C = A B (row-major, A [m, k], B [k, n], C row stride ldc) on the 3xTF32 kernel; false: not\n"
                      "// applicable (fp64, TM_REX_TC=0, shapes/alignment), use E.gemm\n"
                      "bool tc_gemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const fp* A, const fp* B, fp* C, int64_t ldc);\n"
                      "// cuda_node_ops.cu: GEMMs in one launch, each distinct C = the sum of its entries' A B (row-major, dense); false: not\n"
                      "// applicable (nothing launched), make them with tc_gemm / E.gemm\n"
                      "struct LinGemm {\n"
                      "  const fp* A;\n"
                      "  const fp* B;\n"
                      "  fp* C;\n"
                      "  int64_t m, n, k;\n"
                      "  // (LinScale: the entry's rows are those of nodes n0 .. n0 + nodes, nodes 0: all N; the conv basis's per-element\n"
                      "  // ranges, TM_CONV_BASIS_ELEM)\n"
                      "  int64_t n0 = 0, nodes = 0;\n"
                      "};\n"
                      "// (dry: only whether the call would take the products, nothing launched; sc: LinScale)\n"
                      "bool lin_gemms(CudaEngineImpl& E, const std::vector<LinGemm>& g, const LinScale* sc = nullptr, bool dry = false, bool trim40 = false);\n",
                      "")
        source = once(source, '#include "cuda_target.hpp"\n', "")
        source = once(source, '#include "cuda_tc5.hpp"\n', "")  # Blackwell's tensor cores
        source = once(source, "using cuda_detail::nvrtc_architecture;",
                      'inline std::string nvrtc_architecture(int) { return "disabled"; }')
        source = source.replace('#include <cuda.h>\n', '').replace('#include <nvrtc.h>\n', '')
        source = once(source, "  int64_t sender_chunk = 0;",
                      "  int64_t sender_chunk = 0, hip_chunk_builds = 0;")
        source = once(source, "    chunk_key[0] = graph_epoch;",
                      "    ++hip_chunk_builds;\n    chunk_key[0] = graph_epoch;")
        source = once(source, '#include "cuda_resources.hpp"', '#include "hip_nojit.hpp"')
        source = '#include "hip_linear.hpp"\n#include "hip_linear_profile.hpp"\n#include "hip_graph.hpp"\n#include "hip_device_graph.hpp"\n#include "hip_rtc_add.hpp"\n#include "hip_rtc_symcon.hpp"\n#include "hip_rtc_conv.hpp"\n' + source
        source = once(source, "  DBuf<char> scr[10];", """  DBuf<char> scr[10];
  size_t hip_sort_bytes = 0, hip_scan_bytes = 0;""")
        source = once(source, "  cudaGraphExec_t gexec = nullptr;", """  std::unique_ptr<hip_detail::GraphReplay> hip_replay;
  int64_t hip_device_builds = 0, hip_host_builds = 0, hip_graph_verified = 0, hip_graph_rejects = 0;
  bool hip_graph_drop_deferred = false;
  int64_t hip_graph_warmups = 0, hip_graph_captures = 0, hip_graph_updates = 0;
  int64_t hip_graph_reinstantiates = 0, hip_graph_replays = 0, hip_graph_fallbacks = 0, hip_graph_unsupported = 0;
  int64_t hip_graph_direct_calls = 0, hip_graph_direct_replays = 0;
  int64_t hip_graph_direct_bytes = 0, hip_graph_staged_bytes = 0;
  void hip_graph_invalidate(bool drop) {
    if (!hip_replay) return;
    if (hip_replay->callback_active()) {
      hip_replay->invalidate();  // defers draining until capture has ended
      hip_graph_drop_deferred = hip_graph_drop_deferred || drop;
      return;
    }
    try {
      hip_replay->invalidate();  // checked drain before any storage-changing drop
      if (drop) { hip_replay.reset(); hip_graph_drop_deferred = false; }
    }
    catch (const hip_detail::RuntimeError&) { fault = kFaultContext; throw; }
  }
  void hip_graph_abort() noexcept {
    if (!hip_replay) return;
    try { hip_replay->invalidate(); }
    catch (...) { fault = kFaultContext; }  // a failed drain must never permit engine reuse
    hip_replay.reset();
    hip_graph_drop_deferred = false;
  }
  cudaGraphExec_t gexec = nullptr;""")
        source = once(source, "  void drop_graph() {\n", "  void drop_graph() {\n    hip_graph_invalidate(true);\n")
        source = once(source, "  void stale_graph() {\n", "  void stale_graph() {\n    hip_graph_invalidate(false);\n")
        source = once(source, "  void release_workspace() {\n", "  void release_workspace() {\n    hip_graph_invalidate(false);\n    hip_graph_invalidate(true);\n")
        source = once(source, "  void abort_compute(cudaStream_t user) noexcept {\n",
                      "  void abort_compute(cudaStream_t user) noexcept {\n    hip_graph_abort();\n")
        source = once(source, "  ~CudaEngineImpl() {\n", "  ~CudaEngineImpl() {\n    hip_graph_abort();\n")
        source = once(source, "  std::vector<std::unique_ptr<COp>> ops;", """  std::shared_ptr<hip_detail::rtc::AddContext> rtc_add_context;
  hip_detail::rtc::Family rtc_conv_fwd, rtc_conv_recv, rtc_conv_buffer, rtc_conv_reverse;
  int64_t hip_conv_reverse_parts = 0, hip_reverse_passes = 0, hip_reverse_ops = 0;
  int64_t hip_gh_budget = 0, hip_gh_gathers = 0, hip_gh_refusals = 0, hip_conv_buffer_parts = 0;
  int64_t hip_loc_budget = -1, hip_loc_rows = 0;
  int64_t hip_loc_fills = 0, hip_loc_hits = 0, hip_loc_refusals = 0;
  int64_t hip_conv_fwd_generic = 0, hip_conv_recv_generic = 0;
  int64_t hip_conv_fwd_parts = 0, hip_conv_recv_parts = 0;
  hip_detail::rtc::Family rtc_symcon;
  int hip_symcon_nodes = 0;
  int64_t hip_symcon_walk = 0, hip_symcon_block = 0;
  hip_detail::TileBudget hip_tile_budget;
  int64_t hip_offload_refusals = 0;
  std::atomic<size_t> hip_hk_pinned{0};
  mutable int64_t hip_hk_pageable = 0;
  hip_detail::LinearProfile hip_linear_profile;
  int hip_linear_requested = 0, hip_linear_rows = 0;
  int64_t hip_linear_forward = 0, hip_linear_backward = 0, hip_linear_products = 0, hip_linear_fallbacks = 0;
  bool hip_symmetric = false;
  int hip_sender_width = 0;  // zero selects the conservative block sender
  bool rtc_add_context_tried = false, rtc_add_notice = false;
  std::vector<std::unique_ptr<COp>> ops;""")
        source = once(source, '#include "cuda_compile.hpp"', '#include "hip_subgroup.hpp"')
        source = once(source, '#include "cuda_math_source.hpp"',
                      '')
        # hipCUB supplies the same public algorithms; it does not expose CUDA's
        # device/*.cuh implementation header paths.
        source = re.sub(r'#include <cub/device/[^>]+>\n', '', source)
        source = '#include <hipcub/hipcub.hpp>\n' + source
    if name == "cuda_offload.cu":
        # Always ask HIP for a device mapping. Adjacent registrations need
        # not alias their host addresses or even share a device address range.
        source = '#include "hip_pinned.hpp"\n' + source
        source = region(source, '  static const bool chunked = env_on("TM_H_CHUNKED");',
                        "  p = nullptr;\n  bool reg = false;", "  CK(hipPeekAtLastError());\n")
        source = once(source, "  if (avail < 0) return true;  // unknown: the pinned allocation decides",
                      "  if (avail < 0) return false;  // no safe host budget")
        source = once(source, "cudaHostAlloc(&p, abytes, cudaHostAllocMapped)",
                      "hipHostMalloc(&p, abytes, hipHostMallocMapped)")
        source = once(source, "cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess",
                      "cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || !d")
        alloc = _function(source, "void* hk_pinned_alloc(size_t bytes, int device, unsigned flags) {")
        source = once(source, alloc, region(alloc,
            "  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());",
            "  if (cudaSetDevice(device) != cudaSuccess", "  hip_detail::first_touch(p, bytes);\n"))
        source = once(source, "  const int64_t ha = host_available();",
                      "  const int64_t ha = host_available();\n  if (ha < 0) return false;")
        source = once(source, "  hk_thread = std::thread([this, bytes, dev] {",
                      "  try {\n    hk_thread = std::thread([this, bytes, dev] {")
        source = once(source, "    hk_state = p ? 2 : 3;\n  });", """    hk_state = p ? 2 : 3;
    });
  } catch (...) {
    hk_state = 0;
    hk_pend_n = 0;
    return false;
  }""")
        source = once(source, "if (sync && progressive && bytes > 2 * chunk)",
                      "if (sync && progressive && chunk && chunk <= (bytes - 1) / 2)")
        # Each progressive chunk has its own registration. Preserve the
        # published prefix on failure. The remaining transfers must wait for
        # the device ring slot before using ordinary pageable memory.
        source = region(source, "    hk_prog = std::thread([this, p, bytes, dev] {",
                        "    stale_graph();\n    if (env_flag(\"TM_DEBUG\"))\n      fprintf(stderr, \"tile host keep: %.2f GiB of pinned memory", """    if (!hip_detail::prepare_tiles(*this, p, bytes, chunk,
        [dev] { return hipSetDevice(dev) == hipSuccess; },
        [](void* c, size_t n) { return hipHostRegister(c, n, hipHostRegisterDefault) == hipSuccess; })) {
      std::free(p);
      hk_host = nullptr;
      hk_host_n = 0;
      hk_chunked = false;
      hk_fail_n = size_t(elems);
      return false;
    }
""")
        source = once(source,
                      "    CK(cudaMemcpyAsync(static_cast<char*>(dst) + done, static_cast<const char*>(src) + done, n, kind, hk_stream));",
                      """    auto* d = static_cast<char*>(dst) + done;
    const auto* s = static_cast<const char*>(src) + done;
    if (off0 + done + n <= hip_hk_pinned.load()) {
      CK(hipMemcpyAsync(d, s, n, kind, hk_stream));
    } else {
      CK(hipStreamSynchronize(hk_stream));
      CK(hipMemcpy(d, s, n, kind));
      hip_hk_pageable += int64_t(n);
    }""")
    if name == "cuda_plan.cu":
        # A supplied cell list must reproduce the stored graph before dropping its arrays.
        source = once(source, 'static const bool check = env_flag("TM_REGEN_CHECK");',
                      "constexpr bool check = true;")
        source = once(source, "    h_offload = false;\n    return plan(N, grads, tr, dry);",
                      """    ++hip_offload_refusals;
    h_offload = false;
    if (auto_tile && tile_rows == 0)
      throw hip_detail::OutOfMemory("HIP automatic tile plan requires unavailable pinned host memory");
    return plan(N, grads, tr, dry);""")
        # Change only the opt-in automatic HIP chooser. Keep the canonical 15% margin
        # at the first call. Never attempt CUDA's over-budget fallback allocation.
        source = once(source, "  int64_t* key = choose_key;", """  size_t hip_free = 0, hip_total = 0;
  CK(hipMemGetInfo(&hip_free, &hip_total));
  if (hip_tile_budget.observe(int64_t(hip_free), room_held(nullptr, hip_free), est_S, est_f_given)) {
    forget_choices();
    plan_key[0] = -1;
  }
  int64_t* key = choose_key;""")
        source = once(source, "double(last_free_after) - double(reserve_ext)",
                      "double(hip_tile_budget.regrow_free(last_free_after)) - double(reserve_ext)")
        source = region(source, "    // near the capacity limit: nothing fits under the margin",
                        "    tile_keep = keep0;\n  }\n  h_chosen =", """    if (!fit)
      throw hip_detail::OutOfMemory("HIP automatic tiling: no plan fits with the reserved memory and 15% margin");
    chosen_fallback = regrow_tiles && chosen < (int64_t(1) << 15) && chosen < N;
""")
        source = once(source, "    return arena_used;\n  reorder_ops(",
                      "    return arena_used;\n  if (!dry) hip_graph_invalidate(false);  // drain before replan releases storage\n"
                      "  reorder_ops(")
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
    source = re.sub(r'\bcudaDevAttr(\w+)', r'hipDeviceAttribute\1', source)  # HIP's name for the rest
    source = re.sub(r'\bcublas([A-Za-z0-9_]+)', r'hipblas\1', source)
    source = source.replace("CUBLAS_", "HIPBLAS_")
    source = re.sub(r'\bcuda([A-Z][A-Za-z0-9_]*)', r'hip\1', source)
    # Diagnostics describe the executing backend; lowercase internal identifiers
    # are retained where they are neither API calls nor filenames.
    source = source.replace("CUDA", "HIP").replace("cuBLAS", "hipBLAS")
    source = source.replace('"cuda ', '"hip ')
    if re.search(r'\basm\s*(?:volatile\s*)?\(', source):
        raise ValueError(f"NVIDIA assembly remains in {name}")
    from hip_reduction_adapter import reductions
    return reductions(name, source)


def convolution_types(math: str) -> str:
    """HIPRTC receives the same by-value spline, weight and row layouts as the engine."""
    from hip_generic_ops import _span

    types = _span(math, "template <class Real, int Segments>\nstruct DeviceSpline",
                  "template <class Index>\n__device__ __forceinline__ Index csr_row")
    # The packed CUDA table is never a HIP layout. Its host-compiler guards
    # may differ from HIPRTC's and its intrinsics have no place in the source.
    types = region(types, "#if !defined(__HIPCC__)", "  __device__ __forceinline__ bool locate_q", "")
    types = region(types, "#if !defined(TM_FULL_CD) && !defined(__HIPCC__)",
                   "      const double2 v0 = *reinterpret_cast", "")
    # Nor are the B-spline rows.
    types = region(types, "#if defined(TM_BSPLINE_ROWS)", "  // Every sum of products below",
                   "  __host__ __device__ static constexpr bool bspline() { return false; }\n")
    types = re.sub(r"//[^\n]*", "", types)
    if "#" in types or ')TM_MATH"' in types:
        raise ValueError("review new conditional or delimiter in HIPRTC math types")
    return types


def generate(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "turbomace").mkdir(exist_ok=True)
    inputs: dict[str, str] = {}
    def emit(src: Path, dest: str) -> None:
        raw = src.read_text(encoding="utf-8")
        inputs[src.relative_to(root).as_posix()] = hashlib.sha256(raw.encode()).hexdigest()
        body = adapt(src.name, raw)
        if src.name == "cuda_conv.cu":
            # cuda_math.cuh also goes in the source manifest as hip_math.cuh.
            math = src.with_name("cuda_math.cuh")
            types = convolution_types(adapt(math.name, math.read_text(encoding="utf-8")))
            body = once(body, '#include "hip_engine_impl.cuh"',
                        '#include "hip_engine_impl.cuh"\n'
                        'static constexpr char hip_conv_math[] = R"TM_MATH(' + types + ')TM_MATH";')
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
    for stage in STAGES:
        for suffix in ("", "_f32"):
            emit(root / f"cpp/src/cuda/cuda_{stage}{suffix}.cu", f"hip_{stage}{suffix}.hip")
    for name in ("engine_impl.cuh", "kernels_common.cuh", "math.cuh"):
        emit(root / f"cpp/src/cuda/cuda_{name}", f"hip_{name}")
    emit(root / "cpp/include/turbomace/cuda_engine.hpp", "turbomace/hip_native_engine.hpp")
    emit(root / "cpp/include/turbomace/cuda_neighbors.hpp", "turbomace/hip_native_neighbors.hpp")
    emit(root / "cpp/src/cuda/cuda_neighbors.cu", "hip_neighbors.hip")
    emit(root / "cpp/include/turbomace/cuda_md.hpp", "turbomace/hip_native_md.hpp")
    emit(root / "cpp/src/cuda/cuda_md_stretch.cuh", "hip_md_stretch.cuh")
    emit(root / "cpp/src/cuda/cuda_md.cu", "hip_md.hip")
    (output / "source-manifest.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.root.resolve(), args.output.resolve())
