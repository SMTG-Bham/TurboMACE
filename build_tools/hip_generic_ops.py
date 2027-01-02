"""Select the portable generic operations from TurboMACE's CUDA implementation.

This runs before API/name translation. Source markers are checked, so a CUDA
refactor requires reviewing its HIP counterpart instead of silently selecting a
different region. The portable DFS emitter is also used by opt-in HIPRTC.
CUDA compiler and driver calls stay out of the HIP operations.
"""

from __future__ import annotations

import re


def _index(source: str, marker: str) -> int:
    count = source.count(marker)
    if count != 1:
        raise ValueError(f"HIP generic port expected one {marker!r}, found {count}")
    return source.index(marker)


def _span(source: str, start: str, end: str) -> str:
    a, b = _index(source, start), _index(source, end)
    if a >= b:
        raise ValueError(f"HIP generic port markers out of order: {start!r}, {end!r}")
    return source[a:b]


def _replace(source: str, old: str, new: str) -> str:
    _index(source, old)
    return source.replace(old, new, 1)


def _braced_end(source: str, start: int) -> int:
    """Find a C++ scope end, ignoring comments and ordinary/raw string literals."""
    depth = 0
    i = source.index("{", start)
    while i < len(source):
        if source.startswith("//", i):
            end = source.find("\n", i + 2)
            i = len(source) if end < 0 else end + 1
            continue
        if source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                raise ValueError("Unterminated C++ comment")
            i = end + 2
            continue
        if source.startswith('R"', i):
            begin = source.index("(", i + 2)
            closing = ")" + source[i + 2:begin] + '"'
            end = source.find(closing, begin + 1)
            if end < 0:
                raise ValueError("Unterminated C++ raw string")
            i = end + len(closing)
            continue
        if source[i] in "\"'":
            quote = source[i]
            i += 1
            while i < len(source):
                if source[i] == "\\":
                    i += 2
                elif source[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("Unterminated C++ scope")


def _function(source: str, signature: str) -> str:
    start = _index(source, signature)
    return source[start:_braced_end(source, start)] + "\n"


def _remove_scope(source: str, signature: str) -> str:
    start = _index(source, signature)
    return source[:start] + source[_braced_end(source, start):]


def _conv(source: str) -> str:
    # CUDA's four divergent 32-lane subgroups cannot share a block barrier.
    # Keep the uniform block sender and optionally use one physical wave per slab.
    kernels = source[:_index(source, "// sender pass of the backward: dE/dH (gather over edges grouped by sender).")]
    kernels = _replace(kernels, _span(kernels, "// Fused conv sender pass", "// ---------------------------------------------------------------- convolution"), "")
    # (the halo overlap's sender ids serve only the NVRTC receiver pass)
    kernels = _replace(kernels, _span(kernels, "// TM_HALO_OVERLAP: sender ids", "// Sender pass from the per-edge"), "")
    kernels = _replace(kernels, _span(kernels, "// Sender pass from the per-edge", "__device__ __forceinline__ void conv_stage_T("), "")
    kernels = kernels[kernels.index('#include "cuda_engine_impl.cuh"'):]
    kernels += '#include "hip_conv_sender.cuh"\n#include "hip_conv_gather.cuh"\n'
    kernels += '#include "hip_conv_locations.cuh"\n'
    fields = _span(source, "struct CConv : COp {", "  explicit CConv(")
    fields += "  hip_detail::rtc::ConvKernels rtc_conv;\n"
    fields = _replace(fields, _span(fields, "  cuda_detail::DriverModule jit_mod;", "  DBuf<int32_t> comp_ptr"), "")
    members = "".join(_function(source, sig) for sig in (
        "  explicit CConv(", "  void build_T_tables()", "  void declare(",
        "  size_t sh_fwd()", "  size_t sh_send_blk()",
    ))
    prepare = _function(source, "  void prepare(")
    prepare = prepare[:_index(prepare, "    const size_t sh_f = sh_fwd();")] + """    const size_t sh_f = sh_fwd(), sh_b = sh_send_blk();
    const size_t sh_r = sizeof(fp) * size_t(E.values[0].cols + 1) * (threads + 2 * (threads / 32));
    if (std::max({sh_f, sh_b, sh_r}) > E.max_shared)
      throw std::runtime_error("conv: generic kernel exceeds shared memory");
    rtc_conv.prepare<fp>(E, *this, hip_conv_math, {RadialOp::kSeg, sizeof(DSpline), sizeof(WSrc), sizeof(RowRange)});
  }
"""
    forward = _function(source, "  void forward(")
    # The halo overlap runs the NVRTC kernels over row ranges; the generic kernel exchanges H first, as the engine
    # does without the overlap.
    forward = _replace(forward, _span(forward, "    CUfunction kf = k_fwd(E);", "    if (hx && !ov) E.halo_exchange"), "")
    forward = _replace(forward, "    if (hx && !ov) E.halo_exchange", "    if (hx) E.halo_exchange")
    forward = _remove_scope(forward, "    if (kf) {")
    # (WholeView, TM_HALO_WHOLE, picks NVRTC kernels for a domain's owned rows; see conv_whole_all below)
    forward = _replace(forward, "    const WholeView whole(E);\n", "")
    # (the first-layer radial basis path, TM_CONV_BASIS, uses the CUDA tensor-core GEMM and is not ported)
    forward = _replace(forward, "    if (basis_forward(E, hx)) return;  // TM_CONV_BASIS\n", "")
    # (nor are blocks of receivers, TM_CONV_BLOCKS: no op here offers them to the plan)
    forward = _replace(forward, "    if (work_rows) out_room(E);\n", "")
    forward = _replace(forward, "    if (block_rows && (!kf || ov || E.fwd_schedule.enabled())) not_blocked(\"forward\");\n", "")
    # Exact weights can be materialised lazily. Request each view once.
    forward = _replace(forward, "c, spl(E), wsrc(E), E.gv.rows()", "c, spl(E), weights, E.gv.rows()")
    forward = _replace(forward, "    k_conv_fwd<<<", """    const auto weights = wsrc(E);
    if (rtc_conv.has_forward() && rtc_conv.forward(E, *this, hi, spl(E), weights)) return;
    ++E.hip_conv_fwd_generic;
    k_conv_fwd<<<""")
    backward = _function(source, "  void backward(")
    backward = _replace(backward, "    const WholeView whole(E);\n", "")
    backward = _remove_scope(backward, "    if (bs.fwd && !hx) {")
    # (the reverse exchange of dE/dH stays with the engine: hx_done is never set)
    backward = _replace(backward, "    const bool hx = E.hx_now;  // TM_HALO_OVERLAP: this op may return the ghost rows' dE/dH itself\n"
                        "    E.hx_now = false;\n", "    E.hx_now = false;  // (TM_HALO_OVERLAP)\n")
    recv = _span(backward, "    const int Jp = J >= 8", "#undef TM_RECV") + "#undef TM_RECV\n"
    recv = _replace(recv, "c, spl(E), wsrc(E), E.gv.rows()", "c, spl(E), receiver_weights, E.gv.rows()")
    recv = """    const auto receiver_weights = wsrc(E);
    bool gather = false, reversed = false;
    if (!rtc_conv.has_receiver() || !rtc_conv.receiver(E, *this, hi, spl(E), receiver_weights, J, gather, reversed)) {
      ++E.hip_conv_recv_generic;
""" + recv + "    }\n"
    sender = _span(backward, "        k_conv_bwd_send_blk<<<", "    }\n  }")
    # All variants consume the same lists and view offsets as the canonical block launch.
    for old, new in (("E.gv.n_snd", "ns"), ("E.gv.snodes.p", "snodes"),
                     ("E.gv.send_ptr.p", "ptr"), ("E.gv.send_edges32.p", "edges"),
                     ("E.gv.send_base", "base")):
        sender = _replace(sender, old, new)
    args = sender[_index(sender, ">>>(") + 3:].strip()
    backward = backward[:_index(backward, "    const bool fz = fused_ok(E, Hv);")] + """    const HIn hi = h_in(E);
""" + recv + """    E.unmark();
    if (reversed || !Hv.needs_grad || E.gv.n_snd == 0) return;
    E.mark("  conv send pass");
    struct Unmark {
      CudaEngineImpl& e;
      ~Unmark() { e.unmark(); }
    } unmark_send{E};
    if (gather) {
      k_conv_gather<<<unsigned(E.gv.n_snd), 128, 0, E.stream>>>(
          E.gv.NH, E.gv.snodes.p, c, E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.send_base, E.gh_edge.p, Hv.grad.p);
      ++E.hip_gh_gathers;
      return;
    }
    auto send = [&](int64_t ns, const int32_t* snodes, const int64_t* ptr, const int32_t* edges, int64_t base) {
      if (!ns) return;
      if (const int W = E.hip_sender_width) {
        const dim3 grid(unsigned(ns), unsigned((c.C + W - 1) / W));
        const size_t smem = sizeof(fp) * (size_t(c.nci) * std::min(c.C, W) + 2 * size_t(c.nT));
        if (W == 64)
          k_conv_bwd_send_wave<64><<<grid, 64, smem, E.stream>>>""" + args + """
        else
          k_conv_bwd_send_wave<32><<<grid, 32, smem, E.stream>>>""" + args + """
      } else {
""" + sender + """      }
    };
    // Lists use global edge ids. Receiver chunks can revisit a sender, so add
    // their contributions in ascending row order on a single stream.
    if (!E.chunks.empty() && E.gv.n0 == 0 && E.gv.N == E.g.N) {
      for (const auto& ch : E.chunks)
        send(ch.nsnd, E.c_snodes.p + ch.snode_off, E.c_sptr.p + ch.sptr_off, E.c_sedges.p, 0);
    } else {
      send(E.gv.n_snd, E.gv.snodes.p, E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.send_base);
    }
  }
"""
    helpers = "".join(_function(source, sig) for sig in
                      ("  std::pair<int64_t, int64_t> w_cols() const", "  WSrc wsrc(", "  DSpline spl("))
    helpers += _span(source, "  struct HIn {", "  // Warps per (node, slab)")
    helpers += """
  bool reverse_eligible(CudaEngineImpl& E) const {
    if (!E.hip_symmetric || !E.val(in[0]).needs_grad || E.alch || E.mixed || E.halo.on ||
        E.owned_rows >= 0 || E.repeated_weights || E.active_tile_rows || E.checkpoint || E.h_offload ||
        E.skin_rows || E.geo_tiled || E.y_tiled || E.h_bound >= 0 || !E.tsegs.empty() || !E.chunks.empty() || !E.h_list.empty() ||
        E.gv.n0 || E.gv.N != E.g.N || E.gv.NH != E.g.N || E.gv.E != E.g.E || E.gv.n_snd <= 0)
      return false;
    return hip_detail::reciprocal_spline(static_cast<const CudaRadial*>(E.val(in[2]).provider));
  }
  std::pair<const int32_t*, const fp*> locations(CudaEngineImpl& E, const HIn& hi, const DSpline& sp,
                                                 const WSrc& weights) const {
    if (!rtc_conv.uses_locations() || weights.Wm) return {};
    return hip_detail::conv_locations<fp>(E, hi, sp, [&] {
      k_hip_conv_locations<<<unsigned(E.gv.N), 128, 0, E.stream>>>(
          sp, E.gv.rows(), hi.snd, hi.sp, E.gv.species.p, E.gv.r.p, E.loc_q.p, E.loc_t.p);
      CK(hipGetLastError());
    });
  }
"""
    footer = """
};

}  // namespace

""" + _function(source, "int conv_gw_full_input(") + """
// The optional HIPRTC location cache never fuses with geometry or reorders edges.
bool conv_loc_env() { return false; }
bool conv_order_env() { return false; }
// The generic receiver pass has no atomic dE/dH variant (the NVRTC one, #748/#757): the planner keeps its rows.
bool conv_atomic_on() { return false; }
bool conv_rows_only(CudaEngineImpl&, int64_t) { return false; }  // (so packs_rows is false: every call reads all edges)
// nor a fixed-point one (#766): no conv takes it, so the planner keeps the rows and sizes no fixed-point sums.
bool conv_fixed_all(CudaEngineImpl&) { return false; }
// so a domain's owned rows keep their sender lists and run as a tile (TM_HALO_WHOLE).
bool conv_whole_all(CudaEngineImpl&) { return false; }
bool conv_tiles_atomic(CudaEngineImpl&, int64_t) { return false; }
int64_t conv_gx_bytes(CudaEngineImpl&, int64_t) { return 0; }
void conv_gx_prepare(CudaEngineImpl&, int64_t) {}
bool conv_gx_overflow(CudaEngineImpl&) { return false; }  // (so no call is recomputed)
int conv_gx_flags_enqueue(CudaEngineImpl&) { return 0; }
bool conv_gx_flags_read(CudaEngineImpl&) { return false; }
// TM_ATT_ALIAS shares an Att conv's dE/dR with R where the NVRTC receiver pass overwrites R in place; the
// generic receiver pass never does, so no conv input is aliased.
int conv_alias_input(CudaEngineImpl&, const COp&) { return -1; }
// dE/dvec's buffer holds no other data (TM_EDGE_SHARE).
bool edge_share_env() { return false; }
int64_t conv_loc_bytes(const CudaEngineImpl& E, int64_t edges, bool) {
  return hip_detail::conv_location_bytes<fp, CConv, CudaRadial>(E, edges);
}
void conv_loc_prepare(CudaEngineImpl& E, int64_t edges, bool tiled, bool) {
  if (E.hip_loc_budget < 0) return;
  const bool eligible = !tiled && !E.checkpoint && !E.h_offload && conv_loc_bytes(E, edges) > 0;
  hip_detail::plan_conv_locations(E, edges, eligible);
}

""" + _function(source, "std::unique_ptr<COp> make_cuda_conv_op(") + """
}  // namespace TM_NS
}  // namespace turbomace
"""
    return kernels + fields + members + "  bool gw_full = false;\n" + prepare + helpers + forward + backward + footer


def _symcon(source: str) -> str:
    kernels = source[:_index(source, "// Compile `src` with NVRTC")]
    kernels = kernels[kernels.index('#include "cuda_engine_impl.cuh"'):]
    fields = _span(source, "struct CSymcon : COp {", "  explicit CSymcon(")
    fields = _replace(fields, _span(fields, "  cuda_detail::DriverModule jit_mod;", "  // depth-first walk of the union"), "")
    fields = _replace(fields, _span(fields, "  // nodes per thread of the NVRTC", "  SymWalkDev wd{};"), "")
    fields = _replace(fields, "NVRTC code generation and the generic walk kernels.", "generic walk kernels.")
    # (TM_SYMCON_DIV: the node_div's backward rides on the NVRTC tree kernel only, never found here)
    fields = _replace(fields, "  int bwd_grad_extra() const override {",
                      "  COp* nd_op = nullptr;\n  int bwd_grad_extra() const override {")
    # Generic HIP runs the readout separately. Keep the checkpoint read
    # declarations intact, but never select the joint NVRTC kernel.
    fields += "  static constexpr bool joint_fb() { return false; }\n"
    prepare = _function(source, "  void prepare(")
    prepare = _remove_scope(prepare, "    if (!jit_tried)")
    prepare = _remove_scope(prepare, "    if (tree_live) {")
    prepare = _replace(prepare, "if (dfs && walk_ok && !jit_fwd)", "if (dfs && walk_ok)")
    forward = _remove_scope(_function(source, "  void forward("), "    if (jit_fwd)")
    backward = _remove_scope(_function(source, "  void backward("), "    if (jit_bwd)")
    # (TM_SYMCON_DIVF: the node_div's forward rides on the NVRTC tree kernels only, never asked for here)
    forward = _replace(forward, "    fwd_div_now = false;\n", "")
    forward = _remove_scope(forward, "    if (nd_op && nd_op->div_fold() && nd_op->div_fold()->fwd_by_consumer) {")
    backward = _replace(backward, "    if (fb_did) return;\n", "")
    backward = _remove_scope(backward, "    if (fwd_div_now) {")
    backward = _remove_scope(backward, "    if (extra_ovw && !nd_now(E))")
    members = "".join(_function(source, sig) for sig in (
        "  explicit CSymcon(", "  void declare(", "  void build_walk()", "  void upload_walk()",
        "  std::vector<std::pair<int, int>> dfs_parts(", "  std::string gen_part_dfs(",
    ))
    # A 128-thread maximum matches the launcher. The unrestricted HIPRTC
    # default forces heavy VGPR spills in the fp64 adjoint on gfx90a.
    for entry in ("symcon_fwd_jit", "symcon_bwd_jit"):
        members = _replace(members, f"__global__ void {entry}(",
                           f"__global__ __launch_bounds__(128) void {entry}(")
    fields += "  hip_detail::rtc::SymconKernels rtc_symcon;\n"
    prepare = _replace(prepare, "    if (dfs && walk_ok) upload_walk();",
                       "    if (dfs && walk_ok) upload_walk();\n    rtc_symcon.prepare(E, *this, sizeof(fp) == 4);")
    def with_dispatch(body, direction):
        return _replace(body, "    if (use_walk()) {", f"""    if (rtc_symcon.launch(E, *this, {direction})) return;
    ++(use_walk() ? E.hip_symcon_walk : E.hip_symcon_block);
    if (use_walk()) {{""")

    forward = with_dispatch(forward, "true")
    backward = with_dispatch(backward, "false")
    return kernels + fields + members + prepare + forward + """
  bool use_walk() const { return dfs && walk_ok; }
""" + backward + """
  // The walk overwrites all inputs; the per-block fallback accumulates them.
  bool may_overwrite(int q) const override { return q == 0 && use_walk(); }
};

}  // namespace

""" + _function(source, "std::unique_ptr<COp> make_cuda_symcon_op(") + """
}  // namespace TM_NS
}  // namespace turbomace
"""


def _graph(source: str) -> str:
    # ROCm 6.3 has no public __syncwarp. This optional edge-regeneration fast
    # path uses divergent logical-warp shared-memory barriers; retain the
    # existing scan/sort path instead of emulating a warp fence incorrectly.
    source = _replace(source, _span(source, "// Faster path (receivers with up to kRegenWarp edges)",
                                    "static __global__ void k_regen_seg("), "")
    source = _replace(source, '#include "cuda_row_edges.cuh"\n', "")
    # The engine's own search (TM_NL_ENGINE) uses the same barriers and the CUDA cell list; -1 asks for the ordinary one.
    search = _function(source, "int64_t CudaEngineImpl::search_graph(")
    source = _replace(source, search, "int64_t CudaEngineImpl::search_graph(int64_t, int64_t, uintptr_t, uintptr_t, uintptr_t,\n"
                      "                                     int64_t, double, const int32_t*, const int32_t*) { return -1; }\n")
    return _replace(source, _span(source, "  int64_t maxdeg = 0;  // host row_ptr:",
                                 "  rg_key.ensure(cap);"), "")


def _polar(source: str) -> str:
    """Six MACE-POLAR ops. The field tensor product and the cuFFT path of MACELES stay out."""
    def heading(text):
        # Match a unique section heading without depending on the width of its rule.
        line, = re.findall(r"^// -+ " + re.escape(text) + r".*$", source, re.M)
        return line

    for start, end in (
        ("// a cuFFT plan", "// per-call geometry shared by the polar ops"),
        ("  lesmesh::Options mesh_opt;", "  int64_t call_id = -1, epoch = -1;"),
        (heading("lr_les (MACELES"), heading("fukui")),
        (heading("lr_les mesh"), "LrGeomC& geometry(CudaEngineImpl& E,"),
        (heading("field_tp"), "struct CNodeMlp : COp {"),
        ("// MACELES latent Ewald summation:", "}  // namespace\n\nstd::unique_ptr<COp> make_cuda_polar_op"),
        ("    std::vector<LesMeshC> old_mesh", "    for (int64_t s = 0; s < S; ++s) {\n      bool p[3]"),
        ("      const int64_t natoms = G.sys_ptr", "      const polar::KCell c = polar::kvectors"),
        ("    G.mesh_w.ensure(", "    G.epoch = E.graph_epoch;"),
    ):
        source = _replace(source, _span(source, start, end), "")
    for line in ('#include <cufft.h>', '#include "../fourier_d3/fd3_math.hpp"', '#include "../mesh/les_mesh.hpp"',
                 '    for (const auto& m : mesh) b += m.bytes();',
                 '  if (kind == "field_tp") return std::make_unique<CFieldTp>(p);',
                 '  if (kind == "lr_les") return std::make_unique<CLrLes>(p);'):
        source = _replace(source, line + "\n", "")
    source = _replace(source, " + mesh_w.n", "")
    source = _replace(source, _span(source, "(!want_box || box == G.box) &&", "  if (!same) {"),
                      "(!want_box || box == G.box);\n")

    # The backward LayerNorm kernel has two row-local barriers. Give a row a
    # whole 32-thread block, including on wave64. Both exits are now uniform
    # over the block, unlike a tail block of four rows in the CUDA launch.
    kernel = _function(source, "__global__ void k_mlp_row_bwd(")
    if (kernel.count("__syncwarp();") != 2 or kernel.count("return") != 2 or
            "if (n >= N) return;" not in kernel or "if (eps < 0) return;" not in kernel):
        raise ValueError("HIP polar: review LayerNorm block convergence")
    body = _replace(kernel, "(int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;", "blockIdx.x;")
    source = _replace(source, kernel, body.replace("__syncwarp();", "__syncthreads();"))
    source = _replace(source, "k_mlp_row_bwd<<<nblocks(N * 32, 128), 128, 0, E.stream>>>",
                      "k_mlp_row_bwd<<<unsigned(N), 32, 0, E.stream>>>")
    return source


def transform(name: str, source: str) -> str:
    """Select generic GPU operations and leave other files unchanged."""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    operation = {"cuda_conv.cu": _conv, "cuda_symcon.cu": _symcon, "cuda_graph.cu": _graph,
                 "cuda_polar.cu": _polar}.get(name)
    if operation is None:
        return source
    result = operation(source)
    # Fail closed if an upstream edit reintroduces a runtime compiler or a
    # driver-dispatched path into a region retained by the generic selection.
    forbidden = r"\b(?:CUfunction|DriverModule|NvrtcPrefetch|compile_nvrtc|compile_and_load|cuLaunchKernel|jit_\w+)\b|__syncwarp"
    found = re.search(forbidden, result)
    if found:
        raise ValueError(f"HIP generic {name} retained unsupported token {found.group()!r}")
    return result
