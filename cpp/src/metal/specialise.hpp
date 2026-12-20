#pragma once
// Model-specialised Metal source for the convolution and the symmetric contraction: every path, CG entry,
// monomial and component index becomes a compile-time constant, so features, gradients and accumulators
// live in registers (the Metal counterpart of the NVRTC kernels of the CUDA backend; the shaders are
// compiled at run time anyway). The generic kernels in kernels.hpp stay as the fallback and the reference.
#include <algorithm>
#include <iomanip>
#include <functional>
#include <set>
#include <stdexcept>
#include <vector>
#include <sstream>
#include <string>

#include "../cpu/conv_host.hpp"
#include "../cpu/symcon_host.hpp"

namespace turbomace::metal_src {

inline std::string flt(double v) {  // float32 literal
  std::ostringstream o;
  o << std::setprecision(9) << float(v);
  std::string s = o.str();
  if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
  return s + "f";
}

inline const char* const kSpecPrelude = R"MSL(
#include <metal_stdlib>
using namespace metal;
typedef float fp;
)MSL"
#include "spline_msl.inc"
R"MSL()MSL";

// Receiver backward, forward and sender backward kernels. Spline weights (table rows located per edge), or with
// wm materialised weights (the attention block's edge_mlp output): the kernels keep their buffer slots, but
// `table` is then Wm [E, n_out] (n_out = its row stride), the location buffers are unused, and the receiver pass
// writes dE/dWm through the `gr` slot when `write_he` is set (no dE/dr term: edge_mlp's backward forms it).
inline std::string gen_conv_src(const ConvOp& host, int NY, bool fuse, bool wm = false) {
  std::ostringstream o;
  if (wm) fuse = false;  // the fused per-edge dE/dh buffer is a spline-path variant
  // the per-edge prologue (weights row) and the weight of column `col`
  const char* row_spline = R"MSL(    const int li = loc_idx[e];
    if (li < 0) continue;  // uniform
    device const fp* row = table + ulong(li) * sp_nk * ulong(n_out);
)MSL";
  const char* row_wm = "    device const fp* row = table + long(e) * n_out;\n";
  auto wval = [&](const std::string& col) {
    return wm ? "row[" + col + "]" : "sp_val(row, t, " + col + ", n_out)";
  };
  const int64_t Cc = host.C;
  const int nco = int(host.ir_out.dim / Cc), nci = int(host.ir_in.dim / Cc);
  int nyp = 16;
  while (nyp < NY) nyp *= 2;
  if (nyp > 32) nyp = 0;  // very large lmax: plain shuffle trees
  o << kSpecPrelude;
  o << "#define NY " << NY << "\n#define NYP " << (nyp ? nyp : NY) << "\n#define NCO " << nco << "\n#define NCI " << nci
    << "\n";

  // ---------------------------------------------------------------- receiver backward
  o << R"MSL(
kernel void conv_recv_jit(constant long& N [[buffer(0)]], constant int& C [[buffer(1)]], constant int& J [[buffer(2)]],
    constant long& n_out [[buffer(3)]], device const fp* table [[buffer(4)]], device const int* row_ptr [[buffer(5)]],
    device const int* snd [[buffer(6)]], device const int* loc_idx [[buffer(7)]], device const fp* loc_t [[buffer(8)]],
    device const fp* loc_ih [[buffer(9)]], device const fp* Y [[buffer(10)]], device const fp* H [[buffer(11)]],
    device const fp* GO [[buffer(12)]], device fp* gY [[buffer(13)]], device fp* gr [[buffer(14)]],
    device fp* gHe [[buffer(15)]], constant int& write_he [[buffer(16)]], constant int& u0 [[buffer(17)]],
    threadgroup fp* part [[threadgroup(0)]], uint bid [[threadgroup_position_in_grid]],
    uint u_ [[thread_position_in_threadgroup]], uint Bu [[threads_per_threadgroup]]) {
  const long n = long(bid) / J;
  const int chunk = int(bid) % J;
  // channels [u0, u0 + Bu): one dispatch covers every channel unless the pipeline's thread limit is below the
  // channel count (MACE-OMOL-0's 1024-channel first layer); then ordered dispatches each add their share
  const int ul = int(u_), u = u0 + ul, lane = ul & 31, wid = ul >> 5, nw = int(Bu) >> 5;
  int par = 0;
)MSL";
  // dE/dout of the receiver is the same for all its edges: load it once
  for (const auto& B : host.ir_out.b)
    for (int m = 0; m < 2 * B.l + 1; ++m)
      o << "  const fp G" << B.off / Cc + m << " = u < C ? GO[N * " << B.off << "L + (n * " << 2 * B.l + 1 << "L + " << m
        << ") * C + u] : 0.0f;\n";
  o << R"MSL(
  for (int e = row_ptr[n] + chunk; e < row_ptr[n + 1]; e += J) {
)MSL";
  o << (wm ? row_wm : row_spline);
  if (!wm) o << "    const fp t = loc_t[e], ih = loc_ih[e];\n";
  o << R"MSL(    const long s = snd[e];
    fp gyl[NYP];
    for (int k = 0; k < NYP; ++k) gyl[k] = 0;
)MSL";
  o << R"MSL(
    fp grp = 0;
    if (u < C) {
      device const fp* Ye = Y + long(e) * NY;
)MSL";
  for (int k = 0; k < NY; ++k) o << "      const fp y" << k << " = Ye[" << k << "];\n";
  for (const auto& I : host.ins) {
    const int in_off = int(host.ir_in.b[size_t(I.in_block)].off), out_off = int(host.ir_out.b[size_t(I.out_block)].off);
    const int d1 = 2 * host.ir_in.b[size_t(I.in_block)].l + 1, d2 = 2 * host.ir_out.b[size_t(I.out_block)].l + 1;
    const int ibase = int(host.ir_in.b[size_t(I.in_block)].off / Cc);
    std::set<int> m1s, Ms;
    for (size_t q = 0; q < I.cg.size(); ++q) {
      m1s.insert(I.m1[q]);
      Ms.insert(I.M[q]);
    }
    o << "      {\n        const long col = " << I.w_off << "L + u;\n";
    if (wm)
      o << "        const fp w = row[col];\n";
    else
      o << "        const fp w = sp_val(row, t, col, n_out), dw = sp_der(row, t, ih, col, n_out);\n";
    o << "        device const fp* hb = H + N * " << in_off << "L + s * " << d1 << "L * C + u;\n";
    for (int m : m1s) o << "        const fp h" << m << " = hb[" << m << "L * C];\n";
    for (int m : Ms) o << "        const fp g" << m << " = G" << out_off / Cc + m << ";\n";
    o << "        fp gw = 0;\n";
    for (size_t q = 0; q < I.cg.size(); ++q) {
      const int m2 = I.sh_off + I.m2[q];
      o << "        { const fp hg = h" << I.m1[q] << " * g" << I.M[q] << "; gw += " << flt(I.cg[q]) << " * y" << m2
        << " * hg; gyl[" << m2 << "] += " << flt(I.cg[q]) << " * hg * w;";
    o << " }\n";
    }
    if (wm)
      o << "        if (write_he) gr[long(e) * n_out + col] += gw;  // dE/dWm: a thread-exclusive column\n      }\n";
    else
      o << "        grp += gw * dw;\n      }\n";
  }
  o << "    }\n    threadgroup fp* pp = part + par * ((NY + 1) * nw);\n";
  if (nyp) {
    // butterfly transpose-reduce: after log2(NYP) exchange stages lane l holds the lane-sum of component l
    for (int ob = nyp / 2; ob >= 1; ob >>= 1) {
      o << "    {\n      const bool up = (lane & " << ob << ") != 0;\n";
      for (int i = 0; i < ob; ++i)
        o << "      { const fp snd_ = up ? gyl[" << i << "] : gyl[" << i + ob << "]; const fp keep = up ? gyl[" << i + ob
          << "] : gyl[" << i << "]; gyl[" << i << "] = keep + simd_shuffle_xor(snd_, ushort(" << ob << ")); }\n";
      o << "    }\n";
    }
    if (nyp == 16) o << "    gyl[0] += simd_shuffle_xor(gyl[0], ushort(16));\n";
    o << "    if (lane < NY) pp[lane * nw + wid] = gyl[0];\n";
  } else {
    o << "    for (int k = 0; k < NY; ++k) {\n      fp v = gyl[k];\n"
         "      for (ushort o = 16; o > 0; o >>= 1) v += simd_shuffle_down(v, o);\n"
         "      if (lane == 0) pp[k * nw + wid] = v;\n    }\n";
  }
  if (!wm) o << R"MSL(    {
      fp v = grp;
      for (ushort o = 16; o > 0; o >>= 1) v += simd_shuffle_down(v, o);
      if (lane == 0) pp[NY * nw + wid] = v;
    }
)MSL";
  if (fuse) {
    // dE/dh of this edge (the sender's features) for the sender pass to sum, in a second pass over the paths once
    // the dE/dY partials are stored: computed in the first pass, with the 16 dE/dY accumulators still live, it made
    // this kernel four times slower on an M1 Pro (no change on an M4 Pro). The weights are read again (cached).
    o << "    if (u < C && write_he) {\n      device const fp* Ye = Y + long(e) * NY;\n";
    for (int k = 0; k < NY; ++k) o << "      const fp y" << k << " = Ye[" << k << "];\n";
    o << "      fp ghl[NCI];\n      for (int k = 0; k < NCI; ++k) ghl[k] = 0;\n";
    for (const auto& I : host.ins) {
      const int out_off = int(host.ir_out.b[size_t(I.out_block)].off);
      const int ibase = int(host.ir_in.b[size_t(I.in_block)].off / Cc);
      o << "      {\n        const fp w = sp_val(row, t, " << I.w_off << "L + u, n_out);\n";
      for (size_t q = 0; q < I.cg.size(); ++q)
        o << "        ghl[" << ibase + I.m1[q] << "] += w * (" << flt(I.cg[q]) << " * y" << I.sh_off + I.m2[q] << " * G"
          << out_off / Cc + I.M[q] << ");\n";
      o << "      }\n";
    }
    o << "      for (int k = 0; k < NCI; ++k) gHe[long(e) * NCI * C + long(k) * C + u] = ghl[k];\n    }\n";
  }
  o << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  o << "    for (int k = ul; k " << (wm ? "<" : "<=") << " NY; k += int(Bu)) {\n";
  o << R"MSL(      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += pp[k * nw + w_];
      if (k < NY) gY[long(e) * NY + k] += v; else gr[e] += v;
    }
    par ^= 1;
  }
}
)MSL";

  // ---------------------------------------------------------------- forward: a simdgroup owns (node, slab)
  o << R"MSL(
kernel void conv_fwd_jit(constant long& N [[buffer(0)]], constant int& C [[buffer(1)]], constant long& n_out [[buffer(2)]],
    device const fp* table [[buffer(3)]], device const int* row_ptr [[buffer(4)]], device const int* snd [[buffer(5)]],
    device const int* loc_idx [[buffer(6)]], device const fp* loc_t [[buffer(7)]], device const fp* Y [[buffer(8)]],
    device const fp* H [[buffer(9)]], device fp* O [[buffer(10)]], uint gid [[thread_position_in_grid]]) {
  const long wid = long(gid) >> 5;
  const int lane = int(gid & 31);
  const int slabs = (C + 31) >> 5;
  const long n = wid / slabs;
  if (n >= N) return;
  const int u = int(wid % slabs) * 32 + lane;
  if (u >= C) return;
  fp acc[NCO];
  for (int k = 0; k < NCO; ++k) acc[k] = 0;
  for (int e = row_ptr[n]; e < row_ptr[n + 1]; ++e) {
)MSL";
  o << (wm ? row_wm : row_spline);
  if (!wm) o << "    const fp t = loc_t[e];\n";
  o << R"MSL(    const long s = snd[e];
    device const fp* Ye = Y + long(e) * NY;
)MSL";
  for (int k = 0; k < NY; ++k) o << "    const fp y" << k << " = Ye[" << k << "];\n";
  for (const auto& I : host.ins) {
    const int in_off = int(host.ir_in.b[size_t(I.in_block)].off), d1 = 2 * host.ir_in.b[size_t(I.in_block)].l + 1;
    const int cbase = int(host.ir_out.b[size_t(I.out_block)].off / Cc);
    std::set<int> m1s;
    for (size_t q = 0; q < I.cg.size(); ++q) m1s.insert(I.m1[q]);
    o << "    {\n      const fp w = " << wval(std::to_string(I.w_off) + "L + u") << ";\n";
    o << "      device const fp* hb = H + N * " << in_off << "L + s * " << d1 << "L * C + u;\n";
    for (int m : m1s) o << "      const fp h" << m << " = hb[" << m << "L * C];\n";
    for (size_t q = 0; q < I.cg.size(); ++q)
      o << "      acc[" << cbase + I.M[q] << "] += w * (" << flt(I.cg[q]) << " * y" << I.sh_off + I.m2[q] << " * h"
        << I.m1[q] << ");\n";
    o << "    }\n";
  }
  o << "  }\n";
  for (const auto& B : host.ir_out.b) {
    const int d = 2 * B.l + 1;
    for (int m = 0; m < d; ++m)
      o << "  O[N * " << B.off << "L + (n * " << d << "L + " << m << ") * C + u] = acc[" << B.off / Cc + m << "];\n";
  }
  o << "}\n";

  // ---------------------------------------------------------------- sender backward
  o << R"MSL(
kernel void conv_send_jit(constant long& N [[buffer(0)]], constant int& C [[buffer(1)]], constant long& n_out [[buffer(2)]],
    device const fp* table [[buffer(3)]], device const int* send_ptr [[buffer(4)]], device const int* send_edges [[buffer(5)]],
    device const int* rcv [[buffer(6)]], device const int* loc_idx [[buffer(7)]], device const fp* loc_t [[buffer(8)]],
    device const fp* Y [[buffer(9)]], device const fp* GO [[buffer(10)]], device fp* GH [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
  const long wid = long(gid) >> 5;
  const int lane = int(gid & 31);
  const int slabs = (C + 31) >> 5;
  const long s = wid / slabs;
  if (s >= N) return;
  const int u = int(wid % slabs) * 32 + lane;
  if (u >= C) return;
  fp acc[NCI];
  for (int k = 0; k < NCI; ++k) acc[k] = 0;
  for (int q0 = send_ptr[s]; q0 < send_ptr[s + 1]; ++q0) {
    const int e = send_edges[q0];
    const long n = rcv[e];
)MSL";
  o << (wm ? row_wm : row_spline);
  if (!wm) o << "    const fp t = loc_t[e];\n";
  o << R"MSL(    device const fp* Ye = Y + long(e) * NY;
)MSL";
  for (int k = 0; k < NY; ++k) o << "    const fp y" << k << " = Ye[" << k << "];\n";
  for (const auto& I : host.ins) {
    const int out_off = int(host.ir_out.b[size_t(I.out_block)].off), d2 = 2 * host.ir_out.b[size_t(I.out_block)].l + 1;
    const int ibase = int(host.ir_in.b[size_t(I.in_block)].off / Cc);
    std::set<int> Ms;
    for (size_t q = 0; q < I.cg.size(); ++q) Ms.insert(I.M[q]);
    o << "    {\n      const fp w = " << wval(std::to_string(I.w_off) + "L + u") << ";\n";
    o << "      device const fp* gb = GO + N * " << out_off << "L + n * " << d2 << "L * C + u;\n";
    for (int m : Ms) o << "      const fp g" << m << " = gb[" << m << "L * C];\n";
    for (size_t q = 0; q < I.cg.size(); ++q)
      o << "      acc[" << ibase + I.m1[q] << "] += w * (" << flt(I.cg[q]) << " * y" << I.sh_off + I.m2[q] << " * g"
        << I.M[q] << ");\n";
    o << "    }\n";
  }
  o << "  }\n";
  for (const auto& B : host.ir_in.b) {
    const int d = 2 * B.l + 1;
    for (int m = 0; m < d; ++m)
      o << "  GH[N * " << B.off << "L + (s * " << d << "L + " << m << ") * C + u] += acc[" << B.off / Cc + m << "];\n";
  }
  o << "}\n";
  return o.str();
}

// Symmetric contraction forward / backward with the monomials, entries and component indices baked in.
//
// The coefficient table is the same for every atom of an element, so re-reading it for every atom would make the
// kernel bound by cache bandwidth. A threadgroup handles a tile of up to 4 atoms of one element (one
// simdgroup per atom) for one 32-channel slab, and the coefficients of 64 entries at a time are staged in
// threadgroup memory (double buffered, one barrier per chunk) and shared by the 4 atoms. Large blocks are
// register-limited to 384 threads per threadgroup on an M1 Max: 128-thread groups fill that in threes, where
// 256-thread groups leave a third idle (hence 4 atoms, not 8).
inline constexpr int kSymTile = 4;    // atoms per threadgroup
inline constexpr int kSymChunk = 64;  // staged coefficient entries per chunk

// The monomials of a block form a forest (parent = the monomial with one factor fewer). Both kernels walk it
// depth-first: a stored monomial's value (a product of at most a few components) and its gradient accumulator
// are live only while its subtree is processed, so a thread keeps a handful of registers instead of one per
// stored monomial (the previous layout, with ~150 live values per thread, spilled). The walk fixes the order
// in which the coefficient entries are consumed; the host permutes the coefficient table into that order.
struct SymWalker {
  const Block& B;
  int n_store;
  std::vector<std::vector<int>> entries_of, stored_children, leaf_children;
  std::vector<int> roots_stored, roots_leaf;
  explicit SymWalker(const Block& b) : B(b) {
    n_store = 0;
    for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
    const size_t nm = B.parent.size();
    entries_of.resize(nm);
    stored_children.resize(nm);
    leaf_children.resize(nm);
    for (size_t q = 0; q < B.pM.size(); ++q) entries_of[size_t(B.pmono[q])].push_back(int(q));
    for (size_t m = 0; m < nm; ++m) {
      const int pr = B.parent[m];
      if (pr < 0) (int(m) < n_store ? roots_stored : roots_leaf).push_back(int(m));
      else (int(m) < n_store ? stored_children : leaf_children)[size_t(pr)].push_back(int(m));
    }
  }
};

// entry order of the depth-first walk used by gen_symcon_src (entry rank -> original entry index)
inline std::vector<int> sym_entry_order(const Block& B) {
  SymWalker W(B);
  std::vector<int> order;
  auto node = [&](auto&& self, int p) -> void {
    for (int q : W.entries_of[size_t(p)]) order.push_back(q);
    for (int c : W.stored_children[size_t(p)]) self(self, c);
    for (int l : W.leaf_children[size_t(p)])
      for (int q : W.entries_of[size_t(l)]) order.push_back(q);
  };
  for (int r : W.roots_stored) node(node, r);
  for (int l : W.roots_leaf)
    for (int q : W.entries_of[size_t(l)]) order.push_back(q);
  return order;
}

inline std::string gen_symcon_src(const SymconOp& host) {
  std::ostringstream o;
  o << kSpecPrelude;
  const int nb = int(host.blocks.size());
  std::string params;
  for (int b = 0; b < nb; ++b)
    params += ", device const fp* cf" + std::to_string(b) + " [[buffer(" + std::to_string(8 + b) + ")]]";
  auto head = [&](const char* name, bool bwd) {
    std::ostringstream h;
    h << "kernel void " << name << "(constant long& N [[buffer(0)]], constant int& C [[buffer(1)]], "
         "device const int* species [[buffer(2)]], device const int* el_slot [[buffer(3)]], "
         "device const int* tile_start [[buffer(4)]], device const int* tile_n [[buffer(5)]], "
         "device const fp* in [[buffer(6)]], "
      << (bwd ? "device const fp* GO [[buffer(7)]]" : "device fp* O [[buffer(7)]]") << params;
    if (bwd) h << ", device fp* GX [[buffer(" << 8 + nb << ")]]";
    h << ", threadgroup fp* tgm [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]], "
         "uint tid [[thread_position_in_threadgroup]]) {\n"
         "  const int slabs = (C + 31) >> 5;\n  const int tile = int(tg) / slabs, slab = int(tg) % slabs;\n"
         "  const int lane = int(tid & 31), sg = int(tid >> 5);\n"
         "  const bool nvalid = sg < tile_n[tile];\n"
         "  const long n = long(tile_start[tile]) + (nvalid ? sg : 0);\n"
         "  const int u = slab * 32 + lane;\n  const bool valid = nvalid && u < C;\n"
         "  const int uc = min(u, C - 1);  // clamped for loads; stores are masked by `valid`\n"
         "  const int slot = el_slot[" << (host.agnostic ? "0" : "species[tile_start[tile]]") << "];\n";
    for (int i = 0; i < host.n_comp; ++i) {
      const auto& B = host.ir_in.b[size_t(host.comp_block[size_t(i)])];
      h << "  const fp x" << i << " = in[N * " << B.off << "L + (n * " << 2 * B.l + 1 << "L + "
        << host.comp_m[size_t(i)] << ") * C + uc];\n";
    }
    return h.str();
  };
  const int CH = kSymChunk, BUFSZ = kSymChunk * 32, TPG = kSymTile * 32;

  // Emits the code of one block. `entry()` hands out the next coefficient (staged in threadgroup memory) and
  // emits the chunk barrier / next-chunk staging when a new chunk starts.
  auto emit_block = [&](int b, bool bwd) {
    const auto& B = host.blocks[size_t(b)];
    SymWalker W(B);
    const int dd = 2 * B.L + 1, P = int(B.pM.size());
    o << "  {\n    device const fp* cfb = cf" << b << " + long(slot) * " << P << "L * C;\n";
    for (int m = 0; m < dd; ++m) {
      if (bwd)
        o << "    const fp go" << m << " = GO[N * " << host.ir_out.b[size_t(b)].off << "L + (n * " << dd << "L + " << m
          << ") * C + uc];\n";
      else o << "    fp a" << m << " = 0;\n";
    }
    int rank = 0;
    auto stage = [&](int chunk) {  // cooperative load of the coefficients of ranks [chunk*CH, +CH) into a buffer
      const int buf = chunk & 1;
      for (int k = 0; k < BUFSZ / TPG; ++k)
        o << "    { const int idx = int(tid) + " << k * TPG << ", qq = " << chunk * CH << " + (idx >> 5), uu = slab * 32 + (idx & 31);\n"
          << "      tgm[" << buf * BUFSZ << " + idx] = (qq < " << P << " && uu < C) ? cfb[long(qq) * C + uu] : 0.0f; }\n";
    };
    const int nch = (P + CH - 1) / CH;
    if (P > 0) {
      stage(0);
      o << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }
    auto entry = [&]() {
      const int r = rank++, c = r / CH;
      if (r % CH == 0) {
        if (c > 0) o << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        if (c + 1 < nch) stage(c + 1);
      }
      return "tgm[" + std::to_string((c & 1) * BUFSZ + (r % CH) * 32) + " + lane]";
    };
    auto X = [](int comp) { return "x" + std::to_string(comp); };
    if (!bwd) {
      auto node = [&](auto&& self, int p, const std::string& pv) -> void {
        const std::string v = "v" + std::to_string(p);
        o << "    { const fp " << v << " = " << (pv.empty() ? "" : pv + " * ") << X(B.last[size_t(p)]) << ";\n";
        for (int q : W.entries_of[size_t(p)]) {
          const std::string c = entry();
          o << "      a" << B.pM[size_t(q)] << " += " << c << " * " << v << ";\n";
        }
        for (int c : W.stored_children[size_t(p)]) self(self, c, v);
        for (int l : W.leaf_children[size_t(p)]) {
          if (W.entries_of[size_t(l)].empty()) continue;
          o << "      { const fp w = " << v << " * " << X(B.last[size_t(l)]) << ";\n";
          for (int q : W.entries_of[size_t(l)]) {
            const std::string c = entry();
            o << "        a" << B.pM[size_t(q)] << " += " << c << " * w;\n";
          }
          o << "      }\n";
        }
        o << "    }\n";
      };
      for (int r : W.roots_stored) node(node, r, "");
      for (int l : W.roots_leaf)
        for (int q : W.entries_of[size_t(l)]) {
          const std::string c = entry();
          o << "    a" << B.pM[size_t(q)] << " += " << c << " * " << X(B.last[size_t(l)]) << ";\n";
        }
      o << "    if (valid) {\n";
      for (int m = 0; m < dd; ++m)
        o << "      O[N * " << host.ir_out.b[size_t(b)].off << "L + (n * " << dd << "L + " << m << ") * C + u] = a" << m << ";\n";
      o << "    }\n";
    } else {
      auto node = [&](auto&& self, int p, const std::string& pv, const std::string& pgv) -> void {
        const std::string v = "v" + std::to_string(p), gv = "gv" + std::to_string(p);
        o << "    { const fp " << v << " = " << (pv.empty() ? "" : pv + " * ") << X(B.last[size_t(p)]) << "; fp " << gv
          << " = 0;\n";
        for (int q : W.entries_of[size_t(p)]) {
          const std::string c = entry();
          o << "      " << gv << " += " << c << " * go" << B.pM[size_t(q)] << ";\n";
        }
        for (int c : W.stored_children[size_t(p)]) self(self, c, v, gv);
        for (int l : W.leaf_children[size_t(p)]) {
          if (W.entries_of[size_t(l)].empty()) continue;
          o << "      { fp gl = 0;\n";
          for (int q : W.entries_of[size_t(l)]) {
            const std::string c = entry();
            o << "        gl += " << c << " * go" << B.pM[size_t(q)] << ";\n";
          }
          o << "        gx" << B.last[size_t(l)] << " += gl * " << v << "; " << gv << " += gl * " << X(B.last[size_t(l)])
            << ";\n      }\n";
        }
        if (pv.empty()) o << "      gx" << B.last[size_t(p)] << " += " << gv << ";\n";
        else o << "      gx" << B.last[size_t(p)] << " += " << gv << " * " << pv << "; " << pgv << " += " << gv << " * "
               << X(B.last[size_t(p)]) << ";\n";
        o << "    }\n";
      };
      for (int r : W.roots_stored) node(node, r, "", "");
      for (int l : W.roots_leaf)
        for (int q : W.entries_of[size_t(l)]) {
          const std::string c = entry();
          o << "    gx" << B.last[size_t(l)] << " += " << c << " * go" << B.pM[size_t(q)] << ";\n";
        }
    }
    if (rank != P) throw std::runtime_error("symcon: entry walk does not cover every coefficient entry");
    if (P > 0) o << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";  // buffers are reused by the next block
    o << "  }\n";
  };

  // One kernel per output block (same arguments; dispatched in turn, so the backward ones accumulate into GX).
  // Combining the blocks in one kernel makes a large block's register use apply to all of them, which is slower.
  for (int b = 0; b < nb; ++b) {
    o << head(("symcon_fwd_jit_b" + std::to_string(b)).c_str(), false);
    emit_block(b, false);
    o << "}\n";
    o << head(("symcon_bwd_jit_b" + std::to_string(b)).c_str(), true);
    std::set<int> used;
    for (int c : host.blocks[size_t(b)].last) used.insert(c);
    for (int i : used) o << "  fp gx" << i << " = 0;\n";
    emit_block(b, true);
    o << "  if (valid) {\n";
    for (int i : used) {
      const auto& B = host.ir_in.b[size_t(host.comp_block[size_t(i)])];
      o << "    GX[N * " << B.off << "L + (n * " << 2 * B.l + 1 << "L + " << host.comp_m[size_t(i)] << ") * C + u] += gx"
        << i << ";\n";
    }
    o << "  }\n}\n";
  }
  return o.str();
}

}  // namespace turbomace::metal_src
