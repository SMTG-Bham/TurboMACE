#pragma once
#include "hip_conv_source.hpp"

namespace turbomace::hip_detail::rtc::conv {

// Complete paths own each weight derivative. A later part can only add
// to the same edge's harmonic and distance gradients, in stream order.
template <class Host>
std::vector<std::pair<int, int>> receiver_parts(const Host& host, size_t budget) {
  if (!budget || budget > 2048) throw std::invalid_argument("invalid HIPRTC convolution part budget");
  // Each channel owns its entire weight derivative. Intersecting column
  // ranges could assign the same element to different lanes or parts.
  std::vector<int64_t> columns;
  for (const auto& path : host.ins) columns.push_back(path.w_off);
  std::sort(columns.begin(), columns.end());
  for (size_t i = 1; i < columns.size(); ++i)
    if (columns[i] - columns[i-1] < host.C)
      throw std::invalid_argument("overlapping HIPRTC convolution weight columns");
  std::vector<std::pair<int, int>> result;
  int start = 0;
  size_t cost = 0;
  for (int k = 0; k < int(host.ins.size()); ++k) {
    const size_t next = host.ins[k].cg.size() + 1;
    if (next > budget) throw std::invalid_argument("convolution path exceeds HIPRTC part budget");
    if (cost + next > budget) {
      result.emplace_back(start,k);
      start = k;
      cost = 0;
    }
    cost += next;
  }
  if (cost) result.emplace_back(start,int(host.ins.size()));
  if (result.empty() || result.size() > 32) throw std::invalid_argument("too many HIPRTC receiver parts");
  return result;
}

// Use the sender's pair order. The value of a pair is the contraction of
// the spherical harmonics with all coefficients for that (M, m1).
template <class Real, class Path>
void input_derivative(std::ostringstream& o, const Path& path, int64_t in, int64_t out,
                      int64_t width, int ny, int reverse_channels = 0) {
  for (int m = 0; m < path.d1; ++m) {
    if (path.mm_ptr[m] == path.mm_ptr[m+1]) continue;
    o << "        { fp gh=0;\n";
    for (int i = path.mm_ptr[m]; i < path.mm_ptr[m+1]; ++i) {
      int p = path.mm_pairs[i];
      o << "          { fp contraction=0;\n";
      for (int j = path.pair_k[p]; j < path.pair_k[p+1]; ++j) {
        const int y = path.sh_off + path.tm2[j];
        if (y < 0 || y >= ny) throw std::invalid_argument("invalid HIPRTC pair harmonic");
        o << "            contraction+=(";
        // The receiver row contains s -> n. For n -> s each real
        // spherical harmonic changes sign exactly when its l is odd.
        int l = 0;
        while ((l+1)*(l+1) <= y) ++l;
        constant(o, Real(path.tcg[j]) * (reverse_channels && (l & 1) ? -1 : 1));
        o << ")*y[" << y << "];\n";
      }
      o << "            gh+=contraction*GO[" << index("N",out,reverse_channels ? "s" : "n",path.d2,path.pM[p]) << "]; }\n";
    }
    if (reverse_channels)
      o << "          partial[" << in / reverse_channels + m << "][slab][threadIdx.x]+=w*gh; }\n";
    else
      o << "          edge_grad[e*" << width << "LL+" << in << "LL+" << m << "*C+u]+=w*gh; }\n";
  }
}

template <class Real, class Host>
std::string receiver(const Host& host, int ny, const char* math, Layout layout, int first, int last,
                     bool buffered = false, bool reverse = false) {
  if (first < 0 || first >= last || last > int(host.ins.size()) || ny < 1 || ny > 64)
    throw std::invalid_argument("invalid HIPRTC receiver range");
  if (reverse && (buffered || layout.locations || host.C < 1 || host.C > 128 ||
                  host.ir_in.dim < 1 || host.ir_in.dim % host.C ||
                  host.ir_in.dim / host.C > 64 / ((host.C + 31) / 32)))
    throw std::invalid_argument("unsupported HIPRTC reverse edge schedule");
  std::ostringstream o;
  prelude<Real>(o, math, layout);
  // Two independent logical groups per workgroup. A wave64 also runs the
  // final half-full edge batch. Each active group reaches every shuffle with
  // all 32 lanes, even when C < 32 or the last channel slab is incomplete.
  o << R"RTC(
extern "C" __global__ __launch_bounds__(64) void tm_conv_recv(
    )RTC" << location_args(layout) << R"RTC(long long N, long long NH, Spline sp, Weights ws, RowRange rows,
    const int* snd, const int* species, const int* species_r, const double* r,
    const fp* Y, int groups, const fp* H, const fp* GO, fp* gY, fp* gr)RTC"
    << (buffered ? ", fp* edge_grad" : reverse ? ", fp* GH" : "") << ") {\n";
  o << "  constexpr int C=" << host.C << ", NY=" << ny << ";\n";
  if (reverse) {
    // Each logical group owns all edges of one receiver, including
    // the contributions to its input gradient through reverse edges.
    // The slab loop needs a dynamic index. Keep the accumulator in
    // lane-private columns of LDS (<=32 KiB), without barriers or
    // unrolling all channel slabs into the same register allocation.
    const int components = host.ir_in.dim / host.C;
    o << "  __shared__ fp partial[" << components << "][(C+31)/32][64];\n"
      << "  for (int j=0;j<" << components << ";++j) for (int k=0;k<(C+31)/32;++k) partial[j][k][threadIdx.x]=0;\n";
    o << R"RTC(  const long long n=2LL*blockIdx.x+(threadIdx.x>>5);
  if (n>=N) return;
  const int lane=threadIdx.x&31, index=0;
  const long long stride=1, end=rows.end[n];
)RTC";
  } else {
    o << R"RTC(  const long long n=blockIdx.x/groups;
  const int lane=threadIdx.x&31, index=2*(blockIdx.x%groups)+(threadIdx.x>>5);
  const long long stride=2*groups, end=rows.end[n];
)RTC";
  }
  o << R"RTC(  long long e=rows.begin[n]+index;
  if (e>=end) return;
  int next_s=snd[e];
  const bool read_r=)RTC" << (layout.locations ? "!loc_q && " : "") << R"RTC(!ws.Wm;
  double next_r=read_r?r[e]:0;
  for (;e<end;e+=stride) {
    const long long s=next_s;
    const double distance=next_r;
    if (e+stride<end) {
      next_s=snd[e+stride];
      if (read_r) next_r=r[e+stride];
    }
    const fp* row=nullptr;
    fp t=0,ih=0;
)RTC" << location_lookup(layout, "distance") << R"RTC(    const fp* y=Y+e*NY;
    fp radial=0;
    fp dy[NY]={};
)RTC";
  if (reverse) {
    o << R"RTC(#pragma unroll 1
    for (int slab=0;slab<(C+31)/32;++slab) {
      const int u=32*slab+lane;
      if (u>=C) continue;
)RTC";
  } else {
    o << "#pragma unroll 1\n    for (int u=lane;u<C;u+=32) {\n";
  }
  for (int k = first; k < last; ++k) {
    const auto& path = host.ins[k];
    const auto in = host.ir_in.b[path.in_block].off;
    const auto out = host.ir_out.b[path.out_block].off;
    o << "      {\n        const long long col=" << path.w_off << "LL+u;\n"
      << R"RTC(        const long long wc=e*ws.wstride+col;
        const fp w=ws.Wm?ws.Wm[wc]:sp.val(row,t,col);
        const fp dw=ws.Wm?(ws.dWm?ws.dWm[wc]:fp(0)):sp.der(row,t,ih,col);
        fp gw=0;
)RTC";
    for (size_t q = 0; q < path.cg.size(); ++q) {
      const int m = path.sh_off + path.m2[q];
      if (m < 0 || m >= ny) throw std::invalid_argument("invalid HIPRTC harmonic index");
      o << "        { const fp a=";
      constant(o, Real(path.cg[q]));
      o << ";\n          const fp hg=H[" << index("NH",in,"s",path.d1,path.m1[q])
        << "]*GO[" << index("N",out,"n",path.d2,path.M[q]) << "];\n"
        << "          gw+=a*y[" << m << "]*hg; dy[" << m << "]+=a*hg*w; }\n";
    }
    o << R"RTC(        if (ws.gWm) {
          if (ws.ovw) ws.gWm[wc]=gw;
          else ws.gWm[wc]+=gw;
        }
        if (!ws.Wm || ws.dWm) radial+=gw*dw;
)RTC";
    if (buffered || reverse) input_derivative<Real>(o, path, in, out, host.ir_in.dim, ny, reverse ? host.C : 0);
    o << "      }\n";
  }
  o << "    }\n";
  // Mirror the generic receiver's logical-32 reduction, including the
  // channel iteration above. Only the first lane writes the edge's sums.
  for (int m = 0; m <= ny; ++m) {
    o << "    { fp v=" << (m == ny ? "radial" : "dy[" + std::to_string(m) + "]") << ";\n";
    o << "      #pragma unroll\n      for (int d=16;d>0;d>>=1) v+=__shfl_down(v,d,32);\n";
    o << "      if (lane==0) " << (m == ny ? "gr[e]" : "gY[e*NY+" + std::to_string(m) + "]") << "+=v; }\n";
  }
  o << "  }\n";
  if (reverse) {
    o << "#pragma unroll\n  for (int slab=0;slab<(C+31)/32;++slab) {\n"
      << "    const int u=32*slab+lane;\n    if (u>=C) continue;\n";
    for (const auto& block : host.ir_in.b) {
      const int d = 2*block.l+1;
      if (block.off < 0 || block.off % host.C || block.off / host.C > host.ir_in.dim / host.C - d)
        throw std::invalid_argument("invalid reverse input block");
      for (int m = 0; m < d; ++m)
        o << "    GH[" << index("N",block.off,"n",d,m) << "]+=partial[" << block.off/host.C+m << "][slab][threadIdx.x];\n";
    }
    o << "  }\n";
  }
  o << "}\n";
  return o.str();
}

}  // namespace turbomace::hip_detail::rtc::conv
