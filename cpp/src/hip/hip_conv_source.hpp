#pragma once
// Pure host-side emitter. The generic device kernel uses this same packed
// schedule. The generated forward kernel gives a channel to each thread and
// shares the harmonic contractions across the entire block.
#include "../conv_schedule.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace turbomace::hip_detail::rtc::conv {

inline int partition_size(const char* raw, int maximum, int fallback) {
  if (!raw || !*raw) return fallback;
  const char* end = raw + std::char_traits<char>::length(raw);
  int result = 0;
  auto parsed = std::from_chars(raw, end, result);
  if (parsed.ec != std::errc() || parsed.ptr != end || result < 1 || result > maximum)
    throw std::invalid_argument("invalid HIPRTC convolution partition size");
  return result;
}

struct Layout {
  int segments;
  size_t spline_bytes, weights_bytes, rows_bytes;
  bool locations = false;
};

// Optional leading arguments keep both direct kernel signatures intact.
// A prepared program can still run directly when a call exceeds the budget.
inline const char* location_args(Layout layout) {
  return layout.locations ? "const int* loc_q, const fp* loc_t, " : "";
}

inline std::string location_lookup(Layout layout, const char* distance) {
  std::ostringstream o;
  if (layout.locations) {
    o << R"RTC(    if (loc_q) {
      const int q=loc_q[e];
      if (q<0) continue;
      row=sp.table+4LL*q*sp.n_out;
      t=loc_t[2*e];
      ih=loc_t[2*e+1];
    } else )RTC";
  } else {
    o << "    ";
  }
  o << "if (!ws.Wm && !sp.locate(species[s],species_r[n]," << distance << ",row,t,ih)) continue;\n";
  return o.str();
}

template <class Real>
void prelude(std::ostringstream& o, const char* math, Layout layout) {
  o.imbue(std::locale::classic());
  o << math << "\nusing fp = " << (sizeof(Real) == 4 ? "float" : "double") << ";\n"
    << "using Spline = DeviceSpline<fp," << layout.segments << ">;\n"
    << "using Weights = DeviceWeights<fp>;\n"
    << "static_assert(sizeof(Spline) == " << layout.spline_bytes << ");\n"
    << "static_assert(sizeof(Weights) == " << layout.weights_bytes << ");\n"
    << "static_assert(sizeof(RowRange) == " << layout.rows_bytes << ");\n";
}

template <class Real>
void constant(std::ostringstream& o, Real v) {
  if (!std::isfinite(v)) throw std::invalid_argument("non-finite convolution coefficient");
  o << std::hexfloat << v << (sizeof(Real) == 4 ? "f" : "") << std::defaultfloat;
}

inline std::string index(const char* count, int64_t offset, const char* node, int dim, int m) {
  return std::string(count) + "*" + std::to_string(offset) + "LL+(" + node + "*" +
         std::to_string(dim) + "LL+" + std::to_string(m) + ")*C+u";
}

template <class Host>
int block_threads(const Host& host) { return host.C <= 64 ? 64 : 128; }

template <class Host>
void validate(const Host& host) {
  if (host.C < 1 || host.C > 1024 || host.ins.empty() || host.ins.size() > 256 ||
      host.n_pairs_total < 1 || host.n_pairs_total > 8192 ||
      host.ir_in.dim / host.C > 256 || host.ir_out.dim / host.C > 256)
    throw std::invalid_argument("convolution exceeds HIPRTC schedule limits");
  for (const auto& path : host.ins)
    if (path.w_off < 0 || path.w_off > std::numeric_limits<int64_t>::max() - host.C)
      throw std::invalid_argument("invalid convolution weight offset");
}

// Slice at complete output components. All paths feeding a component stay
// together and in their original order. Each part owns disjoint outputs.
template <class Real, class Host>
std::string forward(const Host& host, const detail::PackedConvSchedule<Real>& p,
                    const char* math, Layout layout, int first, int last) {
  if (first < 0 || first >= last || last > p.nco || last - first > 64)
    throw std::invalid_argument("invalid HIPRTC forward output range");
  std::vector<int> tptr{0}, harmonic;
  std::vector<Real> coefficient;
  std::vector<bool> input(p.nci), weight(host.ins.size());
  for (int g = p.comp_ptr[first]; g < p.comp_ptr[last]; ++g) {
    weight[p.grp_k[g]] = true;
    for (int q = p.grp_t0[g]; q < p.grp_t1[g]; ++q) {
      input[p.tm1[q]] = true;
      for (int k = p.tptr[q]; k < p.tptr[q+1]; ++k) {
        harmonic.push_back(p.pm2[k]);
        coefficient.push_back(p.pcg[k]);
      }
      tptr.push_back(int(coefficient.size()));
    }
  }
  const int nt = int(tptr.size()) - 1;
  if (nt > 1024 || coefficient.size() > 2048)
    throw std::invalid_argument("HIPRTC convolution part exceeds constant table limits");
  std::ostringstream o;
  prelude<Real>(o, math, layout);
  o << "__device__ __constant__ int offsets[] = {";
  for (int x : tptr) o << x << ",";
  o << "};\n__device__ __constant__ int harmonic[] = {";
  for (int x : harmonic) o << x << ",";
  o << "0};\n__device__ __constant__ fp cg[] = {";
  for (Real a : coefficient) { constant(o, a); o << ","; }
  o << "0};\n";
  const int B = block_threads(host);
  o << "extern \"C\" __global__ __launch_bounds__(" << B << ") void tm_conv_fwd(\n"
    << "    " << location_args(layout) << "long long N, long long NH, Spline sp, Weights ws, RowRange rows,\n"
    << "    const int* snd, const int* species, const int* species_r, const double* r,\n"
    << "    const fp* Y, int nY, const fp* H, fp* O) {\n"
    << "  constexpr int C=" << host.C << ", B=" << B << ", slabs=(C+B-1)/B;\n"
    << "  const long long n=blockIdx.x/slabs;\n"
    << "  const int u=threadIdx.x+(blockIdx.x%slabs)*B;\n"
    << "  __shared__ fp T[" << std::max(nt, 1) << "];\n";
  for (int i = first; i < last; ++i) o << "  fp a" << i << "=0;\n";
  o << "  for (long long e=rows.begin[n];e<rows.end[n];++e) {\n"
    << "    const long long s=snd[e];\n"
    << "    const fp* row=nullptr; fp t=0,ih=0;\n"
    << location_lookup(layout, "r[e]")
    << "    for (int j=threadIdx.x;j<" << nt << ";j+=B) {\n"
    << "      fp sum=0;\n"
    << "      for (int k=offsets[j];k<offsets[j+1];++k) sum+=cg[k]*Y[e*nY+harmonic[k]];\n"
    << "      T[j]=sum;\n"
    << "    }\n"
    << "    __syncthreads();\n"
    << "    if (u<C) {\n";
  for (int i = 0; i < p.nci; ++i)
    if (input[i])
      o << "      const fp x" << i << "=H[" << index("NH",p.ic_off[i],"s",p.ic_d[i],p.ic_m[i]) << "];\n";
  for (size_t k = 0; k < host.ins.size(); ++k) {
    if (!weight[k]) continue;
    const auto col = std::to_string(host.ins[k].w_off) + "LL+u";
    o << "      const fp w" << k << "=ws.Wm?ws.Wm[e*ws.wstride+" << col << "]:sp.val(row,t," << col << ");\n";
  }
  int ti = 0;
  for (int i = first; i < last; ++i) {
    o << "      { fp a=0;\n";
    for (int g = p.comp_ptr[i]; g < p.comp_ptr[i+1]; ++g) {
      o << "        { fp v=0;\n";
      for (int q = p.grp_t0[g]; q < p.grp_t1[g]; ++q)
        o << "          v+=T[" << ti++ << "]*x" << p.tm1[q] << ";\n";
      o << "          a+=w" << p.grp_k[g] << "*v; }\n";
    }
    o << "        a" << i << "+=a; }\n";
  }
  // Even unused lanes participate. The next edge cannot overwrite a T row
  // while another wave in the block still consumes this one.
  o << "    }\n    __syncthreads();\n  }\n  if (u<C) {\n";
  for (int i = first; i < last; ++i)
    o << "    O[" << index("N",p.oc_off[i],"n",p.oc_d[i],p.oc_m[i]) << "]=a" << i << ";\n";
  o << "  }\n}\n";
  return o.str();
}

}  // namespace turbomace::hip_detail::rtc::conv
