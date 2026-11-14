// Stand-alone benchmark for issue #316: the forward pass of one CPU convolution layer (MACE-OMAT-0 medium's
// layer 2 by default), the present per-edge kernel against kernels that tile the edges of one node.
//
//   present     the engine's forward loop (conv_host.hpp at main c6f5b6b, see present_kernel.hpp): per edge, the
//               spline weights are evaluated into a scratch row, then every instruction runs its fwd_block kernels,
//               which load and store the node's accumulator rows once per edge
//   tile<TE>    the edges of a node in tiles of TE: per instruction and channel chunk the accumulator rows of the
//               instruction's output block stay in registers across the tile's edges (loaded and stored once per
//               tile), the pair coefficients T of the tile are formed for all its edges at once (vectorised over
//               the edges), and the weights of the tile's edges come from a scratch block filled first
//   tile<TE>f   the same with the weight evaluation fused into the kernel: the cubic is evaluated from the spline
//               table row in registers where it is used, and no weight ever goes through scratch
//   fused1      tile1f: fusion without tiling (the accumulators are loaded and stored once per edge and instruction)
//   *:order     the tiled kernel with the summation order of the present kernel: bit-identical outputs
//   send:*      a side experiment for the backward design: the fused sender part (dE/dH of a node from its edges,
//               reading dE/dout of the edge's sender), the engine's send_instr against the mirrored tile kernel
//
// Data: the instruction list of layer_instr.txt (dump_layer.py), random features, harmonics and spline
// coefficients, and either the real edge list of a timing case (--graph, from dump_layer.py: senders and spline
// rows in the order and pattern of a real call) or a synthetic one. One "pass" is the conv forward of every node
// with the engine's OpenMP schedule; the threads come from OMP_NUM_THREADS.
//
// Build (the flags of the engine's default `v4` extension, read from build/cpu/build.ninja; add -DTM_CPU_F32 for
// the fp32 engine):
//   g++ -O3 -DNDEBUG -std=gnu++20 -fPIC -fvisibility=hidden -fno-stack-protector -Os -O3 -Wall
//       -Wno-unknown-pragmas -march=x86-64-v4 -mprefer-vector-width=256 -ffunction-sections -fdata-sections
//       -fopenmp conv_tiles_bench.cpp -o conv_tiles_bench_fp64
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <x86intrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "present_kernel.hpp"

using namespace tmx;

#define TM_UNROLL _Pragma("GCC unroll 64")

// ------------------------------------------------------------------------------------------------- data
struct Data {
  int64_t N = 0, E = 0, n_rows = 0, n_out = 0, nY = 0;
  std::vector<int64_t> row_ptr;
  std::vector<int32_t> sender, row;  // per edge: sender node, spline table row
  std::vector<double> t;             // per edge: fraction inside the spline interval
  real* table = nullptr;             // [n_rows][4][n_out]
  real* H = nullptr;                 // node features, block-major as in the engine: block b at N * off_b
  real* Y = nullptr;                 // [E][nY]
  real* GO = nullptr;                // dE/dout of every node (sender experiment), block-major
};

static inline uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// uniform in [-1, 1)
static inline double urand(uint64_t i, uint64_t salt) {
  return double(mix64(i * 0x100000001B3ull + salt) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

static real* alloc_real(size_t n) {
  const size_t bytes = ((n * sizeof(real) + 4095) / 4096) * 4096;
  void* p = std::aligned_alloc(4096, bytes);
  if (!p) throw std::runtime_error("out of memory");
  return static_cast<real*>(p);
}

static void read_graph(const std::string& path, Data& d) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  int64_t h[5];
  auto rd = [&](void* p, size_t bytes) {
    if (std::fread(p, 1, bytes, f) != bytes) throw std::runtime_error("short read of " + path);
  };
  rd(h, sizeof h);
  if (h[0] != 0x316E0001) throw std::runtime_error(path + " is not a graph file of dump_layer.py");
  d.N = h[1], d.E = h[2], d.n_rows = h[3], d.n_out = h[4];
  d.row_ptr.resize(size_t(d.N + 1));
  d.sender.resize(size_t(d.E));
  d.row.resize(size_t(d.E));
  d.t.resize(size_t(d.E));
  rd(d.row_ptr.data(), size_t(d.N + 1) * 8);
  rd(d.sender.data(), size_t(d.E) * 4);
  rd(d.row.data(), size_t(d.E) * 4);
  rd(d.t.data(), size_t(d.E) * 8);
  std::fclose(f);
}

// N nodes with `deg` edges each, random senders, spline rows drawn from `hot` rows spread over the table
static void synthetic_graph(Data& d, int64_t N, int64_t deg, int64_t n_rows, int64_t hot, int64_t n_out) {
  d.N = N, d.E = N * deg, d.n_rows = n_rows, d.n_out = n_out;
  d.row_ptr.resize(size_t(N + 1));
  for (int64_t n = 0; n <= N; ++n) d.row_ptr[size_t(n)] = n * deg;
  d.sender.resize(size_t(d.E));
  d.row.resize(size_t(d.E));
  d.t.resize(size_t(d.E));
  hot = std::max<int64_t>(1, std::min(hot, n_rows));
  for (int64_t e = 0; e < d.E; ++e) {
    d.sender[size_t(e)] = int32_t(mix64(uint64_t(e) * 3 + 1) % uint64_t(N));
    const uint64_t k = mix64(uint64_t(e) * 3 + 2) % uint64_t(hot);
    d.row[size_t(e)] = int32_t(mix64(k + 77) % uint64_t(n_rows));
    d.t[size_t(e)] = 0.5 * (urand(uint64_t(e), 5) + 1.0);
  }
}

static void fill_data(Data& d, const ConvOp& op) {
  d.nY = 0;
  for (const auto& I : op.ins)
    for (int32_t m : I.tm2) d.nY = std::max<int64_t>(d.nY, I.sh_off + m + 1);
  const int64_t row_sz = 4 * d.n_out, idim = op.ir_in.dim, odim = op.ir_out.dim;
  d.table = alloc_real(size_t(d.n_rows * row_sz));
  d.H = alloc_real(size_t(d.N * idim));
  d.Y = alloc_real(size_t(d.E * d.nY));
  d.GO = alloc_real(size_t(d.N * odim));
  static const double scale[4] = {1.0, 0.5, 0.25, 0.125};  // A, B, C, D of a row
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < d.n_rows; ++r)
    for (int64_t k = 0; k < row_sz; ++k)
      d.table[r * row_sz + k] = real(scale[k / d.n_out] * urand(uint64_t(r * row_sz + k), 11));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < d.N * idim; ++i) d.H[i] = real(urand(uint64_t(i), 12));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < d.E * d.nY; ++i) d.Y[i] = real(urand(uint64_t(i), 13));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < d.N * odim; ++i) d.GO[i] = real(urand(uint64_t(i), 14));
}

// the engine's conv_chunk (conv_host.hpp): nodes per dynamic-schedule grab
static int conv_chunk(int64_t n_nodes, int threads) {
  const int64_t c = n_nodes / (16 * int64_t(threads));
  return int(c < 1 ? 1 : c > 4 ? 4 : c);
}

// ------------------------------------------------------------------------------------------------- present
// ConvOp::forward_impl of conv_host.hpp (the instruction-level path, fwd_ins), with the engine's values replaced
// by the benchmark's arrays. mode 0: the whole pass. The two partial modes split its time under the same memory
// conditions: 1 evaluates only the weights of every edge, 2 only the products (the node's first edge's weights are
// reused for its other edges).
enum { kPassFull = 0, kPassWeights = 1, kPassProducts = 2 };
static void forward_present(const ConvOp& op, const Data& d, real* O, int chunk, int mode) {
  const int64_t N = d.N;
  const int64_t Cn = op.C;
  const real* H = d.H;
  const int64_t nY = d.nY;
  const int64_t odim = op.ir_out.dim;
  const int64_t wcol0 = op.wcol0, wncol = op.wncol, n_out = d.n_out;
  const auto& ins = op.ins;
  const auto& ir_in = op.ir_in;
  const auto& ir_out = op.ir_out;
  const auto& t_off = op.t_off;
  const ConvOp::FwdBlock* const fbk = op.fblk.data();
  const int32_t* const fbp = op.fb_ptr.data();
  const int32_t* const fbh = op.fb_hub.data();
  const int32_t* const fbq = op.fb_part.data();
  const int32_t* const fbi = op.fb_pid.data();
#pragma omp parallel for schedule(dynamic, chunk)
  for (int64_t n = 0; n < N; ++n) {
    thread_local ScratchBuf acc, w, Tb;
    acc.resize(size_t(odim));
    acc.zero(size_t(odim));
    w.resize(size_t(wncol));
    Tb.resize(size_t(op.n_pairs_total));
    for (int64_t e = d.row_ptr[n]; e < d.row_ptr[n + 1]; ++e) {
      if (mode != kPassProducts || e == d.row_ptr[n])
        spline_row_eval<real>(d.table + int64_t(d.row[e]) * 4 * n_out, n_out, real(d.t[e]), real(1), wcol0, wncol,
                              w.p, nullptr);
      if (mode == kPassWeights) continue;
      const real* Y = d.Y + e * nY;
      const int64_t s = d.sender[e];
      for (size_t ii = 0; ii < ins.size(); ++ii) {
        const Instr& I = ins[ii];
        const auto& Bi = ir_in.b[I.in_block];
        const auto& Bo = ir_out.b[I.out_block];
        const real* hb = H + N * Bi.off + s * I.d1 * Cn;
        const real* __restrict wb = w.p + (I.w_off - wcol0);
        real* T = Tb.p + t_off[ii];
        ConvOp::pair_T(I, Y, T);
        real* ab = acc.p + Bo.off;
        for (int32_t bi = fbp[ii]; bi < fbp[ii + 1]; ++bi) {
          const ConvOp::FwdBlock& B = fbk[bi];
          B.fn(hb, ab, fbh + B.hub_off, fbq + B.pair_off, fbi + B.pair_off, T, wb, Cn);
        }
      }
    }
    for (size_t b = 0; b < ir_out.b.size(); ++b) {
      const auto& Bo = ir_out.b[b];
      const int64_t w_ = ir_out.block_dim(int(b));
      std::memcpy(O + N * Bo.off + n * w_, acc.p + Bo.off, w_ * sizeof(real));
    }
  }
}

// The fused sender part of ConvOp::backward_impl (the `if (fuse)` branch of its receiver loop) on its own: per
// node n, dE/dH[n] from the node's edges, each reading dE/dout of the edge's sender with the edge's weights and
// T (the engine takes the reverse edge's T, which is T or 0 - T by parity; the sign does not change the work).
// In the engine this code shares the edge's weights and T with the receiver kernels of the same loop.
static void sender_present(const ConvOp& op, const Data& d, real* GH, int chunk, int mode) {
  const int64_t N = d.N;
  const int64_t Cn = op.C;
  const real* GO = d.GO;
  const int64_t nY = d.nY;
  const int64_t idim = op.ir_in.dim;
  const int64_t wcol0 = op.wcol0, wncol = op.wncol, n_out = d.n_out;
  const auto& ins = op.ins;
  const auto& ir_in = op.ir_in;
  const auto& ir_out = op.ir_out;
  const auto& t_off = op.t_off;
#pragma omp parallel for schedule(dynamic, chunk)
  for (int64_t n = 0; n < N; ++n) {
    thread_local ScratchBuf w, Tb, gacc, tmp;
    w.resize(size_t(wncol));
    Tb.resize(size_t(op.n_pairs_total));
    gacc.resize(size_t(idim));
    gacc.zero(size_t(idim));
    tmp.resize(size_t(Cn));
    for (int64_t e = d.row_ptr[n]; e < d.row_ptr[n + 1]; ++e) {
      if (mode != kPassProducts || e == d.row_ptr[n])
        spline_row_eval<real>(d.table + int64_t(d.row[e]) * 4 * n_out, n_out, real(d.t[e]), real(1), wcol0, wncol,
                              w.p, nullptr);
      const real* Y = d.Y + e * nY;
      const int64_t s = d.sender[e];
      for (size_t ii = 0; ii < ins.size(); ++ii) {
        const Instr& I = ins[ii];
        const auto& Bi = ir_in.b[I.in_block];
        const auto& Bo = ir_out.b[I.out_block];
        const real* __restrict wb = w.p + (I.w_off - wcol0);
        real* T = Tb.p + t_off[ii];
        ConvOp::pair_T(I, Y, T);
        ConvOp::send_instr<128>(I, T, GO + N * Bo.off + s * I.d2 * Cn, wb, gacc.p + Bi.off, tmp.p, Cn);
      }
    }
    for (size_t b = 0; b < ir_in.b.size(); ++b) {
      const auto& Bi = ir_in.b[b];
      const int64_t w_ = ir_in.block_dim(int(b));
      std::memcpy(GH + N * Bi.off + n * w_, gacc.p + Bi.off, size_t(w_) * sizeof(real));
    }
  }
}

// ------------------------------------------------------------------------------------------------- tiled
// One instruction over one tile of edges. D1, D2: components of the instruction's input and output blocks; MASK:
// bit M * D1 + m1 set when the pair (M, m1) has a coefficient (a kernel with every bit set serves any instruction
// of its shape: the coefficient of an absent pair is zero); NV: channel vectors per chunk. Per chunk:
//   a[M] <- accumulator rows of the output block (zero on the node's first tile)          D2 * NV registers
//   per edge j:  w = the edge's weights (scratch, or the cubic from its spline row)        NV registers
//                x[m1] = h[sender_j][m1] * w                                               D1 * NV registers
//                a[M] += T_j[M, m1] * x[m1] for the pairs of MASK, one term at a time (pair order)
//   a[M] -> accumulator rows
// so the sum of an output element runs over the edges in order and, within an edge, over the pairs in order.
// OPT, a sum of: 8 the summation order of the present kernel (an output row with 2 or 3 pairs adds their sum, formed
// first, as fwd_block does; the default adds one term at a time); software prefetch, measured and not recommended:
// 1 the next tile's spline rows at the same columns, into L2; 4 the same rows four cache lines ahead.
enum { kWScratch = 0, kWFused = 1 };
struct TileArgs {
  const real* const* hb;   // [ne] the sender's rows of the instruction's input block (tile_send: output block)
  const real* const* wp;   // [ne] kWFused: the edge's spline table row; kWScratch: its weights
  const real* tf;          // [ne] kWFused: fraction inside the spline interval
  int64_t woff;            // element offset of the instruction's weights from wp[j]
  int64_t n_out;           // kWFused: distance between the A, B, C, D parts of a table row
  const real* T;           // T[(M * D1 + m1) * tep + j]
  int64_t tep;
  real* ab;                // accumulator rows of the output block (tile_send: of the input block)
  int64_t Cn;
  int ne;
  bool first;              // the accumulators start from zero
  const real* const* wpn;  // [nen] OPT 1: the spline rows of the next tile's edges
  int nen;
};

// the weights of edge j for NV vectors from element offset o of the instruction's columns
template <int NV, int WSRC>
__attribute__((always_inline)) inline void tile_weights(const TileArgs& a, int j, const real* wq,
                                                        typename simd::Vec<real>::v* w) {
  typedef typename simd::Vec<real>::v vec;
  constexpr int W = simd::Vec<real>::W;
  if constexpr (WSRC == kWFused) {
    const int64_t n_out = a.n_out;
    const vec tv = simd::bcast<real>(a.tf[j]);
    TM_UNROLL
    for (int v = 0; v < NV; ++v) {
      const vec A = simd::load(wq + v * W), B = simd::load(wq + n_out + v * W);
      const vec C = simd::load(wq + 2 * n_out + v * W), D = simd::load(wq + 3 * n_out + v * W);
      w[v] = A + tv * (B + tv * (C + tv * D));
    }
  } else {
    TM_UNROLL
    for (int v = 0; v < NV; ++v) w[v] = simd::load(wq + v * W);
  }
}

template <int D1, int D2, uint64_t MASK, int NV, int WSRC, int OPT>
__attribute__((noinline)) void tile_instr(const TileArgs& a) {
  using V = simd::Vec<real>;
  typedef typename V::v vec;
  constexpr int W = V::W;
  const real* const* const hb = a.hb;
  const real* const* const wp = a.wp;
  const real* const T = a.T;
  real* __restrict const ab = a.ab;
  const int64_t Cn = a.Cn, woff = a.woff, tep = a.tep;
  const int ne = a.ne;
  const bool first = a.first;
  for (int64_t o = 0; o < Cn; o += NV * W) {
    vec acc[D2][NV];
    TM_UNROLL
    for (int M = 0; M < D2; ++M) {
      TM_UNROLL
      for (int v = 0; v < NV; ++v) acc[M][v] = first ? simd::zero<real>() : simd::load(ab + M * Cn + o + v * W);
    }
    for (int j = 0; j < ne; ++j) {
      const real* const h = hb[j] + o;
      const real* const wq = wp[j] + woff + o;
      if constexpr ((OPT & 5) != 0) {
        const char* pq = reinterpret_cast<const char*>(wq) + 256;
        if constexpr ((OPT & 1) != 0) pq = j < a.nen ? reinterpret_cast<const char*>(a.wpn[j] + woff + o) : nullptr;
        if (pq) {
          TM_UNROLL
          for (int s = 0; s < 4; ++s) {
            TM_UNROLL
            for (int b = 0; b < int(NV * W * sizeof(real)); b += 64)
              __builtin_prefetch(pq + s * a.n_out * int64_t(sizeof(real)) + b, 0, (OPT & 1) ? 2 : 3);
          }
        }
      }
      vec w[NV];
      tile_weights<NV, WSRC>(a, j, wq, w);
      vec x[D1][NV];
      TM_UNROLL
      for (int m1 = 0; m1 < D1; ++m1) {
        TM_UNROLL
        for (int v = 0; v < NV; ++v) x[m1][v] = simd::load(h + m1 * Cn + v * W) * w[v];
      }
      const real* const Tj = T + j;
      TM_UNROLL
      for (int M = 0; M < D2; ++M) {
        const int npm = __builtin_popcountll((MASK >> (M * D1)) & ((uint64_t(1) << D1) - 1));  // pairs of row M
        if ((OPT & 8) != 0 && npm >= 2 && npm <= 3) {
          vec s[NV];
          bool any = false;
          TM_UNROLL
          for (int m1 = 0; m1 < D1; ++m1) {
            if ((MASK >> (M * D1 + m1)) & 1) {
              const vec tb = simd::bcast<real>(Tj[(M * D1 + m1) * tep]);
              TM_UNROLL
              for (int v = 0; v < NV; ++v) s[v] = any ? s[v] + tb * x[m1][v] : tb * x[m1][v];
              any = true;
            }
          }
          TM_UNROLL
          for (int v = 0; v < NV; ++v) acc[M][v] = acc[M][v] + s[v];
          continue;
        }
        TM_UNROLL
        for (int m1 = 0; m1 < D1; ++m1) {
          if ((MASK >> (M * D1 + m1)) & 1) {
            const vec tb = simd::bcast<real>(Tj[(M * D1 + m1) * tep]);
            TM_UNROLL
            for (int v = 0; v < NV; ++v) acc[M][v] = acc[M][v] + tb * x[m1][v];
          }
        }
      }
    }
    TM_UNROLL
    for (int M = 0; M < D2; ++M) {
      TM_UNROLL
      for (int v = 0; v < NV; ++v) simd::store(ab + M * Cn + o + v * W, acc[M][v]);
    }
  }
}

// The mirror of tile_instr for the fused sender part of the backward: the accumulators are the D1 rows of dE/dH of
// the node (input block), the per-edge rows are the D2 rows of dE/dout of the edge's sender (output block):
//   a[m1] += w * (sum over the pairs (M, m1) of MASK of T_j[M, m1] * g_j[M])
// with the inner sum in pair order, as the engine's send_group forms it.
template <int D1, int D2, uint64_t MASK, int NV, int WSRC, int OPT>
__attribute__((noinline)) void tile_send(const TileArgs& a) {
  using V = simd::Vec<real>;
  typedef typename V::v vec;
  constexpr int W = V::W;
  const real* const* const gb = a.hb;
  const real* const* const wp = a.wp;
  const real* const T = a.T;
  real* __restrict const ab = a.ab;
  const int64_t Cn = a.Cn, woff = a.woff, tep = a.tep;
  const int ne = a.ne;
  const bool first = a.first;
  for (int64_t o = 0; o < Cn; o += NV * W) {
    vec acc[D1][NV];
    TM_UNROLL
    for (int m1 = 0; m1 < D1; ++m1) {
      TM_UNROLL
      for (int v = 0; v < NV; ++v) acc[m1][v] = first ? simd::zero<real>() : simd::load(ab + m1 * Cn + o + v * W);
    }
    for (int j = 0; j < ne; ++j) {
      const real* const g = gb[j] + o;
      vec w[NV];
      tile_weights<NV, WSRC>(a, j, wp[j] + woff + o, w);
      vec gv[D2][NV];
      TM_UNROLL
      for (int M = 0; M < D2; ++M) {
        TM_UNROLL
        for (int v = 0; v < NV; ++v) gv[M][v] = simd::load(g + M * Cn + v * W);
      }
      const real* const Tj = T + j;
      TM_UNROLL
      for (int m1 = 0; m1 < D1; ++m1) {
        vec s[NV];
        bool any = false;
        TM_UNROLL
        for (int M = 0; M < D2; ++M) {
          if ((MASK >> (M * D1 + m1)) & 1) {
            const vec tb = simd::bcast<real>(Tj[(M * D1 + m1) * tep]);
            TM_UNROLL
            for (int v = 0; v < NV; ++v) s[v] = any ? s[v] + tb * gv[M][v] : tb * gv[M][v];
            any = true;
          }
        }
        if (any) {
          TM_UNROLL
          for (int v = 0; v < NV; ++v) acc[m1][v] = acc[m1][v] + w[v] * s[v];
        }
      }
    }
    TM_UNROLL
    for (int m1 = 0; m1 < D1; ++m1) {
      TM_UNROLL
      for (int v = 0; v < NV; ++v) simd::store(ab + m1 * Cn + o + v * W, acc[m1][v]);
    }
  }
}

typedef void (*TileFn)(const TileArgs&);
enum { kKernFwd = 0, kKernSend = 1 };
template <int KERN, int D1, int D2, uint64_t MASK, int NV, int WSRC, int OPT>
constexpr TileFn tile_kernel() {
  if constexpr (KERN == kKernSend) return &tile_send<D1, D2, MASK, NV, WSRC, OPT>;
  else return &tile_instr<D1, D2, MASK, NV, WSRC, OPT>;
}
// The kernel of an instruction: NVS vectors per chunk for the smallest shapes (up to 3 pairs), NVL for the others.
// exact: the kernel of the instruction's own pair pattern where one is instantiated (the three sparse patterns of
// MACE-OMAT-0's layer 2); otherwise, and for every other pattern, the kernel with all pairs of the shape.
template <int KERN, int NVS, int NVL, int WSRC, int OPT>
static TileFn tile_fn(int d1, int d2, uint64_t mask, bool exact, bool* is_exact) {
  *is_exact = true;
#define TILE_KERNEL(D1, D2, MASK) tile_kernel<KERN, D1, D2, MASK, (D1 * D2 <= 3 ? NVS : NVL), WSRC, OPT>()
#define TILE_EXACT(D1, D2, MASK) \
  if (exact && d1 == D1 && d2 == D2 && mask == MASK) return TILE_KERNEL(D1, D2, MASK);
  TILE_EXACT(3, 3, 0x111ull)       // l 1 x l 0 -> l 1: M = m1
  TILE_EXACT(3, 5, 0x5DDDull)      // l 1 x l 1 -> l 2: 11 of 15 pairs
  TILE_EXACT(3, 7, 0x17FFFDull)    // l 1 x l 2 -> l 3: 19 of 21 pairs
#undef TILE_EXACT
#define TILE_DENSE(D1, D2)                                             \
  if (d1 == D1 && d2 == D2) {                                          \
    *is_exact = mask == (uint64_t(1) << (D1 * D2)) - 1;                \
    return TILE_KERNEL(D1, D2, ((uint64_t(1) << (D1 * D2)) - 1));      \
  }
  TILE_DENSE(1, 1) TILE_DENSE(1, 3) TILE_DENSE(1, 5) TILE_DENSE(1, 7)
  TILE_DENSE(3, 1) TILE_DENSE(3, 3) TILE_DENSE(3, 5) TILE_DENSE(3, 7)
#undef TILE_DENSE
#undef TILE_KERNEL
  return nullptr;
}

struct TilePlan {
  std::vector<TileFn> fn;      // per instruction
  std::vector<int64_t> doff;   // per instruction: first row of its D2 * D1 coefficients in the tile's T
  std::vector<uint64_t> mask;  // per instruction: its pairs
  std::vector<char> exact;     // per instruction: the kernel has exactly its pairs
  int64_t ndense = 0;
  // the tile's pair_T: pair p writes T row pt_dst[p] = sum over its triples [pt_k[p], pt_k[p + 1]) of cg * Y[ym]
  std::vector<int64_t> pt_dst;
  std::vector<int32_t> pt_k{0}, tr_ym;
  std::vector<real> tr_cg;

  template <int KERN, int NVS, int NVL, int WSRC, int OPT = 0>
  static TilePlan make(const ConvOp& op, bool exact) {
    TilePlan tp;
    for (const Instr& I : op.ins) {
      uint64_t m = 0;
      for (size_t p = 0; p < I.pM.size(); ++p) m |= uint64_t(1) << (I.pM[p] * I.d1 + I.pm1[p]);
      bool ex = false;
      TileFn f = I.d1 * I.d2 <= 63 ? tile_fn<KERN, NVS, NVL, WSRC, OPT>(I.d1, I.d2, m, exact, &ex) : nullptr;
      if (!f) throw std::runtime_error("no tile kernel for an instruction of this shape");
      tp.fn.push_back(f);
      tp.mask.push_back(m);
      tp.exact.push_back(ex);
      tp.doff.push_back(tp.ndense);
      for (size_t p = 0; p < I.pM.size(); ++p) {
        tp.pt_dst.push_back(tp.ndense + I.pM[p] * I.d1 + I.pm1[p]);
        for (int k = I.pair_k[p]; k < I.pair_k[p + 1]; ++k) {
          tp.tr_ym.push_back(I.sh_off + I.tm2[k]);
          tp.tr_cg.push_back(I.tcg[k]);
        }
        tp.pt_k.push_back(int32_t(tp.tr_ym.size()));
      }
      tp.ndense += I.d1 * I.d2;
    }
    return tp;
  }
};

// The node loop of the tiled kernels: tiles of TE consecutive edges of the node (the last one may be shorter).
// SEND: the sender experiment (tile_send kernels, dE/dH of the node from dE/dout of its edges' senders).
// PFN: also hand the kernels the spline rows of the thread's next tile (prefetch variant).
template <int TE, bool FUSED, bool SEND = false, bool PFN = false>
static void forward_tiled(const ConvOp& op, const Data& d, const TilePlan& tp, real* O, int chunk) {
  constexpr int W = simd::Vec<real>::W, TEP = (TE + W - 1) / W * W;
  const int64_t N = d.N, Cn = op.C, nY = d.nY, n_out = d.n_out;
  const int64_t wcol0 = op.wcol0, wncol = op.wncol;
  const Irreps& ir_acc = SEND ? op.ir_in : op.ir_out;  // the node's accumulator rows
  const Irreps& ir_row = SEND ? op.ir_out : op.ir_in;  // the rows read per edge at its sender
  const real* const rows = SEND ? d.GO : d.H;
  const int64_t adim = ir_acc.dim;
  const int nrow = int(ir_row.b.size()), nacc = int(ir_acc.b.size());
  const size_t npair = tp.pt_dst.size();
  if (Cn % (4 * W)) throw std::runtime_error("the tile kernels of this prototype need C to be a multiple of 4 vectors");
#pragma omp parallel for schedule(dynamic, chunk)
  for (int64_t n = 0; n < N; ++n) {
    thread_local ScratchBuf acc, ws, Ys, Tt, tfb;
    thread_local std::vector<const real*> hp, wp, wpn;
    thread_local std::vector<char> seen;
    acc.resize(size_t(adim));
    Ys.resize(size_t(nY * TEP));
    Tt.resize(size_t(tp.ndense * TEP));  // zero from its first resize; rows of absent pairs stay zero
    tfb.resize(size_t(TEP));
    if (!FUSED) ws.resize(size_t(TE * wncol));
    hp.resize(size_t(nrow * TE));
    wp.resize(size_t(TE));
    wpn.resize(size_t(TE));
    seen.assign(size_t(nacc), 0);  // accumulator blocks already written for this node
    const int64_t e0 = d.row_ptr[n], e1 = d.row_ptr[n + 1];
    TileArgs a;
    a.wp = wp.data();
    a.tf = tfb.p;
    a.n_out = n_out;
    a.tep = TEP;
    a.Cn = Cn;
    a.wpn = wpn.data();
    a.nen = 0;
    for (int64_t q = e0; q < e1; q += TE) {
      const int ne = int(std::min<int64_t>(TE, e1 - q));
      for (int j = 0; j < ne; ++j) {
        const int64_t e = q + j, s = d.sender[e];
        for (int b = 0; b < nrow; ++b) hp[size_t(b * TE + j)] = rows + N * ir_row.b[b].off + s * ir_row.block_dim(b);
        const real* rowp = d.table + int64_t(d.row[e]) * 4 * n_out;
        tfb.p[j] = real(d.t[e]);
        const real* Y = d.Y + e * nY;
        for (int64_t m = 0; m < nY; ++m) Ys.p[m * TEP + j] = Y[m];
        if (FUSED) {
          wp[size_t(j)] = rowp;
        } else {
          spline_row_eval<real>(rowp, n_out, tfb.p[j], real(1), wcol0, wncol, ws.p + j * wncol, nullptr);
          wp[size_t(j)] = ws.p + j * wncol;
        }
      }
      if (PFN) {  // the thread's next tile, when it is inside the edge list (it may belong to the next node)
        const int nen = int(std::max<int64_t>(0, std::min<int64_t>(TE, d.E - (q + TE))));
        for (int j = 0; j < nen; ++j) wpn[size_t(j)] = d.table + int64_t(d.row[q + TE + j]) * 4 * n_out;
        a.nen = nen;
      }
      // pair_T for the whole tile: T[pair][edge], vectorised over the edges
      for (size_t p = 0; p < npair; ++p) {
        real* __restrict tr = Tt.p + tp.pt_dst[p] * TEP;
        for (int j = 0; j < TEP; ++j) tr[j] = 0;
        for (int k = tp.pt_k[p]; k < tp.pt_k[p + 1]; ++k) {
          const real c = tp.tr_cg[size_t(k)];
          const real* __restrict yp = Ys.p + int64_t(tp.tr_ym[size_t(k)]) * TEP;
          for (int j = 0; j < TEP; ++j) tr[j] += c * yp[j];
        }
      }
      a.ne = ne;
      for (size_t ii = 0; ii < op.ins.size(); ++ii) {
        const Instr& I = op.ins[ii];
        const int rb = SEND ? I.out_block : I.in_block, abk = SEND ? I.in_block : I.out_block;
        a.hb = hp.data() + size_t(rb * TE);
        a.woff = FUSED ? I.w_off : I.w_off - wcol0;
        a.T = Tt.p + tp.doff[ii] * TEP;
        a.ab = acc.p + ir_acc.b[abk].off;
        a.first = !seen[size_t(abk)];
        seen[size_t(abk)] = 1;
        tp.fn[ii](a);
      }
    }
    for (size_t b = 0; b < ir_acc.b.size(); ++b) {
      const auto& Ba = ir_acc.b[b];
      const int64_t w_ = ir_acc.block_dim(int(b));
      if (!seen[b]) std::fill(acc.p + Ba.off, acc.p + Ba.off + w_, real(0));  // no edge, or no instruction
      std::memcpy(O + N * Ba.off + n * w_, acc.p + Ba.off, w_ * sizeof(real));
    }
  }
}

// ------------------------------------------------------------------------------------------------- checks
// the output of node n in long double from the definition (sum over the triples), to rounding of the inputs;
// send: dE/dH of the node (the sender experiment) instead of its forward output
static void reference_node(const ConvOp& op, const Data& d, int64_t n, bool send, std::vector<long double>& out) {
  const int64_t N = d.N, Cn = op.C;
  out.assign(size_t(send ? op.ir_in.dim : op.ir_out.dim), 0.0L);
  std::vector<long double> w(size_t(op.wncol));
  for (int64_t e = d.row_ptr[n]; e < d.row_ptr[n + 1]; ++e) {
    const real* R = d.table + int64_t(d.row[e]) * 4 * d.n_out + op.wcol0;
    const long double t = (long double)real(d.t[e]);
    for (int64_t c = 0; c < op.wncol; ++c)
      w[size_t(c)] = (long double)R[c] +
                     t * ((long double)R[d.n_out + c] +
                          t * ((long double)R[2 * d.n_out + c] + t * (long double)R[3 * d.n_out + c]));
    const real* Y = d.Y + e * d.nY;
    const int64_t s = d.sender[e];
    for (const Instr& I : op.ins) {
      const int64_t ioff = op.ir_in.b[I.in_block].off, ooff = op.ir_out.b[I.out_block].off;
      const real* src = send ? d.GO + N * ooff + s * I.d2 * Cn : d.H + N * ioff + s * I.d1 * Cn;
      long double* dst = out.data() + (send ? ioff : ooff);
      const long double* wb = w.data() + (I.w_off - op.wcol0);
      for (size_t q = 0; q < I.cg.size(); ++q) {
        const long double c = (long double)I.cg[q] * (long double)Y[I.sh_off + I.m2[q]];
        const real* x = src + int64_t(send ? I.M[q] : I.m1[q]) * Cn;
        long double* o = dst + int64_t(send ? I.m1[q] : I.M[q]) * Cn;
        for (int64_t u = 0; u < Cn; ++u) o[u] += c * (long double)x[u] * wb[u];
      }
    }
  }
}

struct Variant {
  std::string name;
  std::function<void(real*)> run;
  int group = 0;                         // 0: forward pass, 1: sender experiment
  bool full = true;                      // a whole pass (partial passes are not checked)
  std::vector<double> ms;
  double diff_present = 0, err_ref = 0;  // largest difference, relative to the largest output value
};

static double tsc_ghz() {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  const uint64_t c0 = __rdtsc();
  while (std::chrono::duration<double>(clk::now() - t0).count() < 0.2) {
  }
  const uint64_t c1 = __rdtsc();
  return double(c1 - c0) / std::chrono::duration<double, std::nano>(clk::now() - t0).count();
}

// The core clock while every thread runs 256-bit FMAs: a dependent chain of n FMAs takes 4 n cycles on the cores
// this was written for (Ice Lake, FMA latency 4). An estimate of the clock during the kernels, not a measurement
// of it (the kernels draw more power).
static double core_ghz() {
  using clk = std::chrono::steady_clock;
  const int64_t n = 50000000;
  double slowest = 0;
#pragma omp parallel reduction(max : slowest)
  {
#pragma omp barrier
    const auto t0 = clk::now();
    int64_t k = n;
    // ymm0 = ymm1 * ymm0 + ymm2, n times: each FMA waits for the one before it
    __asm__ volatile("vxorpd %%ymm0, %%ymm0, %%ymm0\n\t"
                     "vxorpd %%ymm1, %%ymm1, %%ymm1\n\t"
                     "vxorpd %%ymm2, %%ymm2, %%ymm2\n"
                     "1:\n\t"
                     "vfmadd213pd %%ymm2, %%ymm1, %%ymm0\n\t"
                     "sub $1, %0\n\t"
                     "jnz 1b"
                     : "+r"(k)
                     :
                     : "xmm0", "xmm1", "xmm2", "cc");
    slowest = std::chrono::duration<double, std::nano>(clk::now() - t0).count();
  }
  return 4.0 * double(n) / slowest;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> arg;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
    const size_t eq = k.find('=');
    if (eq == std::string::npos) arg[k.substr(2)] = "1";
    else arg[k.substr(2, eq - 2)] = k.substr(eq + 1);
  }
  auto geti = [&](const char* k, int64_t dflt) { return arg.count(k) ? std::atoll(arg[k].c_str()) : dflt; };
  if (!arg.count("instr")) {
    std::fprintf(stderr,
                 "usage: conv_tiles_bench --instr=layer_instr.txt [--graph=graph1080.bin | --nodes=1080 --deg=74\n"
                 "         --rows=8479 --hot=256 --n-out=1794] [--rows-mod=K] [--snd-mod=K] [--rounds=5] [--inner=3]\n"
                 "         [--only=name,name,...] [--check-only] [--tag=text]\n"
                 "  --rows-mod / --snd-mod: only the first K spline rows / senders are used (cache-resident data)\n");
    return 2;
  }
  const ConvOp op(ConvParams::read(arg["instr"]));
  if (!op.fwd_ok) throw std::runtime_error("an instruction has no fwd_block kernel");
  if (op.C != 128) throw std::runtime_error("this prototype is written for C = 128");
  Data d;
  if (arg.count("graph")) read_graph(arg["graph"], d);
  else synthetic_graph(d, geti("nodes", 1080), geti("deg", 74), geti("rows", 8479), geti("hot", 256), geti("n-out", 1794));
  if (d.n_out < op.wcol0 + op.wncol) throw std::runtime_error("the table has fewer columns than the conv reads");
  const int64_t rows_mod = geti("rows-mod", 0), snd_mod = geti("snd-mod", 0);
  if (rows_mod > 0)
    for (auto& r : d.row) r = int32_t(r % rows_mod);
  if (snd_mod > 0)
    for (auto& s : d.sender) s = int32_t(s % snd_mod);
  fill_data(d, op);

#ifdef _OPENMP
  const int threads = omp_get_max_threads();
#else
  const int threads = 1;
#endif
  const int chunk = conv_chunk(d.N, threads);
  const int W = simd::Vec<real>::W;
  const char* prec = sizeof(real) == 8 ? "fp64" : "fp32";
  const std::string tag = arg.count("tag") ? arg["tag"] : "";
  const double ghz = tsc_ghz();

  // ---- the layer and the counted work per edge
  int64_t n_triples = 0, sum_d1 = 0, dense = 0, blocks = 0, hubs_ld = 0, part_ld = 0, fp_present = 0;
  for (const Instr& I : op.ins) n_triples += int64_t(I.cg.size()), sum_d1 += I.d1, dense += I.d1 * I.d2;
  for (const auto& B : op.fblk) {
    ++blocks;
    const int nk = B.nh * B.np, per_hub = B.np > 1 && B.np <= 3 ? B.np + 1 : B.np;  // the sum of 2-3 terms, then one add
    if (B.mode == kFwdShared) part_ld += B.np, hubs_ld += B.nh, fp_present += B.np + B.nh * per_hub;
    else if (B.mode == kFwdByM1) part_ld += B.nh, hubs_ld += nk, fp_present += B.nh + nk;
    else part_ld += nk, hubs_ld += B.nh, fp_present += nk + B.nh * per_hub;
  }
  const int64_t nvec = op.C / W, ni = int64_t(op.ins.size());
  std::printf("LAYER %s C %lld instructions %lld pairs %lld (all pairs of the shapes: %lld) triples %lld weight columns "
              "%lld in-comps %lld out-comps %lld nY %lld; fwd_block calls per edge %lld\n",
              prec, (long long)op.C, (long long)ni, (long long)op.n_pairs_total, (long long)dense,
              (long long)n_triples, (long long)op.wncol, (long long)(op.ir_in.dim / op.C),
              (long long)(op.ir_out.dim / op.C), (long long)d.nY, (long long)blocks);
  for (size_t k = 0; k < op.ins.size(); ++k) {
    const Instr& I = op.ins[k];
    std::printf("  ins %zu: d1 %d d2 %d pairs %zu triples %zu; fwd blocks:", k, I.d1, I.d2, I.pM.size(), I.cg.size());
    for (int32_t b = op.fb_ptr[k]; b < op.fb_ptr[k + 1]; ++b)
      std::printf(" %dx%d%s", op.fblk[size_t(b)].nh, op.fblk[size_t(b)].np,
                  op.fblk[size_t(b)].mode == kFwdShared ? "s" : op.fblk[size_t(b)].mode == kFwdByM1 ? "i" : "m");
    std::printf("\n");
  }
  // counted from the kernels' loops, not measured: floating-point operations (multiply, add or FMA), vector loads
  // and stores per edge
  const int64_t fp_p = nvec * (3 * ni + fp_present), ld_p = nvec * (4 * ni + blocks + part_ld + hubs_ld),
                st_p = nvec * (ni + hubs_ld);
  const int64_t fp_t = nvec * (3 * ni + sum_d1 + op.n_pairs_total), ld_t = nvec * (4 * ni + sum_d1);
  std::printf("COUNT per edge (%lld vectors per channel row): present %lld fp ops, %lld vector loads, %lld stores; "
              "tiled fused %lld fp ops, %lld vector loads, %lld coefficient broadcasts per NV vectors, "
              "%lld accumulator loads and stores per tile; at 2 fp ops per cycle: present %lld, tiled %lld cycles\n",
              (long long)nvec, (long long)fp_p, (long long)ld_p, (long long)st_p, (long long)fp_t, (long long)ld_t,
              (long long)(nvec * op.n_pairs_total), (long long)(nvec * (op.ir_out.dim / op.C)),
              (long long)(fp_p / 2), (long long)(fp_t / 2));
  {
    std::vector<int32_t> rows(d.row);
    std::sort(rows.begin(), rows.end());
    const int64_t distinct = std::unique(rows.begin(), rows.end()) - rows.begin();
    int64_t dmin = INT64_MAX, dmax = 0;
    for (int64_t n = 0; n < d.N; ++n) {
      dmin = std::min(dmin, d.row_ptr[n + 1] - d.row_ptr[n]);
      dmax = std::max(dmax, d.row_ptr[n + 1] - d.row_ptr[n]);
    }
    std::printf("DATA %s N %lld E %lld (edges per node %lld..%lld, mean %.1f) table %lld rows x %lld bytes = %.1f MB, "
                "distinct rows read %lld (%.1f MB, of which the conv's columns %.1f MB), H %.1f MB, out %.1f MB%s%s\n",
                arg.count("graph") ? "graph" : "synthetic", (long long)d.N, (long long)d.E, (long long)dmin,
                (long long)dmax, double(d.E) / double(d.N), (long long)d.n_rows,
                (long long)(4 * d.n_out * sizeof(real)), double(d.n_rows * 4 * d.n_out * sizeof(real)) / 1048576.0,
                (long long)distinct, double(distinct * 4 * d.n_out * sizeof(real)) / 1048576.0,
                double(distinct * 4 * op.wncol * sizeof(real)) / 1048576.0,
                double(d.N * op.ir_in.dim * sizeof(real)) / 1048576.0,
                double(d.N * op.ir_out.dim * sizeof(real)) / 1048576.0, rows_mod > 0 ? " rows-mod" : "",
                snd_mod > 0 ? " snd-mod" : "");
  }
  const double cghz = core_ghz();
  std::printf("CLOCK threads %d chunk %d tsc %.4f GHz, core clock under 256-bit FMAs on every thread %.3f GHz "
              "(dependent-chain estimate)\n", threads, chunk, ghz, cghz);

  // ---- variants
  // vectors per chunk: 2 (the fused kernels then use at most 14 + 6 + 2 + 2 of the 32 vector registers of the v4
  // build); "nv42" takes 4 for the instructions of up to 3 pairs, "nv11" one everywhere
  static const TilePlan tpS = TilePlan::make<kKernFwd, 2, 2, kWScratch>(op, true);
  static const TilePlan tpF = TilePlan::make<kKernFwd, 2, 2, kWFused>(op, true);
  static const TilePlan tpFd = TilePlan::make<kKernFwd, 2, 2, kWFused>(op, false);
  static const TilePlan tpF42 = TilePlan::make<kKernFwd, 4, 2, kWFused>(op, true);
  static const TilePlan tpF11 = TilePlan::make<kKernFwd, 1, 1, kWFused>(op, true);
  static const TilePlan tpP1 = TilePlan::make<kKernFwd, 2, 2, kWFused, 1>(op, true);
  static const TilePlan tpP4 = TilePlan::make<kKernFwd, 2, 2, kWFused, 4>(op, true);
  static const TilePlan tpO = TilePlan::make<kKernFwd, 2, 2, kWFused, 8>(op, true);
  static const TilePlan tpOs = TilePlan::make<kKernFwd, 2, 2, kWScratch, 8>(op, true);
  static const TilePlan tsS = TilePlan::make<kKernSend, 2, 2, kWScratch>(op, true);
  static const TilePlan tsF = TilePlan::make<kKernSend, 2, 2, kWFused>(op, true);
  std::printf("TILE kernels:");
  for (size_t k = 0; k < op.ins.size(); ++k)
    std::printf(" %dx%d:%llx%s", op.ins[k].d1, op.ins[k].d2, (unsigned long long)tpF.mask[k], tpF.exact[k] ? "" : "(all)");
  std::printf("\n");
  std::vector<Variant> vs;
  auto add = [&](const char* name, std::function<void(real*)> f, int group = 0, bool full = true) {
    Variant v;
    v.name = name;
    v.run = std::move(f);
    v.group = group;
    v.full = full;
    vs.push_back(std::move(v));
  };
  add("present", [&](real* O) { forward_present(op, d, O, chunk, kPassFull); });
  add("present:weights", [&](real* O) { forward_present(op, d, O, chunk, kPassWeights); }, 0, false);
  add("present:products", [&](real* O) { forward_present(op, d, O, chunk, kPassProducts); }, 0, false);
  add("fused1", [&](real* O) { forward_tiled<1, true>(op, d, tpF, O, chunk); });
  add("tile4", [&](real* O) { forward_tiled<4, false>(op, d, tpS, O, chunk); });
  add("tile8", [&](real* O) { forward_tiled<8, false>(op, d, tpS, O, chunk); });
  add("tile16", [&](real* O) { forward_tiled<16, false>(op, d, tpS, O, chunk); });
  add("tile4f", [&](real* O) { forward_tiled<4, true>(op, d, tpF, O, chunk); });
  add("tile8f", [&](real* O) { forward_tiled<8, true>(op, d, tpF, O, chunk); });
  add("tile12f", [&](real* O) { forward_tiled<12, true>(op, d, tpF, O, chunk); });
  add("tile16f", [&](real* O) { forward_tiled<16, true>(op, d, tpF, O, chunk); });
  add("tile32f", [&](real* O) { forward_tiled<32, true>(op, d, tpF, O, chunk); });
  add("tile96f", [&](real* O) { forward_tiled<96, true>(op, d, tpF, O, chunk); });
  add("tile8f:allpairs", [&](real* O) { forward_tiled<8, true>(op, d, tpFd, O, chunk); });
  add("tile8f:nv42", [&](real* O) { forward_tiled<8, true>(op, d, tpF42, O, chunk); });
  add("tile8f:nv11", [&](real* O) { forward_tiled<8, true>(op, d, tpF11, O, chunk); });
  add("tile8f:pf-next", [&](real* O) { forward_tiled<8, true, false, true>(op, d, tpP1, O, chunk); });
  add("tile8f:pf-ahead", [&](real* O) { forward_tiled<8, true>(op, d, tpP4, O, chunk); });
  add("tile8f:order", [&](real* O) { forward_tiled<8, true>(op, d, tpO, O, chunk); });
  add("tile4f:order", [&](real* O) { forward_tiled<4, true>(op, d, tpO, O, chunk); });
  add("tile16f:order", [&](real* O) { forward_tiled<16, true>(op, d, tpO, O, chunk); });
  add("tile8:order", [&](real* O) { forward_tiled<8, false>(op, d, tpOs, O, chunk); });
  add("send:present", [&](real* O) { sender_present(op, d, O, chunk, kPassFull); }, 1);
  add("send:present:prod", [&](real* O) { sender_present(op, d, O, chunk, kPassProducts); }, 1, false);
  add("send:tile8", [&](real* O) { forward_tiled<8, false, true>(op, d, tsS, O, chunk); }, 1);
  add("send:tile8f", [&](real* O) { forward_tiled<8, true, true>(op, d, tsF, O, chunk); }, 1);
  add("send:tile16f", [&](real* O) { forward_tiled<16, true, true>(op, d, tsF, O, chunk); }, 1);
  if (arg.count("only")) {
    const std::string only = "," + arg["only"] + ",";
    std::vector<Variant> keep;
    for (auto& v : vs)
      if (v.name == "present" || v.name == "send:present" || only.find("," + v.name + ",") != std::string::npos)
        keep.push_back(std::move(v));
    vs = std::move(keep);
  }

  // ---- agreement: every kernel against the present one (all outputs) and both against long double (some nodes)
  const int64_t osize = d.N * std::max(op.ir_out.dim, op.ir_in.dim);
  real* Oref = alloc_real(size_t(osize));
  real* O = alloc_real(size_t(osize));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < osize; ++i) Oref[i] = O[i] = 0;
  std::vector<int64_t> check_nodes;
  for (int64_t n = 0; n < d.N; n += std::max<int64_t>(1, d.N / 6)) check_nodes.push_back(n);
  bool ok = true;
  const double tol = sizeof(real) == 8 ? 1e-12 : 1e-4;
  size_t base_of[2] = {0, 0};
  for (int g = 0; g < 2; ++g) {
    const Irreps& ir = g ? op.ir_in : op.ir_out;
    const int64_t gsize = d.N * ir.dim;
    size_t first = vs.size();
    for (size_t i = 0; i < vs.size(); ++i)
      if (vs[i].group == g && first == vs.size()) first = i;
    if (first == vs.size()) continue;
    base_of[g] = first;
    vs[first].run(Oref);
    double omax = 0;
    for (int64_t i = 0; i < gsize; ++i) omax = std::max(omax, double(std::abs(Oref[i])));
    std::vector<std::vector<long double>> ref(check_nodes.size());
    for (size_t i = 0; i < check_nodes.size(); ++i) reference_node(op, d, check_nodes[i], g == 1, ref[i]);
    for (auto& v : vs) {
      if (v.group != g || !v.full) continue;
      for (int64_t i = 0; i < gsize; ++i) O[i] = real(-777);
      v.run(O);
      double dp = 0, er = 0;
      for (int64_t i = 0; i < gsize; ++i) dp = std::max(dp, double(std::abs(O[i] - Oref[i])));
      for (size_t i = 0; i < check_nodes.size(); ++i)
        for (size_t b = 0; b < ir.b.size(); ++b) {
          const int64_t w_ = ir.block_dim(int(b)), off = ir.b[b].off;
          for (int64_t k = 0; k < w_; ++k)
            er = std::max(er, double(std::fabs((long double)O[d.N * off + check_nodes[i] * w_ + k] - ref[i][size_t(off + k)])));
        }
      v.diff_present = dp / omax;
      v.err_ref = er / omax;
      const bool pass = v.diff_present <= tol && v.err_ref <= tol;
      ok = ok && pass;
      std::printf("CHECK %-18s %s largest |out| %.3e  difference from %s %.2e  error against long double %.2e "
                  "(relative to the largest output; %zu nodes)  %s\n",
                  v.name.c_str(), prec, omax, vs[first].name.c_str(), v.diff_present, v.err_ref, check_nodes.size(),
                  pass ? "ok" : "FAILED");
    }
  }
  if (!ok) {
    std::printf("the kernels do not agree: no timing\n");
    return 1;
  }
  if (arg.count("check-only")) return 0;

  // ---- timing: interleaved rounds, `inner` consecutive passes of each variant per round
  const int rounds = int(geti("rounds", 5)), inner = int(geti("inner", 3));
  using clk = std::chrono::steady_clock;
  for (int r = 0; r < rounds; ++r)
    for (auto& v : vs)
      for (int i = 0; i < inner; ++i) {
        const auto t0 = clk::now();
        v.run(O);
        v.ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
      }
  auto median = [](std::vector<double> x) {
    std::sort(x.begin(), x.end());
    const size_t n = x.size();
    return n % 2 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
  };
  std::printf("TIME columns: variant precision threads | ms per pass: median min max | ns per edge (thread time) | "
              "TSC cycles per edge | core cycles per edge (estimate) | speed against the present kernel | passes\n");
  for (auto& v : vs) {
    const double med = median(v.ms), lo = *std::min_element(v.ms.begin(), v.ms.end()),
                 hi = *std::max_element(v.ms.begin(), v.ms.end());
    const double ns = med * 1e6 * threads / double(d.E);
    std::printf("TIME %-18s %s t%-2d %9.3f %9.3f %9.3f  %8.1f  %7.0f  %7.0f  %6.3f  %zu %s\n", v.name.c_str(), prec,
                threads, med, lo, hi, ns, ns * ghz, ns * cghz, median(vs[base_of[v.group]].ms) / med, v.ms.size(),
                tag.c_str());
  }
  return 0;
}
