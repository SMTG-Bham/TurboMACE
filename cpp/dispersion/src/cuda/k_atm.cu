// K4: streamed Axilrod-Teller-Muto three-body term.
//
// Literal anchored baseline: for every primary-cell centre i and every
// unordered pair of distinct neighbour sites u = (j, n1), v = (k, n2) of its
// ATM row, the triangle contributes with weight 1/3 (each translational
// triangle class is met once from each of its three vertices). The third edge
// is d_uv = d_iv - d_iu, never a fresh minimum image. All three edges are
// screened against the ATM cutoff.
//
// Work items are (centre, chunk of 32 outer sites); a warp owns one item and
// lane l owns the outer site 32 c + l. Energy and virial partials are stored
// per item and reduced per centre in a fixed order, so energies are
// deterministic; forces and dE/dCN are scattered with atomics.
#include "cuda_check.cuh"
#include "device_util.cuh"
#include "kernels.cuh"
#include "precision.cuh"

namespace vanderfast::cuda {

namespace {

constexpr double kThird = 1.0 / 3.0;

template <int M>
struct Weights {
  double w[M];
  double dw[M];
};

template <int M, bool Derivatives>
__device__ __forceinline__ void load_weights(const double* w, const double* dw, int atom,
                                             Weights<M>& out) {
#pragma unroll
  for (int a = 0; a < M; ++a) {
    out.w[a] = w[atom * kRefPad + a];
    out.dw[a] = Derivatives ? dw[atom * kRefPad + a] : 0.0;
  }
}

// C6 between a register-resident atom (x) and an atom read from memory (y),
// with the derivatives with respect to each atom's CN.
template <int M, bool Derivatives>
__device__ __forceinline__ void contract(const Weights<M>& x, int nref_x, const double* wy,
                                         const double* dwy, int nref_y, const double* block,
                                         double& c6, double& dc6_x, double& dc6_y) {
  c6 = 0.0;
  dc6_x = 0.0;
  dc6_y = 0.0;
#pragma unroll
  for (int a = 0; a < M; ++a) {
    if (a >= nref_x) break;
#pragma unroll
    for (int b = 0; b < M; ++b) {
      if (b >= nref_y) break;
      const double k = block[a * kRefPad + b];
      c6 += x.w[a] * wy[b] * k;
      if (Derivatives) {
        dc6_x += x.dw[a] * wy[b] * k;
        dc6_y += x.w[a] * dwy[b] * k;
      }
    }
  }
}

__device__ __forceinline__ bool screened(double r2, double cutoff2) {
  return r2 <= cutoff2 && r2 >= DBL_EPSILON;
}

__device__ __forceinline__ unsigned long long warp_sum_u64(unsigned long long value) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kAllLanes, value, offset);
  }
  return value;
}

template <int M, bool Derivatives>
__global__ void atm_kernel(GeometryView g, ModelView m, GraphView graph,
                           const long long* __restrict__ item_prefix, long long item_begin,
                           long long item_count, const double* __restrict__ w,
                           const double* __restrict__ dw, AccumView acc,
                           double* __restrict__ partials, unsigned long long* __restrict__ counters) {
  const long long local_item = global_warp();
  if (local_item >= item_count) return;
  const long long item = item_begin + local_item;
  // Centre owning this item: the last i with item_prefix[i] <= item.
  int lo = 0;
  int hi = g.n;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (item_prefix[mid] <= item) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const int i = lo;
  const int lane = lane_id();
  const int a = static_cast<int>(item - item_prefix[i]) * kWarpSize + lane;
  const long long row = graph.row_ptr[i];
  const int k = graph.len_atm[i];
  const math::Vec3 xi = position(g, i);
  const int si = species(g, i);
  const int nref_i = m.nref[si];
  const int S = m.n_species;
  Weights<M> wi;
  load_weights<M, Derivatives>(w, dw, i, wi);

  double energy = 0.0;
  double g_i = 0.0;
  math::Vec3 grad_i{0.0, 0.0, 0.0};
  Sym6 vir;
  unsigned long long candidates = 0;
  unsigned long long accepted = 0;
  unsigned long long c6_skipped = 0;

  bool valid_u = false;
  int ju = 0;
  int su = 0;
  int nref_u = 0;
  math::Vec3 diu{0.0, 0.0, 0.0};
  double r2iu = 0.0;
  if (a < k) {
    const int4 edge = edge_site(graph, row + a);
    ju = edge.x;
    diu = edge_displacement(g, xi, edge);
    r2iu = math::norm2(diu);
    valid_u = screened(r2iu, m.disp3_cutoff2);
    su = species(g, ju);
    nref_u = m.nref[su];
  }
  double g_u = 0.0;
  math::Vec3 grad_u{0.0, 0.0, 0.0};
  if (valid_u) {
    Weights<M> wu;
    load_weights<M, Derivatives>(w, dw, ju, wu);
    double c6iu, dc6iu_i, dc6iu_u;
    contract<M, Derivatives>(wi, nref_i, w + ju * kRefPad, Derivatives ? dw + ju * kRefPad : nullptr, nref_u,
                             m.c6ref + (si * S + su) * kC6Block, c6iu, dc6iu_i, dc6iu_u);
    const double r0iu = m.pair[si * S + su].r0_atm;
    for (int t = a + 1; t < k; ++t) {
      const int4 edge = edge_site(graph, row + t);
      const int kv = edge.x;
      const math::Vec3 div = edge_displacement(g, xi, edge);
      const double r2iv = math::norm2(div);
      if (!screened(r2iv, m.disp3_cutoff2)) continue;
      candidates += 1;
      const math::Vec3 duv{div.x - diu.x, div.y - diu.y, div.z - diu.z};
      const double r2uv = math::norm2(duv);
      if (!screened(r2uv, m.disp3_cutoff2)) continue;
      const int sv = species(g, kv);
      const int nref_v = m.nref[sv];
      const double* wv = w + kv * kRefPad;
      const double* dwv = Derivatives ? dw + kv * kRefPad : nullptr;
      double c6iv, dc6iv_i, dc6iv_v, c6uv, dc6uv_u, dc6uv_v;
      contract<M, Derivatives>(wi, nref_i, wv, dwv, nref_v, m.c6ref + (si * S + sv) * kC6Block,
                               c6iv, dc6iv_i, dc6iv_v);
      contract<M, Derivatives>(wu, nref_u, wv, dwv, nref_v, m.c6ref + (su * S + sv) * kC6Block,
                               c6uv, dc6uv_u, dc6uv_v);
      if (fabs(c6iu) < m.atm_c6_floor || fabs(c6iv) < m.atm_c6_floor || fabs(c6uv) < m.atm_c6_floor) {
        c6_skipped += 1;
        continue;
      }
      accepted += 1;
      const double r0 = r0iu * m.pair[si * S + sv].r0_atm * m.pair[su * S + sv].r0_atm;
      const double r2 = r2iu * r2iv * r2uv;
      const double r1 = sqrt(r2);
      const double r3 = r2 * r1;
      const double r5 = r3 * r2;
      const double q = 6.0 * pow(r0 / r1, m.alp3);
      const double fdmp = 1.0 / (1.0 + q);
      const double pa = r2iu + r2uv - r2iv;
      const double pb = r2iu - r2uv + r2iv;
      const double pc = -r2iu + r2uv + r2iv;
      const double abc = pa * pb * pc;
      const double ang = 0.375 * abc / r5 + 1.0 / r3;
      const double pre = kThird * m.s9 * sqrt(fabs(c6iu * c6iv * c6uv));
      const double e = pre * ang * fdmp;
      energy += e;
      if (Derivatives) {
        const double dfac = fdmp * fdmp * (0.5 * m.alp3) * q;
        auto partial = [&](double x, double dp) {
          const double dang = 0.375 * (dp / r5 - 2.5 * abc / (r5 * x)) - 1.5 / (r3 * x);
          return 2.0 * pre * (dang * fdmp + ang * dfac / x);
        };
        const double s_iu = partial(r2iu, pb * pc + pa * pc - pa * pb);
        const double s_iv = partial(r2iv, -pb * pc + pa * pc + pa * pb);
        const double s_uv = partial(r2uv, pb * pc - pa * pc + pa * pb);
        const math::Vec3 g_iu{s_iu * diu.x, s_iu * diu.y, s_iu * diu.z};
        const math::Vec3 g_iv{s_iv * div.x, s_iv * div.y, s_iv * div.z};
        const math::Vec3 g_uv{s_uv * duv.x, s_uv * duv.y, s_uv * duv.z};
        grad_i.x -= g_iu.x + g_iv.x;
        grad_i.y -= g_iu.y + g_iv.y;
        grad_i.z -= g_iu.z + g_iv.z;
        grad_u.x += g_iu.x - g_uv.x;
        grad_u.y += g_iu.y - g_uv.y;
        grad_u.z += g_iu.z - g_uv.z;
        atomic_add3(acc.grad + 3 * kv, {g_iv.x + g_uv.x, g_iv.y + g_uv.y, g_iv.z + g_uv.z});
        vir.add_outer(diu, g_iu);
        vir.add_outer(div, g_iv);
        vir.add_outer(duv, g_uv);
        const double half = 0.5 * e;
        g_i += half * (dc6iu_i / c6iu + dc6iv_i / c6iv);
        g_u += half * (dc6iu_u / c6iu + dc6uv_u / c6uv);
        atomicAdd(acc.g + kv, half * (dc6iv_v / c6iv + dc6uv_v / c6uv));
      }
    }
  }
  if (Derivatives && valid_u) {
    atomic_add3(acc.grad + 3 * ju, grad_u);
    atomicAdd(acc.g + ju, g_u);
  }

  double* out = partials + 7 * local_item;
  energy = warp_sum(energy);
  if (lane == 0) out[0] = energy;
  if (Derivatives) {
    for (int c = 0; c < 6; ++c) {
      const double total = warp_sum(vir.v[c]);
      if (lane == 0) out[1 + c] = total;
    }
    g_i = warp_sum(g_i);
    const math::Vec3 total{warp_sum(grad_i.x), warp_sum(grad_i.y), warp_sum(grad_i.z)};
    if (lane == 0) {
      atomicAdd(acc.g + i, g_i);
      atomic_add3(acc.grad + 3 * i, total);
    }
  } else if (lane == 0) {
    for (int c = 0; c < 6; ++c) out[1 + c] = 0.0;
  }
  candidates = warp_sum_u64(candidates);
  accepted = warp_sum_u64(accepted);
  c6_skipped = warp_sum_u64(c6_skipped);
  if (lane == 0) {
    if (candidates != 0) atomicAdd(counters, candidates);
    if (accepted != 0) atomicAdd(counters + 1, accepted);
    if (c6_skipped != 0) atomicAdd(counters + 2, c6_skipped);
  }
}


template <int M, class Given, class Real>
__device__ __forceinline__ Real dot(const Given* x, const Real* y) {
  Real sum = static_cast<Real>(x[0]) * y[0];
#pragma unroll
  for (int b = 1; b < M; ++b) sum = fma(static_cast<Real>(x[b]), y[b], sum);
  return sum;
}
template <int M, class Real>
__device__ __forceinline__ Real dot(const Real* x, const Real* y, Real sum) {
#pragma unroll
  for (int b = 0; b < M; ++b) sum = fma(x[b], y[b], sum);
  return sum;
}

// Whether ``x`` holds on any lane of the warp.
__device__ __forceinline__ bool any_lane(bool x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
  return __any_sync(kAllLanes, x);  // (an instruction less than a ballot)
#else
  return __ballot_sync(kAllLanes, x) != 0;
#endif
}

template <class Real>
struct Vector {
  Real x, y, z;
};

// The powers of 1 / r that the term takes of each side of a triangle.
template <class Real>
struct Side {
  Real r2, r3;  // 1 / r^2 and 1 / r^3
  Real damp;    // 1 / r^(alp_eff / 3)
};

// The model's numbers that the loop over triangles takes, in its precision.
template <class Real>
struct Limits {
  Real cutoff2, floor;          // of the squares of the sides, and of a C6
  Real half_alp3, rest;         // half the exponent of a side in the damping, and that minus 5/2
  bool usual;                   // whether alp_eff is 16, as by default
};
constexpr double kUsualExponent = 16.0;
// Added to the square of a side and to a C6, which they do not change beyond rounding, so that neither is zero.
constexpr double kNoSide = DBL_EPSILON, kNoC6 = 1e-30;

// From r^2, without a division or a root in double precision: t = r^(-1/3) in single precision, corrected by two terms of
// (1 - h)^(-1/6) with h = 1 - r^2 t^6. Within 3e-15, for r above 1e-8. With the usual exponent.
__device__ __forceinline__ Side<double> side(double r2) {
  double t = approximate_power(static_cast<float>(r2), -1.0f / 6.0f);
  double t2 = t * t;
  const double h = fma(-(r2 * t2), t2 * t2, 1.0);
  t = fma(t * h, fma(h, 7.0 / 72.0, 1.0 / 6.0), t);
  t2 = t * t;
  const double t4 = t2 * t2;
  const double t8 = t4 * t4;
  return {t4 * t2, t8 * t, t8 * t8};
}

__device__ __forceinline__ Side<float> side(float r2) {
  const float back = inverse_root(r2), square = back * back;
  return {square, square * back, approximate_power(r2, -8.0f / 3.0f)};
}

// An inner site v of a tile, prepared once per warp, with the side from the centre. The first 16 bytes in single
// precision are all that a triangle beyond the cutoff takes. Where the C6 with the centre is below the floor, the
// weights are zero and with them the C6 of every other side.
template <int M, class Real>
struct alignas(16) VSlot {
  Vector<Real> d;
  Real r2, inv_r2;
  Real strength;  // sqrt(C6) / r^3
  Real damp;      // (r0 / r)^(alp_eff / 3)
  Real by_i;      // dC6/dCN of the centre over C6
  Real w[M];      // the weights
  Real dw[M];     // their derivatives by CN, plus the weights times dC6/dCN over C6 with the centre
  int species;
};

// An outer site u of a lane, and what it has for the inner sites of a species: its weights contracted with the reference
// C6, their derivatives, and its damping with the radius of the two species. All zero without a site, but for the damping,
// so that its triangles are finite and add nothing.
template <int M, class Real>
struct Outer {
  Vector<Real> d{0, 0, 0};
  Real r2 = 0, inv_r2 = 0, angle = 0, strength = 0, damp = 1;
  Real by_i = 0, by_u = 0;  // dC6/dCN over C6 of the side from the centre, for the centre and for u
  bool below = true;        // whether that C6 is below the floor
  int species = 0;
  Real u[M], du[M], damp_v;
};

// Sums of an inner site over the outer ones: dE/dx, four times dE/dCN and, where it is wanted, twice the energy.
template <class Real, bool Energy>
struct alignas(16) VSums {
  Vector<Real> f{0, 0, 0};
  Real g = 0;
  __device__ __forceinline__ Real energy() const { return 0; }
  __device__ __forceinline__ void add_energy(Real, Real) {}
};
template <class Real>
struct alignas(16) VSums<Real, true> {
  Vector<Real> f{0, 0, 0};
  Real g = 0, e = 0;
  __device__ __forceinline__ Real energy() const { return e; }
  __device__ __forceinline__ void add_energy(Real x, Real y) { e = fma(x, y, e); }
};

// The same of an outer site over the inner ones, with dE/dx = a d - b.
template <class Real>
struct USums {
  Vector<Real> b{0, 0, 0};
  Real a = 0, g = 0, e = 0;
};

// Of a tile of inner sites of one species. ``by_w``: the weights of the inner sites times twice the energy over C6.
template <int M, class Real>
struct TileSums {
  Vector<Real> b{0, 0, 0};
  Real a = 0, e = 0, by_w[M] = {};
};

// Shared memory gives a warp 128 bytes at a time, each from a bank of its own, so 32 threads that read at a distance of 128
// bytes take turns. At an odd number of 16 bytes they spread evenly over the banks.
__host__ __device__ constexpr std::size_t spread(std::size_t bytes) { return ((bytes + 15) / 16 | 1) * 16; }

// Shared memory of a lane: its inner site, and the sums of that. Few bytes let more warps share the GPU, whose
// instructions wait for each other here.
template <int M, class Real, bool Split>
__host__ __device__ constexpr std::size_t lane_bytes() {
  return spread(sizeof(VSlot<M, Real>)) + spread(sizeof(VSums<Real, Split>));
}
constexpr int kAtmWarps = 2, kAtmBlock = kAtmWarps * kWarpSize;
// Outer sites of a lane, which share what the lane reads and writes for an inner site.
constexpr int kAtmOuter = kAtmCanonicalWidth / kWarpSize;
// Blocks that should fit an SM at once, which limits the registers of a lane to what the loop takes.
template <int M, class Real>
constexpr int kAtmResident = sizeof(Real) == 4 ? 10 : M <= 5 ? 6 : 5;

// Every term of a triangle is a product of factors of its three sides, which are evaluated once for the two sides from
// the centre. The gradient along a side is s d with a number s for each side, so the sums over the triangles of a site
// are those of its numbers, and of the third side's numbers times the vectors of the other site. The virial and the
// centre's gradient follow from them after the loop. ``Real`` is the type of the terms and of their sums over a tile of
// 32 inner sites; all sums of tiles are in double precision.
//
// Waiting for results limits the speed, so a lane evaluates an inner site with K outer ones at once and without branches: a
// triangle that does not count has zero strength. What the outer sites have for a species of inner ones stays in
// registers, so the sites of a row should come in the order of their species (NeighborGraph).
template <int M, bool Derivatives, bool Split, class Real>
__global__ void __launch_bounds__(kAtmBlock, (kAtmResident<M, Real>))
atm_canonical_kernel(GeometryView g, ModelView m, GraphView graph, Limits<Real> limits,
                     const long long* __restrict__ item_prefix, long long item_begin,
                     long long item_count, const double* __restrict__ w,
                     const double* __restrict__ dw, ContractedView cv, AccumView acc, int copies,
                     double* __restrict__ partials, unsigned long long* __restrict__ counters) {
  using Slot = VSlot<M, Real>;
  using Sums = VSums<Real, Split>;
  constexpr int K = kAtmOuter;
  constexpr bool Sides = Derivatives || Split;  // whether the sums of every inner site are needed
  const bool unusual = sizeof(Real) == sizeof(double) && !limits.usual;  // an exponent that single precision does not have
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  const int warp_in_block = static_cast<int>(threadIdx.x / kWarpSize);
  const long long local_item = static_cast<long long>(blockIdx.x) * kAtmWarps + warp_in_block;
  if (local_item >= item_count) return;
  const int S = m.n_species;
  unsigned char* own = shared_bytes + warp_in_block * kWarpSize * lane_bytes<M, Real, Split>();
  unsigned char* own_sums = own + kWarpSize * spread(sizeof(Slot));
  const auto tile = [&](int t) -> Slot& { return *reinterpret_cast<Slot*>(own + t * spread(sizeof(Slot))); };
  const auto of_v = [&](int t) -> Sums& { return *reinterpret_cast<Sums*>(own_sums + t * spread(sizeof(Sums))); };
  const long long item = item_begin + local_item;
  int lo = 0;
  int hi = g.n;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (item_prefix[mid] <= item) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const int i = lo;
  const int lane = lane_id();
  const int k = graph.counts[4 * i + 3];
  // The item's outer sites, and which of their inner ones it takes.
  int first = 0, piece = static_cast<int>(item - item_prefix[i]);
  for (int pieces; piece >= (pieces = atm_pieces(k, first)); first += kAtmCanonicalWidth) piece -= pieces;
  const int from = first + piece * kAtmPiece, until = min(k, from + kAtmPiece);
  const long long copy = copies > 1 ? item % copies * g.n : 0;  // of the sums over triangles for every atom
  const long long row = graph.upper == nullptr ? graph.row_ptr[i + 1] - k : graph.row_ptr[i];
  const int* upper = graph.upper == nullptr ? nullptr : graph.upper + row;
  const math::Vec3 xi = position(g, i);
  const int si = species(g, i);
  const double* ui = cv.u + static_cast<long long>(i) * S * kRefPad;
  const double* dui = Derivatives ? cv.du + static_cast<long long>(i) * S * kRefPad : nullptr;

  // The site ``t`` of the row, with the side from the centre, and its dC6/dCN over C6 of that side. Its atom, or -1
  // beyond the cutoff or the row, with numbers that add nothing.
  const auto prepare = [&](int t, Slot& v, Real& by_v) {
    const int4 edge = t < k ? edge_site(graph, row + (upper == nullptr ? t : upper[t])) : int4{};
    const math::Vec3 d = t < k ? edge_displacement(g, xi, edge) : math::Vec3{0, 0, 0};
    const double r2 = math::norm2(d);
    by_v = 0;
    if (!screened(r2, m.disp3_cutoff2)) {
      v = Slot{};
      v.damp = 1;
      v.species = -1;
      return -1;
    }
    v.d = {static_cast<Real>(d.x), static_cast<Real>(d.y), static_cast<Real>(d.z)};
    v.r2 = static_cast<Real>(r2);
    const int sv = species(g, edge.x);
    const double* weight = w + static_cast<long long>(edge.x) * kRefPad;
#pragma unroll
    for (int b = 0; b < M; ++b) v.w[b] = static_cast<Real>(weight[b]);  // (zero beyond an atom's references)
    const Real c6 = dot<M>(ui + sv * kRefPad, v.w);
    const bool below = !(fabs(c6) >= limits.floor);
    v.species = sv;
    const Side<Real> s = side(v.r2);
    v.inv_r2 = s.r2;
    v.strength = below ? Real{} : sqrt(fabs(c6)) * s.r3;
    v.damp = static_cast<Real>(m.pair[si * S + sv].damp_atm) * (unusual ? pow(v.r2, -limits.half_alp3) : s.damp);
    v.by_i = 0;
    if (Derivatives) {
      const double* slope = dw + static_cast<long long>(edge.x) * kRefPad;
#pragma unroll
      for (int b = 0; b < M; ++b) v.dw[b] = static_cast<Real>(slope[b]);
      if (!below) {
        v.by_i = dot<M>(dui + sv * kRefPad, v.w) / c6;
        by_v = dot<M>(ui + sv * kRefPad, v.dw) / c6;
      }
#pragma unroll
      for (int b = 0; b < M; ++b) v.dw[b] = below ? Real{} : fma(by_v, v.w[b], v.dw[b]);
    }
#pragma unroll
    for (int b = 0; b < M; ++b) v.w[b] = below ? Real{} : v.w[b];
    return edge.x;
  };

  double energy = 0.0, g_i = 0.0;
  math::Vec3 grad_i{0.0, 0.0, 0.0};
  Sym6 vir;
  unsigned candidates = 0, reached = 0, accepted = 0;  // triangles, those within the cutoff, and those with all C6
  // What a site's gradient and sums give for itself, the centre and the virial.
  const auto finish = [&](int atom, const Vector<Real>& d, const math::Vec3& grad, double g_site, double e) {
    if (Derivatives) {
      atomic_add3(acc.grad + 3 * (copy + atom), grad);
      atomicAdd(acc.g + copy + atom, 0.25 * g_site);
      vir.add_outer({d.x, d.y, d.z}, grad);
      grad_i.x -= grad.x;
      grad_i.y -= grad.y;
      grad_i.z -= grad.z;
    }
    if (Split) atomicAdd(acc.atm_split + copy + atom, e / 6.0);
  };

  Outer<M, Real> outer[K];
  USums<double> of_u[K];
  int atom_u[K];
#pragma unroll
  for (int o = 0; o < K; ++o) {
    Outer<M, Real>& u = outer[o];
    Slot site;
    atom_u[o] = prepare(first + o * kWarpSize + lane, site, u.by_u);
    if (atom_u[o] < 0) continue;
    u.d = site.d;
    u.r2 = site.r2;
    u.inv_r2 = site.inv_r2;
    u.angle = static_cast<Real>(0.375) * site.inv_r2;
    u.strength = site.strength * static_cast<Real>(2.0 * m.s9);
    u.damp = 6 * site.damp;
    u.by_i = site.by_i;
    u.below = site.strength == 0;
    u.species = site.species;
  }
  int row_species = -1;
  const auto load_rows = [&](int species) {
    row_species = species;
#pragma unroll
    for (int o = 0; o < K; ++o) {
      Outer<M, Real>& u = outer[o];
      u.damp_v = u.damp;
#pragma unroll
      for (int b = 0; b < M; ++b) u.u[b] = u.du[b] = 0;
      if (u.below) continue;
      const long long at = (static_cast<long long>(atom_u[o]) * S + species) * kRefPad;
#pragma unroll
      for (int b = 0; b < M; ++b) {
        u.u[b] = static_cast<Real>(cv.u[at + b]);
        if (Derivatives) u.du[b] = static_cast<Real>(cv.du[at + b]);
      }
      u.damp_v = u.damp * static_cast<Real>(m.pair[u.species * S + species].damp_atm);
    }
  };

  for (int base = from; base < until; base += kWarpSize) {
    Real by_v;  // (the slope of an inner site has it already)
    const int atom_v = prepare(base + lane, tile(lane), by_v);
    const int species_v = tile(lane).species;
    of_v(lane) = Sums();
    unsigned sites = __ballot_sync(kAllLanes, atom_v >= 0);
    if (sites == 0) continue;
    // The sites of the tile that each outer site takes: each pair of sites once.
    unsigned wanted[K];
#pragma unroll
    for (int o = 0; o < K; ++o) {
      const int own_tile = first + o * kWarpSize;
      wanted[o] = atom_u[o] < 0 || base < own_tile ? 0 : base == own_tile ? sites & ~1u << lane : sites;
      candidates += __popc(wanted[o]);
    }
    __syncwarp();
    while (sites != 0) {  // the sites of one species after the other
      const int now = __shfl_sync(kAllLanes, species_v, __ffs(static_cast<int>(sites)) - 1);
      const unsigned same = __ballot_sync(kAllLanes, species_v == now);
      sites &= ~same;
      if (now != row_species) load_rows(now);
      unsigned turned[K];  // bit s: whether the site of step s is wanted
#pragma unroll
      for (int o = 0; o < K; ++o) {
        turned[o] = (wanted[o] & same) >> lane | (wanted[o] & same) << (-lane & (kWarpSize - 1));
      }
      TileSums<M, Real> part[K];
      Real centre = 0;
      // Rotate: at step s, lane l works on slot (l + s) mod 32, so the lanes of
      // a step touch distinct inner sites and can accumulate without atomics.
      for (int step = 0; step < kWarpSize; ++step) {
        const int t = (lane + step) & (kWarpSize - 1);
        const Slot& at = tile(t);
        const Vector<Real> dv = at.d;
        const Real r2v = at.r2;
        Real r2uv[K];
        bool inside[K], some = false;
#pragma unroll
        for (int o = 0; o < K; ++o) {
          const Vector<Real> duv{dv.x - outer[o].d.x, dv.y - outer[o].d.y, dv.z - outer[o].d.z};
          r2uv[o] = fma(duv.x, duv.x, fma(duv.y, duv.y, fma(duv.z, duv.z, static_cast<Real>(kNoSide))));
          inside[o] = (turned[o] >> step & 1u) && r2uv[o] <= limits.cutoff2;
          some = some || inside[o];
        }
        if (!any_lane(some)) continue;
        Real powers[K];
        if (unusual) {
#pragma unroll
          for (int o = 0; o < K; ++o) powers[o] = pow(r2uv[o], -limits.half_alp3);
        }
        const Slot v = at;
        Sums out;
        if (Sides) out = of_v(t);
        Real both, twice_e;  // sums over the outer sites
#pragma unroll
        for (int o = 0; o < K; ++o) {
          const Outer<M, Real>& u = outer[o];
          TileSums<M, Real>& sums = part[o];
          constexpr Real one = 1, two = 2;
          const Real c6 = dot<M>(u.u, v.w, static_cast<Real>(kNoC6));
          const bool counts = inside[o] && fabs(c6) >= limits.floor;
          if (inside[o]) reached += 1;
          if (counts) accepted += 1;
          const Real strength = counts ? u.strength : Real{};
          Side<Real> s = side(r2uv[o]);
          if (unusual) s.damp = powers[o];
          const Real fdmp = quick_reciprocal(fma(u.damp_v * v.damp, s.damp, one));
          // Twice the energy without the angle, over this C6 and as it is.
          const Real per_c6 = copysign(strength * v.strength * (s.r3 * fdmp) * quick_inverse_root(fabs(c6)), c6);
          const Real twice = per_c6 * c6;
          const Real ratio = u.angle * v.inv_r2 * s.r2;
          // with x, y and z the squares of the sides iu, iv and uv
          const Real less = u.r2 - r2v;
          const Real pa = less + r2uv[o];          // x + z - y
          const Real pb = (u.r2 + r2v) - r2uv[o];  // x - z + y
          const Real pc = r2uv[o] - less;          // -x + z + y
          const Real bc = pb * pc;
          const Real angle = fma(ratio * bc, pa, one);
          // (The energy is the same to the last bit with and without derivatives.)
          sums.e = fma(twice, angle, sums.e);
          out.add_energy(twice, angle);
          if (Derivatives) {
            // Twice dE/d(r^2) of a side is scale times the derivative of pa pb pc, plus rest / r^2. s_u and s_v are
            // the sums of that over the two sides of a site, where more cancels.
            const Real e = twice * angle;
            const Real scale = twice * ratio, scale2 = two * scale;
            const Real rest = fma(e, fma(-limits.half_alp3, fdmp, limits.rest), twice);
            const Real rest_uv = rest * s.r2;
            const Real ab = pa * pb;
            const Real s_uv = fma(scale, fma(pc, pb - pa, ab), rest_uv);
            sums.a += fma(scale2, bc, fma(rest, u.inv_r2, rest_uv));
            sums.b.x = fma(s_uv, dv.x, sums.b.x);
            sums.b.y = fma(s_uv, dv.y, sums.b.y);
            sums.b.z = fma(s_uv, dv.z, sums.b.z);
            const Real s_v = fma(scale2, ab, fma(rest, v.inv_r2, rest_uv));
            both = o == 0 ? s_v : both + s_v;
            out.f.x = fma(-s_uv, u.d.x, out.f.x);
            out.f.y = fma(-s_uv, u.d.y, out.f.y);
            out.f.z = fma(-s_uv, u.d.z, out.f.z);
            const Real by_c6 = per_c6 * angle;
#pragma unroll
            for (int b = 0; b < M; ++b) sums.by_w[b] = fma(by_c6, v.w[b], sums.by_w[b]);
            out.g = fma(by_c6, dot<M>(u.u, v.dw), out.g);
            twice_e = o == 0 ? e : twice_e + e;
          }
        }
        if (Derivatives) {
          out.f.x = fma(both, dv.x, out.f.x);
          out.f.y = fma(both, dv.y, out.f.y);
          out.f.z = fma(both, dv.z, out.f.z);
          centre = fma(twice_e, v.by_i, centre);
        }
        if (Sides) of_v(t) = out;
        __syncwarp();
      }
#pragma unroll
      for (int o = 0; o < K; ++o) {
        of_u[o].e += part[o].e;
        if (!Derivatives) continue;
        of_u[o].a += part[o].a;
        of_u[o].b.x += part[o].b.x;
        of_u[o].b.y += part[o].b.y;
        of_u[o].b.z += part[o].b.z;
        of_u[o].g += dot<M>(outer[o].du, part[o].by_w);
      }
      g_i += centre;
    }
    const Sums& s = of_v(lane);
    // Energies of both signs can cancel to exactly 0 where the gradient does not.
    if (Sides && atom_v >= 0 && (s.energy() != 0 || s.g != 0 || s.f.x != 0 || s.f.y != 0 || s.f.z != 0)) {
      finish(atom_v, tile(lane).d, {s.f.x, s.f.y, s.f.z}, s.g, s.energy());
    }
    __syncwarp();
  }
#pragma unroll
  for (int o = 0; o < K; ++o) {
    if (atom_u[o] < 0) continue;
    const Outer<M, Real>& u = outer[o];
    const USums<double>& s = of_u[o];
    energy += 0.5 * s.e;
    g_i += s.e * u.by_i;
    if (Sides) {
      finish(atom_u[o], u.d, {s.a * u.d.x - s.b.x, s.a * u.d.y - s.b.y, s.a * u.d.z - s.b.z}, s.g + s.e * u.by_u, s.e);
    }
  }
  energy = warp_sum(energy);

  double* out = partials + 7 * local_item;
  if (lane == 0) {
    out[0] = energy;
    if (Split) atomicAdd(acc.atm_split + copy + i, energy / 3.0);
  }
  if (Derivatives) {
    for (int c = 0; c < 6; ++c) {
      const double total = warp_sum(vir.v[c]);
      if (lane == 0) out[1 + c] = total;
    }
    g_i = 0.25 * warp_sum(g_i);
    const math::Vec3 total{warp_sum(grad_i.x), warp_sum(grad_i.y), warp_sum(grad_i.z)};
    if (lane == 0) {
      atomicAdd(acc.g + copy + i, g_i);
      atomic_add3(acc.grad + 3 * (copy + i), total);
    }
  } else if (lane == 0) {
    for (int c = 0; c < 6; ++c) out[1 + c] = 0.0;
  }
  const unsigned long long counts[3] = {warp_sum_u64(candidates), warp_sum_u64(accepted), warp_sum_u64(reached - accepted)};
  if (lane == 0) {
    for (int c = 0; c < 3; ++c) {
      if (counts[c] != 0) atomicAdd(counters + c, counts[c]);
    }
  }
}

// Add up the copies of the sums for every atom.
__global__ void atm_copies_kernel(AccumView parts, int copies, AccumView acc, bool derivatives, bool split) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= acc.n) return;
  double sums[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  for (long long at = i; at < static_cast<long long>(copies) * acc.n; at += acc.n) {
    if (derivatives) {
#pragma unroll
      for (int c = 0; c < 3; ++c) sums[c] += parts.grad[3 * at + c];
      sums[3] += parts.g[at];
    }
    if (split) sums[4] += parts.atm_split[at];
  }
  if (derivatives) {
#pragma unroll
    for (int c = 0; c < 3; ++c) acc.grad[3 * i + c] += sums[c];
    acc.g[i] += sums[3];
  }
  if (split) acc.atm_split[i] += sums[4];
}

// Add the item partials of one launch to the per-centre accumulators in item
// order (deterministic).
__global__ void atm_reduce_kernel(const long long* __restrict__ item_prefix, int n,
                                  long long item_begin, long long item_count,
                                  const double* __restrict__ partials, AccumView acc) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const long long first = max(item_prefix[i], item_begin);
  const long long last = min(item_prefix[i + 1], item_begin + item_count);
  if (first >= last) return;
  double sums[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (long long item = first; item < last; ++item) {
    const double* p = partials + 7 * (item - item_begin);
#pragma unroll
    for (int c = 0; c < 7; ++c) sums[c] += p[c];
  }
  acc.e_atm[i] += sums[0];
#pragma unroll
  for (int c = 0; c < 6; ++c) acc.vir[c * n + i] += sums[1 + c];
}

template <int M>
void launch_atm_m(const GeometryView& g, const ModelView& m, const GraphView& graph,
                  const long long* item_prefix, long long item_begin, long long item_count,
                  const double* w, const double* dw, const AccumView& acc, double* partials,
                  unsigned long long* counters, cudaStream_t stream) {
  const auto blocks = static_cast<unsigned>((item_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
  if (dw != nullptr) {
    atm_kernel<M, true><<<blocks, kWarpBlock, 0, stream>>>(g, m, graph, item_prefix, item_begin,
                                                           item_count, w, dw, acc, partials, counters);
  } else {
    atm_kernel<M, false><<<blocks, kWarpBlock, 0, stream>>>(g, m, graph, item_prefix, item_begin,
                                                            item_count, w, dw, acc, partials, counters);
  }
}

template <int M, class Real>
void launch_atm_canonical_m(const GeometryView& g, const ModelView& m, const GraphView& graph,
                            const long long* item_prefix, long long item_begin, long long item_count,
                            const double* w, const double* dw, const ContractedView& cv,
                            const AccumView& acc, int copies, double* partials, unsigned long long* counters,
                            bool split, cudaStream_t stream) {
  const auto blocks = static_cast<unsigned>((item_count + kAtmWarps - 1) / kAtmWarps);
  const Limits<Real> limits{static_cast<Real>(m.disp3_cutoff2),
                            static_cast<Real>(max(m.atm_c6_floor, 2 * kNoC6)), static_cast<Real>(0.5 * m.alp3),
                            static_cast<Real>(0.5 * m.alp3 - 2.5), m.alp_eff == kUsualExponent};
#define VF_ATM_CANONICAL(D, SPLIT)                                                                      \
  atm_canonical_kernel<M, D, SPLIT, Real><<<blocks, kAtmBlock, (kAtmBlock * lane_bytes<M, Real, SPLIT>()), stream>>>(                        \
      g, m, graph, limits, item_prefix, item_begin, item_count, w, dw, cv, acc, copies, partials, counters)
  if (dw != nullptr && split) {
    VF_ATM_CANONICAL(true, true);
  } else if (dw != nullptr) {
    VF_ATM_CANONICAL(true, false);
  } else if (split) {
    VF_ATM_CANONICAL(false, true);
  } else {
    VF_ATM_CANONICAL(false, false);
  }
#undef VF_ATM_CANONICAL
}

}  // namespace

void launch_atm_canonical(const GeometryView& g, const ModelView& m, const GraphView& graph,
                          const long long* item_prefix, long long item_begin, long long item_count,
                          const double* w, const double* dw, const ContractedView& cv,
                          const AccumView& acc, const AccumView& parts, int copies, double* partials,
                          unsigned long long* counters, bool split_atoms, bool single, cudaStream_t stream) {
  if (g.n == 0 || item_count == 0) return;
  dispatch_max_nref(m.max_nref, [&](auto max_nref) {
    constexpr int M = decltype(max_nref)::value;
    // Single precision needs the usual exponent; all sets of parameters in use have it.
    if (single && m.alp_eff == kUsualExponent) {
      launch_atm_canonical_m<M, float>(g, m, graph, item_prefix, item_begin, item_count, w, dw, cv, parts, copies,
                                       partials, counters, split_atoms, stream);
    } else {
      launch_atm_canonical_m<M, double>(g, m, graph, item_prefix, item_begin, item_count, w, dw, cv, parts, copies,
                                        partials, counters, split_atoms, stream);
    }
  });
  VF_LAUNCH_CHECK(stream);
  atm_reduce_kernel<<<(g.n + 127) / 128, 128, 0, stream>>>(item_prefix, g.n, item_begin, item_count,
                                                           partials, acc);
  VF_LAUNCH_CHECK(stream);
}

void launch_atm_copies(const AccumView& parts, int copies, const AccumView& acc, bool derivatives, bool split,
                       cudaStream_t stream) {
  atm_copies_kernel<<<(acc.n + 127) / 128, 128, 0, stream>>>(parts, copies, acc, derivatives, split);
  VF_LAUNCH_CHECK(stream);
}

void launch_atm(const GeometryView& g, const ModelView& m, const GraphView& graph,
                const long long* item_prefix, long long item_begin, long long item_count,
                const double* w, const double* dw, const AccumView& acc, double* partials,
                unsigned long long* counters, cudaStream_t stream) {
  if (g.n == 0 || item_count == 0) return;
  dispatch_max_nref(m.max_nref, [&](auto max_nref) {
    launch_atm_m<decltype(max_nref)::value>(g, m, graph, item_prefix, item_begin, item_count, w, dw,
                                            acc, partials, counters, stream);
  });
  VF_LAUNCH_CHECK(stream);
  atm_reduce_kernel<<<(g.n + 127) / 128, 128, 0, stream>>>(item_prefix, g.n, item_begin, item_count,
                                                           partials, acc);
  VF_LAUNCH_CHECK(stream);
}

}  // namespace vanderfast::cuda
