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
    const int4 edge = graph.edges[row + a];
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
      const int4 edge = graph.edges[row + t];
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


template <int M>
__device__ __forceinline__ double dot(const double* x, const double* y) {
  double sum = x[0] * y[0];
#pragma unroll
  for (int b = 1; b < M; ++b) sum = fma(x[b], y[b], sum);
  return sum;
}

// The powers of 1 / r that the term takes of each side of a triangle.
struct Side {
  double r2, r3;  // 1 / r^2 and 1 / r^3
  double damp;    // 1 / r^(alp_eff / 3)
};

// From r^2, without a division or a root in double precision: t = r^(-1/3) in single precision, corrected by two terms of
// (1 - h)^(-1/6) with h = 1 - r^2 t^6. Within 3e-15, for r above 1e-8.
__device__ __forceinline__ Side side(double r2, const ModelView& m) {
  double t = exp2f(log2f(static_cast<float>(r2)) * (-1.0f / 6.0f));
  double t2 = t * t;
  const double h = fma(-(r2 * t2), t2 * t2, 1.0);
  t = fma(t * h, fma(h, 7.0 / 72.0, 1.0 / 6.0), t);
  t2 = t * t;
  const double t4 = t2 * t2;
  const double t8 = t4 * t4;
  // (the default exponent is 16)
  return {t4 * t2, t8 * t, m.alp_eff == 16.0 ? t8 * t8 : pow(r2, -0.5 * m.alp3)};
}

// An inner site v of a tile, prepared once per warp, with the side from the centre.
template <int M>
struct VSlot {
  math::Vec3 d;
  double r2, inv_r2;
  double strength;  // sqrt(C6) / r^3
  double damp;      // (r0 / r)^(alp_eff / 3)
  double by_i, by_v;  // dC6/dCN over C6, for the centre and for v
  double w[M], dw[M];
  int atom, species, valid, weak;
};

// Sums of an inner site over the lanes of a tile: dE/dx = a d - b, the energy, and dE/dCN from the side between the two
// other sites.
struct VSums {
  math::Vec3 b;
  double a, e, g;
};

// Every term of a triangle is a product of factors of its three sides, which are evaluated once for the two sides from
// the centre. The gradient along a side is s d with a number s for each side, so the sums over the triangles of a site
// are those of its numbers, and of the third side's numbers times the vectors of the other site. The virial and the
// centre's gradient follow from them after the loop.
template <int M, bool Derivatives, bool Split>
__global__ void __launch_bounds__(kWarpBlock, 4)
atm_canonical_kernel(GeometryView g, ModelView m, GraphView graph,
                     const long long* __restrict__ item_prefix, long long item_begin,
                     long long item_count, const double* __restrict__ w,
                     const double* __restrict__ dw, ContractedView cv, AccumView acc,
                     double* __restrict__ partials, unsigned long long* __restrict__ counters) {
  __shared__ VSlot<M> tiles[kWarpsPerBlock][kWarpSize];
  __shared__ VSums sums[kWarpsPerBlock][kWarpSize];
  const long long local_item = global_warp();
  if (local_item >= item_count) return;
  const int warp_in_block = static_cast<int>(threadIdx.x / kWarpSize);
  VSlot<M>* tile = tiles[warp_in_block];
  VSums* of_v = sums[warp_in_block];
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
  const int first = static_cast<int>(item - item_prefix[i]) * kWarpSize;
  const int a = first + lane;
  const long long row = graph.row_ptr[i];
  const int k = graph.counts[4 * i + 3];
  const int* upper = graph.upper + row;
  const math::Vec3 xi = position(g, i);
  const int si = species(g, i);
  const int S = m.n_species;
  const double* ui = cv.u + static_cast<long long>(i) * S * kRefPad;
  const double* dui = Derivatives ? cv.du + static_cast<long long>(i) * S * kRefPad : nullptr;
  constexpr bool Sides = Derivatives || Split;  // whether the energy of every side is needed

  // The site ``t`` of the row, with the side from the centre.
  const auto prepare = [&](int t, VSlot<M>& v) {
    v.valid = 0;
    if (t >= k) return;
    const int4 edge = graph.edges[row + upper[t]];
    v.d = edge_displacement(g, xi, edge);
    v.r2 = math::norm2(v.d);
    if (!screened(v.r2, m.disp3_cutoff2)) return;
    v.valid = 1;
    v.atom = edge.x;
    v.species = species(g, edge.x);
    const double* from = w + static_cast<long long>(edge.x) * kRefPad;
#pragma unroll
    for (int b = 0; b < M; ++b) v.w[b] = from[b];  // (zero beyond an atom's references)
    const double c6 = dot<M>(ui + v.species * kRefPad, v.w);
    v.weak = fabs(c6) < m.atm_c6_floor;
    const Side s = side(v.r2, m);
    v.inv_r2 = s.r2;
    v.strength = sqrt(fabs(c6)) * s.r3;
    v.damp = m.pair[si * S + v.species].damp_atm * s.damp;
    if (Derivatives) {
      const double* slope = dw + static_cast<long long>(edge.x) * kRefPad;
#pragma unroll
      for (int b = 0; b < M; ++b) v.dw[b] = slope[b];
      v.by_i = dot<M>(dui + v.species * kRefPad, v.w) / c6;
      v.by_v = dot<M>(ui + v.species * kRefPad, v.dw) / c6;
    }
  };

  // The outer site u of this lane.
  VSlot<M> u;
  prepare(a, u);
  const double* uu = nullptr;
  const double* duu = nullptr;
  const PairConst* pair_u = nullptr;
  if (u.valid) {
    uu = cv.u + static_cast<long long>(u.atom) * S * kRefPad;
    duu = Derivatives ? cv.du + static_cast<long long>(u.atom) * S * kRefPad : nullptr;
    pair_u = m.pair + static_cast<long long>(u.species) * S;
    u.strength *= m.s9;
    u.damp *= 6.0;
  }
  const double half_alp3 = 0.5 * m.alp3;
  VSums of_u{{0.0, 0.0, 0.0}, 0.0, 0.0, 0.0};
  double g_i = 0.0;
  math::Vec3 grad_i{0.0, 0.0, 0.0};
  Sym6 vir;
  unsigned candidates = 0, accepted = 0, c6_skipped = 0;

  // What a site's sums give for itself, the centre and the virial.
  const auto finish = [&](const VSlot<M>& v, const VSums& s) {
    if (Derivatives) {
      const math::Vec3 grad{s.a * v.d.x - s.b.x, s.a * v.d.y - s.b.y, s.a * v.d.z - s.b.z};
      atomic_add3(acc.grad + 3 * static_cast<long long>(v.atom), grad);
      atomicAdd(acc.g + v.atom, 0.5 * (s.e * v.by_v + s.g));
      vir.add_outer(v.d, grad);
      grad_i.x -= grad.x;
      grad_i.y -= grad.y;
      grad_i.z -= grad.z;
      g_i += 0.5 * s.e * v.by_i;
    }
    if (Split) atomicAdd(acc.atm_split + v.atom, s.e / 3.0);
  };

  for (int base = first; base < k; base += kWarpSize) {
    prepare(base + lane, tile[lane]);
    of_v[lane] = {{0.0, 0.0, 0.0}, 0.0, 0.0, 0.0};
    __syncwarp();
    // Rotate: at step s, lane l works on slot (l + s) mod 32, so the lanes of
    // a step touch distinct inner sites and can accumulate without atomics.
    for (int step = 0; step < kWarpSize; ++step) {
      const int t = (lane + step) & (kWarpSize - 1);
      const VSlot<M>& v = tile[t];
      if (u.valid && v.valid && base + t > a) {
        candidates += 1;
        const math::Vec3 duv{v.d.x - u.d.x, v.d.y - u.d.y, v.d.z - u.d.z};
        const double r2uv = math::norm2(duv);
        if (screened(r2uv, m.disp3_cutoff2)) {
          const double c6 = dot<M>(uu + v.species * kRefPad, v.w);
          if (u.weak || v.weak || fabs(c6) < m.atm_c6_floor) {
            c6_skipped += 1;
          } else {
            accepted += 1;
            const Side s = side(r2uv, m);
            const double back = rsqrt(fabs(c6));
            const double q = u.damp * v.damp * (pair_u[v.species].damp_atm * s.damp);
            const double fdmp = 1.0 / (1.0 + q);
            const double strength = u.strength * v.strength * (fabs(c6) * back * s.r3) * fdmp;
            const double ratio = 0.375 * u.inv_r2 * v.inv_r2 * s.r2;
            // with x, y and z the squares of the sides iu, iv and uv
            const double less = u.r2 - v.r2;
            const double pa = less + r2uv;            // x + z - y
            const double pb = (u.r2 + v.r2) - r2uv;   // x - z + y
            const double pc = r2uv - less;            // -x + z + y
            const double bc = pb * pc, ac = pa * pc, ab = pa * pb;
            const double angle = ratio * (bc * pa);
            const double e = fma(strength, angle, strength);
            of_u.e += e;
            if (Sides) of_v[t].e += e;
            if (Derivatives) {
              // dE/d(r^2) of a side is scale (dabc / d(r^2)) + rest / r^2; twice that is s
              const double two = 2.0 * strength;
              const double scale = two * ratio;
              const double rest = two * fma(1.0 + angle, half_alp3 * (1.0 - fdmp), fma(-2.5, angle, -1.5));
              const double all = bc + ac + ab;
              const double s_iu = fma(scale, fma(-2.0, ab, all), rest * u.inv_r2);
              const double s_iv = fma(scale, fma(-2.0, bc, all), rest * v.inv_r2);
              const double s_uv = fma(scale, fma(-2.0, ac, all), rest * s.r2);
              of_u.a += s_iu + s_uv;
              of_u.b.x = fma(s_uv, v.d.x, of_u.b.x);
              of_u.b.y = fma(s_uv, v.d.y, of_u.b.y);
              of_u.b.z = fma(s_uv, v.d.z, of_u.b.z);
              VSums& out = of_v[t];
              out.a += s_iv + s_uv;
              out.b.x = fma(s_uv, u.d.x, out.b.x);
              out.b.y = fma(s_uv, u.d.y, out.b.y);
              out.b.z = fma(s_uv, u.d.z, out.b.z);
              const double by_c6 = copysign(e * (back * back), c6);
              of_u.g = fma(by_c6, dot<M>(duu + v.species * kRefPad, v.w), of_u.g);
              out.g = fma(by_c6, dot<M>(uu + v.species * kRefPad, v.dw), out.g);
            }
          }
        }
      }
      __syncwarp();
    }
    if (Sides && tile[lane].valid && of_v[lane].e != 0.0) finish(tile[lane], of_v[lane]);
    __syncwarp();
  }
  const double energy = warp_sum(of_u.e);
  if (Sides && u.valid) finish(u, of_u);

  double* out = partials + 7 * local_item;
  if (lane == 0) {
    out[0] = energy;
    if (Split) atomicAdd(acc.atm_split + i, energy / 3.0);
  }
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
  const unsigned long long counts[3] = {warp_sum_u64(candidates), warp_sum_u64(accepted), warp_sum_u64(c6_skipped)};
  if (lane == 0) {
    for (int c = 0; c < 3; ++c) {
      if (counts[c] != 0) atomicAdd(counters + c, counts[c]);
    }
  }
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

template <int M>
void launch_atm_canonical_m(const GeometryView& g, const ModelView& m, const GraphView& graph,
                            const long long* item_prefix, long long item_begin, long long item_count,
                            const double* w, const double* dw, const ContractedView& cv,
                            const AccumView& acc, double* partials, unsigned long long* counters,
                            bool split, cudaStream_t stream) {
  const auto blocks = static_cast<unsigned>((item_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
#define VF_ATM_CANONICAL(D, SPLIT)                                                         \
  atm_canonical_kernel<M, D, SPLIT><<<blocks, kWarpBlock, 0, stream>>>(                    \
      g, m, graph, item_prefix, item_begin, item_count, w, dw, cv, acc, partials, counters)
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
                          const AccumView& acc, double* partials, unsigned long long* counters,
                          bool split_atoms, cudaStream_t stream) {
  if (g.n == 0 || item_count == 0) return;
  dispatch_max_nref(m.max_nref, [&](auto max_nref) {
    launch_atm_canonical_m<decltype(max_nref)::value>(g, m, graph, item_prefix, item_begin,
                                                      item_count, w, dw, cv, acc, partials,
                                                      counters, split_atoms, stream);
  });
  VF_LAUNCH_CHECK(stream);
  atm_reduce_kernel<<<(g.n + 127) / 128, 128, 0, stream>>>(item_prefix, g.n, item_begin, item_count,
                                                           partials, acc);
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
