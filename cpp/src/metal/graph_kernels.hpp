#pragma once
// Metal shader sources of the device graph (metal_graph.mm, #391): the cell-list neighbour search, the
// transposes of the engine's graph, and the geometry of an engine-owned graph (integer image shifts and cells).
//
// kGraph is compiled on its own (no fast-math). kGraphGeom is appended to the device-geometry library (kDevice
// with the spherical harmonics, metal_device.mm), because it evaluates the harmonics like k_geom.
//
// The pair test of the search is the geometry kernel's own expression: v = pos[r] - pos[s] + n @ cell from the
// unwrapped float32 positions and the final integer image shift n, so the r the engine computes is the r the
// search tested (both list directions of a pair see the same |v|).

namespace turbomace::metal_src {

inline const char* const kGraph = R"MSL(
#include <metal_stdlib>
using namespace metal;

// One row per system, the float32 image of turbomace::NlSys (neighbors._NLSYS) built on the host.
struct NlSysF {
  float cell[9];    // row-vector cell of the frame (identity if the system is not periodic)
  float cinv[9];    // frac = pos @ cinv
  float fmin[3];    // first bin edge along non-periodic axes (fractional coordinate)
  float fscale[3];  // bins per unit fractional coordinate along non-periodic axes
  int bin_off;      // first global bin id of the system
  int n[3];         // bins per axis
  int reach[3];     // neighbouring bins to scan on each side
  int periodic[3];
};

// status (int32): [0] error bits (1 nonfinite position, 2 periodic wrap overflows int32, 4 coincident atoms,
// 8 image shift overflows int32, 16 nonfinite wrapped position), [1] smallest receiver of a coincident pair
// (bad_j[i]: its smallest sender)

inline int floor_div(int a, int n) {
  int q = a / n;
  if ((a % n != 0) && ((a < 0) != (n < 0))) --q;
  return q;
}

kernel void k_g_fill(constant long& n [[buffer(0)]], device int* p [[buffer(1)]], constant int& v [[buffer(2)]],
                     uint gi [[thread_position_in_grid]]) {
  if (long(gi) < n) p[gi] = v;
}

// wrap atom i into the cell along periodic axes (the integer wrap is kept) and take a slot in its bin
kernel void k_nl_assign(constant long& N [[buffer(0)]], device const float* pos [[buffer(1)]],
                        device const int* sys [[buffer(2)]], device const NlSysF* tab [[buffer(3)]],
                        device int* bin_id [[buffer(4)]], device int* wrap [[buffer(5)]],
                        device atomic_int* bin_count [[buffer(6)]], device int* slot [[buffer(7)]],
                        device atomic_int* status [[buffer(8)]], uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= N) return;
  const NlSysF T = tab[sys[i]];
  const float p[3] = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
  int w[3] = {0, 0, 0}, b[3] = {0, 0, 0};
  bool ok = isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
  if (!ok) atomic_fetch_or_explicit(status, 1, memory_order_relaxed);
  for (int k = 0; k < 3 && ok; ++k) {
    float f = p[0] * T.cinv[k] + p[1] * T.cinv[3 + k] + p[2] * T.cinv[6 + k];
    if (!isfinite(f)) {
      atomic_fetch_or_explicit(status, 16, memory_order_relaxed);
      ok = false;
      break;
    }
    if (T.periodic[k]) {
      const float fl = floor(f);
      if (fl < -2147483648.0f || fl >= 2147483648.0f) {
        atomic_fetch_or_explicit(status, 2, memory_order_relaxed);
        f = 0.0f;
      } else {
        w[k] = int(fl);
        f -= fl;
      }
      b[k] = int(f * float(T.n[k]));
    } else {
      // clamp in floating point before the integer cast, including roundoff outside the box
      const float bin = (f - T.fmin[k]) * T.fscale[k];
      b[k] = int(fmin(fmax(bin, 0.0f), float(T.n[k] - 1)));
    }
    b[k] = min(max(b[k], 0), T.n[k] - 1);
  }
  if (!ok) w[0] = w[1] = w[2] = b[0] = b[1] = b[2] = 0;
  for (int k = 0; k < 3; ++k) wrap[3 * i + k] = w[k];
  const int bid = T.bin_off + (b[0] * T.n[1] + b[1]) * T.n[2] + b[2];
  bin_id[i] = bid;
  slot[i] = atomic_fetch_add_explicit(&bin_count[bid], 1, memory_order_relaxed);
}

// exclusive scan of in[0, n) into out[0, n] (out[n] the total) in one threadgroup of 1024 threads, a contiguous
// chunk per thread; the total is also written as a 64-bit value (the host rejects totals beyond int32)
kernel void k_g_scan(constant long& n [[buffer(0)]], device const int* in [[buffer(1)]], device int* out [[buffer(2)]],
                     device long* total [[buffer(3)]], uint t [[thread_position_in_threadgroup]],
                     uint bd [[threads_per_threadgroup]]) {
  threadgroup long part[1024];
  const long chunk = (n + long(bd) - 1) / long(bd);
  const long lo = min(long(t) * chunk, n), hi = min(lo + chunk, n);
  long s = 0;
  for (long k = lo; k < hi; ++k) s += in[k];
  part[t] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    long run = 0;
    for (uint u = 0; u < bd; ++u) {
      const long v = part[u];
      part[u] = run;
      run += v;
    }
    total[0] = run;
    out[n] = int(run);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = part[t];
  for (long k = lo; k < hi; ++k) {
    out[k] = int(s);
    s += in[k];
  }
}

// counting sort by key: out[ptr[key[e]] + slot[e]] = e (slots from atomics: the order inside a key is sorted
// afterwards by k_g_seg_sort, so the result is the stable sort)
kernel void k_g_count(constant long& n [[buffer(0)]], device const int* key [[buffer(1)]],
                      device atomic_int* count [[buffer(2)]], device int* slot [[buffer(3)]],
                      uint gi [[thread_position_in_grid]]) {
  if (long(gi) < n) slot[gi] = atomic_fetch_add_explicit(&count[key[gi]], 1, memory_order_relaxed);
}
kernel void k_g_place(constant long& n [[buffer(0)]], device const int* key [[buffer(1)]],
                      device const int* slot [[buffer(2)]], device const int* ptr [[buffer(3)]],
                      device int* out [[buffer(4)]], uint gi [[thread_position_in_grid]]) {
  if (long(gi) < n) out[ptr[key[gi]] + slot[gi]] = int(gi);
}
// sort every segment [ptr[s], ptr[s + 1]) ascending (insertion sort, one thread per segment: segments are bins
// of a few atoms or the edges of one sender)
kernel void k_g_seg_sort(constant long& nseg [[buffer(0)]], device const int* ptr [[buffer(1)]],
                         device int* v [[buffer(2)]], uint gi [[thread_position_in_grid]]) {
  if (long(gi) >= nseg) return;
  const int a = ptr[gi], b = ptr[gi + 1];
  for (int k = a + 1; k < b; ++k) {
    const int x = v[k];
    int m = k - 1;
    while (m >= a && v[m] > x) {
      v[m + 1] = v[m];
      --m;
    }
    v[m + 1] = x;
  }
}

// The neighbours of receiver r (atom i = recv_order[r], or r): every atom j and periodic image within the cutoff.
// One SIMD-group per receiver: the 32 lanes share its (2 reach + 1)^3 neighbouring bins round-robin. Count pass
// (fill == 0): counts[r]. Fill pass: lane by lane from starts[r] on, sender send_map[j] (or j), receiver r and image
// shift n with v = pos[i] - pos[j] + n @ cell, in search order (k_nl_rank sorts them).
struct PairCtx {
  int i, r, lane, mapped, self_inter;
  float rc;
  float pi[3];
  int wi[3], b[3];
  NlSysF T;
};

template <bool WRITE>
inline int lane_pairs(thread const PairCtx& c, device const float* pos, device const int* wrap,
                      device const int* order, device const int* bin_start, device const int* send_map, int out,
                      device int* snd, device int* rcv, device int* shift, device atomic_int* status,
                      device atomic_int* bad_j) {
  const int n0 = c.T.n[0], n1 = c.T.n[1], n2 = c.T.n[2];
  const int w0 = 2 * c.T.reach[0] + 1, w1 = 2 * c.T.reach[1] + 1, w2 = 2 * c.T.reach[2] + 1;
  const int n_off = w0 * w1 * w2;
  int cnt = 0;
  for (int o = c.lane; o < n_off; o += 32) {
    const int dc = o % w2 - c.T.reach[2];
    const int rest = o / w2;
    const int db = rest % w1 - c.T.reach[1];
    const int da = rest / w1 - c.T.reach[0];
    int q[3] = {0, 0, 0}, l0 = c.b[0] + da, l1 = c.b[1] + db, l2 = c.b[2] + dc;
    if (c.T.periodic[0]) {
      q[0] = floor_div(l0, n0);
      l0 -= q[0] * n0;
    } else if (l0 < 0 || l0 >= n0) {
      continue;
    }
    if (c.T.periodic[1]) {
      q[1] = floor_div(l1, n1);
      l1 -= q[1] * n1;
    } else if (l1 < 0 || l1 >= n1) {
      continue;
    }
    if (c.T.periodic[2]) {
      q[2] = floor_div(l2, n2);
      l2 -= q[2] * n2;
    } else if (l2 < 0 || l2 >= n2) {
      continue;
    }
    const int cell_id = c.T.bin_off + (l0 * n1 + l1) * n2 + l2;
    for (int t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int j = order[t];
      // image shift of the unwrapped positions: sender j seen at image q of its wrapped position
      long nl[3];
      bool over = false;
      for (int k = 0; k < 3; ++k) {
        nl[k] = long(wrap[3 * j + k]) - long(c.wi[k]) - long(q[k]);
        over = over || nl[k] < -2147483648L || nl[k] > 2147483647L;
      }
      if (over) {
        atomic_fetch_or_explicit(status, 8, memory_order_relaxed);
        continue;
      }
      const int n[3] = {int(nl[0]), int(nl[1]), int(nl[2])};
      const bool self = j == c.i && n[0] == 0 && n[1] == 0 && n[2] == 0;
      if (self && !c.self_inter) continue;
      float v[3];
      for (int k = 0; k < 3; ++k) {
        const float sh = float(n[0]) * c.T.cell[k] + float(n[1]) * c.T.cell[3 + k] + float(n[2]) * c.T.cell[6 + k];
        v[k] = c.pi[k] - pos[3 * j + k] + sh;
      }
      const float len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      if (!(len < c.rc)) continue;
      if (!self && v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f) {
        atomic_fetch_or_explicit(status, 4, memory_order_relaxed);
        atomic_fetch_min_explicit(status + 1, c.i, memory_order_relaxed);
        atomic_fetch_min_explicit(bad_j + c.i, j, memory_order_relaxed);
        continue;
      }
      if (WRITE) {
        const int k = out + cnt;
        snd[k] = c.mapped ? send_map[j] : j;
        rcv[k] = c.r;
        shift[3 * k] = n[0];
        shift[3 * k + 1] = n[1];
        shift[3 * k + 2] = n[2];
      }
      ++cnt;
    }
  }
  return cnt;
}

kernel void k_nl_pairs(constant long& N [[buffer(0)]], constant int& fill [[buffer(1)]],
                       device const float* pos [[buffer(2)]], device const int* sys [[buffer(3)]],
                       device const NlSysF* tab [[buffer(4)]], device const int* bin_id [[buffer(5)]],
                       device const int* wrap [[buffer(6)]], device const int* order [[buffer(7)]],
                       device const int* bin_start [[buffer(8)]], constant float& rc [[buffer(9)]],
                       constant int& self_inter [[buffer(10)]], constant int& mapped [[buffer(11)]],
                       device const int* recv_order [[buffer(12)]], device const int* send_map [[buffer(13)]],
                       device int* counts [[buffer(14)]], device const int* starts [[buffer(15)]],
                       device int* snd [[buffer(16)]], device int* rcv [[buffer(17)]], device int* shift [[buffer(18)]],
                       device atomic_int* status [[buffer(19)]], device atomic_int* bad_j [[buffer(20)]],
                       uint gi [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const long r = long(gi / 32);
  if (r >= N) return;  // the whole SIMD-group leaves together
  PairCtx c;
  c.r = int(r);
  c.i = mapped ? recv_order[r] : int(r);
  c.lane = int(lane);
  c.mapped = mapped;
  c.self_inter = self_inter;
  c.rc = rc;
  c.T = tab[sys[c.i]];
  int lb = bin_id[c.i] - c.T.bin_off;
  c.b[2] = lb % c.T.n[2];
  lb /= c.T.n[2];
  c.b[1] = lb % c.T.n[1];
  c.b[0] = lb / c.T.n[1];
  for (int k = 0; k < 3; ++k) {
    c.pi[k] = pos[3 * c.i + k];
    c.wi[k] = wrap[3 * c.i + k];
  }
  const int mine = lane_pairs<false>(c, pos, wrap, order, bin_start, send_map, 0, snd, rcv, shift, status, bad_j);
  if (!fill) {
    const int total = simd_sum(mine);
    if (lane == 0) counts[r] = total;
    return;
  }
  const int before = simd_prefix_exclusive_sum(mine);
  lane_pairs<true>(c, pos, wrap, order, bin_start, send_map, starts[r] + before, snd, rcv, shift, status, bad_j);
}

// The fill pass writes each receiver's edges in search order (bins); this puts them in ascending (sender, image
// shift), an order that does not depend on the bins the atoms fell into, so a graph rebuilt at other positions (a
// restart, another skin rebuild) sums the edges both graphs hold in the same order. One thread per edge: its rank
// among its receiver's edges (the keys are distinct), then a scatter from the search-order copy (tsnd, tshift).
kernel void k_nl_rank(constant long& E [[buffer(0)]], device const int* starts [[buffer(1)]],
                      device const int* rcv [[buffer(2)]], device const int* tsnd [[buffer(3)]],
                      device const int* tshift [[buffer(4)]], device int* snd [[buffer(5)]],
                      device int* shift [[buffer(6)]], uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  const int r = rcv[e], a = starts[r], b = starts[r + 1];
  const int ks = tsnd[e], k0 = tshift[3 * e], k1 = tshift[3 * e + 1], k2 = tshift[3 * e + 2];
  int rank = 0;
  for (int m = a; m < b; ++m) {
    const int ms = tsnd[m], m0 = tshift[3 * m], m1 = tshift[3 * m + 1], m2 = tshift[3 * m + 2];
    rank += ms != ks ? ms < ks : m0 != k0 ? m0 < k0 : m1 != k1 ? m1 < k1 : m2 < k2;
  }
  const int d = a + rank;
  snd[d] = ks;
  shift[3 * d] = k0;
  shift[3 * d + 1] = k1;
  shift[3 * d + 2] = k2;
}

// edges of the system lists (k_sys_virial): node j's edges [row_ptr[j], row_ptr[j + 1]) from base[j] on
kernel void k_g_sys_edges(constant long& N [[buffer(0)]], device const int* row_ptr [[buffer(1)]],
                          device const int* base [[buffer(2)]], device int* out [[buffer(3)]],
                          uint gi [[thread_position_in_grid]]) {
  if (long(gi) >= N) return;
  const int a = row_ptr[gi], b = row_ptr[gi + 1], o = base[gi] - a;
  for (int e = a; e < b; ++e) out[o + e] = e;
}
)MSL";

// Appended to the device-geometry library (after the spherical harmonics): k_geom of an engine-owned graph.
// The shift of internal edge e is img[e] @ cells[system of its receiver], formed as in the search's pair test.
// Geometry that cannot be evaluated (a nonfinite or zero displacement, or a radius whose inverse overflows) is
// replaced by a safe edge at r_safe (beyond every cutoff: the ops give it no weight) and its smallest edge id is
// recorded in bad[0], a nonfinite position's smallest atom in bad[1] (k_geom_pos); the host then raises the
// message of its own validation for that edge or atom.
inline const char* const kGraphGeom = R"MSL(
kernel void k_geom_img(constant long& E [[buffer(0)]], constant int& L [[buffer(1)]], constant int& nY [[buffer(2)]],
                       device const float* pos [[buffer(3)]], device const float* cells [[buffer(4)]],
                       device const int* node_perm [[buffer(5)]], device const int* node_sys [[buffer(6)]],
                       device const int* snd [[buffer(7)]], device const int* rcv [[buffer(8)]],
                       device const int* img [[buffer(9)]], device float* vec [[buffer(10)]],
                       device float* unit [[buffer(11)]], device float* rbuf [[buffer(12)]], device float* Y [[buffer(13)]],
                       device atomic_int* bad [[buffer(14)]], constant float& r_safe [[buffer(15)]],
                       uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  const int s = node_perm[snd[e]], t = node_perm[rcv[e]];
  device const float* c = cells + 9 * node_sys[rcv[e]];
  const int n[3] = {img[3 * e], img[3 * e + 1], img[3 * e + 2]};
  float v[3];
  for (int k = 0; k < 3; ++k) {
    const float sh = float(n[0]) * c[k] + float(n[1]) * c[3 + k] + float(n[2]) * c[6 + k];
    v[k] = pos[3 * t + k] - pos[3 * s + k] + sh;
  }
  float len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  float inv = len > 0 ? 1.0f / len : 0.0f;
  if (!(isfinite(len) && len > 0 && isfinite(inv))) {
    atomic_fetch_min_explicit(bad, int(e), memory_order_relaxed);
    v[0] = r_safe;
    v[1] = v[2] = 0.0f;
    len = r_safe;
    inv = 1.0f / r_safe;
  }
  for (int k = 0; k < 3; ++k) {
    vec[3 * e + k] = v[k];
    unit[3 * e + k] = v[k] * inv;
  }
  rbuf[e] = len;
  float Yl[49];
  turbomace::sph::eval<float>(L, v[0] * inv, v[1] * inv, v[2] * inv, Yl);
  for (int k = 0; k < nY; ++k) Y[e * nY + k] = Yl[k];
}

kernel void k_geom_pos(constant long& N [[buffer(0)]], device const float* pos [[buffer(1)]],
                       device atomic_int* bad [[buffer(2)]], uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= N) return;
  if (!(isfinite(pos[3 * i]) && isfinite(pos[3 * i + 1]) && isfinite(pos[3 * i + 2])))
    atomic_fetch_min_explicit(bad + 1, int(i), memory_order_relaxed);
}
)MSL";

}  // namespace turbomace::metal_src
