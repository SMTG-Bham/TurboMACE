// Spline tables built on the GPU (TM_TABLE_DEVICE=1). Included by cuda_radial.cu inside its anonymous namespace
// (both precisions; everything here is float64).
//
// RadialOp::prepare_tables (radial_prepare.cpp) builds the tables on the host: the radial MLP evaluated by OpenBLAS in
// OpenMP tasks for the column scale, the interval search and the fill, then CRadial::prepare interleaves the rows into
// the device layout and uploads them (MACE-OMAT-0 medium, three elements: about 0.5 s on 16 cores, most of a warm first
// call). TableDevice runs the same algorithm with the MLP, the search's error measure, the coefficients and the
// stored-table error on the device: every evaluation of a level, of the fill or of the test points is one batch of
// rows (cuBLAS DGEMMs and the kernels below), the coefficients go straight into the device layout, and only the
// per-task errors and per-column maxima come back to the host, which keeps the decisions (the level-synchronous
// powers of two, the 5/8, 3/4, 7/8 steps, the cap at 4096, the column scale, the memory budget and the notices) in the
// order and with the rules of the host build. It mirrors the host default path: per-pair grids (TM_PAIR_GRID),
// TM_GRID_STEPS, TM_PAIR_DEDUP, TM_PAIR_SEGS; the host-only switches (TM_TABLE_LEVEL, TM_TABLE_BATCH, TM_GRID_NEIGHBOUR,
// TM_TABLE_PAR) do not apply, and unchanged per-pair grids can reuse device rows after the search.
//
// Not bit-identical to the host build: the MLP's sums run in another order (cuBLAS against OpenBLAS) and the device's
// exp/sin/tanh/pow round differently from glibc's, so the table values differ at rounding level, and a segment whose
// sampled error lies within that rounding of spline_tol can choose another interval count. The host build stays the
// fallback. TM_GRID_STEPS=2 also tests an intermediate single-pair grid on SM100 for fp64 MPA-0 (#807).
// Mode 3 tries a fixed interval budget and a nonuniform distance map on SM100.
// SM80 and SM86 try the same checked map by default for an unsplit fp32 Agnesi table.
// tests/backends/cuda/test_cuda_table_device.py compares the two builds.

// Each adaptive segment can only grow from its current trial. The smallest
// subsequent refinement tests 5/8 of an accepted count of at least eight.
// A shared grid is stored once per pair. Equality still fits the budget.
inline bool tb_cubic_over_budget(const std::vector<int32_t>& counts, bool fine_steps,
                                 int64_t copies, int64_t row_bytes, int64_t budget) {
  int64_t minimum = 0;
  for (int32_t n : counts) minimum += fine_steps && n >= 8 ? 5 * n / 8 : n;
  return copies > 0 && minimum > budget / row_bytes / copies;
}

struct TbBasis {
  int basis, n_basis, cut_p, transform, apply_cutoff;
  double prefactor, gcoeff, cut_rmax, tq, tp, ta, talpha;
  const double* bw;
  const double* radii;
};

__device__ __forceinline__ double tb_act(int fn, double x) {  // act_f (ops_common.hpp)
  switch (fn) {
    case 1: return x / (1.0 + exp(-x));
    case 2: return tanh(x);
    case 3: return fabs(x);
    case 4: return 1.0 / (1.0 + exp(-x));
    default: return x;
  }
}
__device__ __forceinline__ double tb_dact(int fn, double x) {  // act_df
  switch (fn) {
    case 1: {
      const double s = 1.0 / (1.0 + exp(-x));
      return s * (1.0 + x * (1.0 - s));
    }
    case 2: {
      const double t = tanh(x);
      return 1.0 - t * t;
    }
    case 3: return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0);
    case 4: {
      const double s = 1.0 / (1.0 + exp(-x));
      return s * (1.0 - s);
    }
    default: return 1.0;
  }
}
__device__ __forceinline__ double tb_wsum(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ double tb_wmax(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ double tb_inf() { return __longlong_as_double(0x7ff0000000000000LL); }
// RadialOp::scaled_error
__device__ __forceinline__ double tb_scaled(double difference, double scale) {
  if (!isfinite(difference) || !isfinite(scale)) return tb_inf();
  if (scale == 0) return difference == 0 ? 0.0 : tb_inf();
  return fabs(difference) / scale;
}
// max of non-negative doubles (+inf included) through their bit patterns
__device__ __forceinline__ void tb_atomic_max(double* a, double v) {
  atomicMax(reinterpret_cast<unsigned long long*>(a), static_cast<unsigned long long>(__double_as_longlong(v)));
}
// block-wide max into *a (blockDim.x a multiple of 32, at most 1024)
__device__ __forceinline__ void tb_block_max(double* a, double v) {
  __shared__ double part[32];
  v = tb_wmax(v);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) part[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = lane < int(blockDim.x >> 5) ? part[lane] : 0.0;
    v = tb_wmax(v);
    if (lane == 0) tb_atomic_max(a, v);
  }
}

// layer input of n rows (RadialOp::exact_rows): basis of the transformed distance with the cutoff when the basis
// carries it, then the pair inputs; values in rows [0, n), d/dr in rows [n, 2 n) (width w); cut and dcut per row
__global__ void k_tb_in(int64_t n, TbBasis B, const double* __restrict__ r, const int32_t* __restrict__ sp,
                        const int32_t* __restrict__ tp, int pw, const double* __restrict__ src,
                        const double* __restrict__ tgt, int w, double* __restrict__ X, double* __restrict__ cut,
                        double* __restrict__ dcut) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double ri = r[i];
  const int s = sp[i], t = tp[i];
  double c, dc;
  d_poly_cutoff(ri, B.cut_rmax, B.cut_p, c, dc);
  double x = ri, dx = 1;
  if (B.transform == 1) {
    const double r0 = 0.5 * (B.radii[s] + B.radii[t]), u = ri / r0;
    const double A = B.ta * pow(u, B.tq), Bq = 1 + pow(u, B.tq - B.tp);
    const double dA = B.ta * B.tq * pow(u, B.tq - 1) / r0;
    const double dB = (B.tq - B.tp) * pow(u, B.tq - B.tp - 1) / r0;
    const double f = A / Bq, df = (dA * Bq - A * dB) / (Bq * Bq);
    x = 1 / (1 + f);
    dx = -df * x * x;
  } else if (B.transform == 2) {
    const double r0 = B.radii[s] + B.radii[t];
    const double p0 = 0.75 * r0, p1 = (4.0 / 3.0) * r0, m = 0.5 * (p0 + p1);
    const double al = B.talpha / (p1 - p0), th = tanh(al * (ri - m)), sx = 0.5 * (1 + th);
    x = p0 + (ri - p0) * sx;
    dx = sx + (ri - p0) * 0.5 * al * (1 - th * th);
  }
  double* h = X + i * w;
  double* d = X + (n + i) * w;
  const int nb = B.n_basis;
  if (B.basis == 0) {
    for (int k = 0; k < nb; ++k) {
      const double bw = B.bw[k], wx = bw * x;
      if (fabs(wx) < 1e-6) {
        h[k] = B.prefactor * bw * (1 - wx * wx / 6);
        d[k] = B.prefactor * bw * (-bw * wx / 3);
      } else {
        h[k] = B.prefactor * sin(wx) / x;
        d[k] = B.prefactor * (bw * cos(wx) * x - sin(wx)) / (x * x);
      }
    }
  } else if (B.basis == 1) {
    for (int k = 0; k < nb; ++k) {
      const double dd = x - B.bw[k];
      h[k] = exp(B.gcoeff * dd * dd);
      d[k] = 2 * B.gcoeff * dd * h[k];
    }
  } else {
    double T0 = 1, T1 = x, U0 = 1, U1 = 2 * x;
    for (int k = 1; k <= nb; ++k) {
      h[k - 1] = T1;
      d[k - 1] = double(k) * U0;
      const double T2 = 2 * x * T1 - T0, U2 = 2 * x * U1 - U0;
      T0 = T1;
      T1 = T2;
      U0 = U1;
      U1 = U2;
    }
  }
  for (int k = 0; k < nb; ++k) {
    const double b = h[k], db = d[k] * dx;
    if (B.apply_cutoff) {
      h[k] = b * c;
      d[k] = db * c + b * dc;
    } else {
      d[k] = db;
    }
  }
  for (int k = 0; k < pw; ++k) {  // pair inputs: constant in r
    h[nb + k] = src[s * pw + k];
    h[nb + pw + k] = tgt[t * pw + k];
    d[nb + k] = d[nb + pw + k] = 0;
  }
  cut[i] = c;
  dcut[i] = dc;
}
// bias, LayerNorm and activation of one layer with their forward-mode derivatives (RadialOp::rex_layer), in place on
// value rows Z (stride ldz) and derivative rows dZ (stride lddz); one warp per row
__global__ void k_tb_layer(int64_t n, int wo, const double* __restrict__ b, const double* __restrict__ lg,
                           const double* __restrict__ lb, double eps, double cst, int act, double* Z, int64_t ldz,
                           double* dZ, int64_t lddz) {
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (i >= n) return;
  double* z = Z + i * ldz;
  double* dz = dZ + i * lddz;
  if (b)
    for (int o = lane; o < wo; o += 32) z[o] += b[o];
  if (lg) {
    double mu = 0, dmu = 0;
    for (int o = lane; o < wo; o += 32) {
      mu += z[o];
      dmu += dz[o];
    }
    mu = tb_wsum(mu) / wo;
    dmu = tb_wsum(dmu) / wo;
    double var = 0, cov = 0;
    for (int o = lane; o < wo; o += 32) {
      const double c = z[o] - mu;
      var += c * c;
      cov += c * (dz[o] - dmu);
    }
    var = tb_wsum(var) / wo;
    cov = tb_wsum(cov) / wo;
    const double inv = 1 / sqrt(var + eps);
    for (int o = lane; o < wo; o += 32) {
      const double xh = (z[o] - mu) * inv;
      dz[o] = ((dz[o] - dmu) * inv - xh * cov * inv * inv) * lg[o];
      z[o] = xh * lg[o] + lb[o];
    }
  }
  if (act >= 0)
    for (int o = lane; o < wo; o += 32) {
      dz[o] = cst * tb_dact(act, z[o]) * dz[o];
      z[o] = cst * tb_act(act, z[o]);
    }
}
// a group's columns written from its last activation (when the last layer did not write them)
__global__ void k_tb_copy(int64_t n, int w, int ncol, int64_t col, int64_t ldo, const double* __restrict__ X,
                          double* __restrict__ Y, double* __restrict__ D) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n * ncol) return;
  const int64_t e = i / ncol, o = i % ncol;
  Y[e * ldo + col + o] = X[e * w + o];
  D[e * ldo + col + o] = X[(n + e) * w + o];
}
// post tanh(x^2), the output cutoff (when the basis carries none), zero past the cutoff
__global__ void k_tb_post(int64_t n, int ncol, int64_t col, int64_t ldo, int post, int apply_cutoff, double r_cut,
                          const double* __restrict__ r, const double* __restrict__ cut, const double* __restrict__ dcut,
                          double* __restrict__ Y, double* __restrict__ D) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n * ncol) return;
  const int64_t e = i / ncol, o = i % ncol;
  double* v = Y + e * ldo + col + o;
  double* dv = D + e * ldo + col + o;
  if (r[e] >= r_cut) {
    *v = *dv = 0;
    return;
  }
  double a = *v, da = *dv;
  if (post == 1) {
    const double tt = tanh(a * a);
    da = (1 - tt * tt) * 2 * a * da;
    a = tt;
  }
  if (!apply_cutoff) {
    const double c = cut[e], dc = dcut[e];
    da = da * c + a * dc;
    a = a * c;
  }
  *v = a;
  *dv = da;
}
// column maxima of |Y| over rows [k * m, (k + 1) * m) for table k (block k)
__global__ void k_tb_colmax(int64_t m, int64_t n_out, const double* __restrict__ Y, double* __restrict__ cm) {
  const int64_t k = blockIdx.x;
  for (int64_t c = threadIdx.x; c < n_out; c += blockDim.x) {
    double v = 0;
    for (int64_t i = 0; i < m; ++i) {
      const double a = fabs(Y[(k * m + i) * n_out + c]);
      v = v < a ? a : v;  // std::max(v, a): a NaN is ignored
    }
    cm[k * n_out + c] = v;
  }
}
// Three cubic test rows follow right. Quintics insert the midpoint before four tests.
// Adjacent intervals of one task can share their common knot.
struct TbIv {
  double hh;
  int32_t left, right;
  int32_t task, tmask;  // tmask bit j: test point j counts (r0 + kTs[j] hh >= rmin)
};
template <bool Quintic>
__device__ __forceinline__ double tb_meas(const double*, double, double, double, double);
// Pack one cubic into 128 bits. Keep 47 and 39 high bits of the two
// leading doubles, then 25 and 17 high bits of the two trailing floats.
// Those of c take the place of the low bits of b, and those of d the low
// bits of a (DSpline::low_cd). The kernels read a and b with them, so a
// and b are rounded to the nearest doubles that end in these bits.
// Round d first. With residual ed, c += 1.5 ed cancels the derivative's
// odd part about t=1/2. The least-squares linear fit to ec t² + ed t³
// on [0,1] has slope ec + 0.9 ed. After rounding this slope, transfer
// the remaining mean residual to a. Check the stored polynomial below.
__device__ __forceinline__ void tb_compact(double* cf) {
  auto keep = [](double x, int discard, double low) {
    const long long bits = __double_as_longlong(x), sign = bits & (1ll << 63);
    const long long end = __float_as_uint(float(low)) >> (32 - discard);
    const long long n = (bits ^ sign) + (1ll << (discard - 1)) - end;
    return __longlong_as_double(sign | (n > 0 ? n >> discard << discard : 0) | end);
  };
  auto keep_float = [](double x, int discard) {
    const unsigned n = __float_as_uint(float(x)) + (1u << (discard - 1));
    return double(__uint_as_float(n & (~0u << discard)));
  };
  const double d = keep_float(cf[3], 15), ed = cf[3] - d;
  const double c = keep_float(cf[2] + 1.5 * ed, 7), ec = cf[2] - c;
  const double b = keep(cf[1] + ec + 0.9 * ed, 25, c), eb = cf[1] - b;
  cf[0] = keep(cf[0] + 0.5 * eb + ec / 3. + 0.25 * ed, 17, d);
  cf[1] = b;
  cf[2] = c;
  cf[3] = d;
}
// the search's error of each sampled interval, max-reduced into terr[task] (block per interval)
template <bool Quintic>
__global__ void k_tb_seg_err(int64_t n_out, const TbIv* __restrict__ iv, const double* __restrict__ Y,
                             const double* __restrict__ D, const double* __restrict__ colmax, double* __restrict__ terr, int begin, int end) {
  const int64_t q = blockIdx.x;
  const TbIv v = iv[q];
  const int64_t lo = v.left * n_out, hi = v.right * n_out;
  const double hh = v.hh;
  const double ts[3] = {0.25, 0.5, 0.75};
  double err = 0;
  for (int64_t c = threadIdx.x; c < n_out; c += blockDim.x) {
    const double A = Y[lo + c], m1 = hh * D[hi + c], B = hh * D[lo + c], y1 = Y[hi + c];
    if constexpr (Quintic) {
      const double points[] = {0.1, 0.2, 0.8, 0.9};
      const int64_t mid = hi + n_out + c;
      double cf[6];
      RadialOp::quintic_coefs(A, Y[mid], y1, B, hh * D[mid], m1, cf);
      for (int j = 0; j < 4; ++j) {
        if (!(v.tmask >> j & 1)) continue;
        const double t = points[j];
        const int64_t test = mid + (j + 1) * n_out;
        err = fmax(err, tb_scaled(RadialOp::quintic_val(cf, 1, t) - Y[test], colmax[c]));
        err = fmax(err, tb_scaled(0.1 * (RadialOp::quintic_der(cf, 1, t) / hh - D[test]), colmax[c]));
      }
      continue;
    }
    const double C = 3 * (y1 - A) - 2 * B - m1, Dd = 2 * (A - y1) + B + m1;
    if (DSpline::record_bytes(begin) == 16 && c >= begin && c < end && v.tmask) {
      double cf[4] = {A, B, C, Dd};
      tb_compact(cf);
      if (v.tmask == 7) err = fmax(err, tb_scaled(tb_meas<false>(cf, 0, hh, A, D[lo + c]), colmax[c]));
      err = fmax(err, tb_scaled(tb_meas<false>(cf, 1, hh, y1, D[hi + c]), colmax[c]));
      for (int k = 0; k < 3; ++k) {
        if (!(v.tmask >> k & 1)) continue;
        const long long idx = hi + (1 + k) * n_out + c;
        err = fmax(err, tb_scaled(tb_meas<false>(cf, ts[k], hh, Y[idx], D[idx]), colmax[c]));
      }
    }
    for (int j = 0; j < 3; ++j) {
      if (!(v.tmask >> j & 1)) continue;
      const double t = ts[j];
      const double val = A + t * (B + t * (C + t * Dd));
      const double dv = (B + t * (2 * C + 3 * t * Dd)) / hh;
      err = fmax(err, tb_scaled(val - Y[hi + (1 + j) * n_out + c], colmax[c]));
      err = fmax(err, tb_scaled(0.1 * (dv - D[hi + (1 + j) * n_out + c]), colmax[c]));
    }
  }
  tb_block_max(terr + v.task, err);
}
// device row index of coefficient k of column c in table row q (CRadial::prepare's dix)
__device__ __forceinline__ int64_t tb_dix(int64_t q, int64_t c, int k, int64_t no, int planes) {
  return planes ? q * 4 * no + (k >> 1) * 2 * no + c * 2 + (k & 1) : (q * no + c) * 4 + k;
}
// |difference| for the stored-table error: the value and the 0.1 A derivative, infinite when not finite
template <bool Quintic>
__device__ __forceinline__ double tb_meas(const double* cf, double tq, double hh, double y, double d) {
  const double kInf = tb_inf(), kMax = 1.7976931348623157e308;
  const double v = Quintic ? RadialOp::quintic_val(cf, 1, tq) : cf[0] + tq * (cf[1] + tq * (cf[2] + tq * cf[3]));
  const double dv = Quintic ? RadialOp::quintic_der(cf, 1, tq) / hh : (cf[1] + tq * (2 * cf[2] + 3 * tq * cf[3])) / hh;
  const double a1 = fabs(v - y), a2 = fabs(0.1 * (dv - d));
  const double m1 = a1 <= kMax ? a1 : kInf, m2 = a2 <= kMax ? a2 : kInf;
  return m1 > m2 ? m1 : m2;
}
// an interval of the fill: table row q, its knots at rows k0 and k0 + 1 of the batch, which of its ends to measure
struct TbFill {
  int64_t q, k0;
  double hh;
  int32_t midpoint;
  int32_t emask, pair;  // bit 0: measure at t = 0, bit 1: at t = 1 (the end lies in [rmin, r_max))
};
// coefficients of each interval into the device table (float-rounded for the measure when store_float), and the
// stored error at both ends: per-column maxima into colerr (block per kTbPer intervals)
constexpr int kTbPer = 16;
template <class T, bool Quintic>
__global__ void k_tb_fill(int64_t n_iv, int64_t n_out, int64_t pitch, const TbFill* __restrict__ fl, const double* __restrict__ Y,
                          const double* __restrict__ D, T* __restrict__ table, int planes, int lo, int hi, double* __restrict__ colerr) {
  const int64_t q0 = int64_t(blockIdx.x) * kTbPer, q1 = min(q0 + kTbPer, n_iv);
  for (int64_t c = threadIdx.x; c < n_out; c += blockDim.x) {
    double m = 0;
    for (int64_t q = q0; q < q1; ++q) {
      const TbFill f = fl[q];
      if (q > q0 && f.pair != fl[q - 1].pair) {
        tb_atomic_max(colerr + fl[q - 1].pair * n_out + c, m);
        m = 0;
      }
      const double A = Y[f.k0 * n_out + c], d0 = D[f.k0 * n_out + c];
      const double B = Y[(f.k0 + 1) * n_out + c], d1 = D[(f.k0 + 1) * n_out + c];
      const double m0 = f.hh * d0, m1 = f.hh * d1;
      double cf[6] = {A, m0, 3 * (B - A) - 2 * m0 - m1, 2 * (A - B) + m0 + m1};
      if constexpr (Quintic) {
        const int64_t mid = f.midpoint * n_out + c;
        RadialOp::quintic_coefs(A, Y[mid], B, m0, f.hh * D[mid], m1, cf);
        for (int k = 0; k < 6; ++k) {
          const T s = T(cf[k]);
          table[(f.q * pitch + c) * 6 + k] = s;
          cf[k] = double(s);
        }
      } else if (DSpline::record_bytes(lo) == 16 && c >= lo && c < hi) {
        tb_compact(cf);
        if (!isfinite(cf[0]) || !isfinite(cf[1]) || !isfinite(cf[2]) || !isfinite(cf[3])) m = INFINITY;
        T* row = table + f.q * (4 * pitch - DSpline::saved(lo, hi));
        reinterpret_cast<double2*>(row)[c] = make_double2(cf[0], cf[1]);
      } else if (c >= lo && c < hi) {
        // Match the original derivative at t=3/4 before rounding d.
        // Since p'(t) = b + 2ct + 3dt^2, compensate the rounded c
        // by 2/(3t) of the residual at this interior test point.
        cf[3] += (cf[2] - double(float(cf[2]))) * (8.0 / 9.0);
        cf[2] = double(float(cf[2]));
        cf[3] = double(float(cf[3]));
        T* row = table + f.q * (4 * pitch - DSpline::saved(lo, hi));
        row[2 * c] = T(cf[0]);
        row[2 * c + 1] = T(cf[1]);
        *reinterpret_cast<float2*>(row + 2 * pitch + lo + c) = make_float2(float(cf[2]), float(cf[3]));
      } else for (int k = 0; k < 4; ++k) {
        const T s = T(cf[k]);
        table[tb_dix(f.q, c, k, pitch, planes) - f.q * DSpline::saved(lo, hi) - (c >= hi && k >= 2 ? DSpline::saved(lo, hi) : 0)] = s;
        cf[k] = double(s);  // the stored coefficient (prepare_tables: real(float(cf)) when store_float)
      }
      if (f.emask & 1) m = fmax(m, tb_meas<Quintic>(cf, 0.0, f.hh, A, d0));
      if (f.emask & 2) m = fmax(m, tb_meas<Quintic>(cf, 1.0, f.hh, B, d1));
    }
    tb_atomic_max(colerr + fl[q1 - 1].pair * n_out + c, m);
  }
}
// a sampled test point of the fill: table row q, t in the interval, its row i of the batch
struct TbTest {
  int64_t q;
  double tq, hh;
  int64_t pair;
};
template <class T, bool Quintic>
__global__ void k_tb_test(int64_t n_pt, int64_t n_out, int64_t pitch, const TbTest* __restrict__ pt, const double* __restrict__ Y,
                          const double* __restrict__ D, const T* __restrict__ table, int planes, int lo, int hi,
                          double* __restrict__ colerr) {
  const int64_t p0 = int64_t(blockIdx.x) * kTbPer, p1 = min(p0 + kTbPer, n_pt);
  for (int64_t c = threadIdx.x; c < n_out; c += blockDim.x) {
    double m = 0;
    for (int64_t p = p0; p < p1; ++p) {
      const TbTest t = pt[p];
      if (p > p0 && t.pair != pt[p - 1].pair) {
        tb_atomic_max(colerr + pt[p - 1].pair * n_out + c, m);
        m = 0;
      }
      double cf[6];
      if constexpr (Quintic) {
        for (int k = 0; k < 6; ++k) cf[k] = double(table[(t.q * pitch + c) * 6 + k]);
      } else if (DSpline::record_bytes(lo) == 16 && c >= lo && c < hi) {
        const T* row = table + t.q * (4 * pitch - DSpline::saved(lo, hi));
        const double2 ab = reinterpret_cast<const double2*>(row)[c];
        const float2 cd = DSpline::low_cd(ab);
        cf[0] = ab.x; cf[1] = ab.y; cf[2] = cd.x; cf[3] = cd.y;
      } else if (c >= lo && c < hi) {
        const T* row = table + t.q * (4 * pitch - DSpline::saved(lo, hi));
        const auto cd = *reinterpret_cast<const float2*>(row + 2 * pitch + lo + c);
        cf[0] = row[2 * c]; cf[1] = row[2 * c + 1];
        cf[2] = cd.x; cf[3] = cd.y;
      } else {
        for (int k = 0; k < 4; ++k)
          cf[k] = double(table[tb_dix(t.q, c, k, pitch, planes) - t.q * DSpline::saved(lo, hi) - (c >= hi && k >= 2 ? DSpline::saved(lo, hi) : 0)]);
      }
      m = fmax(m, tb_meas<Quintic>(cf, t.tq, t.hh, Y[p * n_out + c], D[p * n_out + c]));
    }
    tb_atomic_max(colerr + pt[p1 - 1].pair * n_out + c, m);
  }
}

// Radial table products of medium MP-0 and MPA-0. The general GEMM library
// kernels take time to load on SM100, and on SM80 they round the rows of a
// small batch in another way.
__global__ void k_tb_input_product(int m, int n, const double* __restrict__ a,
                                   const double* __restrict__ b, double* __restrict__ c, int ldc) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int row = i / n, col = i % n;
  if (row >= m) return;
  a += row * 10;
  double t = 0;
  if (n == 1) {
    // The scalar density projection is a matrix-vector product. Use
    // three short partial sums to preserve its observed SM100 rounding.
    double part[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int p = 3 * j;
      const double x = __fma_rn(a[p + 1], b[p + 1], __dmul_rn(a[p], b[p]));
      part[j] = __fma_rn(a[p + 2], b[p + 2], x);
    }
    t = (part[0] + part[2]) + (part[1] + __dmul_rn(a[9], b[9]));
  } else {
    #pragma unroll
    for (int j = 0; j < 10; ++j) t = __fma_rn(a[j], b[j * n + col], t);
  }
  c[row * ldc + col] = t;
}

// The product uses a 16 by 32 tile. Each warp writes four rows. K: the inner width, 0 for any k. The numbers of a row
// do not depend on the other rows, which a library product does not promise.
template <int K>
__global__ void k_tb_product(int m, int n, int k, const double* __restrict__ a,
                             const double* __restrict__ b, double* __restrict__ c, int ldc) {
  const int w = K ? K : k;
  const int x = threadIdx.x, y = threadIdx.y;
  const int col = blockIdx.x * 32 + x, row = blockIdx.y * 16 + y;
  __shared__ double sa[16][9];
  __shared__ double sb[8][32];
  double r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  #pragma unroll 1
  for (int p = 0; p < w; p += 8) {
    const int i = y * 4 + x / 8, ai = blockIdx.y * 16 + i;
    sa[i][x % 8] = ai < m && (K || p + x % 8 < w) ? a[ai * w + p + x % 8] : 0.;
    sb[y][x] = col < n && (K || p + y < w) ? b[(p + y) * n + col] : 0.;
    sb[y + 4][x] = col < n && (K || p + y + 4 < w) ? b[(p + y + 4) * n + col] : 0.;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const double t = sb[j][x];
      r0 = __fma_rn(sa[y][j], t, r0);
      r1 = __fma_rn(sa[y + 4][j], t, r1);
      r2 = __fma_rn(sa[y + 8][j], t, r2);
      r3 = __fma_rn(sa[y + 12][j], t, r3);
    }
    __syncthreads();
  }
  if (col < n) {
    if (row < m) c[row * ldc + col] = r0;
    if (row + 4 < m) c[(row + 4) * ldc + col] = r1;
    if (row + 8 < m) c[(row + 8) * ldc + col] = r2;
    if (row + 12 < m) c[(row + 12) * ldc + col] = r3;
  }
}

// The radial MLP of a RadialOp on the device, in float64, for batches of (r, s, t) rows: RadialOp::exact_rows.
struct TbMlp {
  struct L {
    DBuf<double> W, b, lg, lb;
    int64_t n_out = 0;
    double eps = 0, cst = 1;
    int act = -1;
  };
  struct G {
    std::vector<L> layers;
    DBuf<double> src, tgt;
    int64_t pw = 0, col = 0, ncol = 0;
    int post = 0;
  };
  std::vector<G> gs;
  DBuf<double> bw, radii;
  TbBasis B{};
  int64_t n_out = 0, nb = 0, mw = 1, cap = 0;  // mw: the widest activation, cap: rows per batch
  double r_cut = 0;
  int apply_cutoff = 0;
  bool rowwise = false;  // the values of a row do not depend on the batch it comes in (up to 2^18 rows per batch)
  bool fixed = false;    // nor do they without `rowwise`, because every product has a kernel of its own (has_kernel)
  DBuf<double> X, Z, cut, dcut, Y, D, r;
  DBuf<int32_t> s, t;
  explicit TbMlp(const RadialOp& h) {
    n_out = h.n_out;
    nb = h.n_basis;
    r_cut = h.cut_rmax;
    apply_cutoff = h.apply_cutoff ? 1 : 0;
    if (!h.bw.empty()) bw.upload(h.bw.data(), h.bw.size());
    if (!h.radii.empty()) radii.upload(h.radii.data(), h.radii.size());
    B.basis = h.basis;
    B.n_basis = int(h.n_basis);
    B.cut_p = h.cut_p;
    B.transform = h.transform;
    B.apply_cutoff = apply_cutoff;
    B.prefactor = h.prefactor;
    B.gcoeff = h.gcoeff;
    B.cut_rmax = h.cut_rmax;
    B.tq = h.tq;
    B.tp = h.tp;
    B.ta = h.ta;
    B.talpha = h.talpha;
    B.bw = bw.p;
    B.radii = radii.p;
    gs.resize(h.groups.size());
    for (size_t g = 0; g < h.groups.size(); ++g) {
      const Group& HG = h.groups[g];
      G& DG = gs[g];
      DG.pw = HG.pair_inputs ? HG.pair_w : 0;
      DG.col = HG.col;
      DG.ncol = HG.ncol;
      DG.post = HG.post;
      if (DG.pw) {
        DG.src.upload(HG.src.data(), HG.src.size());
        DG.tgt.upload(HG.tgt.data(), HG.tgt.size());
      }
      mw = std::max(mw, nb + 2 * DG.pw);
      DG.layers.resize(HG.layers.size());
      for (size_t j = 0; j < HG.layers.size(); ++j) {
        const Layer& HL = HG.layers[j];
        L& DL = DG.layers[j];
        DL.W.upload(HL.W.data(), HL.W.size());
        if (!HL.b.empty()) DL.b.upload(HL.b.data(), HL.b.size());
        if (!HL.ln_g.empty()) {
          DL.lg.upload(HL.ln_g.data(), HL.ln_g.size());
          DL.lb.upload(HL.ln_b.data(), HL.ln_b.size());
        }
        DL.n_out = HL.n_out;
        DL.eps = HL.ln_eps;
        DL.cst = HL.cst;
        DL.act = HL.act;
        // (eval writes the last layer straight into Y and D)
        if (j + 1 < HG.layers.size() || HL.n_out != HG.ncol) mw = std::max(mw, HL.n_out);
      }
    }
    cap = batch_rows(0, 8193);  // the builders take less where this would set the peak
    fixed = true;
    for (const G& g : gs) {
      int64_t w = nb + 2 * g.pw;
      for (size_t j = 0; j < g.layers.size(); ++j) {  // (the products of eval)
        const int64_t wo = g.layers[j].n_out;
        fixed = fixed && has_kernel(wo, w, j + 1 == g.layers.size() && wo == g.ncol ? n_out : wo);
        w = wo;
      }
    }
    if (fixed) cap = std::min(cap, kKernelRows / 2);  // (values and derivatives in one product)
  }
  // The shapes with a kernel here, for up to kKernelRows rows. The others go to cuBLAS, which on SM80 rounds the rows of
  // a small batch in another way.
  static constexpr int64_t kKernelRows = 32768;
  static bool has_kernel(int64_t n, int64_t k, int64_t ldc) {
    return ((k == 10 && (n == 1 || n == 64)) || (k == 64 && (n == 64 || n == 512 || n == 1280))) && ldc <= 8192 &&
           env_on("TM_TABLE_FIXED");
  }
  // Rows per batch: the two [2 rows, mw] activations, Y, D [rows, n_out] and the caller's [rows, extra] within `bytes`,
  // but at least this many rows. The tables are built before the graph's arrays, so more than those take would raise
  // the peak of small systems.
  int64_t batch_rows(int64_t extra, int64_t least, int64_t bytes = int64_t(128) << 20) const {
    return std::max<int64_t>(least, bytes / (8 * (4 * mw + 2 * n_out + extra + 4)));
  }
  // Arrays for batches of this many rows from now on
  void resize(int64_t rows) {
    for (auto* b : {&X, &Z, &cut, &dcut, &Y, &D, &r}) *b = DBuf<double>();
    s = DBuf<int32_t>();
    t = DBuf<int32_t>();
    cap = rows;
    reserve(rows);
  }
  void reserve(int64_t rows) {
    X.ensure_exact(size_t(2 * rows * mw));
    Z.ensure_exact(size_t(2 * rows * mw));
    cut.ensure_exact(size_t(rows));
    dcut.ensure_exact(size_t(rows));
    Y.ensure_exact(size_t(rows * n_out));
    D.ensure_exact(size_t(rows * n_out));
    r.ensure_exact(size_t(rows));
    s.ensure_exact(size_t(rows));
    t.ensure_exact(size_t(rows));
  }
  void gemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const double* A, const double* Bm, double* C,
            int64_t ldc) const {  // row-major C[m, n] = A[m, k] B[k, n]
    if (m == 0 || n == 0) return;
    if (rowwise) {
      const dim3 blocks(unsigned((n + 31) / 32), unsigned((m + 15) / 16)), threads(32, 4);
      if (k == 64) k_tb_product<64><<<blocks, threads, 0, E.stream>>>(int(m), int(n), 64, A, Bm, C, int(ldc));
      else k_tb_product<0><<<blocks, threads, 0, E.stream>>>(int(m), int(n), int(k), A, Bm, C, int(ldc));
      CK(cudaGetLastError());
      return;
    }
    if (m <= kKernelRows && has_kernel(n, k, ldc)) {
      if (k == 10) {
        k_tb_input_product<<<nblocks(m * n, 256), 256, 0, E.stream>>>(int(m), int(n), A, Bm, C, int(ldc));
      } else {
        const dim3 blocks(unsigned(n / 32), unsigned((m + 15) / 16)), threads(32, 4);
        k_tb_product<64><<<blocks, threads, 0, E.stream>>>(int(m), int(n), 64, A, Bm, C, int(ldc));
      }
      CK(cudaGetLastError());
      return;
    }
    const double one = 1, zero = 0;
    CB(tm_gemm(E.blas, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &one, Bm, int(n), A, int(k), &zero, C,
               int(ldc)));
  }
  // rows [0, n) of r/s/t (host) evaluated into Y, D ([n, n_out], device)
  void eval(CudaEngineImpl& E, int64_t n, const double* hr, const int32_t* hs, const int32_t* ht) {
    if (n <= 0) return;
    if (n > cap) throw std::logic_error("TbMlp: batch above its capacity");
    CK(cudaMemcpyAsync(r.p, hr, size_t(n) * sizeof(double), cudaMemcpyHostToDevice, E.stream));
    CK(cudaMemcpyAsync(s.p, hs, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    CK(cudaMemcpyAsync(t.p, ht, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    for (const G& g : gs) {
      int64_t w = nb + 2 * g.pw;
      k_tb_in<<<nblocks(n, 128), 128, 0, E.stream>>>(n, B, r.p, s.p, t.p, int(g.pw), g.src.p, g.tgt.p, int(w), X.p,
                                                      cut.p, dcut.p);
      double* x = X.p;
      double* z = Z.p;
      bool written = false;
      for (size_t j = 0; j < g.layers.size(); ++j) {
        const L& l = g.layers[j];
        const int64_t wo = l.n_out;
        const bool any = l.b.p || l.lg.p || l.act >= 0;
        if (j + 1 == g.layers.size() && wo == g.ncol) {  // last layer: straight into the output columns
          gemm(E, n, wo, w, x, l.W.p, Y.p + g.col, n_out);
          gemm(E, n, wo, w, x + n * w, l.W.p, D.p + g.col, n_out);
          if (any)
            k_tb_layer<<<nblocks(n * 32, 128), 128, 0, E.stream>>>(n, int(wo), l.b.p, l.lg.p, l.lb.p, l.eps, l.cst,
                                                                    l.act, Y.p + g.col, n_out, D.p + g.col, n_out);
          written = true;
        } else {
          gemm(E, 2 * n, wo, w, x, l.W.p, z, wo);
          if (any)
            k_tb_layer<<<nblocks(n * 32, 128), 128, 0, E.stream>>>(n, int(wo), l.b.p, l.lg.p, l.lb.p, l.eps, l.cst,
                                                                    l.act, z, wo, z + n * wo, wo);
          std::swap(x, z);
          w = wo;
        }
      }
      if (!written && g.ncol > 0)
        k_tb_copy<<<nblocks(n * g.ncol, 256), 256, 0, E.stream>>>(n, int(w), int(g.ncol), g.col, n_out, x, Y.p, D.p);
      if (g.ncol > 0)
        k_tb_post<<<nblocks(n * g.ncol, 256), 256, 0, E.stream>>>(n, int(g.ncol), g.col, n_out, g.post, apply_cutoff,
                                                                   r_cut, r.p, cut.p, dcut.p, Y.p, D.p);
    }
    CK(cudaGetLastError());
  }
};

// max |R| per column over 600 radii of each of these tables, [table][column] (batches of whole tables)
static std::vector<double> tb_pair_columns(CudaEngineImpl& E, TbMlp& mlp, const std::vector<std::pair<int, int>>& pairs,
                                           double rmin, double r_max) {
  const int64_t P = int64_t(pairs.size()), no = mlp.n_out, per = std::max<int64_t>(1, mlp.cap / 600);
  std::vector<double> cm(size_t(P * no)), rr;
  std::vector<int32_t> ss, tt;
  DBuf<double> dcm;
  dcm.ensure_exact(size_t(std::min(P, per) * no));
  for (int64_t p0 = 0; p0 < P; p0 += per) {
    const int64_t p1 = std::min(P, p0 + per);
    rr.clear();
    ss.clear();
    tt.clear();
    for (int64_t pi = p0; pi < p1; ++pi)
      for (int k = 0; k < 600; ++k) {
        rr.push_back(rmin + (r_max - rmin) * (k + 0.5) / 600);
        ss.push_back(pairs[size_t(pi)].first);
        tt.push_back(pairs[size_t(pi)].second);
      }
    mlp.eval(E, int64_t(rr.size()), rr.data(), ss.data(), tt.data());
    k_tb_colmax<<<unsigned(p1 - p0), 256, 0, E.stream>>>(600, no, mlp.Y.p, dcm.p);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(cm.data() + p0 * no, dcm.p, size_t((p1 - p0) * no) * sizeof(double), cudaMemcpyDeviceToHost,
                       E.stream));
    CK(cudaStreamSynchronize(E.stream));  // the host rows are refilled next
  }
  return cm;
}
// column scale: the largest over the tables, floored at 1e-6 of the largest column
static void tb_column_scale(CudaEngineImpl& E, TbMlp& mlp, const std::vector<std::pair<int, int>>& pairs, double rmin,
                            double r_max, std::vector<double>& colmax) {
  const int64_t P = int64_t(pairs.size()), no = mlp.n_out;
  const std::vector<double> cm = tb_pair_columns(E, mlp, pairs, rmin, r_max);
  colmax.assign(size_t(no), 0.0);
  for (int64_t pi = 0; pi < P; ++pi)
    for (int64_t c = 0; c < no; ++c) colmax[size_t(c)] = std::max(colmax[size_t(c)], cm[size_t(pi * no + c)]);
  double gmax = 0;
  for (double v : colmax) gmax = std::max(gmax, v);
  for (double& v : colmax) v = std::max(v, 1e-6 * gmax);
}

// The cache stores only trial interval counts. Keep all the radial inputs
// in the key, including the present element indices and the pair map. A
// stale or damaged hint must never supply coefficients or skip validation.
static cuda_detail::kernel_cache::Key tb_grid_key(const RadialOp& h, const CudaEngineImpl& E,
                                                  bool store_float, bool planes, int64_t pitch,
                                                  int prefix, const std::vector<double>& colmax, int record_bytes, bool quintic) {
  using namespace cuda_detail::kernel_cache;
  Sha256 hash;
  hash.field("turbomace.cuda.spline-grid.v1");
  // Keep existing SM100 cubic hints. The two polynomial orders test different
  // points and the two devices may use different knot evaluation schedules.
  if (quintic) hash.field("turbomace.cuda.quintic.v1");
  if (E.sm80) hash.field("turbomace.cuda.sm80.v1");
  // Packed angular coefficients can require a finer grid. Keep the
  // compressed and ordinary interval hints separate across processes.
  if (record_bytes == 16) hash.field("turbomace.cuda.angular16.v3-4-1.5");
  if (store_float && E.mixed && h.n_out == 1792 && E.present.size() > 1 && !E.alch && !env_flag("TM_DETERMINISTIC"))
    hash.field("turbomace.cuda.mixed.cutoff.v1");
  auto add = [&](const auto&... x) { (hash.field(&x, sizeof(x)), ...); };
  auto vec = [&](const auto& x) { hash.field(x.data(), x.size() * sizeof(x[0])); };
  add(store_float, planes, pitch, prefix, E.opt.spline_tol, E.opt.spline_rmin, E.opt.spline_mem_budget,
      h.n_el, h.nsp, h.n_out, h.basis, h.n_basis, h.cut_p, h.cut_rmax, h.apply_cutoff,
      h.prefactor, h.gcoeff, h.transform, h.tq, h.tp, h.ta, h.talpha, h.pair_dependent,
      env_int("TM_GRID_STEPS", 1), env_on("TM_PAIR_DEDUP"));
  vec(E.present);
  vec(h.pair_table);
  vec(h.bw);
  vec(h.radii);
  vec(colmax);
  add(h.groups.size());
  for (const auto& g : h.groups) {
    add(g.post, g.col, g.ncol, g.pair_inputs, g.pair_w, g.layers.size());
    vec(g.src);
    vec(g.tgt);
    for (const auto& l : g.layers) {
      add(l.n_in, l.n_out, l.ln_eps, l.act, l.cst);
      vec(l.W);
      vec(l.b);
      vec(l.ln_g);
      vec(l.ln_b);
    }
  }
  Key key;
  hash.finish(key.digest);
  return key;
}

// One cache per radial op. Only the last successful device build owns reusable
// rows. Unscaled per-pair errors can be reduced again with a new column scale.
struct TbPrevious {
  int ns = 0, prefix = 0;
  int64_t pitch = 0;
  bool planes = false, quintic = false;
  double rmin = 0, tol = 0;
  std::vector<int32_t> lookup, counts;
  std::vector<int64_t> starts;
  std::vector<double> errors;
  int lo = 0, hi = 0;  // compact column range, part of the cached row layout
};

// RadialOp::prepare_tables on the device (see the top of this file). Sets the same host fields (grids, pair tables,
// notices; `h.table` stays empty) and writes the coefficients into `table` in the device layout (planes: the fp64
// [a, b | c, d] planes of TM_SPLINE_PLANES). Returns false, with nothing changed, when it does not apply (splines off).
template <class T, bool Quintic>
bool try_build_tables_device(CudaEngineImpl& E, RadialOp& h, double& last_err, DBuf<T>& table, bool planes, int& prefix, int64_t& pitch,
                             bool allow_fixed, TbPrevious& previous, DBuf<T>& old, int lo = 0, int hi = 0, bool prune = false) {
  const Options& opt = E.opt;
  if (!opt.spline) return false;
  constexpr int nk = Quintic ? 6 : 4;
  const bool store_float = std::is_same_v<T, float>;
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
  const bool prof = env_flag("TM_PROFILE");
  if (prof) prof_mark("spline tables begin (device)");
  const int64_t no = h.n_out;
  h.n_el = E.n_elements;
  h.use_spline = true;
  h.fallback_notice.clear();
  h.accuracy_notice.clear();
  h.storage_notice.clear();
  h.table_cache.valid = false;
  h.hi_float_used = false;
  decltype(h.table)().swap(h.table);
  const int n_el = h.n_el;
  std::vector<std::pair<int, int>> pairs;
  std::vector<std::pair<int64_t, int64_t>> keys;
  h.assign_pairs(E.present, pairs, keys);
  const int64_t P = int64_t(pairs.size());
  const bool per_pair = RadialOp::pair_grid_enabled() && (P > 1 || Quintic);
  h.per_pair = per_pair;
  const bool fine_steps = per_pair && env_on("TM_GRID_STEPS");
  const bool predict = !Quintic && E.sm100 && !store_float && P == 1 && no == 1794 &&
                       h.transform == TRANSFORM_AGNESI && env_int("TM_GRID_STEPS", 1) == 2;
  const int64_t NG = per_pair ? P : 1;
  h.seg_len = h.cut_rmax / RadialOp::kSeg;
  h.inv_seg_len = 1 / h.seg_len;
  h.nsp = per_pair ? RadialOp::pair_segments() : RadialOp::kSeg;
  const int NS = h.nsp;
  const double SL = h.cut_rmax / NS;
  h.pseg_len = SL;
  h.inv_pseg_len = 1 / SL;
  const int32_t n_start = per_pair ? std::max(1, 4 * RadialOp::kSeg / NS) : 4;
  // Reserve additional margin where different element pairs use
  // independent grids. An over-budget search retries the original layout.
  const double rmin = opt.spline_rmin, tol = opt.spline_tol * (DSpline::record_bytes(lo) == 16 && per_pair ? 0.5 : 1.);
  const double r_max = h.cut_rmax;
  auto knot_r = [&](double r) { return std::min<double>(std::max<double>(r, 1e-4), r_max * (1 - 1e-12)); };

  TbMlp mlp(h);
  // The search may take the memory that the tables need after it, about 768 rows per pair. Beside the tables batches of
  // 32 MiB are enough, because the fill and its test are one pass each. More would set the peak of a small system, except
  // beside large tables, which take longer to fill: a twelfth of their size, up to 128 MiB. Only where the batches do not
  // change the rows (TbMlp::fixed): rows kept from a smaller set of elements must be those of a full build.
  const int64_t scratch = std::max<int64_t>(0, env_int("TM_TABLE_SCRATCH_MB", 0)) << 20, most_rows = mlp.cap;
  auto rows_in = [&](int64_t bytes) {
    return scratch || mlp.fixed ? std::min(most_rows, mlp.batch_rows(0, 1024, scratch ? scratch : bytes)) : most_rows;
  };
  const int64_t table_bytes = P * 768 * nk * no * int64_t(sizeof(T));
  int64_t cap = rows_in((int64_t(32) << 20) + table_bytes);
  mlp.cap = cap;
  mlp.reserve(cap);
  std::vector<double> rr;
  std::vector<int32_t> ss, tt;
  rr.reserve(size_t(cap));
  ss.reserve(size_t(cap));
  tt.reserve(size_t(cap));
  auto push_row = [&](double r, const std::pair<int, int>& pr) {
    rr.push_back(r);
    ss.push_back(pr.first);
    tt.push_back(pr.second);
  };
  auto clear_rows = [&] {
    rr.clear();
    ss.clear();
    tt.clear();
  };

  std::vector<double> colmax;
  tb_column_scale(E, mlp, pairs, rmin, r_max, colmax);
  DBuf<double> dcolmax;
  dcolmax.upload(colmax.data(), colmax.size());
  const double t_colmax = ms_since(t_start);

  // interval search, level-synchronous (prepare_tables' default): every (grid-segment, pair) task of a level in
  // batches of whole sampled intervals; the per-task errors come back to the host, which decides as the host build
  const auto t_search0 = clk::now();
  std::vector<int32_t> nseg(size_t(NG * NS), n_start);
  std::vector<int> capped(size_t(NG * NS), 0);
  std::vector<double> gerr(size_t(NG * NS), 0.0);
  auto pairs_lo = [&](int64_t gi) { return per_pair ? gi : int64_t(0); };
  auto pairs_hi = [&](int64_t gi) { return per_pair ? gi + 1 : P; };
  constexpr double kTs3[] = {0.25, 0.5, 0.75};
  constexpr double kTs5[] = {0.1, 0.2, 0.8, 0.9};
  const double* kTs = Quintic ? kTs5 : kTs3;
  DBuf<TbIv> div;
  const bool share_knots = E.sm100 && no == 1794 && h.transform == TRANSFORM_AGNESI;
  div.ensure_exact(size_t(cap / (share_knots ? 4 : 5) + 1));
  DBuf<double> dterr;
  std::vector<TbIv> ivs;
  // errors of tasks (segment sgi, n intervals, pair) into err[task]
  struct Task {
    int sgi;
    int32_t n;
    int64_t pi;
  };
  auto seg_errs = [&](const std::vector<Task>& tasks, std::vector<double>& err) {
    const int64_t nt = int64_t(tasks.size());
    err.assign(size_t(nt), 0.0);
    if (nt == 0) return;
    dterr.ensure_exact(size_t(nt));
    CK(cudaMemsetAsync(dterr.p, 0, size_t(nt) * sizeof(double), E.stream));
    clear_rows();
    ivs.clear();
    auto flush = [&] {
      if (ivs.empty()) return;
      mlp.eval(E, int64_t(rr.size()), rr.data(), ss.data(), tt.data());
      CK(cudaMemcpyAsync(div.p, ivs.data(), ivs.size() * sizeof(TbIv), cudaMemcpyHostToDevice, E.stream));
      k_tb_seg_err<Quintic><<<unsigned(ivs.size()), 256, 0, E.stream>>>(no, div.p, mlp.Y.p, mlp.D.p, dcolmax.p, dterr.p, lo, hi);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(E.stream));  // rr/ivs are refilled next
      clear_rows();
      ivs.clear();
    };
    std::vector<int> ks;
    for (int64_t q = 0; q < nt; ++q) {
      const Task& tk = tasks[size_t(q)];
      const int32_t n = tk.n;
      const double a = tk.sgi * SL, hh = SL / n;
      const int stride = std::max(1, n / 64);
      ks.clear();
      for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1))
        if (a + k * hh + hh >= rmin) ks.push_back(k);
      for (int k : ks) {
        if (int64_t(rr.size()) + (Quintic ? 7 : 5) > cap) flush();
        const double r0 = a + k * hh;
        const auto& pr = pairs[size_t(tk.pi)];
        // Task identity fixes both elements. Compare the actual radii,
        // since consecutive expressions may round differently. After a
        // flush ivs is empty and the next interval starts a fresh batch.
        const double x0 = knot_r(r0);
        int32_t left;
        if (share_knots && !ivs.empty() && ivs.back().task == q && rr[ivs.back().right] == x0) {
          left = ivs.back().right;
        } else {
          left = int32_t(rr.size());
          push_row(x0, pr);
        }
        const int32_t right = int32_t(rr.size());
        push_row(knot_r(r0 + hh), pr);
        if (Quintic) push_row(knot_r(r0 + 0.5 * hh), pr);
        int mask = 0;
        for (int j = 0; j < (Quintic ? 4 : 3); ++j) {
          push_row(r0 + kTs[j] * hh, pr);
          if (!(r0 + kTs[j] * hh < rmin)) mask |= 1 << j;
        }
        ivs.push_back(TbIv{hh, left, right, int32_t(q), mask});
      }
    }
    flush();
    CK(cudaMemcpy(err.data(), dterr.p, size_t(nt) * sizeof(double), cudaMemcpyDeviceToHost));
    // The per-column normalisation can hide errors from short contacts
    // where the Cartesian force is sensitive to small derivative errors.
    // Give these segments a smaller interpolation allowance. This applies
    // equally to fresh grids and checks of persisted interval counts.
    if (DSpline::record_bytes(lo) == 16 && per_pair)
      for (int64_t q = 0; q < nt; ++q)
        if (tasks[size_t(q)].sgi * SL < 1.5) err[size_t(q)] *= 4;
  };
  // Fit a piecewise-linear distance-to-row map using the existing segment
  // offsets and inverse spacings. No extra lookup or transform at inference.
  // Probe at 32 intervals per segment. Cubic Hermite derivative error is
  // O(h^3), so cube-root scaling predicts the minimum counts. Reserve 5.5%
  // for estimation and coefficient rounding. Spend spare rows in proportion
  // to the estimated error at uniform spacing, concentrating them where the
  // radial function changes fastest. Only measured errors can accept the map.
  auto fixed_grid = [&] {
    // The optional split export gives the final convolution its own grid.
    // Fit and validate each table independently, including coefficient rounding.
    const bool split = no == 514 || no == 1280;
    const int rows = split && no == 1280 ? 1536 : 1792;
    if (!allow_fixed || P != 1 || (!split && no != 1794) || h.transform != TRANSFORM_AGNESI ||
        tol != 1e-7 || rmin != 0.4 || r_max != 6.0 || opt.spline_mem_budget < rows * 4 * no * int64_t(sizeof(T)))
      return false;
    // Only unsplit single-pair fp32 graphs on SM80 and SM86 opt in by default.
    const bool ampere = !E.sm100 && !split && store_float && !E.mixed &&
                        (E.sm80 || nvrtc_architecture(E.device) == "--gpu-architecture=sm_86");
    if ((!ampere && !E.sm100) || env_int("TM_GRID_STEPS", ampere ? 3 : 1) != 3) return false;
    std::vector<Task> tasks;
    for (int i = 0; i < NS; ++i)
      if (i * SL + SL > rmin) tasks.push_back({i, 32, 0});
    std::vector<double> errors;
    seg_errs(tasks, errors);
    int remaining = rows - (NS - int(tasks.size())) * n_start;
    double weight = 0;
    for (size_t i = 0; i < tasks.size(); ++i) {
      const double need = std::ceil(32 * std::cbrt(errors[i] / tol) * 1.055);
      if (!std::isfinite(need) || need > remaining) return false;
      const int n = tasks[i].n = std::max(n_start, int32_t(need));
      remaining -= n;
      weight += double(n) * n * n;
    }
    if (remaining < 0 || weight == 0) return false;
    double cumulative = 0;
    int assigned = 0;
    for (Task& task : tasks) {
      const double n = task.n;
      cumulative += n * n * n;
      const int target = int(std::round(cumulative * remaining / weight));
      task.n += target - assigned;
      assigned = target;
    }
    seg_errs(tasks, errors);
    for (double e : errors)
      if (!(e <= tol)) return false;
    for (size_t i = 0; i < tasks.size(); ++i) {
      nseg[tasks[i].sgi] = tasks[i].n;
      gerr[tasks[i].sgi] = errors[i];
    }
    return true;
  };
  // For many distinct pairs the adaptive search costs several full table
  // evaluations. Single-pair searches are cheaper than hashing the weights.
  namespace cache = cuda_detail::kernel_cache;
  const bool cacheable = (E.sm80 || E.sm100) && per_pair && fine_steps && no == 1794 &&
                         (P >= 8 || (P == 6 && DSpline::record_bytes(lo) == 16)) &&
                         h.transform == TRANSFORM_AGNESI && env_on("TM_TABLE_CACHE") &&
                         !cache::directory().empty();
  cache::Key grid_key{};
  auto cached_grid = [&] {
    if (!cacheable) return false;
    grid_key = tb_grid_key(h, E, store_float, planes, pitch, prefix, colmax, DSpline::record_bytes(lo), Quintic);
    std::vector<char> bytes;
    if (!cache::load(grid_key, bytes, ".grid", nseg.size() * sizeof(int32_t))) return false;
    std::vector<int32_t> trial(nseg.size());
    std::memcpy(trial.data(), bytes.data(), bytes.size());
    std::vector<Task> tasks;
    int64_t rows = 0;
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int32_t n = trial[size_t(gs)];
      if (n < n_start || n > 4096) return false;
      rows += n;
      if ((gs % NS) * SL + SL > rmin) tasks.push_back({int(gs % NS), n, gs / NS});
      else if (n != n_start) return false;
    }
    if (rows > opt.spline_mem_budget / (no * nk * int64_t(sizeof(T)))) return false;
    // Repeat every retained segment's interpolation test. The normal
    // storage-error test, memory budget and fallback below still apply.
    std::vector<double> err;
    seg_errs(tasks, err);
    for (double e : err)
      if (!(std::isfinite(e) && e <= tol)) return false;
    nseg.swap(trial);
    if (prof || env_flag("TM_DEBUG")) fprintf(stderr, "spline tables: validated cached grid\n");
    return true;
  };
  const bool cached = cached_grid();
  const bool fixed = fixed_grid();
  if (!fixed && !cached) {
    std::vector<int32_t> cur(size_t(NG * NS), n_start);
    std::vector<int64_t> active;
    for (int64_t gs = 0; gs < NG * NS; ++gs)
      if (!((gs % NS) * SL + SL <= rmin)) active.push_back(gs);
    std::vector<Task> tasks;
    std::vector<int64_t> task_off;
    std::vector<double> terr;
    while (!active.empty()) {
      tasks.clear();
      task_off.assign(1, 0);
      for (int64_t gs : active) {
        const int64_t gi = gs / NS;
        for (int64_t pi = pairs_lo(gi); pi < pairs_hi(gi); ++pi) tasks.push_back({int(gs % NS), cur[size_t(gs)], pi});
        task_off.push_back(int64_t(tasks.size()));
      }
      seg_errs(tasks, terr);
      std::vector<int64_t> next;
      for (size_t ia = 0; ia < active.size(); ++ia) {
        const int64_t gs = active[ia];
        double err = 0;
        for (int64_t q = task_off[ia]; q < task_off[ia + 1]; ++q) err = std::max(err, terr[size_t(q)]);
        if (err <= tol || !std::isfinite(err) || cur[size_t(gs)] >= 4096) {
          nseg[size_t(gs)] = cur[size_t(gs)];
          if (!std::isfinite(err)) prune = false;  // retain the normal failure path
          capped[size_t(gs)] = err > tol;
          gerr[size_t(gs)] = err;
        } else {
          // The derivative error of a smooth cubic Hermite interpolant scales
          // as h^3. Try an intermediate count with 2% headroom, then measure
          // it exactly as for a doubling. On a miss resume at the next power
          // of two. Never accept the prediction without the sampled test.
          int32_t& n = cur[size_t(gs)];
          if (predict && (n & (n - 1))) {
            int32_t next_power = n_start;
            while (next_power < n) next_power *= 2;
            n = next_power;
          } else if (predict && tol > 0 && err < 7.5 * tol) {
            const auto trial = int32_t(std::ceil(n * 1.02 * std::cbrt(err / tol)));
            n = std::clamp(trial, n + 1, 2 * n);
          } else {
            n *= 2;
          }
          next.push_back(gs);
        }
      }
      active.swap(next);
      // Only automatic cubic selection has another table to try. A compact
      // fp64 attempt must retry the original tolerance before trying quintic.
      if (prune && !Quintic &&
          tb_cubic_over_budget(cur, fine_steps, per_pair ? 1 : P, 4 * no * int64_t(sizeof(T)), opt.spline_mem_budget)) {
        if (prof || env_flag("TM_DEBUG")) fprintf(stderr, "spline tables: cubic minimum exceeds budget\n");
        if (hi > lo) return false;
        h.use_spline = false;
        return true;
      }
    }
  }
  if (fine_steps && !cached) {  // 5/8, 3/4, 7/8 of the power of two that met the tolerance, in that order (one round each)
    std::vector<int64_t> open;
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int32_t n = nseg[size_t(gs)];
      const double err = gerr[size_t(gs)];
      if (!(std::isfinite(err) && n >= 8 && n <= 4096 && err <= tol)) continue;
      if ((gs % NS) * SL + SL <= rmin) continue;
      open.push_back(gs);
    }
    const std::vector<int32_t> base(nseg);
    std::vector<Task> tasks;
    std::vector<double> terr;
    for (int step = 0; step < 3 && !open.empty(); ++step) {
      tasks.clear();
      for (int64_t gs : open) {
        const int32_t n = base[size_t(gs)];
        const int32_t m = step == 0 ? 5 * n / 8 : step == 1 ? 3 * n / 4 : 7 * n / 8;
        tasks.push_back({int(gs % NS), m, gs / NS});
      }
      seg_errs(tasks, terr);
      std::vector<int64_t> still;
      for (size_t k = 0; k < open.size(); ++k) {
        const double e = terr[k];
        if (std::isfinite(e) && e <= tol) {
          nseg[size_t(open[k])] = tasks[k].n;
          gerr[size_t(open[k])] = e;
        } else {
          still.push_back(open[k]);
        }
      }
      open.swap(still);
    }
  }
  // The global per-column scale can hide interpolation errors in weak
  // Bessel tails. A shell near the cutoff can repeat that error many times
  // in the energy and stress. Recheck coarse segments on a finer grid if
  // the additional rows fit both the user's budget and 1% of this table.
  const bool mixed_tail = E.mixed && no == 1792 && E.present.size() > 1 && !E.alch && !env_flag("TM_DETERMINISTIC");
  if (!Quintic && (!store_float || mixed_tail) && P == 1 && !h.pair_dependent && h.basis == BASIS_BESSEL &&
      h.transform == TRANSFORM_NONE && h.apply_cutoff && tol == 1e-7) {
    // In mixed precision, narrow only the outer eighth of the cutoff
    // range. The many weak edges there add coherently to the stress.
    const int32_t floor_n = store_float ? 12 : 16;
    const int first = store_float ? NS - NS / 8 : 0;
    std::vector<Task> tasks;
    int64_t rows = 0, extra = 0;
    for (int s = 0; s < NS; ++s) {
      rows += nseg[s];
      if (s >= first && nseg[s] < floor_n && (s + 1) * SL > rmin) {
        tasks.push_back({s, floor_n, 0});
        extra += floor_n - nseg[s];
      }
    }
    if (extra && extra <= rows / 100 && rows + extra <= opt.spline_mem_budget / (4 * no * int64_t(sizeof(T)))) {
      std::vector<double> trial;
      seg_errs(tasks, trial);
      for (size_t i = 0; i < tasks.size(); ++i) {
        const int s = tasks[i].sgi;
        if (trial[i] <= tol && trial[i] < gerr[s]) {
          nseg[s] = floor_n;
          gerr[s] = trial[i];
        }
      }
    }
  }
  double err_all = 0;
  for (double e : gerr) err_all = std::max(err_all, e);
  if (hi > lo && (!std::isfinite(err_all) || err_all > tol)) return false;
  if (!std::isfinite(err_all)) throw std::runtime_error("radial spline preparation encountered nonfinite values or derivatives");
  const double t_search = ms_since(t_search0);

  // grids (prepare_tables' layout)
  h.n_int = 0;
  h.pseg_start.assign(per_pair ? P * (NS + 1) : 0, 0);
  h.pseg_n.assign(per_pair ? P * NS : 0, 0);
  h.pseg_inv_h.assign(per_pair ? P * NS : 0, 0);
  if (per_pair) {
    std::fill(h.seg_start, h.seg_start + RadialOp::kSeg + 1, int64_t(0));
    std::fill(h.seg_n, h.seg_n + RadialOp::kSeg, int32_t(0));
    std::fill(h.seg_inv_h, h.seg_inv_h + RadialOp::kSeg, 0.0);
    for (int64_t pi = 0; pi < P; ++pi) {
      for (int sgi = 0; sgi < NS; ++sgi) {
        h.pseg_start[pi * (NS + 1) + sgi] = h.n_int;
        h.pseg_n[pi * NS + sgi] = nseg[pi * NS + sgi];
        h.pseg_inv_h[pi * NS + sgi] = double(nseg[pi * NS + sgi]) / SL;
        h.n_int += nseg[pi * NS + sgi];
      }
      h.pseg_start[pi * (NS + 1) + NS] = h.n_int;
    }
    if (hi > lo && h.n_int >= (int64_t(1) << 31)) return false;
    if (h.n_int >= (int64_t(1) << 31)) throw std::runtime_error("radial spline: too many per-pair rows");
    h.pseg_rec.assign(size_t(n_el) * n_el * NS, RadialOp::PairSeg{0.0, 0, 1});
    for (int64_t st = 0; st < int64_t(n_el) * n_el; ++st) {
      const int32_t tab = h.pair_table[size_t(st)];
      if (tab < 0) continue;
      for (int sgi = 0; sgi < NS; ++sgi)
        h.pseg_rec[size_t(st * NS + sgi)] = RadialOp::PairSeg{h.pseg_inv_h[tab * NS + sgi],
                                                              int32_t(h.pseg_start[tab * (NS + 1) + sgi]),
                                                              h.pseg_n[tab * NS + sgi]};
    }
  } else {
    for (int sgi = 0; sgi < RadialOp::kSeg; ++sgi) {
      h.seg_start[sgi] = h.n_int;
      h.seg_n[sgi] = nseg[sgi];
      h.seg_inv_h[sgi] = double(nseg[sgi]) / h.seg_len;
      h.n_int += nseg[sgi];
    }
    h.seg_start[RadialOp::kSeg] = h.n_int;
  }
  if (predict && env_flag("TM_DEBUG"))
    fprintf(stderr, "spline (device): single-pair fp64 grid search on SM100, %lld intervals\n",
            (long long)h.n_int);
  const int64_t rows_all = per_pair ? h.n_int : P * h.n_int;
  const int64_t bytes = rows_all * nk * no * int64_t(store_float ? sizeof(float) : sizeof(double));
  // Reserve compact storage for large angular coefficient streams.
  // Small tables retain all bits even when the sampled tolerance would
  // allow rounding. The 64 MiB floor uses the logical unpadded size.
  if (hi > lo && bytes < (int64_t(64) << 20)) return false;
  if (hi > lo && bytes > opt.spline_mem_budget) return false;
  if (bytes > opt.spline_mem_budget) {  // the exact MLP instead (the host build's notice)
    h.use_spline = false;
    char buf[512];
    snprintf(buf, sizeof buf,
             "the %lld spline table(s) need %.0f MB, above the spline memory budget of %.0f MB: "
             "falling back to the exact radial MLP, which is slower (%s; it keeps the input of the network's "
             "last layer and its r derivative for every edge, %.1f KB per edge for this radial function). Use "
             "fewer distinct elements, raise spline_tol, or raise the budget "
             "with model.engine.set_options(True, spline_tol, budget_in_bytes).",
             (long long)P, bytes / 1048576.0, opt.spline_mem_budget / 1048576.0, RadialOp::kExactCostCpu,
             2.0 * double(h.rex_stored_width()) * double(store_float ? sizeof(float) : sizeof(double)) / 1024.0);
    h.fallback_notice = buf;
    return true;
  }

  // fill: the knots of whole segments per batch, the coefficients into the device table with the stored error at
  // both ends of every interval, then the sampled test points (up to 65 intervals per segment) against the table
  const auto t_fill0 = clk::now();
  table = DBuf<T>();
  // Prefer the original sector alignment (or no prefix) over exceeding the budget.
  if (prefix && opt.spline_mem_budget - bytes < int64_t((rows_all * 4 * (pitch - no) + prefix) * sizeof(T))) {
    pitch = no;
    prefix = opt.spline_mem_budget - bytes >= 16 ? int(16 / sizeof(T)) : 0;
  }
  const int64_t stride = nk * pitch - DSpline::saved(lo, hi);
  // The search above always uses the current column maxima. Copy a pair only
  // if all its segment counts agree, so the coefficients and sampled radii
  // are unchanged. Pair lookup also handles reordering and radius aliases.
  const bool incremental = per_pair && env_on("TM_TABLE_INCR");
  const int64_t slots = incremental ? P : 1;
  std::vector<double> sc(size_t(no * slots), 0.0);
  std::vector<int> keep(size_t(P), -1);
  int reused = 0;
  if (old.p && incremental && previous.ns == NS && previous.pitch == pitch &&
      previous.lo == lo && previous.hi == hi &&
      previous.planes == planes && previous.quintic == Quintic && previous.rmin == rmin && previous.tol == tol) {
    for (int64_t pi = 0; pi < P; ++pi) {
      const auto& pair = pairs[size_t(pi)];
      const int id = previous.lookup[size_t(pair.first * n_el + pair.second)];
      if (id < 0 || !std::equal(nseg.begin() + pi * NS, nseg.begin() + (pi + 1) * NS,
                                 previous.counts.begin() + int64_t(id) * NS)) continue;
      keep[size_t(pi)] = id;
      ++reused;
    }
  }
  if (!reused) old = DBuf<T>();
  const int64_t filled = rows_all * stride * int64_t(sizeof(T));
  const int64_t fill_cap = rows_in(std::clamp(filled / 12, int64_t(32) << 20, int64_t(128) << 20));
  if (cap != fill_cap) mlp.resize(cap = fill_cap);
  div = DBuf<TbIv>();
  table.ensure_exact(size_t(std::max<int64_t>(rows_all * stride, 1)) + prefix);
  if (reused) {
    for (int64_t pi = 0; pi < P; ++pi) {
      const int id = keep[size_t(pi)];
      if (id < 0) continue;
      const int64_t dst = h.pseg_start[pi * (NS + 1)];
      const int64_t rows = h.pseg_start[pi * (NS + 1) + NS] - dst;
      const int64_t src = previous.starts[int64_t(id) * (NS + 1)];
      CK(cudaMemcpyAsync(table.p + prefix + dst * stride, old.p + previous.prefix + src * stride,
                         size_t(rows * stride) * sizeof(T), cudaMemcpyDeviceToDevice, E.stream));
      std::copy_n(previous.errors.data() + id * no, no, sc.data() + pi * no);
    }
    CK(cudaStreamSynchronize(E.stream));
    old = DBuf<T>();
  }
  if (prof || env_flag("TM_DEBUG"))
    fprintf(stderr, "spline tables (device): %lld pairs (%d reused, %lld built)\n",
            (long long)P, reused, (long long)(P - reused));
  DBuf<double> colerr;
  colerr.ensure_exact(sc.size());
  if (reused)
    CK(cudaMemcpyAsync(colerr.p, sc.data(), sc.size() * sizeof(double), cudaMemcpyHostToDevice, E.stream));
  else
    CK(cudaMemsetAsync(colerr.p, 0, sc.size() * sizeof(double), E.stream));
  auto seg_row0 = [&](int64_t pi, int sgi) {
    return per_pair ? h.pseg_start[pi * (NS + 1) + sgi] : pi * h.n_int + h.seg_start[sgi];
  };
  auto seg_cnt = [&](int64_t pi, int sgi) -> int64_t { return per_pair ? h.pseg_n[pi * NS + sgi] : h.seg_n[sgi]; };
  {
    std::vector<TbFill> fl;
    DBuf<TbFill> dfl;
    dfl.ensure_exact(size_t(cap));
    auto flush = [&] {
      if (fl.empty()) return;
      mlp.eval(E, int64_t(rr.size()), rr.data(), ss.data(), tt.data());
      CK(cudaMemcpyAsync(dfl.p, fl.data(), fl.size() * sizeof(TbFill), cudaMemcpyHostToDevice, E.stream));
      k_tb_fill<T, Quintic><<<nblocks(int64_t(fl.size()), kTbPer), 256, 0, E.stream>>>(int64_t(fl.size()), no, pitch, dfl.p, mlp.Y.p,
                                                                              mlp.D.p, table.p + prefix, planes ? 1 : 0, lo, hi,
                                                                              colerr.p);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(E.stream));
      clear_rows();
      fl.clear();
    };
    clear_rows();
    for (int64_t pi = 0; pi < P; ++pi)
      for (int sgi = 0; sgi < NS; ++sgi) {
        if (keep[size_t(pi)] >= 0) continue;
        const int64_t ns = seg_cnt(pi, sgi), row0 = seg_row0(pi, sgi);
        const double hh = SL / ns;
        // a segment in one batch, or in as many as it needs: the knot between two is then evaluated in both
        const int64_t most = (cap - 1) / (Quintic ? 2 : 1);
        for (int64_t first = 0, last; first < ns; first = last) {
          last = std::min(ns, first + most);
          if (int64_t(rr.size()) + (Quintic ? 2 : 1) * (last - first) + 1 > cap) flush();
          const int64_t k0 = int64_t(rr.size()) - first;
          for (int64_t local = first; local <= last; ++local) {  // an interval's left end is r0, its right end r0 + hh
            const double r0 = sgi * SL + (local < ns ? local : local - 1) * hh;
            push_row(knot_r(local < ns ? r0 : r0 + hh), pairs[size_t(pi)]);
          }
          for (int64_t local = first; local < last; ++local) {
            const double r0 = sgi * SL + local * hh;
            int mask = 0;
            if (!(r0 < rmin || r0 >= r_max)) mask |= 1;
            const double r1 = r0 + 1.0 * hh;
            if (!(r1 < rmin || r1 >= r_max)) mask |= 2;
            const int32_t midpoint = int32_t(rr.size());
            if (Quintic) push_row(knot_r(r0 + 0.5 * hh), pairs[size_t(pi)]);
            fl.push_back(TbFill{row0 + local, k0 + local, hh, midpoint, mask, incremental ? int(pi) : 0});
          }
        }
      }
    flush();
  }
  {
    std::vector<TbTest> pts;
    DBuf<TbTest> dpt;
    dpt.ensure_exact(size_t(cap));
    auto flush = [&] {
      if (pts.empty()) return;
      mlp.eval(E, int64_t(rr.size()), rr.data(), ss.data(), tt.data());
      CK(cudaMemcpyAsync(dpt.p, pts.data(), pts.size() * sizeof(TbTest), cudaMemcpyHostToDevice, E.stream));
      k_tb_test<T, Quintic><<<nblocks(int64_t(pts.size()), kTbPer), 256, 0, E.stream>>>(int64_t(pts.size()), no, pitch, dpt.p, mlp.Y.p,
                                                                               mlp.D.p, table.p + prefix, planes ? 1 : 0, lo, hi,
                                                                               colerr.p);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(E.stream));
      clear_rows();
      pts.clear();
    };
    clear_rows();
    for (int64_t pi = 0; pi < P; ++pi)
      for (int sgi = 0; sgi < NS; ++sgi) {
        if (keep[size_t(pi)] >= 0) continue;
        const int64_t ns = seg_cnt(pi, sgi), row0 = seg_row0(pi, sgi);
        const double hh = SL / ns;
        const int64_t stride = std::max<int64_t>(1, ns / 64);
        for (int64_t local = 0; local < ns; ++local) {
          if (!(local % stride == 0 || local == ns - 1)) continue;
          const double r0 = sgi * SL + local * hh;
          for (int j = 0; j < (Quintic ? 4 : 3); ++j) {
            const double r = r0 + kTs[j] * hh;
            if (r < rmin || r >= r_max) continue;
            if (int64_t(rr.size()) + 1 > cap) flush();
            push_row(r, pairs[size_t(pi)]);
            pts.push_back(TbTest{row0 + local, kTs[j], hh, incremental ? pi : 0});
          }
        }
      }
    flush();
  }
  CK(cudaMemcpy(sc.data(), colerr.p, sc.size() * sizeof(double), cudaMemcpyDeviceToHost));
  double stored_err = 0;
  for (int64_t i = 0; i < slots; ++i)
    for (int64_t c = 0; c < no; ++c)
      stored_err = std::max(stored_err, RadialOp::scaled_error(sc[size_t(i * no + c)], colmax[size_t(c)]));
  if (prof) {
    prof_mark("spline tables end (device)");
    fprintf(stderr, "spline tables (device): %lld pair(s), %lld intervals, %lld columns: colmax %.1f ms, search %.1f ms, "
            "fill %.1f ms, %lld rows per batch\n", (long long)P, (long long)h.n_int, (long long)no, t_colmax, t_search,
            ms_since(t_fill0), (long long)cap);
  }
  if (hi > lo && !std::isfinite(stored_err)) return false;
  if (!std::isfinite(stored_err)) throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
  if ((fixed || hi > lo) && stored_err > tol) return false;
  // Optional per-preparation evidence without CUDA events on subsequent calls.
  if (env_flag("TM_TABLE_TRACE"))
    fprintf(stderr, "DEVICE_TABLE %s rows %lld bytes %lld pairs %lld reused %d err %.17g\n",
            Quintic ? "quintic" : "cubic", (long long)rows_all, (long long)(table.n * sizeof(T)),
            (long long)P, reused, stored_err);
  if (env_flag("TM_TABLE_HASH")) {
    // Debug-only logical digest, before any model-specific repacking.
    // Read just the initialised bytes of each plane. Exclude alignment
    // prefixes and row padding, which can differ after device reuse.
    cache::Sha256 digest;
    digest.field("turbomace.cuda.table.v1");
    auto field = [&](const auto& x) { digest.field(&x, sizeof(x)); };
    field(nk);
    field(no);
    field(planes);
    field(lo);
    field(hi);
    field(NS);
    field(SL);
    digest.field(h.pair_table.data(), h.pair_table.size() * sizeof(h.pair_table[0]));
    digest.field(nseg.data(), nseg.size() * sizeof(nseg[0]));
    CK(cudaStreamSynchronize(E.stream));
    auto read = [&](int64_t offset, int64_t width) {
      if (!width) return;
      const size_t bytes_per_row = size_t(width) * sizeof(T);
      const int64_t batch = std::max<int64_t>(1, (4 << 20) / bytes_per_row);
      std::vector<uint8_t> host(size_t(std::min(batch, rows_all)) * bytes_per_row);
      for (int64_t start = 0; start < rows_all; start += batch) {
        const size_t count = size_t(std::min(batch, rows_all - start));
        CK(cudaMemcpy2D(host.data(), bytes_per_row, table.p + prefix + start * stride + offset,
                        size_t(stride) * sizeof(T), bytes_per_row, count, cudaMemcpyDeviceToHost));
        digest.update(host.data(), count * bytes_per_row);
      }
    };
    if (planes) {
      read(0, 2 * no);
      read(2 * pitch, 2 * no - DSpline::saved(lo, hi));
    } else {
      read(0, nk * no);
    }
    cache::Key result;
    digest.finish(result.digest);
    fprintf(stderr, "TABLE_HASH %s rows %lld tables %lld err %.17g\n", result.hex().c_str(),
            (long long)rows_all, (long long)P, stored_err);
  }
  if (fixed && env_flag("TM_DEBUG"))
    fprintf(stderr, "spline (device): fixed single-pair grid on %s, %lld intervals\n",
            E.sm100 ? "SM100" : E.sm80 ? "SM80" : "SM86", (long long)h.n_int);
  if (incremental)
    previous = {NS, prefix, pitch, planes, Quintic, rmin, tol, h.pair_table, nseg, h.pseg_start, std::move(sc), lo, hi};
  if (DSpline::record_bytes(lo) == 16 && per_pair && E.present.size() == 3) {
    E.basis_column_scale = colmax;
    E.basis_scale_table = table.p + prefix;
  }
  last_err = std::max(last_err, stored_err);
  int capped_count = 0;
  for (int sgi = 0; sgi < NS; ++sgi) {
    bool c = false;
    for (int64_t gi = 0; gi < NG; ++gi) c = c || capped[size_t(gi * NS + sgi)];
    capped_count += c;
  }
  if (capped_count) {
    char buf[512];
    snprintf(buf, sizeof buf,
             "radial spline interpolation tolerance %.3g was not met in %d segment(s) at the "
             "4096-interval cap (interpolation estimate %.3g; stored-table sampled error %.3g). "
             "The capped tables remain in use; relax spline_tol or use exact radial mode on CPU.",
             tol, capped_count, err_all, stored_err);
    h.accuracy_notice = buf;
  }
  if (cacheable && !cached && !capped_count) {
    const auto* data = reinterpret_cast<const char*>(nseg.data());
    cache::store(grid_key, {data, data + nseg.size() * sizeof(int32_t)}, ".grid");
  }
  if (stored_err > tol) h.storage_notice = RadialOp::storage_error(stored_err, tol, store_float);
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "radial (device build): %lld pair tables x %.0f intervals%s x %lld cols, err %.2e, %.1f MB\n",
            (long long)P, double(rows_all) / double(P), per_pair ? " (mean, per-pair grids)" : "", (long long)no,
            stored_err, bytes / 1048576.0);
  return true;
}

template <class T>
bool build_tables_device(CudaEngineImpl& E, RadialOp& h, double& last_err, DBuf<T>& table, bool planes,
                         int& prefix, int64_t& pitch, TbPrevious& previous, DBuf<T>& old, bool quintic, int& lo, int& hi, bool prune) {
  if (quintic) {
    lo = hi = 0;
    pitch = h.n_out;
    prefix = 0;
    return try_build_tables_device<T, true>(E, h, last_err, table, false, prefix, pitch, false, previous, old);
  }
  if (!E.opt.spline) return false;
  const int original_prefix = prefix;
  const int64_t original_pitch = pitch;
  // Always retry the original table and tolerance if compact storage
  // fails any size, grid or stored-value check. Keep only one allocation.
  if (hi > lo) {
    if (try_build_tables_device<T, false>(E, h, last_err, table, planes, prefix, pitch, true, previous, old, lo, hi, prune)) return true;
    lo = hi = 0;
    table = DBuf<T>();
    prefix = original_prefix;
    pitch = original_pitch;
  }
  if (try_build_tables_device<T, false>(E, h, last_err, table, planes, prefix, pitch, true, previous, old, 0, 0, prune)) return true;
  // Rounding the proposed coefficients exceeded the tolerance. Release all
  // temporary storage before repeating the standard search and budget check.
  table = DBuf<T>();
  prefix = original_prefix;
  pitch = original_pitch;
  return try_build_tables_device<T, false>(E, h, last_err, table, planes, prefix, pitch, false, previous, old, 0, 0, prune);
}
