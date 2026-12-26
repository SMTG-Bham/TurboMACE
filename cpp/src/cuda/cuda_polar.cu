// CUDA engine, long-range (polar) ops of mace-torch's PolarMACE: fukui, dot_uvu, scale_uvu, node_mlp, lr_feat,
// lr_energy. Same semantics as the CPU ops (cpu/polar.cpp, which documents the formulation); the electrostatics
// run in float64 in both builds. k-space sums are fixed-order reductions per k-vector (one block each, over the
// system's atoms) and per atom (threads over atoms and chunks of the system's k-vectors, the chunks' partial sums
// added in chunk order); real-space pair sums loop over the system's atoms. The phases e^{i k.r} come from per-atom
// power tables built once per call (k_pow_tab): at most two complex products per (k, atom) instead of a float64
// sincos. Per-atom inputs of the k-space sums (charges, feature gradients) are converted once into float64 columns
// in the order of the per-system atom lists (sys_nodes), so the k-space kernels read them coalesced. Forces go to
// E.g_pos (internal order), strain derivatives to E.g_strain (per system), as on the CPU.
#include <cufft.h>

#include <memory>

#include "cuda_engine_impl.cuh"
#include "cuda_kernels_common.cuh"
#include "../fourier_d3/fd3_math.hpp"
#include "../mesh/les_mesh.hpp"
#include "../polar_common.hpp"

namespace turbomace {
namespace TM_NS {

// a cuFFT plan, destroyed with its owner
struct CufftPlan {
  cufftHandle h = 0;
  bool ok = false;
  CufftPlan() = default;
  CufftPlan(const CufftPlan&) = delete;
  CufftPlan& operator=(const CufftPlan&) = delete;
  ~CufftPlan() {
    if (ok) cufftDestroy(h);
  }
};

// One system of the call on the opt-in particle-mesh path of lr_les (mesh/les_mesh.hpp has the formulation):
// its mesh, cuFFT plans and buffers, built with the geometry (before any graph capture)
struct LesMeshC {
  int64_t s = 0;              // system
  int K[3] = {0, 0, 0}, order = 0;
  double rc[9] = {}, vol = 0;
  std::unique_ptr<CufftPlan> r2c, c2r;
  DBuf<double> grid, bmod, part;  // [K0 K1 K2] (Q, then Psi), [K0 + K1 + K2], per-block partial sums [blocks x 7]
  DBuf<double2> spec;             // [K0 K1 (K2 / 2 + 1)]
  size_t bytes() const { return (grid.n + bmod.n + part.n) * 8 + spec.n * 16; }
};

// per-call geometry shared by the polar ops (built by the first one to run, cached while the graph, cells and
// periodic flags are unchanged)
struct LrGeomC {
  lesmesh::Options mesh_opt;               // lr_les: the particle-mesh option (set by the op when declared)
  std::vector<LesMeshC> mesh;              // lr_les: the systems on the mesh path (their k-vector ranges are empty)
  DBuf<double> mesh_w;                     // [S, 9] their strain derivatives at gamma 1 (forward)
  double mesh_key[3] = {-1, -1, -1};       // the option the mesh list was built for
  int64_t call_id = -1, epoch = -1;
  double kc = 0;
  int handling = -1;
  std::vector<double> cells, pbc;           // what the k-vectors were built from
  std::vector<int64_t> sys_ptr;             // host copy of g.sys_node_ptr
  std::vector<int64_t> k0, nk;              // per system
  std::vector<int32_t> mode;
  std::vector<double> box;                  // [3S] mace-torch's box lengths of the systems that take it (0: the given cell)
  bool any_box = false;                     // some system runs in that box: the k-vectors follow the positions
  bool any_mol = false;                     // some system takes the molecule-in-box corrections (S_KMOL)
  std::vector<int32_t> nm;                  // [S,3] power-table extents (polar::KCell::nmax)
  std::vector<int64_t> t0;                  // [S] power-table offsets
  int64_t K = 0, T = 0;                     // k-vectors, power-table entries
  DBuf<double> kv, k2, vol, bary, field;    // [K,3], [K], [S], [S,3], [S,3]
  DBuf<double> rb;                          // [S,9] reciprocal rows b_a
  std::vector<double> h_field;              // host copy of what field holds
  DBuf<int32_t> ksys, dmode, kn, dnm;       // [K], [S], [K,3] integer triplets, [S,3]
  DBuf<int64_t> dk0, dnk, dt0;              // [S]
  DBuf<double> ext;                         // [3S] atoms' extent of the call (mace-torch's box)
  DBuf<double2> tab;                        // [T] (cos, sin)(m b_a.r) of every k-space atom (k_pow_tab)
  DBuf<double> part;                        // chunk partial sums of a per-atom k-space sum (kchunk), shared:
                                            // each op folds and reads them right after writing them
  size_t bytes() const {
    size_t b = (kv.n + k2.n + vol.n + bary.n + field.n + rb.n + part.n + mesh_w.n) * 8 +
               (ksys.n + dmode.n + kn.n + dnm.n) * 4 + (dk0.n + dnk.n + dt0.n) * 8 + tab.n * 16;
    for (const auto& m : mesh) b += m.bytes();
    return b;
  }
};

namespace {

using polar::GtoBasis;
using polar::kMaxW;
// feature components per spin channel on CUDA (at most 4 widths, l <= 1): sizes the per-thread arrays
constexpr int kMaxF = 16;

// upload a small per-system input only when it changed: DBuf::upload is a synchronous cudaMemcpy, which would
// otherwise stall the host on every call
void upload_cached(const std::vector<double>& v, double dflt, int64_t n, std::vector<double>& host, DBuf<double>& d) {
  std::vector<double> h = v;
  if (h.empty()) h.assign(size_t(std::max<int64_t>(n, 1)), dflt);
  if (d.p && h == host) return;
  host = h;
  d.upload(h);
}

template <int NV>
__device__ void block_sum(double (&v)[NV], double* sh) {
  const int t = threadIdx.x, B = blockDim.x;
  for (int k = 0; k < NV; ++k) sh[k * B + t] = v[k];
  __syncthreads();
  for (int s = B / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < NV; ++k) sh[k * B + t] += sh[k * B + t + s];
    __syncthreads();
  }
  for (int k = 0; k < NV; ++k) v[k] = sh[k * B];
  __syncthreads();
}

// --------------------------------------------------------------------------------------------- layouts
// a value of spin-resolved blocks: block c * nl + l at N * off[c * nl + l], (2l + 1) x mul entries per node
struct BLay {
  int64_t off[8];
  int nl, mul;  // blocks per channel (l_max + 1), multiplicity
};
__device__ __forceinline__ int64_t bidx(const BLay& L, int64_t N, int c, int l, int64_t n, int m, int w) {
  return N * L.off[c * L.nl + l] + (n * (2 * l + 1) + m) * L.mul + w;
}

// constants of lr_feat / lr_energy (kernel parameter, by value)
struct LrK {
  int ld, lf, nw, nd, nf, F;
  double C, sigma_d, rs_off_f, rs_off_e;
  int field_si, energy_si;
  GtoBasis dens, feat;
  double si_feat[2][kMaxW], si_energy[2];
  double rs_l0[kMaxW], rs_l1[kMaxW], rs_tau[kMaxW];
  double ext[kMaxF][4], norms[kMaxF];
  __device__ int fcol(int l, int w, int m) const { return nw * l * l + w * (2 * l + 1) + m; }
};

struct SysDev {  // per-system geometry of the call
  const int64_t *ptr, *k0, *nk, *t0;
  const int32_t *nodes, *mode, *ksys, *system, *kn, *nm;
  const double *kv, *k2, *vol, *bary, *field, *pos, *rb;
  const double2* tab;
  const uint8_t* ghost;  // per node: a domain's ghost, which takes no part in the sums over atoms (null: no halo)
};

__device__ __forceinline__ bool is_ghost(const SysDev& D, int64_t n) { return D.ghost && D.ghost[n]; }

// graph_longrange's corrections of a molecule in a periodic box (polar_common.hpp: mol_coeffs, mol_field)
__device__ __forceinline__ void mol_coef(double C, double vol, double e, double& a, double& b) {
  const double Cp = C / (4 * polar::kPi);
  a = polar::kCubicMadelung * Cp / pow(vol, e);
  b = Cp / (3 * vol);
}
// m = [Qt, D_x, D_y, D_z, T]; out = [V, x, y, z] at r
__device__ __forceinline__ void mol_fld(const double* m, double a, double b, const double* r, double* out) {
  const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
  const double Dr = m[1] * r[0] + m[2] * r[1] + m[3] * r[2];
  out[0] = a * m[0] + b * (4 * polar::kPi * Dr - 2 * polar::kPi * m[4] - 2 * polar::kPi * m[0] * r2);
  for (int k = 0; k < 3; ++k) out[1 + k] = 4 * polar::kPi * b * (m[1 + k] - m[0] * r[k]);
}

__device__ __forceinline__ void load_q(const BLay& L, int64_t N, const fp* x, int nchan, int ld, int64_t n, double* q) {
  const int nd = (ld + 1) * (ld + 1);
  for (int c = 0; c < nchan; ++c)
    for (int l = 0; l <= ld; ++l)
      for (int m = 0; m < 2 * l + 1; ++m) q[c * nd + l * l + m] = double(x[bidx(L, N, c, l, n, m, 0)]);
}

// --------------------------------------------------------------------------------------------- power tables
// Atom i of a k-space system s (its place in the system's atom list, ns atoms) has the entries (cos, sin)(m b_a.r)
// of m < nm[a] at tab[t0[s] + (moff_a + m) ns + i] with moff = 0, nm[0], nm[0] + nm[1]: threads of consecutive
// atoms read and write consecutive entries.
__global__ void k_pow_tab(int64_t N, SysDev D, double2* tab) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int a = blockIdx.y;
  if (q >= N) return;
  const int64_t n = D.nodes[q];
  const int s = D.system[n];
  if (D.nk[s] == 0) return;
  const int64_t p0 = D.ptr[s], ns = D.ptr[s + 1] - p0;
  const int32_t* M = D.nm + 3 * s;
  const int64_t moff = a == 0 ? 0 : (a == 1 ? M[0] : M[0] + M[1]);
  const double* b = D.rb + 9 * s + 3 * a;
  const double* r = D.pos + 3 * n;
  const double th = b[0] * r[0] + b[1] * r[1] + b[2] * r[2];
  double2* t = tab + D.t0[s] + moff * ns + (q - p0);
  for (int m = 0; m < M[a]; ++m) {
    double sn, cs;
    sincos(double(m) * th, &sn, &cs);
    t[m * ns] = make_double2(cs, sn);
  }
}
// the three table rows of k-vector k in system s (offsets in entries) and whether n2, n3 are negative
struct KPow {
  int64_t o1, o2, o3;
  bool c2, c3;
  __device__ __forceinline__ KPow(const SysDev& D, int s, int64_t ns, int64_t k) {
    const int32_t* n = D.kn + 3 * k;
    const int32_t* M = D.nm + 3 * s;
    o1 = int64_t(n[0]) * ns;
    o2 = int64_t(M[0] + abs(n[1])) * ns;
    o3 = int64_t(M[0] + M[1] + abs(n[2])) * ns;
    c2 = n[1] < 0;
    c3 = n[2] < 0;
  }
  // e^{i k.r} = cs + i sn of the atom whose tables start at T (D.tab + D.t0[s] + i)
  __device__ __forceinline__ void phase(const double2* T, double& cs, double& sn) const {
    const double2 a = T[o1], b = T[o2], c = T[o3];
    polar::pow_phase(a.x, a.y, b.x, c2 ? -b.y : b.y, c.x, c3 ? -c.y : c.y, cs, sn);
  }
};

// phases of one atom over consecutive k-vectors: z1^n1 z2^n2 is kept while (n1, n2) repeats (kvectors runs n3
// innermost), so most k-vectors cost one table entry and one complex product (the same products as KPow)
struct AtomPhase {
  const double2* T;  // the atom's tables (D.tab + D.t0[s] + i), rows ns apart
  int64_t ns;
  int32_t m0, m01, n1 = -1, n2 = 0;
  double zr = 0, zi = 0;
  __device__ __forceinline__ AtomPhase(const SysDev& D, int s, int64_t ns_, const double2* T_) : T(T_), ns(ns_) {
    m0 = D.nm[3 * s];
    m01 = m0 + D.nm[3 * s + 1];
  }
  __device__ __forceinline__ void at(const int32_t* n, double& cs, double& sn) {
    if (n[0] != n1 || n[1] != n2) {  // uniform over a warp of one system
      n1 = n[0];
      n2 = n[1];
      const double2 a = T[int64_t(n1) * ns], b = T[int64_t(m0 + abs(n2)) * ns];
      polar::cmul(a.x, a.y, b.x, n2 < 0 ? -b.y : b.y, zr, zi);
    }
    const double2 c = T[int64_t(m01 + abs(n[2])) * ns];
    polar::cmul(zr, zi, c.x, n[2] < 0 ? -c.y : c.y, cs, sn);
  }
};

// Per-atom k-space sums: thread (q, c) (grid y) sums chunk c of the k-vectors of atom q's system (system-list order,
// so a warp's k-vector and coefficients are uniform and its power-table reads coalesced) into partial sums
// part[(c W + j) N + q] of the W values j; k_chunk_sum adds the chunks in order into chunk 0. Real-space atoms get
// an empty range (zeros, never read). false: past the last atom
__device__ __forceinline__ bool kchunk(int64_t N, const SysDev& D, int64_t& q, int& s, int64_t& ns, const double2*& T,
                                       int64_t& ka, int64_t& kb) {
  q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= N) return false;
  s = D.system[D.nodes[q]];
  const int64_t p0 = D.ptr[s], nk = D.mode[s] == polar::S_REAL ? 0 : D.nk[s], c = blockIdx.y, nch = gridDim.y;
  ns = D.ptr[s + 1] - p0;
  T = D.tab + D.t0[s] + (q - p0);
  ka = D.k0[s] + nk * c / nch;
  kb = D.k0[s] + nk * (c + 1) / nch;
  return true;
}

// part[j N + q] = sum over the chunks c in order of part[(c W + j) N + q]
__global__ void k_chunk_sum(int64_t N, int W, int nch, double* part) {
  const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= N * W) return;
  double v = part[t];
  for (int c = 1; c < nch; ++c) v += part[int64_t(c) * W * N + t];
  part[t] = v;
}

// charges of every atom as float64 columns in system-list order: Q[c][q] (c < nchan (ld + 1)^2)
__global__ void k_load_q(int64_t N, SysDev D, BLay L, const fp* x, int nchan, int ld, double* Q) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= N) return;
  double qq[8];
  load_q(L, N, x, nchan, ld, D.nodes[q], qq);
  const int nc = nchan * (ld + 1) * (ld + 1);
  if (is_ghost(D, D.nodes[q]))  // a ghost's charges are its owner's, summed on the owner's rank
    for (int c = 0; c < nc; ++c) qq[c] = 0;
  for (int c = 0; c < nc; ++c) Q[c * N + q] = qq[c];
}

// --------------------------------------------------------------------------------------------- k-space kernels
// S_k = sum_n q_n e^{-i k r_n} for the NC columns of every k (block per k, fixed order)
template <int NC>
__global__ void k_sfac(SysDev D, int64_t N, const double* Q, double* Sre, double* Sim) {
  extern __shared__ double sh[];
  const int64_t k = blockIdx.x;
  const int s = D.ksys[k];
  const int64_t p0 = D.ptr[s], ns = D.ptr[s + 1] - p0;
  const KPow P{D, s, ns, k};
  const double2* T = D.tab + D.t0[s];
  double acc[2 * NC];
  for (int i = 0; i < 2 * NC; ++i) acc[i] = 0;
  for (int64_t i = threadIdx.x; i < ns; i += blockDim.x) {
    double sn, cs;
    P.phase(T + i, cs, sn);
    for (int c = 0; c < NC; ++c) {
      const double qq = Q[c * N + p0 + i];
      acc[c] += cs * qq;
      acc[NC + c] -= sn * qq;
    }
  }
  block_sum<2 * NC>(acc, sh);
  if (threadIdx.x == 0)
    for (int c = 0; c < NC; ++c) {
      Sre[k * NC + c] = acc[c];
      Sim[k * NC + c] = acc[NC + c];
    }
}

// lr_feat: per k, A + iB = w conj(F) (both channels) with w = rho 2C / (V k^2), rho = sum_d B_d S_d
__device__ void feat_coeffs(const LrK& K, const double* kv, double k2, double vol, const double* sre, const double* sim,
                            double* A, double* B, double* wr, double* wi) {
  double br[4], bi[4], fr[kMaxF], fi[kMaxF];
  polar::basis_eval(K.dens, kv, k2, br, bi);
  polar::basis_eval(K.feat, kv, k2, fr, fi);
  const double pre = 2 * K.C / (vol * k2);
  for (int c = 0; c < 2; ++c) {
    double rr = 0, ri = 0;
    for (int d = 0; d < K.nd; ++d) {
      const double sr = sre[c * K.nd + d], si = sim[c * K.nd + d];
      rr += br[d] * sr - bi[d] * si;
      ri += br[d] * si + bi[d] * sr;
    }
    wr[c] = rr * pre;
    wi[c] = ri * pre;
    for (int o = 0; o < K.F; ++o) {
      A[c * K.F + o] = wr[c] * fr[o] + wi[c] * fi[o];
      B[c * K.F + o] = wi[c] * fr[o] - wr[c] * fi[o];
    }
  }
}
__global__ void k_feat_coeff(int64_t Kt, LrK K, SysDev D, const double* Sre, const double* Sim, double* A, double* B) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= Kt) return;
  double wr[2], wi[2];
  const int nc = 2 * K.nd, F2 = 2 * K.F;
  feat_coeffs(K, D.kv + 3 * k, D.k2[k], D.vol[D.ksys[k]], Sre + k * nc, Sim + k * nc, A + k * F2, B + k * F2, wr, wi);
}

// real-space scalar features of node n (both channels): sc[c][point][w]
// real-space sums are one block per atom: thread t takes partners t, t + blockDim, ... of the atom's system, and a
// fixed-order block reduction adds them (deterministic); kRsW widths x 2 channels x 4 points per atom
constexpr int kRsT = 64;
constexpr int kRsW = kMaxF / 4;
__device__ void rs_scalar_feats(const LrK& K, const SysDev& D, const BLay& L, int64_t N, const fp* x, int64_t n, int s,
                                int64_t j0, int64_t js, double (&sc)[2][4][kRsW]) {
  const double c4 = K.C / (4 * polar::kPi), dl = K.rs_off_f;
  const int nrs = K.lf ? 4 : 1;
  const double* ri = D.pos + 3 * n;
  for (int c = 0; c < 2; ++c)
    for (int p = 0; p < 4; ++p)
      for (int w = 0; w < kRsW; ++w) sc[c][p][w] = 0;
  for (int64_t qj = D.ptr[s] + j0; qj < D.ptr[s + 1]; qj += js) {
    const int64_t j = D.nodes[qj];
    if (j == n) continue;
    const double* rj = D.pos + 3 * j;
    double q[8], Qs[2][4];
    load_q(L, N, x, 2, K.ld, j, q);
    int ns = 0;
    for (int c = 0; c < 2; ++c) ns = polar::rs_charges(K.ld, q + c * K.nd, dl, Qs[c]);
    for (int bq = 0; bq < nrs; ++bq) {
      double pb[3];
      polar::sub_pos(ri, bq, dl, pb);
      for (int aq = 0; aq < ns; ++aq) {
        double pa[3];
        polar::sub_pos(rj, aq, dl, pa);
        const double d = sqrt((pa[0] - pb[0]) * (pa[0] - pb[0]) + (pa[1] - pb[1]) * (pa[1] - pb[1]) +
                              (pa[2] - pb[2]) * (pa[2] - pb[2]));
        for (int w = 0; w < K.nw; ++w) {
          double kf, kd;
          polar::rs_kernel(d, K.rs_tau[w], c4, kf, kd);
          for (int c = 0; c < 2; ++c) sc[c][bq][w] += Qs[c][aq] * kf;
        }
      }
    }
  }
}

__global__ void k_rs_feat(int64_t N, LrK K, SysDev D, BLay Lq, const fp* x, double* rs_sc) {
  extern __shared__ double sh[];
  const int64_t n = blockIdx.x;
  const int s = D.system[n];
  if (D.mode[s] != polar::S_REAL) return;  // uniform over the block
  double sc[2][4][kRsW];
  rs_scalar_feats(K, D, Lq, N, x, n, s, threadIdx.x, blockDim.x, sc);
  double v[2 * 4 * kRsW];
  for (int i = 0; i < 2 * 4 * kRsW; ++i) v[i] = (&sc[0][0][0])[i];
  block_sum<2 * 4 * kRsW>(v, sh);
  if (threadIdx.x == 0)
    for (int i = 0; i < 2 * 4 * kRsW; ++i) rs_sc[n * 2 * 4 * kRsW + i] = v[i];
}

// k-space projection of the features of every atom of a k-space system (partial sums of chunks, kchunk):
// fk = sum_k A_k[o] cos(k.r_n) - B_k[o] sin(k.r_n), o < f2 = 2F <= F2
template <int F2>
__global__ void k_feat_ksum(int64_t N, int f2, SysDev D, const double* A, const double* B, double* part) {
  int64_t q, ns, ka, kb;
  int s;
  const double2* T;
  if (!kchunk(N, D, q, s, ns, T, ka, kb)) return;
  AtomPhase ph(D, s, ns, T);
  double f[F2];
  for (int o = 0; o < F2; ++o) f[o] = 0;
  for (int64_t k = ka; k < kb; ++k) {
    double sn, cs;
    ph.at(D.kn + 3 * k, cs, sn);
    const double* a = A + k * f2;
    const double* b = B + k * f2;
#pragma unroll
    for (int o = 0; o < F2; ++o)
      if (o < f2) f[o] += a[o] * cs - b[o] * sn;
  }
  double* P = part + int64_t(blockIdx.y) * f2 * N + q;
#pragma unroll
  for (int o = 0; o < F2; ++o)
    if (o < f2) P[o * N] = f[o];
}

// features of every node: k-space projection (fk) or the real-space sums (rs_sc), then self-interaction, slab and
// external field, normalised, into the output blocks
__global__ void k_feat_node(int64_t N, LrK K, SysDev D, BLay Lq, BLay Lo, const fp* x, const double* fk,
                            const double* Ez, const double* rs_sc, const double* momf, fp* out) {
  const int64_t q0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q0 >= N) return;
  const int64_t n = D.nodes[q0];
  const int s = D.system[n], mode = D.mode[s];
  const int F = K.F, F2 = 2 * F;
  double f[2 * kMaxF];
  for (int o = 0; o < F2; ++o) f[o] = 0;
  const double* r = D.pos + 3 * n;
  if (mode == polar::S_REAL) {
    const double(&sc)[2][4][kRsW] = *reinterpret_cast<const double(*)[2][4][kRsW]>(rs_sc + n * 2 * 4 * kRsW);
    for (int c = 0; c < 2; ++c)
      for (int w = 0; w < K.nw; ++w) {
        f[c * F + K.fcol(0, w, 0)] = K.rs_l0[w] * sc[c][0][w];
        if (K.lf)
          for (int m = 0; m < 3; ++m) f[c * F + K.fcol(1, w, m)] = K.rs_l1[w] * (sc[c][polar::perm(m) + 1][w] - sc[c][0][w]);
      }
  } else {
    for (int o = 0; o < F2; ++o) f[o] = fk[o * N + q0];
  }
  double q[8];
  load_q(Lq, N, x, 2, K.ld, n, q);
  const double si_sign = mode == polar::S_REAL ? (K.field_si ? 1.0 : 0.0) : (K.field_si ? 0.0 : -1.0);
  const double* E = D.field + 3 * s;
  const double* bc = D.bary + 3 * s;
  const double V = (r[0] - bc[0]) * E[0] + (r[1] - bc[1]) * E[1] + (r[2] - bc[2]) * E[2];
  for (int c = 0; c < 2; ++c) {
    double* fi = f + c * F;
    if (si_sign != 0)
      for (int l = 0; l <= min(K.ld, K.lf); ++l)
        for (int w = 0; w < K.nw; ++w)
          for (int m = 0; m < 2 * l + 1; ++m) fi[K.fcol(l, w, m)] += si_sign * K.si_feat[l][w] * q[c * K.nd + l * l + m];
    const double ez = mode == polar::S_KSLAB ? Ez[2 * s + c] : 0.0;
    double mf[4] = {0, 0, 0, 0};  // molecule in a box: [V, x, y, z] of graph_longrange's feature correction (V^0.333333)
    if (mode == polar::S_KMOL) {
      double ma, mb;
      mol_coef(K.C, D.vol[s], 0.333333, ma, mb);
      mol_fld(momf + 10 * s + 5 * c, ma, mb, r, mf);
    }
    for (int col = 0; col < F; ++col) {
      const double* M = K.ext[col];
      double v = 0.5 * (M[0] * V + M[1] * E[2] + M[2] * E[0] + M[3] * E[1]);
      v += M[0] * ez * r[2] + M[1] * ez;
      if (mode == polar::S_KMOL) v += M[0] * mf[0] + M[1] * mf[3] + M[2] * mf[1] + M[3] * mf[2];
      fi[col] = (fi[col] + v) / K.norms[col];
    }
    for (int l = 0; l <= K.lf; ++l)
      for (int m = 0; m < 2 * l + 1; ++m)
        for (int w = 0; w < K.nw; ++w) out[bidx(Lo, N, c, l, n, m, w)] = fp(fi[K.fcol(l, w, m)]);
  }
}

// per-system z-dipole of both channels (slab correction): Ez_c = C mz_c / V
__global__ void k_slab_ez(SysDev D, BLay L, int64_t N, const fp* x, int nchan, int ld, double C, double* Ez) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double m[2] = {0, 0};
  if (D.mode[s] == polar::S_KSLAB)
    for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
      const int64_t n = D.nodes[q];
      double qq[8];
      load_q(L, N, x, nchan, ld, n, qq);
      const int nd = (ld + 1) * (ld + 1);
      for (int c = 0; c < nchan; ++c) m[c] += D.pos[3 * n + 2] * qq[c * nd] + (ld ? qq[c * nd + 2] : 0.0);
    }
  block_sum<2>(m, sh);
  if (threadIdx.x == 0)
    for (int c = 0; c < nchan; ++c) Ez[nchan * s + c] = D.mode[s] == polar::S_KSLAB ? C * m[c] / D.vol[s] : 0.0;
}

// barycentres of the systems
__global__ void k_bary(SysDev D, double* bary) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double v[3] = {0, 0, 0};
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x)
    for (int c = 0; c < 3; ++c) v[c] += D.pos[3 * D.nodes[q] + c];
  block_sum<3>(v, sh);
  const int64_t n = D.ptr[s + 1] - D.ptr[s];
  if (threadIdx.x == 0)
    for (int c = 0; c < 3; ++c) bary[3 * s + c] = n ? v[c] / double(n) : 0.0;
}
__global__ void k_gather_pos(int64_t N, const int64_t* perm, const double* pos, double* out) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  for (int c = 0; c < 3; ++c) out[3 * j + c] = pos[3 * perm[j] + c];
}

// ---------------------------------------------------------------- molecule in a box
// extent (max - min) of the atoms of every system along x, y, z, from the positions in input order: ext[3 s + c]
__global__ void k_extent(SysDev D, const int64_t* perm, const double* pos, double* ext) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
    const double* r = pos + 3 * perm[D.nodes[q]];
    for (int c = 0; c < 3; ++c) {
      lo[c] = fmin(lo[c], r[c]);
      hi[c] = fmax(hi[c], r[c]);
    }
  }
  // fixed-order reduction of the minima and maxima through shared memory (exact: min and max do not round)
  for (int c = 0; c < 3; ++c) {
    sh[threadIdx.x * 6 + c] = lo[c];
    sh[threadIdx.x * 6 + 3 + c] = hi[c];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int t = 1; t < blockDim.x; ++t)
      for (int c = 0; c < 3; ++c) {
        lo[c] = fmin(lo[c], sh[t * 6 + c]);
        hi[c] = fmax(hi[c], sh[t * 6 + 3 + c]);
      }
    for (int c = 0; c < 3; ++c) ext[3 * s + c] = D.ptr[s + 1] > D.ptr[s] ? hi[c] - lo[c] : 0.0;
  }
}
// moments [Qt, D, T] of each of nchan channels of a molecule-in-box system (block per system): mom[(s nchan + c) 5]
__global__ void k_mol_moments(SysDev D, BLay L, int64_t N, const fp* x, int nchan, int ld, double* mom) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  if (D.mode[s] != polar::S_KMOL) return;  // uniform over the block
  double v[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const int nd = (ld + 1) * (ld + 1);
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
    const int64_t n = D.nodes[q];
    const double* r = D.pos + 3 * n;
    double qq[8];
    load_q(L, N, x, nchan, ld, n, qq);
    for (int c = 0; c < nchan; ++c) {
      const double* qi = qq + c * nd;
      const double p[3] = {ld ? qi[3] : 0.0, ld ? qi[1] : 0.0, ld ? qi[2] : 0.0};
      double* w = v + 5 * c;
      w[0] += qi[0];
      for (int k = 0; k < 3; ++k) w[1 + k] += qi[0] * r[k] + p[k];
      w[4] += qi[0] * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) + 2 * (p[0] * r[0] + p[1] * r[1] + p[2] * r[2]);
    }
  }
  block_sum<10>(v, sh);
  if (threadIdx.x == 0)
    for (int i = 0; i < 5 * nchan; ++i) mom[int64_t(s) * 5 * nchan + i] = v[i];
}

// ---------------------------------------------------------------- lr_feat backward
// dE/d(pre-normalisation feature) of node n: Gf[c * F + col]
__device__ __forceinline__ void load_gf(const LrK& K, const BLay& Lo, int64_t N, const fp* go, int64_t n, double* g) {
  for (int c = 0; c < 2; ++c)
    for (int l = 0; l <= K.lf; ++l)
      for (int m = 0; m < 2 * l + 1; ++m)
        for (int w = 0; w < K.nw; ++w) {
          const int col = K.fcol(l, w, m);
          g[c * K.F + col] = double(go[bidx(Lo, N, c, l, n, m, w)]) / K.norms[col];
        }
}
// the same as float64 columns in system-list order: G[o][q]
__global__ void k_load_g(int64_t N, LrK K, SysDev D, BLay Lo, const fp* go, double* G) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= N) return;
  double g[2 * kMaxF];
  load_gf(K, Lo, N, go, D.nodes[q], g);
  if (is_ghost(D, D.nodes[q]))
    for (int o = 0; o < 2 * K.F; ++o) g[o] = 0;
  for (int o = 0; o < 2 * K.F; ++o) G[o * N + q] = g[o];
}
// gA_k = sum_n cos G_n, gB_k = -sum_n sin G_n (block per k); F2 bounds f2 = 2F
template <int F2>
__global__ void k_feat_gsum(SysDev D, int f2, int64_t N, const double* G, double* gA, double* gB) {
  extern __shared__ double sh[];
  const int64_t k = blockIdx.x;
  const int s = D.ksys[k];
  const int64_t p0 = D.ptr[s], ns = D.ptr[s + 1] - p0;
  const KPow P{D, s, ns, k};
  const double2* T = D.tab + D.t0[s];
  double acc[2 * F2];
  for (int i = 0; i < 2 * F2; ++i) acc[i] = 0;
  for (int64_t i = threadIdx.x; i < ns; i += blockDim.x) {
    double sn, cs;
    P.phase(T + i, cs, sn);
#pragma unroll
    for (int o = 0; o < F2; ++o)
      if (o < f2) {
        const double g = G[o * N + p0 + i];
        acc[o] += cs * g;
        acc[F2 + o] -= sn * g;
      }
  }
  block_sum<2 * F2>(acc, sh);
  if (threadIdx.x == 0)
#pragma unroll
    for (int o = 0; o < F2; ++o)
      if (o < f2) {
        gA[k * f2 + o] = acc[o];
        gB[k * f2 + o] = acc[F2 + o];
      }
}
// per k: dS (for dq and phase forces), A, B (recomputed) and the strain derivative W_k
__global__ void k_feat_kback(int64_t Kt, LrK K, SysDev D, const double* Sre, const double* Sim, const double* gA,
                             const double* gB, double* A, double* B, double* dSr, double* dSi, double* Wk) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= Kt) return;
  const int nd = K.nd, F = K.F, nc = 2 * nd, F2 = 2 * F;
  const double* kv = D.kv + 3 * k;
  const double k2 = D.k2[k], vol = D.vol[D.ksys[k]];
  const double* sre = Sre + k * nc;
  const double* sim = Sim + k * nc;
  double wr[2], wi[2];
  feat_coeffs(K, kv, k2, vol, sre, sim, A + k * F2, B + k * F2, wr, wi);
  const double pre = 2 * K.C / (vol * k2);
  double br[4], bi[4], fr[kMaxF], fi[kMaxF];
  polar::basis_eval(K.dens, kv, k2, br, bi);
  polar::basis_eval(K.feat, kv, k2, fr, fi);
  double Dv[3] = {0, 0, 0}, Ek = 0;
  for (int c = 0; c < 2; ++c) {
    const double* ga = gA + k * F2 + c * F;
    const double* gb = gB + k * F2 + c * F;
    double dwr = 0, dwi = 0;
    for (int o = 0; o < F; ++o) {
      dwr += ga[o] * fr[o] - gb[o] * fi[o];
      dwi += ga[o] * fi[o] + gb[o] * fr[o];
      Ek += A[k * F2 + c * F + o] * ga[o] + B[k * F2 + c * F + o] * gb[o];
    }
    const double xr = pre * dwr, xi = -pre * dwi;
    for (int d = 0; d < nd; ++d) {
      dSr[k * nc + c * nd + d] = pre * (dwr * br[d] + dwi * bi[d]);
      dSi[k * nc + c * nd + d] = pre * (-dwr * bi[d] + dwi * br[d]);
    }
    for (int b = 0; b < 3; ++b) {
      double dbr[4], dbi[4], dfr[kMaxF], dfi[kMaxF];
      polar::basis_grad(K.dens, kv, k2, b, dbr, dbi);
      polar::basis_grad(K.feat, kv, k2, b, dfr, dfi);
      double tr = 0, ti = 0;
      for (int d = 0; d < nd; ++d) {
        tr += dbr[d] * sre[c * nd + d] - dbi[d] * sim[c * nd + d];
        ti += dbr[d] * sim[c * nd + d] + dbi[d] * sre[c * nd + d];
      }
      double ur = 0, ui = 0;
      for (int o = 0; o < F; ++o) {
        ur += dfr[o] * ga[o] - dfi[o] * gb[o];
        ui += -dfr[o] * gb[o] - dfi[o] * ga[o];
      }
      Dv[b] += tr * xr - ti * xi + wr[c] * ur - wi[c] * ui;
    }
  }
  for (int b = 0; b < 3; ++b) Dv[b] -= 2 * kv[b] * Ek / k2;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) Wk[9 * k + 3 * a + b] = -kv[a] * Dv[b] - (a == b ? Ek : 0.0);
}
// per system: [mean of a_n (external field), gamma_c and Ez_c (slab)], a_n = 0.5 sum_c,col G M[col][0] (G the
// gradient columns of k_load_g)
__global__ void k_feat_sys_bwd(SysDev D, LrK K, int64_t N, const double* G, const double* Ez, double* out) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double v[3] = {0, 0, 0};
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
    const double z = D.pos[3 * D.nodes[q] + 2];
    for (int c = 0; c < 2; ++c)
      for (int col = 0; col < K.F; ++col) {
        const double g = G[(c * K.F + col) * N + q];
        v[0] += 0.5 * g * K.ext[col][0];
        v[1 + c] += g * (K.ext[col][0] * z + K.ext[col][1]);
      }
  }
  block_sum<3>(v, sh);
  const int64_t n = D.ptr[s + 1] - D.ptr[s];
  if (threadIdx.x == 0) {
    out[5 * s] = n ? v[0] / double(n) : 0.0;
    out[5 * s + 1] = v[1];
    out[5 * s + 2] = v[2];
    out[5 * s + 3] = Ez[2 * s];
    out[5 * s + 4] = Ez[2 * s + 1];
  }
}
// molecule-in-box feature correction, backward (polar::mol_backward on the CPU), block per system: from the gradient
// columns G and the forward moments momf, per channel [dQt, dT, dD_x, dD_y, dD_z] into momb[(s 2 + c) 5] and the
// volume term (a ~ V^-e, b ~ 1/V) summed over the channels into xv[s]
__global__ void k_mol_feat_bwd_sys(SysDev D, LrK K, int64_t N, const double* G, const double* momf, double* momb,
                                   double* xv) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  if (D.mode[s] != polar::S_KMOL) return;
  // per channel: G0, R2, Gr, Rg[3], GE[3]
  double v[18];
  for (int i = 0; i < 18; ++i) v[i] = 0;
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
    const double* r = D.pos + 3 * D.nodes[q];
    for (int c = 0; c < 2; ++c) {
      double e[4] = {0, 0, 0, 0};
      for (int col = 0; col < K.F; ++col) {
        const double g = G[(c * K.F + col) * N + q];
        for (int j = 0; j < 4; ++j) e[j] += g * K.ext[col][j];
      }
      const double g4[4] = {e[0], e[2], e[3], e[1]};
      double* w = v + 9 * c;
      w[0] += g4[0];
      w[1] += g4[0] * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
      for (int k = 0; k < 3; ++k) {
        w[3 + k] += g4[0] * r[k];
        w[6 + k] += g4[1 + k];
        w[2] += g4[1 + k] * r[k];
      }
    }
  }
  block_sum<18>(v, sh);
  if (threadIdx.x != 0) return;
  const double ex = 0.333333;
  double x = 0;
  for (int c = 0; c < 2; ++c) {
    const double* M = momf + 10 * s + 5 * c;
    const double* w = v + 9 * c;
    double ma, mb;
    mol_coef(K.C, D.vol[s], ex, ma, mb);
    const double fpb = 4 * polar::kPi * mb, tp = 2 * polar::kPi * mb;
    const double G0 = w[0], R2 = w[1], Gr = w[2];
    const double DRg = M[1] * w[3] + M[2] * w[4] + M[3] * w[5];
    const double DGE = M[1] * w[6] + M[2] * w[7] + M[3] * w[8];
    const double LA = ma * M[0] * G0;
    const double LB = mb * (4 * polar::kPi * DRg - 2 * polar::kPi * M[4] * G0 - 2 * polar::kPi * M[0] * R2) +
                      fpb * (DGE - M[0] * Gr);
    double* o = momb + 10 * s + 5 * c;
    o[0] = ma * G0 - tp * R2 - fpb * Gr;
    o[1] = -tp * G0;
    for (int k = 0; k < 3; ++k) o[2 + k] = fpb * (w[3 + k] + w[6 + k]);
    x += ex * LA + LB;
  }
  xv[s] = x;
}
// real-space receiver weights dE/d(scalar feature) per node: dsc[n][c][point][w]
__global__ void k_feat_dsc(int64_t N, LrK K, SysDev D, BLay Lo, const fp* go, double* dsc) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N || D.mode[D.system[n]] != polar::S_REAL) return;
  double g[2 * kMaxF];
  load_gf(K, Lo, N, go, n, g);
  double* d = dsc + n * 2 * 4 * K.nw;
  for (int i = 0; i < 2 * 4 * K.nw; ++i) d[i] = 0;
  for (int c = 0; c < 2; ++c)
    for (int w = 0; w < K.nw; ++w) {
      d[(c * 4) * K.nw + w] += K.rs_l0[w] * g[c * K.F + K.fcol(0, w, 0)];
      if (K.lf)
        for (int m = 0; m < 3; ++m) {
          const double v = K.rs_l1[w] * g[c * K.F + K.fcol(1, w, m)];
          d[(c * 4 + polar::perm(m) + 1) * K.nw + w] += v;
          d[(c * 4) * K.nw + w] -= v;
        }
    }
}
// real-space pair sums of the feature backward, block per atom: dE/d(its displaced charges) and dE/dr
__global__ void k_rs_feat_bwd(int64_t N, LrK K, SysDev D, BLay Lq, const fp* x, const double* dsc, double* rs_bwd) {
  extern __shared__ double sh[];
  const int64_t n = blockIdx.x;
  const int s = D.system[n];
  if (D.mode[s] != polar::S_REAL) return;
  const int nd = K.nd;
  const double* r = D.pos + 3 * n;
  double q[8], gp[3] = {0, 0, 0};
  load_q(Lq, N, x, 2, K.ld, n, q);
  const double c4 = K.C / (4 * polar::kPi), dl = K.rs_off_f;
  const int nrs = K.lf ? 4 : 1;
  double Qi[2][4], dQi[2][4] = {};
  int nsi = 0;
  for (int c = 0; c < 2; ++c) nsi = polar::rs_charges(K.ld, q + c * nd, dl, Qi[c]);
  const double* dsn = dsc + n * 2 * 4 * K.nw;
  for (int64_t qj = D.ptr[s] + threadIdx.x; qj < D.ptr[s + 1]; qj += blockDim.x) {
    const int64_t j = D.nodes[qj];
    if (j == n) continue;
    const double* rj = D.pos + 3 * j;
    double qjv[8], Qj[2][4];
    load_q(Lq, N, x, 2, K.ld, j, qjv);
    int nsj = 0;
    for (int c = 0; c < 2; ++c) nsj = polar::rs_charges(K.ld, qjv + c * nd, dl, Qj[c]);
    const double* dsj = dsc + j * 2 * 4 * K.nw;
    for (int bq = 0; bq < nrs; ++bq) {  // n receives j's charges
      double pb[3];
      polar::sub_pos(r, bq, dl, pb);
      for (int aq = 0; aq < nsj; ++aq) {
        double pa[3], dv[3];
        polar::sub_pos(rj, aq, dl, pa);
        for (int k = 0; k < 3; ++k) dv[k] = pb[k] - pa[k];
        const double d = sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
        double t = 0;
        for (int w = 0; w < K.nw; ++w) {
          double kf, kd;
          polar::rs_kernel(d, K.rs_tau[w], c4, kf, kd);
          for (int c = 0; c < 2; ++c) t += dsn[(c * 4 + bq) * K.nw + w] * Qj[c][aq] * kd;
        }
        if (d > 0)
          for (int k = 0; k < 3; ++k) gp[k] += t * dv[k] / d;
      }
    }
    for (int bq = 0; bq < nrs; ++bq) {  // n's charges at j's receiver points
      double pb[3];
      polar::sub_pos(rj, bq, dl, pb);
      for (int aq = 0; aq < nsi; ++aq) {
        double pa[3], dv[3];
        polar::sub_pos(r, aq, dl, pa);
        for (int k = 0; k < 3; ++k) dv[k] = pa[k] - pb[k];
        const double d = sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
        double t = 0;
        for (int w = 0; w < K.nw; ++w) {
          double kf, kd;
          polar::rs_kernel(d, K.rs_tau[w], c4, kf, kd);
          for (int c = 0; c < 2; ++c) {
            const double ds = dsj[(c * 4 + bq) * K.nw + w];
            dQi[c][aq] += ds * kf;
            t += ds * Qi[c][aq] * kd;
          }
        }
        if (d > 0)
          for (int k = 0; k < 3; ++k) gp[k] += t * dv[k] / d;
      }
    }
  }
  double v[11];
  for (int c = 0; c < 2; ++c)
    for (int p = 0; p < 4; ++p) v[4 * c + p] = dQi[c][p];
  for (int k = 0; k < 3; ++k) v[8 + k] = gp[k];
  block_sum<11>(v, sh);
  if (threadIdx.x == 0)
    for (int i = 0; i < 11; ++i) rs_bwd[n * 11 + i] = v[i];
}
// k-space backward of every atom of a k-space system (partial sums of chunks, kchunk): [dq (NC = 2 nd), the phase
// gradient (3)], dq = sum_k cos dSr - sin dSi, phase gradient -sum_k k [sin (A.G + dSr.q) + cos (B.G + dSi.q)]
template <int F2, int NC>
__global__ void k_feat_ksum_bwd(int64_t N, int f2, SysDev D, const double* A, const double* B, const double* dSr,
                                const double* dSi, const double* Q, const double* G, double* part) {
  int64_t q, ns, ka, kb;
  int s;
  const double2* T;
  if (!kchunk(N, D, q, s, ns, T, ka, kb)) return;
  AtomPhase ph(D, s, ns, T);
  double g[F2], qv[NC], acc[NC + 3];
#pragma unroll
  for (int o = 0; o < F2; ++o) g[o] = o < f2 ? G[o * N + q] : 0.0;
  for (int i = 0; i < NC; ++i) qv[i] = Q[i * N + q];
  for (int i = 0; i < NC + 3; ++i) acc[i] = 0;
  for (int64_t k = ka; k < kb; ++k) {
    double sn, cs;
    ph.at(D.kn + 3 * k, cs, sn);
    const double* a = A + k * f2;
    const double* b = B + k * f2;
    const double* sr = dSr + k * NC;
    const double* si = dSi + k * NC;
    double pa = 0, pb = 0;
#pragma unroll
    for (int o = 0; o < F2; ++o)
      if (o < f2) {
        pa += a[o] * g[o];
        pb += b[o] * g[o];
      }
    for (int i = 0; i < NC; ++i) {
      acc[i] += cs * sr[i] - sn * si[i];
      pa += sr[i] * qv[i];
      pb += si[i] * qv[i];
    }
    const double t = sn * pa + cs * pb;
    const double* kv = D.kv + 3 * k;
    for (int c = 0; c < 3; ++c) acc[NC + c] -= kv[c] * t;
  }
  double* P = part + int64_t(blockIdx.y) * (NC + 3) * N + q;
  for (int i = 0; i < NC + 3; ++i) P[i * N] = acc[i];
}
// per node: dq into the input gradient, dE/dpos into g_pos, non-phase dE/dpos into gp (virial r (x) gp)
__global__ void k_feat_node_bwd(int64_t N, LrK K, SysDev D, BLay Lq, BLay Lo, const fp* x, const fp* go,
                                const double* kb, const double* sysb, const double* rs_bwd, const double* momf,
                                const double* momb, fp* gx, double* gpos, double* gp_np) {
  const int64_t q0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q0 >= N) return;
  const int64_t n = D.nodes[q0];
  if (is_ghost(D, n)) {  // no gradient at a domain's ghost: its owner's rank adds it
    for (int c = 0; c < 3; ++c) gp_np[3 * n + c] = 0;
    return;
  }
  const int s = D.system[n], mode = D.mode[s];
  const int nd = K.nd, F = K.F, nc = 2 * nd;
  double g[2 * kMaxF], q[8], dq[8], gp[3] = {0, 0, 0}, gph[3] = {0, 0, 0};
  load_gf(K, Lo, N, go, n, g);
  load_q(Lq, N, x, 2, K.ld, n, q);
  for (int i = 0; i < nc; ++i) dq[i] = 0;
  const double* r = D.pos + 3 * n;
  const double* E = D.field + 3 * s;
  // external field: (a_n - mean a) E
  {
    double a = 0;
    for (int c = 0; c < 2; ++c)
      for (int col = 0; col < F; ++col) a += 0.5 * g[c * F + col] * K.ext[col][0];
    for (int k = 0; k < 3; ++k) gp[k] += (a - sysb[5 * s]) * E[k];
  }
  const double si_sign = mode == polar::S_REAL ? (K.field_si ? 1.0 : 0.0) : (K.field_si ? 0.0 : -1.0);
  if (si_sign != 0)
    for (int c = 0; c < 2; ++c)
      for (int l = 0; l <= min(K.ld, K.lf); ++l)
        for (int w = 0; w < K.nw; ++w)
          for (int m = 0; m < 2 * l + 1; ++m) dq[c * nd + l * l + m] += si_sign * K.si_feat[l][w] * g[c * F + K.fcol(l, w, m)];
  if (mode == polar::S_KSLAB)
    for (int c = 0; c < 2; ++c) {
      const double gam = sysb[5 * s + 1 + c], ez = sysb[5 * s + 3 + c], dmz = gam * K.C / D.vol[s];
      double az = 0;
      for (int col = 0; col < F; ++col) az += g[c * F + col] * K.ext[col][0];
      dq[c * nd] += dmz * r[2];
      if (K.ld) dq[c * nd + 2] += dmz;
      gp[2] += dmz * q[c * nd] + ez * az;
    }
  if (mode == polar::S_KMOL)  // molecule in a box: graph_longrange's feature correction (k_mol_feat_bwd_sys)
    for (int c = 0; c < 2; ++c) {
      double ma, mb;
      mol_coef(K.C, D.vol[s], 0.333333, ma, mb);
      const double fpb = 4 * polar::kPi * mb;
      const double* M = momf + 10 * s + 5 * c;
      const double* o = momb + 10 * s + 5 * c;
      double e[4] = {0, 0, 0, 0};
      for (int col = 0; col < F; ++col)
        for (int j = 0; j < 4; ++j) e[j] += g[c * F + col] * K.ext[col][j];
      const double g4[4] = {e[0], e[2], e[3], e[1]};
      const double* qc = q + c * nd;
      const double pp[3] = {K.ld ? qc[3] : 0.0, K.ld ? qc[1] : 0.0, K.ld ? qc[2] : 0.0};
      const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
      dq[c * nd] += o[0] + o[2] * r[0] + o[3] * r[1] + o[4] * r[2] + o[1] * r2;
      if (K.ld) {
        dq[c * nd + 3] += o[2] + 2 * o[1] * r[0];
        dq[c * nd + 1] += o[3] + 2 * o[1] * r[1];
        dq[c * nd + 2] += o[4] + 2 * o[1] * r[2];
      }
      for (int k = 0; k < 3; ++k)
        gp[k] += g4[0] * fpb * (M[1 + k] - M[0] * r[k]) - fpb * M[0] * g4[1 + k] + o[2 + k] * qc[0] +
                 2 * o[1] * (qc[0] * r[k] + pp[k]);
    }
  if (mode == polar::S_REAL) {
    const double* rb = rs_bwd + n * 11;  // dE/d(displaced charges) [2][4] and dE/dr [3] of the pair sums
    double dQi[2][4];
    for (int c = 0; c < 2; ++c)
      for (int p = 0; p < 4; ++p) dQi[c][p] = rb[4 * c + p];
    for (int k = 0; k < 3; ++k) gp[k] += rb[8 + k];
    for (int c = 0; c < 2; ++c) polar::rs_charges_bwd(K.ld, dQi[c], K.rs_off_f, dq + c * nd);
  } else {
    for (int i = 0; i < nc; ++i) dq[i] += kb[i * N + q0];
    for (int c = 0; c < 3; ++c) gph[c] = kb[(nc + c) * N + q0];
  }
  if (gx)
    for (int c = 0; c < 2; ++c)
      for (int l = 0; l <= K.ld; ++l)
        for (int m = 0; m < 2 * l + 1; ++m) gx[bidx(Lq, N, c, l, n, m, 0)] += fp(dq[c * nd + l * l + m]);
  for (int c = 0; c < 3; ++c) {
    gpos[3 * n + c] += gp[c] + gph[c];
    gp_np[3 * n + c] = gp[c];
  }
}
// strain derivative per system: sum over its k of W_k, r (x) gp of its atoms and the slab volume terms
// (once: 1, or 0 on all but one rank of a domain decomposition, which compute the per-k and per-system terms alike)
__global__ void k_lr_strain(SysDev D, const double* Wk, const double* gp_np, const double* vterm, double once,
                            double* g_strain) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  if (Wk)
    for (int64_t k = D.k0[s] + threadIdx.x; k < D.k0[s] + D.nk[s]; k += blockDim.x)
      for (int i = 0; i < 9; ++i) W[i] += once * Wk[9 * k + i];
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
    const int64_t n = D.nodes[q];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += D.pos[3 * n + a] * gp_np[3 * n + b];
  }
  block_sum<9>(W, sh);
  if (threadIdx.x == 0) {
    const double v = vterm ? once * vterm[s] : 0.0;
    for (int i = 0; i < 9; ++i) g_strain[9 * s + i] += W[i] - ((i % 4 == 0) ? v : 0.0);
  }
}
__global__ void k_feat_vterm(int64_t S, const double* sysb, const int32_t* mode, const double* molx, double* v) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  v[s] = mode[s] == polar::S_KSLAB ? sysb[5 * s + 1] * sysb[5 * s + 3] + sysb[5 * s + 2] * sysb[5 * s + 4]
                                   : (mode[s] == polar::S_KMOL ? molx[s] : 0.0);
}

// ---------------------------------------------------------------- lr_energy
// per k: (dSr, dSi) = (Re, -Im) of (2C / (V k^2)) conj(rho) B_d, rho = sum_d B_d S_d
__global__ void k_en_coeff(int64_t Kt, LrK K, SysDev D, const double* Sre, const double* Sim, double* dSr, double* dSi) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= Kt) return;
  const int nd = K.nd;
  const double* kv = D.kv + 3 * k;
  const double k2 = D.k2[k];
  double br[4], bi[4];
  polar::basis_eval(K.dens, kv, k2, br, bi);
  double rr = 0, ri = 0;
  for (int d = 0; d < nd; ++d) {
    rr += br[d] * Sre[k * nd + d] - bi[d] * Sim[k * nd + d];
    ri += br[d] * Sim[k * nd + d] + bi[d] * Sre[k * nd + d];
  }
  const double pre = 2 * K.C / (D.vol[D.ksys[k]] * k2);
  for (int d = 0; d < nd; ++d) {
    dSr[k * nd + d] = pre * (rr * br[d] + ri * bi[d]);
    dSi[k * nd + d] = pre * (-rr * bi[d] + ri * br[d]);
  }
}
// real-space potential of every displaced charge of an atom (lr_energy), block per atom
__global__ void k_rs_en_phi(int64_t N, LrK K, SysDev D, BLay Lq, const fp* x, double* rs_phi) {
  extern __shared__ double sh[];
  const int64_t n = blockIdx.x;
  const int s = D.system[n];
  if (D.mode[s] != polar::S_REAL) return;
  const double* r = D.pos + 3 * n;
  const double c4 = K.C / (4 * polar::kPi), dl = K.rs_off_e;
  const int nsi = K.ld ? 4 : 1;
  double phi[4] = {0, 0, 0, 0};
  for (int64_t qj = D.ptr[s] + threadIdx.x; qj < D.ptr[s + 1]; qj += blockDim.x) {
    const int64_t j = D.nodes[qj];
    if (j == n) continue;
    double qj4[4], Qj[4];
    load_q(Lq, N, x, 1, K.ld, j, qj4);
    const int nsj = polar::rs_charges(K.ld, qj4, dl, Qj);
    for (int bq = 0; bq < nsi; ++bq) {
      double pb[3];
      polar::sub_pos(r, bq, dl, pb);
      for (int aq = 0; aq < nsj; ++aq) {
        double pa[3];
        polar::sub_pos(D.pos + 3 * j, aq, dl, pa);
        const double d = sqrt((pa[0] - pb[0]) * (pa[0] - pb[0]) + (pa[1] - pb[1]) * (pa[1] - pb[1]) +
                              (pa[2] - pb[2]) * (pa[2] - pb[2]));
        double kf, kd;
        polar::rs_kernel(d, K.sigma_d, c4, kf, kd);
        phi[bq] += Qj[aq] * kf;
      }
    }
  }
  block_sum<4>(phi, sh);
  if (threadIdx.x == 0)
    for (int i = 0; i < 4; ++i) rs_phi[n * 4 + i] = phi[i];
}
// k-space potential of every atom of a k-space system (partial sums of chunks, kchunk): sum_k cos dSr - sin dSi
template <int ND>
__global__ void k_en_ksum(int64_t N, SysDev D, const double* dSr, const double* dSi, double* part) {
  int64_t q, ns, ka, kb;
  int s;
  const double2* T;
  if (!kchunk(N, D, q, s, ns, T, ka, kb)) return;
  AtomPhase ph(D, s, ns, T);
  double p[ND];
  for (int d = 0; d < ND; ++d) p[d] = 0;
  for (int64_t k = ka; k < kb; ++k) {
    double sn, cs;
    ph.at(D.kn + 3 * k, cs, sn);
    for (int d = 0; d < ND; ++d) p[d] += cs * dSr[k * ND + d] - sn * dSi[k * ND + d];
  }
  double* P = part + int64_t(blockIdx.y) * ND * N + q;
  for (int d = 0; d < ND; ++d) P[d * N] = p[d];
}
// potential P_n = dE/dq_n (quadratic form) and the per-atom energy 0.5 q.P + E.(q r + p)
__global__ void k_en_node(int64_t N, LrK K, SysDev D, BLay Lq, const fp* x, const double* pk, const double* Ez,
                          const double* rs_phi, const double* mome, double* P, fp* out) {
  const int64_t q0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q0 >= N) return;
  const int64_t n = D.nodes[q0];
  const int s = D.system[n], mode = D.mode[s];
  const int nd = K.nd;
  double q[4], p[4] = {0, 0, 0, 0};
  load_q(Lq, N, x, 1, K.ld, n, q);
  const double* r = D.pos + 3 * n;
  if (mode == polar::S_REAL) {
    const double dl = K.rs_off_e;
    double phi[4];
    for (int i = 0; i < 4; ++i) phi[i] = rs_phi[n * 4 + i];
    polar::rs_charges_bwd(K.ld, phi, dl, p);
    if (K.energy_si)
      for (int l = 0; l <= K.ld; ++l)
        for (int m = 0; m < 2 * l + 1; ++m) p[l * l + m] += K.si_energy[l] * q[l * l + m];
  } else {
    if (!K.energy_si)
      for (int l = 0; l <= K.ld; ++l)
        for (int m = 0; m < 2 * l + 1; ++m) p[l * l + m] -= K.si_energy[l] * q[l * l + m];
    if (mode == polar::S_KSLAB) {
      p[0] += Ez[s] * r[2];
      if (K.ld) p[2] += Ez[s];
    }
    if (mode == polar::S_KMOL) {  // molecule in a box: graph_longrange's energy correction (V^0.3333)
      double ma, mb, mf[4];
      mol_coef(K.C, D.vol[s], 0.3333, ma, mb);
      mol_fld(mome + 5 * s, ma, mb, r, mf);
      p[0] += mf[0];
      if (K.ld) {
        p[3] += mf[1];
        p[1] += mf[2];
        p[2] += mf[3];
      }
    }
    for (int d = 0; d < nd; ++d) p[d] += pk[d * N + q0];
  }
  const double* E = D.field + 3 * s;
  double e = 0;
  for (int d = 0; d < nd; ++d) {
    e += 0.5 * q[d] * p[d];
    P[n * nd + d] = p[d];
  }
  e += q[0] * (r[0] * E[0] + r[1] * E[1] + r[2] * E[2]);
  if (K.ld) e += q[3] * E[0] + q[1] * E[1] + q[2] * E[2];
  out[n] = fp(e);
}
// real-space dE/dr of an atom (lr_energy, unit gradient), block per atom
__global__ void k_rs_en_force(int64_t N, LrK K, SysDev D, BLay Lq, const fp* x, double* rs_g) {
  extern __shared__ double sh[];
  const int64_t n = blockIdx.x;
  const int s = D.system[n];
  if (D.mode[s] != polar::S_REAL) return;
  double q[4], gp[3] = {0, 0, 0};
  load_q(Lq, N, x, 1, K.ld, n, q);
  const double* r = D.pos + 3 * n;
  const double c4 = K.C / (4 * polar::kPi), dl = K.rs_off_e;
  double Qi[4];
  const int nsi = polar::rs_charges(K.ld, q, dl, Qi);
  for (int64_t qj = D.ptr[s] + threadIdx.x; qj < D.ptr[s + 1]; qj += blockDim.x) {
    const int64_t j = D.nodes[qj];
    if (j == n) continue;
    double qj4[4], Qj[4];
    load_q(Lq, N, x, 1, K.ld, j, qj4);
    const int nsj = polar::rs_charges(K.ld, qj4, dl, Qj);
    for (int bq = 0; bq < nsi; ++bq) {
      double pb[3];
      polar::sub_pos(r, bq, dl, pb);
      for (int aq = 0; aq < nsj; ++aq) {
        double pa[3], dv[3];
        polar::sub_pos(D.pos + 3 * j, aq, dl, pa);
        for (int k = 0; k < 3; ++k) dv[k] = pb[k] - pa[k];
        const double d = sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
        double kf, kd;
        polar::rs_kernel(d, K.sigma_d, c4, kf, kd);
        if (d > 0)
          for (int k = 0; k < 3; ++k) gp[k] += Qi[bq] * Qj[aq] * kd * dv[k] / d;
      }
    }
  }
  block_sum<3>(gp, sh);
  if (threadIdx.x == 0)
    for (int k = 0; k < 3; ++k) rs_g[n * 3 + k] = gp[k];
}
// k-space phase gradient of every atom of a k-space system (partial sums of chunks, kchunk), unit gamma:
// -sum_k k [sin (dSr.q) + cos (dSi.q)]
template <int ND>
__global__ void k_en_ksum_bwd(int64_t N, SysDev D, const double* dSr, const double* dSi, const double* Q,
                              double* part) {
  int64_t q, ns, ka, kb;
  int s;
  const double2* T;
  if (!kchunk(N, D, q, s, ns, T, ka, kb)) return;
  AtomPhase ph(D, s, ns, T);
  double qv[ND], gph[3] = {0, 0, 0};
  for (int d = 0; d < ND; ++d) qv[d] = Q[d * N + q];
  for (int64_t k = ka; k < kb; ++k) {
    double sn, cs;
    ph.at(D.kn + 3 * k, cs, sn);
    double pa = 0, pb = 0;
    for (int d = 0; d < ND; ++d) {
      pa += dSr[k * ND + d] * qv[d];
      pb += dSi[k * ND + d] * qv[d];
    }
    const double t = sn * pa + cs * pb;
    const double* kv = D.kv + 3 * k;
    for (int c = 0; c < 3; ++c) gph[c] -= kv[c] * t;
  }
  double* P = part + int64_t(blockIdx.y) * 3 * N + q;
  for (int c = 0; c < 3; ++c) P[c * N] = gph[c];
}
// backward per node, gamma = dE/de of the system's first atom (the energy op seeds every atom alike)
__global__ void k_en_node_bwd(int64_t N, LrK K, SysDev D, BLay Lq, const fp* x, const fp* go, const double* P,
                              const double* gk, const double* Ez, const double* rs_g, const double* gamma,
                              const double* mome, fp* gx, double* gpos, double* gp_np) {
  const int64_t q0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q0 >= N) return;
  const int64_t n = D.nodes[q0];
  if (is_ghost(D, n)) {  // no gradient at a domain's ghost: its owner's rank adds it
    for (int c = 0; c < 3; ++c) gp_np[3 * n + c] = 0;
    return;
  }
  const int s = D.system[n], mode = D.mode[s];
  const int nd = K.nd;
  const double gam = gamma[s];  // dE/d(node energy), the same for every atom of the system (k_en_sys_bwd)
  double q[4];
  load_q(Lq, N, x, 1, K.ld, n, q);
  const double* r = D.pos + 3 * n;
  const double* E = D.field + 3 * s;
  double dq[4], gp[3], gph[3] = {0, 0, 0};
  for (int d = 0; d < nd; ++d) dq[d] = P[n * nd + d];
  dq[0] += r[0] * E[0] + r[1] * E[1] + r[2] * E[2];
  if (K.ld) {
    dq[3] += E[0];
    dq[1] += E[1];
    dq[2] += E[2];
  }
  for (int k = 0; k < 3; ++k) gp[k] = q[0] * E[k];
  if (mode == polar::S_REAL) {
    for (int k = 0; k < 3; ++k) gp[k] += rs_g[n * 3 + k];
  } else {
    if (mode == polar::S_KSLAB) gp[2] += Ez[s] * q[0];
    if (mode == polar::S_KMOL) {  // dE/dr = q (field) - 4 pi b Qt p at fixed multipoles
      double ma, mb, mf[4];
      mol_coef(K.C, D.vol[s], 0.3333, ma, mb);
      const double* M = mome + 5 * s;
      mol_fld(M, ma, mb, r, mf);
      const double pp[3] = {K.ld ? q[3] : 0.0, K.ld ? q[1] : 0.0, K.ld ? q[2] : 0.0};
      for (int k = 0; k < 3; ++k) gp[k] += q[0] * mf[1 + k] - 4 * polar::kPi * mb * M[0] * pp[k];
    }
    for (int c = 0; c < 3; ++c) gph[c] = gk[c * N + q0];
  }
  if (gx)
    for (int l = 0; l <= K.ld; ++l)
      for (int m = 0; m < 2 * l + 1; ++m) gx[bidx(Lq, N, 0, l, n, m, 0)] += fp(gam * dq[l * l + m]);
  for (int c = 0; c < 3; ++c) {
    gpos[3 * n + c] += gam * (gp[c] + gph[c]);
    gp_np[3 * n + c] = gam * gp[c];
  }
}
// strain per k of the energy (gamma-scaled), and the slab volume term per system
__global__ void k_en_kstrain(int64_t Kt, LrK K, SysDev D, const double* Sre, const double* Sim, const double* gamma,
                             double* Wk) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= Kt) return;
  const int nd = K.nd;
  const double* kv = D.kv + 3 * k;
  const double k2 = D.k2[k], vol = D.vol[D.ksys[k]], gam = gamma[D.ksys[k]];
  double br[4], bi[4];
  polar::basis_eval(K.dens, kv, k2, br, bi);
  double rr = 0, ri = 0;
  for (int d = 0; d < nd; ++d) {
    rr += br[d] * Sre[k * nd + d] - bi[d] * Sim[k * nd + d];
    ri += br[d] * Sim[k * nd + d] + bi[d] * Sre[k * nd + d];
  }
  const double Ek = K.C / vol * (rr * rr + ri * ri) / k2;
  double Dv[3];
  for (int b = 0; b < 3; ++b) {
    double dbr[4], dbi[4];
    polar::basis_grad(K.dens, kv, k2, b, dbr, dbi);
    double tr = 0, ti = 0;
    for (int d = 0; d < nd; ++d) {
      tr += dbr[d] * Sre[k * nd + d] - dbi[d] * Sim[k * nd + d];
      ti += dbr[d] * Sim[k * nd + d] + dbi[d] * Sre[k * nd + d];
    }
    Dv[b] = gam * (2 * K.C / vol * (rr * tr + ri * ti) / k2 - 2 * kv[b] * Ek / k2);
  }
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) Wk[9 * k + 3 * a + b] = -kv[a] * Dv[b] - (a == b ? gam * Ek : 0.0);
}
// gamma per system and the slab volume term gamma 0.5 Ez mz (mz from Ez)
__global__ void k_en_sys_bwd(int64_t S, SysDev D, const fp* go, const double* Ez, const double* mome, double C,
                             double* gamma, double* v) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  // dE/d(node energy) is the same for every atom of a system: read it at its first atom that is not a domain's
  // ghost (ghosts carry no energy)
  double gam = 0.0;
  for (int64_t q = D.ptr[s]; q < D.ptr[s + 1]; ++q)
    if (!is_ghost(D, D.nodes[q])) {
      gam = double(go[D.nodes[q]]);
      break;
    }
  gamma[s] = gam;
  v[s] = D.mode[s] == polar::S_KSLAB ? gam * 0.5 * Ez[s] * Ez[s] * D.vol[s] / C : 0.0;
  if (D.mode[s] == polar::S_KMOL) {  // molecule in a box: gamma dE/dV of the correction (a ~ V^-e, b ~ 1/V)
    const double* M = mome + 5 * s;
    double ma, mb;
    const double ex = 0.3333;
    mol_coef(C, D.vol[s], ex, ma, mb);
    const double D2 = M[1] * M[1] + M[2] * M[2] + M[3] * M[3];
    const double EV = -ex * 0.5 * ma * M[0] * M[0] - 2 * polar::kPi * mb * (D2 - M[0] * M[4]);
    v[s] = -gam * EV;  // the strain adds gamma EV on the diagonal: k_lr_strain subtracts v
  }
}

// ---------------------------------------------------------------- lr_les (MACELES; cpu/polar.cpp LesOp)
// Charges Q are float64 columns in system-list order (k_load_q); P, rs_phi and rs_g are in that order too.
struct LesK {
  double sigma, C, cs, ra;  // width, Coulomb constant, self coefficient C / (sqrt(2 pi) sigma), 1 / (sqrt(2) sigma)
};
// per k (half space): (dSr, dSi) = w (Sre, Sim), w = 8 pi C exp(-sigma^2 k^2 / 2) / (k^2 V)
__global__ void k_les_coeff(int64_t Kt, LesK K, SysDev D, const double* Sre, const double* Sim, double* dSr,
                            double* dSi) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= Kt) return;
  const double k2 = D.k2[k];
  const double w = 8 * polar::kPi * K.C * exp(-0.5 * K.sigma * K.sigma * k2) / (k2 * D.vol[D.ksys[k]]);
  dSr[k] = w * Sre[k];
  dSi[k] = w * Sim[k];
}
// open system: phi of the atom at system-list place q0 (block per atom, fixed-order reduction)
__global__ void k_les_rs_phi(int64_t N, LesK K, SysDev D, const double* Q, double* rs_phi) {
  extern __shared__ double sh[];
  const int64_t q0 = blockIdx.x;
  const int64_t n = D.nodes[q0];
  const int s = D.system[n];
  if (D.mode[s] != polar::S_REAL) return;
  const double* r = D.pos + 3 * n;
  double v[1] = {0};
  for (int64_t qj = D.ptr[s] + threadIdx.x; qj < D.ptr[s + 1]; qj += blockDim.x) {
    if (qj == q0) continue;
    const double* rj = D.pos + 3 * D.nodes[qj];
    const double dx = r[0] - rj[0], dy = r[1] - rj[1], dz = r[2] - rj[2];
    const double d = sqrt(dx * dx + dy * dy + dz * dz);
    v[0] += Q[qj] * erf(K.ra * d) / d;
  }
  block_sum<1>(v, sh);
  if (threadIdx.x == 0) rs_phi[q0] = K.C * v[0];
}
// the atom's potential P (system-list order) and energy q phi / 2 - c_s q^2 (c_s: periodic systems only)
__global__ void k_les_node(int64_t N, LesK K, SysDev D, const double* Q, const double* pk, const double* rs_phi,
                           double* P, fp* out) {
  const int64_t q0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q0 >= N) return;
  const int64_t n = D.nodes[q0];
  const bool real_space = D.mode[D.system[n]] == polar::S_REAL;
  const double q = Q[q0], phi = real_space ? rs_phi[q0] : pk[q0];
  P[q0] = phi;
  out[n] = fp(0.5 * q * phi - (real_space ? 0.0 : K.cs * q * q));
}
// open system: dE/dr of the atom at fixed charges (block per atom)
__global__ void k_les_rs_force(int64_t N, LesK K, SysDev D, const double* Q, double* rs_g) {
  extern __shared__ double sh[];
  const int64_t q0 = blockIdx.x;
  const int64_t n = D.nodes[q0];
  const int s = D.system[n];
  if (D.mode[s] != polar::S_REAL) return;
  const double* r = D.pos + 3 * n;
  double g[3] = {0, 0, 0};
  for (int64_t qj = D.ptr[s] + threadIdx.x; qj < D.ptr[s + 1]; qj += blockDim.x) {
    if (qj == q0) continue;
    const double* rj = D.pos + 3 * D.nodes[qj];
    const double dx = r[0] - rj[0], dy = r[1] - rj[1], dz = r[2] - rj[2];
    const double d = sqrt(dx * dx + dy * dy + dz * dz);
    const double ar = K.ra * d;
    const double t = Q[qj] * (2 * K.ra / sqrt(polar::kPi) * exp(-ar * ar) - erf(ar) / d) / (d * d);
    g[0] += t * dx;
    g[1] += t * dy;
    g[2] += t * dz;
  }
  block_sum<3>(g, sh);
  if (threadIdx.x == 0)
    for (int c = 0; c < 3; ++c) rs_g[3 * q0 + c] = K.C * Q[q0] * g[c];
}
// gamma per system: dE/d(node energy) at its first atom that is not a domain's ghost (the energy op seeds all alike)
__global__ void k_les_gamma(int64_t S, SysDev D, const fp* go, double* gamma) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  double gam = 0.0;
  for (int64_t q = D.ptr[s]; q < D.ptr[s + 1]; ++q)
    if (!is_ghost(D, D.nodes[q])) {
      gam = double(go[D.nodes[q]]);
      break;
    }
  gamma[s] = gam;
}
// backward per atom: dE/dq into the charge readout, dE/dr (k-space phase part gk, or the open pair sum rs_g) into
// gpos, and the part that strains as r (x) dE/dr (open systems) into gp_np
__global__ void k_les_node_bwd(int64_t N, LesK K, SysDev D, BLay Lq, const double* Q, const double* P,
                               const double* gk, const double* rs_g, const double* gamma, fp* gx, double* gpos,
                               double* gp_np) {
  const int64_t q0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q0 >= N) return;
  const int64_t n = D.nodes[q0];
  if (is_ghost(D, n)) {
    for (int c = 0; c < 3; ++c) gp_np[3 * n + c] = 0;
    return;
  }
  const int s = D.system[n];
  const bool real_space = D.mode[s] == polar::S_REAL;
  const double gam = gamma[s];
  if (gx) gx[bidx(Lq, N, 0, 0, n, 0, 0)] += fp(gam * (P[q0] - (real_space ? 0.0 : 2 * K.cs * Q[q0])));
  for (int c = 0; c < 3; ++c) {
    const double g = real_space ? rs_g[3 * q0 + c] : gk[int64_t(c) * N + q0];
    gpos[3 * n + c] += gam * g;
    gp_np[3 * n + c] = real_space ? gam * g : 0.0;
  }
}
// strain per k (gamma-scaled): -k (x) dE_k/dk - delta E_k, E_k = 4 pi C g(k) |S|^2 / V (k and -k),
// dE_k/dk = E_k (-sigma^2 - 2/k^2) k
__global__ void k_les_kstrain(int64_t Kt, LesK K, SysDev D, const double* Sre, const double* Sim, const double* gamma,
                              double* Wk) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= Kt) return;
  const double* kv = D.kv + 3 * k;
  const double k2 = D.k2[k], gam = gamma[D.ksys[k]];
  const double Ek = 4 * polar::kPi * K.C * exp(-0.5 * K.sigma * K.sigma * k2) / (k2 * D.vol[D.ksys[k]]) *
                    (Sre[k] * Sre[k] + Sim[k] * Sim[k]);
  const double c = gam * Ek * (-K.sigma * K.sigma - 2.0 / k2);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) Wk[9 * k + 3 * a + b] = -kv[a] * c * kv[b] - (a == b ? gam * Ek : 0.0);
}

// ---------------------------------------------------------------- lr_les particle mesh (mesh/les_mesh.hpp)
// One mesh system per launch. The spreading adds with float64 atomics, so its sums are not reproducible bit for bit
// run to run (rounding level); the k-space sums are fixed-order block reductions.
struct MeshK {
  int K0, K1, K2, H, p;
  int64_t q0, n;  // the system's atoms: system-list places [q0, q0 + n)
  double inv[9];  // rows rc_a / (2 pi): u_a = K_a inv_a . r
  double rc[9];   // reciprocal rows b_a
  double vol, sigma, C, k2max;
};
__device__ __forceinline__ long long mesh_mod(long long a, long long n) {
  const long long r = a % n;
  return r < 0 ? r + n : r;
}
// base indices and spline weights (and derivatives, dw non-null) of the atom at r along each axis:
// w[a * kMaxOrder + k] = M_p(u_a - (base_a - k))
__device__ __forceinline__ void mesh_weights(const MeshK& M, const double* r, long long* base, double* w, double* dw) {
  const int Ks[3] = {M.K0, M.K1, M.K2};
  for (int a = 0; a < 3; ++a) {
    const double* b = M.inv + 3 * a;
    const double u = (b[0] * r[0] + b[1] * r[1] + b[2] * r[2]) * Ks[a];
    const double fl = floor(u);
    base[a] = (long long)fl;
    fd3::spline_weights(u - fl, M.p, w + a * lesmesh::kMaxOrder, dw ? dw + a * lesmesh::kMaxOrder : nullptr);
  }
}
// thread (atom i, plane offset k0 = blockIdx.y): Q(g) += q_i M(u_i - g) on the p x p rows of plane base_0 - k0
__global__ void k_mesh_spread(MeshK M, SysDev D, const double* Q, double* grid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= M.n) return;
  const int64_t q = M.q0 + i;
  const double c = Q[q];
  if (c == 0.0) return;
  long long base[3];
  double w[3 * lesmesh::kMaxOrder];
  mesh_weights(M, D.pos + 3 * D.nodes[q], base, w, nullptr);
  const double* w1 = w + lesmesh::kMaxOrder;
  const double* w2 = w1 + lesmesh::kMaxOrder;
  const int k0 = blockIdx.y;
  const long long i0 = mesh_mod(base[0] - k0, M.K0);
  int i2s[lesmesh::kMaxOrder];
  for (int k2 = 0; k2 < M.p; ++k2) i2s[k2] = int(mesh_mod(base[2] - k2, M.K2));
  for (int k1 = 0; k1 < M.p; ++k1) {
    const long long i1 = mesh_mod(base[1] - k1, M.K1);
    const double w01 = (w[k0] * w1[k1]) * c;
    double* row = grid + (i0 * M.K1 + i1) * M.K2;
    for (int k2 = 0; k2 < M.p; ++k2) atomicAdd(row + i2s[k2], w01 * w2[k2]);
  }
}
// per half-spectrum entry: T(m) = 4 pi C g(k) B(m) / V inside the sphere (else 0); spec *= T; block partial sums of
// the energy and the strain derivative (xx yy zz yz xz xy) into part[block * 7 + c]
__global__ void k_mesh_kspace(MeshK M, const double* bmod, double2* spec, double* part) {
  extern __shared__ double sh[];
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t Mh = int64_t(M.K0) * M.K1 * M.H;
  double acc[7] = {0, 0, 0, 0, 0, 0, 0};
  if (idx < Mh) {
    const int m2 = int(idx % M.H), m1 = int((idx / M.H) % M.K1), m0 = int(idx / (int64_t(M.H) * M.K1));
    const double h0 = fd3::fftfreq(m0, M.K0), h1 = fd3::fftfreq(m1, M.K1), h2 = fd3::fftfreq(m2, M.K2);
    double kv[3];
    for (int c = 0; c < 3; ++c) kv[c] = h0 * M.rc[c] + h1 * M.rc[3 + c] + h2 * M.rc[6 + c];
    const double k2 = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2];
    double2 f = spec[idx];
    if (k2 <= M.k2max && idx != 0) {
      const double b = (bmod[m0] * bmod[M.K0 + m1]) * bmod[M.K0 + M.K1 + m2];
      const double t = 4 * polar::kPi * M.C * exp(-0.5 * M.sigma * M.sigma * k2) / (k2 * M.vol) * b;
      const double em = (m2 == 0 ? 0.5 : 1.0) * t * (f.x * f.x + f.y * f.y);
      const double c = em * (-M.sigma * M.sigma - 2.0 / k2);
      acc[0] = em;
      acc[1] = -c * kv[0] * kv[0];
      acc[2] = -c * kv[1] * kv[1];
      acc[3] = -c * kv[2] * kv[2];
      acc[4] = -c * kv[1] * kv[2];
      acc[5] = -c * kv[0] * kv[2];
      acc[6] = -c * kv[0] * kv[1];
      f.x *= t;
      f.y *= t;
    } else {
      f.x = f.y = 0.0;
    }
    spec[idx] = f;
  }
  block_sum<7>(acc, sh);
  if (threadIdx.x == 0)
    for (int c = 0; c < 7; ++c) part[int64_t(blockIdx.x) * 7 + c] = acc[c];
}
// W[9 s ..] = the strain derivative of the system's mesh energy (gamma 1): the block partial sums in block order
__global__ void k_mesh_reduce(int64_t nb, const double* part, int64_t s, double* W) {
  __shared__ double sum[7];
  const int c = threadIdx.x;
  if (c < 7) {
    double v = 0.0;
    for (int64_t b = 0; b < nb; ++b) v += part[b * 7 + c];
    sum[c] = v;
  }
  __syncthreads();
  if (c == 0) {
    const int map[9] = {1, 6, 5, 6, 2, 4, 5, 4, 3};
    for (int i = 0; i < 9; ++i) W[9 * s + i] = sum[map[i]] - (i % 4 == 0 ? sum[0] : 0.0);
  }
}
// phi of the system's atoms (the mesh potential Psi gathered with the spline weights) into pk (system-list order)
__global__ void k_mesh_phi(MeshK M, SysDev D, const double* psi, double* pk) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= M.n) return;
  const int64_t q = M.q0 + i;
  long long base[3];
  double w[3 * lesmesh::kMaxOrder];
  mesh_weights(M, D.pos + 3 * D.nodes[q], base, w, nullptr);
  const double* w1 = w + lesmesh::kMaxOrder;
  const double* w2 = w1 + lesmesh::kMaxOrder;
  int i2s[lesmesh::kMaxOrder];
  for (int k2 = 0; k2 < M.p; ++k2) i2s[k2] = int(mesh_mod(base[2] - k2, M.K2));
  double v = 0.0;
  for (int k0 = 0; k0 < M.p; ++k0) {
    const long long i0 = mesh_mod(base[0] - k0, M.K0);
    for (int k1 = 0; k1 < M.p; ++k1) {
      const long long i1 = mesh_mod(base[1] - k1, M.K1);
      const double* row = psi + (i0 * M.K1 + i1) * M.K2;
      double r = 0.0;
      for (int k2 = 0; k2 < M.p; ++k2) r += w2[k2] * row[i2s[k2]];
      v += (w[k0] * w1[k1]) * r;
    }
  }
  pk[q] = v;
}
// dE/dr at fixed charges of the system's atoms into gk[c N + q] (the layout of the per-atom k-space sums)
__global__ void k_mesh_grad(MeshK M, SysDev D, int64_t N, const double* Q, const double* psi, double* gk) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= M.n) return;
  const int64_t q = M.q0 + i;
  long long base[3];
  double w[3 * lesmesh::kMaxOrder], dw[3 * lesmesh::kMaxOrder];
  mesh_weights(M, D.pos + 3 * D.nodes[q], base, w, dw);
  const double* w1 = w + lesmesh::kMaxOrder;
  const double* w2 = w1 + lesmesh::kMaxOrder;
  const double* d1 = dw + lesmesh::kMaxOrder;
  const double* d2 = d1 + lesmesh::kMaxOrder;
  int i2s[lesmesh::kMaxOrder];
  for (int k2 = 0; k2 < M.p; ++k2) i2s[k2] = int(mesh_mod(base[2] - k2, M.K2));
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  for (int k0 = 0; k0 < M.p; ++k0) {
    const long long i0 = mesh_mod(base[0] - k0, M.K0);
    for (int k1 = 0; k1 < M.p; ++k1) {
      const long long i1 = mesh_mod(base[1] - k1, M.K1);
      const double* row = psi + (i0 * M.K1 + i1) * M.K2;
      double r = 0.0, rd = 0.0;
      for (int k2 = 0; k2 < M.p; ++k2) {
        r += w2[k2] * row[i2s[k2]];
        rd += d2[k2] * row[i2s[k2]];
      }
      g0 += (dw[k0] * w1[k1]) * r;
      g1 += (w[k0] * d1[k1]) * r;
      g2 += (w[k0] * w1[k1]) * rd;
    }
  }
  const double du[3] = {g0 * M.K0, g1 * M.K1, g2 * M.K2};
  for (int c = 0; c < 3; ++c)
    gk[int64_t(c) * N + q] = Q[q] * (du[0] * M.inv[c] + du[1] * M.inv[3 + c] + du[2] * M.inv[6 + c]);
}
// gamma times the mesh systems' strain derivatives into g_strain (one block of 9 threads per mesh system)
__global__ void k_mesh_strain(int64_t s, const double* gamma, const double* W, double* g_strain) {
  const int i = threadIdx.x;
  if (i < 9) g_strain[9 * s + i] += gamma[s] * W[9 * s + i];
}

// --------------------------------------------------------------------------------------------- fukui
__global__ void k_fukui_sums(SysDev D, int64_t N, const fp* x, int64_t off_a, int64_t off_b, const fp* f, const fp* go,
                             const double* fhat, const double* R, int bwd, double* out) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double v[4] = {0, 0, 0, 0};
  for (int64_t q = D.ptr[s] + threadIdx.x; q < D.ptr[s + 1]; q += blockDim.x) {
    const int64_t n = D.nodes[q];
    if (is_ghost(D, n)) continue;
    if (!bwd) {
      v[0] += double(f[2 * n]);
      v[1] += double(f[2 * n + 1]);
      v[2] += double(x[N * off_a + n]);
      v[3] += double(x[N * off_b + n]);
    } else {
      const double g0 = double(go[N * off_a + n]), g1 = double(go[N * off_b + n]);
      v[0] += g0 * fhat[2 * n];
      v[1] += g1 * fhat[2 * n + 1];
      v[2] += g0 * R[2 * s] * fhat[2 * n];
      v[3] += g1 * R[2 * s + 1] * fhat[2 * n + 1];
    }
  }
  block_sum<4>(v, sh);
  if (threadIdx.x == 0)
    for (int i = 0; i < 4; ++i) out[4 * s + i] = v[i];
}
__global__ void k_fukui_targets(int64_t S, const double* sums, const double* charge, const double* spin, double* R,
                                double* A) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  const double Q = charge[s], Sp = spin[s];
  R[2 * s] = 0.5 * (Q + Sp - 1) - sums[4 * s + 2];
  R[2 * s + 1] = 0.5 * (Q - Sp + 1) - sums[4 * s + 3];
  A[2 * s] = sums[4 * s];
  A[2 * s + 1] = sums[4 * s + 1];
}
__global__ void k_fukui_fwd(int64_t N, int64_t D2, const int32_t* system, const fp* x, int64_t off_a, int64_t off_b,
                            const fp* f, const double* R, const double* A, double* fhat, fp* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N * D2) o[i] = x[i];
  if (i >= N) return;
  const int s = system[i];
  for (int c = 0; c < 2; ++c) {
    const double a = A[2 * s + c];
    const double fh = double(f[2 * i + c]) / (a == 0 ? 1.0 : a);
    fhat[2 * i + c] = fh;
  }
}
__global__ void k_fukui_fwd2(int64_t N, const int32_t* system, int64_t off_a, int64_t off_b, const double* R,
                             const double* fhat, fp* o) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const int s = system[n];
  o[N * off_a + n] = fp(double(o[N * off_a + n]) + fhat[2 * n] * R[2 * s]);
  o[N * off_b + n] = fp(double(o[N * off_b + n]) + fhat[2 * n + 1] * R[2 * s + 1]);
}
__global__ void k_add_grad(int64_t n, const fp* go, fp* gx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) gx[i] += go[i];
}
__global__ void k_fukui_bwd(int64_t N, const int32_t* system, int64_t off_a, int64_t off_b, const fp* go,
                            const double* fhat, const double* R, const double* A, const double* sums, fp* gx, fp* gf,
                            const uint8_t* ghost) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N || (ghost && ghost[i])) return;  // a domain's ghost took no part in the sums
  const int s = system[i];
  const int64_t offs[2] = {off_a, off_b};
  for (int c = 0; c < 2; ++c) {
    const double g0 = double(go[N * offs[c] + i]);
    if (gx) gx[N * offs[c] + i] -= fp(sums[4 * s + c]);
    if (gf) {
      const double a = A[2 * s + c], d = g0 * R[2 * s + c];
      gf[2 * i + c] += fp(a == 0 ? d : (d - sums[4 * s + 2 + c]) / a);
    }
  }
}

// --------------------------------------------------------------------------------------------- uvu, mlp
__global__ void k_uvu_dot(int64_t N, int d, int C, const fp* a, const fp* z, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * C) return;
  const int64_t n = i / C, u = i % C;
  fp acc = 0;
  for (int m = 0; m < d; ++m) acc += a[(n * d + m) * C + u] * z[(n * d + m) * C + u];
  y[i] += acc;
}
__global__ void k_uvu_scale(int64_t N, int d, int C, const fp* a, const fp* t, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * d * C) return;
  const int64_t n = i / (int64_t(d) * C), u = i % C;
  y[i] += a[i] * t[n * C + u];
}
__global__ void k_uvu_dot_bwd(int64_t N, int d, int C, const fp* a, const fp* z, const fp* gy, fp* ga, fp* gz) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * d * C) return;
  const int64_t n = i / (int64_t(d) * C), u = i % C;
  const fp g = gy[n * C + u];
  if (ga) ga[i] += g * z[i];
  gz[i] = g * a[i];
}
__global__ void k_uvu_scale_bwd(int64_t N, int d, int C, const fp* a, const fp* t, const fp* gy, fp* ga, fp* gt) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * C) return;
  const int64_t n = i / C, u = i % C;
  fp acc = 0;
  for (int m = 0; m < d; ++m) {
    const int64_t j = (n * d + m) * C + u;
    if (ga) ga[j] += gy[j] * t[n * C + u];
    acc += gy[j] * a[j];
  }
  gt[i] = acc;
}
__global__ void k_concat(int64_t N, int w, int din, int c0, const fp* x, fp* h) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * w) return;
  h[(i / w) * din + c0 + i % w] = x[i];
}
__global__ void k_unconcat(int64_t N, int w, int din, int c0, const fp* h, fp* gx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * w) return;
  gx[i] += h[(i / w) * din + c0 + i % w];
}
// one warp per row: bias, LayerNorm (optional) and activation of z [N, w] -> y (pre-activation), h, rstd
__global__ void k_mlp_row(int64_t N, int w, const fp* b, const fp* lng, const fp* lnb, double eps, int act, fp cst,
                          fp* z, fp* y, fp* h, fp* rstd) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (n >= N) return;
  fp* zr = z + n * w;
  if (b)
    for (int c = lane; c < w; c += 32) zr[c] += b[c];
  if (eps >= 0) {
    double mu = 0;
    for (int c = lane; c < w; c += 32) mu += double(zr[c]);
    for (int o = 16; o > 0; o >>= 1) mu += __shfl_xor_sync(0xffffffffu, mu, o);
    mu /= double(w);
    double var = 0;
    for (int c = lane; c < w; c += 32) var += (double(zr[c]) - mu) * (double(zr[c]) - mu);
    for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const double rs = 1.0 / sqrt(var / double(w) + eps);
    if (lane == 0) rstd[n] = fp(rs);
    for (int c = lane; c < w; c += 32) y[n * w + c] = fp((double(zr[c]) - mu) * rs) * lng[c] + lnb[c];
  } else {
    for (int c = lane; c < w; c += 32) y[n * w + c] = zr[c];
  }
  for (int c = lane; c < w; c += 32) h[n * w + c] = act >= 0 ? cst * d_act(act, y[n * w + c]) : y[n * w + c];
}
__global__ void k_mlp_row_bwd(int64_t N, int w, const fp* lng, double eps, int act, fp cst, const fp* z, const fp* y,
                              const fp* rstd, const fp* dh, fp* dz) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (n >= N) return;
  for (int c = lane; c < w; c += 32) {
    const fp v = y[n * w + c];
    dz[n * w + c] = act >= 0 ? dh[n * w + c] * cst * d_dact(act, v) : dh[n * w + c];
  }
  if (eps < 0) return;
  __syncwarp();
  const fp* zr = z + n * w;
  double mu = 0;
  for (int c = lane; c < w; c += 32) mu += double(zr[c]);
  for (int o = 16; o > 0; o >>= 1) mu += __shfl_xor_sync(0xffffffffu, mu, o);
  mu /= double(w);
  const double rs = double(rstd[n]);
  double m1 = 0, m2 = 0;
  for (int c = lane; c < w; c += 32) {
    const double xh = (double(zr[c]) - mu) * rs, dx = double(dz[n * w + c]) * double(lng[c]);
    m1 += dx;
    m2 += dx * xh;
  }
  for (int o = 16; o > 0; o >>= 1) {
    m1 += __shfl_xor_sync(0xffffffffu, m1, o);
    m2 += __shfl_xor_sync(0xffffffffu, m2, o);
  }
  m1 /= double(w);
  m2 /= double(w);
  __syncwarp();
  for (int c = lane; c < w; c += 32) {
    const double xh = (double(zr[c]) - mu) * rs, dx = double(dz[n * w + c]) * double(lng[c]);
    dz[n * w + c] = fp(rs * (dx - m1 - xh * m2));
  }
}

// --------------------------------------------------------------------------------------------- host helpers
BLay layout(const Irreps& ir, int nl) {
  BLay L{};
  for (size_t b = 0; b < ir.b.size() && b < 8; ++b) L.off[b] = ir.b[b].off;
  L.nl = nl;
  L.mul = ir.b.empty() ? 1 : ir.b[0].mul;
  return L;
}

SysDev sysdev(CudaEngineImpl& E, const LrGeomC& G) {
  SysDev D;
  D.ptr = E.g.sys_node_ptr.p;
  D.nodes = E.g.sys_nodes.p;
  D.system = E.g.system.p;
  D.k0 = G.dk0.p;
  D.nk = G.dnk.p;
  D.t0 = G.dt0.p;
  D.mode = G.dmode.p;
  D.ksys = G.ksys.p;
  D.kn = G.kn.p;
  D.nm = G.dnm.p;
  D.kv = G.kv.p;
  D.k2 = G.k2.p;
  D.vol = G.vol.p;
  D.bary = G.bary.p;
  D.field = G.field.p;
  D.pos = E.lr_pos.p;
  D.rb = G.rb.p;
  D.tab = G.tab.p;
  D.ghost = E.halo.on ? E.halo.ghost.p : nullptr;
  return D;
}

// Domain decomposition: every global sum over a system's atoms is this rank's owned atoms (ghosts masked) summed
// over the ranks in place; the per-k-vector and per-system strain terms, alike on every rank, count on one only.
void lr_allreduce(CudaEngineImpl& E, double* p, int64_t n) {
  if (!E.halo.on || !E.halo.allreduce || n <= 0) return;
  CK(cudaStreamSynchronize(E.stream));
  E.halo.allreduce(uintptr_t(p), n);
}
double lr_once(const CudaEngineImpl& E) { return E.halo.on && !E.halo.lr_first ? 0.0 : 1.0; }

LrGeomC& geometry_host(CudaEngineImpl& E, double kc, int handling, const double* pos = nullptr);

// --------------------------------------------------------------------------------------------- lr_les mesh
void cufft_check(cufftResult r, const char* what) {
  if (r == CUFFT_SUCCESS) return;
  const std::string msg = std::string("lr_les mesh: cuFFT ") + what + " failed (cufftResult " + std::to_string(int(r)) + ")";
  if (r == CUFFT_ALLOC_FAILED) throw cuda_detail::OutOfMemory(msg);
  throw cuda_detail::RuntimeError(msg);
}
constexpr int kMeshT = 256;  // threads per block of the mesh's k-space kernel
// the plans, spline moduli and buffers of mesh m: taken over from the last call's mesh of the same size, else made
void les_mesh_buffers(LesMeshC& m, std::vector<LesMeshC>& old) {
  for (auto& o : old)
    if (o.r2c && o.K[0] == m.K[0] && o.K[1] == m.K[1] && o.K[2] == m.K[2] && o.order == m.order) {
      m.r2c = std::move(o.r2c);
      m.c2r = std::move(o.c2r);
      m.grid = std::move(o.grid);
      m.bmod = std::move(o.bmod);
      m.part = std::move(o.part);
      m.spec = std::move(o.spec);
      return;
    }
  const size_t M = size_t(m.K[0]) * m.K[1] * m.K[2], Mh = size_t(m.K[0]) * m.K[1] * (m.K[2] / 2 + 1);
  m.r2c = std::make_unique<CufftPlan>();
  cufft_check(cufftPlan3d(&m.r2c->h, m.K[0], m.K[1], m.K[2], CUFFT_D2Z), "plan (D2Z)");
  m.r2c->ok = true;
  m.c2r = std::make_unique<CufftPlan>();
  cufft_check(cufftPlan3d(&m.c2r->h, m.K[0], m.K[1], m.K[2], CUFFT_Z2D), "plan (Z2D)");
  m.c2r->ok = true;
  std::vector<double> b;
  for (int a = 0; a < 3; ++a) {
    const auto v = lesmesh::euler_moduli(m.K[a], m.order);
    b.insert(b.end(), v.begin(), v.end());
  }
  m.bmod.upload(b);
  m.grid.ensure_exact(M);
  m.spec.ensure_exact(Mh);
  m.part.ensure_exact(7 * size_t(nblocks(int64_t(Mh), kMeshT)));
}

LrGeomC& geometry(CudaEngineImpl& E, double kc, int handling) {
  if (!E.lr_geom) E.lr_geom = std::make_shared<LrGeomC>();
  LrGeomC& G = *static_cast<LrGeomC*>(E.lr_geom.get());
  if (G.call_id == E.call_id) {
    if (G.kc != kc || G.handling != handling)
      throw std::runtime_error("polar ops with different k-space cutoffs or periodic handling");
    return G;
  }
  G.call_id = E.call_id;
  geometry_host(E, kc, handling);
  // the power tables of this call's positions
  const int64_t N = E.g.N;
  if (G.T && N) k_pow_tab<<<dim3(nblocks(N, 128), 3), 128, 0, E.stream>>>(N, sysdev(E, G), G.tab.p);
  return G;
}

// The host part of the call's geometry: the k-vectors and per-system data, rebuilt and uploaded (synchronously) only
// when the graph, cells, periodicity, cutoff or handling changed, and the field uploaded when it changed. lr_prepare
// runs it before a call's pipeline, so a captured CUDA graph never contains these uploads.
LrGeomC& geometry_host(CudaEngineImpl& E, double kc, int handling, const double* pos) {
  if (!E.lr_geom) E.lr_geom = std::make_shared<LrGeomC>();
  LrGeomC& G = *static_cast<LrGeomC*>(E.lr_geom.get());
  const int64_t S = E.g.S;
  const auto& in = E.sysin;
  // mace-torch's box of the open systems that take it: the atoms' extent plus 2 r_max + 1 along x, y, z, so the
  // k-vectors follow the positions. Only lr_prepare (given the positions) reads them back and rebuilds; the ops'
  // geometry() uses what it built. That is a device-to-host copy (3 S doubles) per call, only for such systems.
  std::vector<double> box(size_t(3 * std::max<int64_t>(S, 1)), 0.0);
  bool want_box = false;
  std::vector<char> in_box(size_t(std::max<int64_t>(S, 1)), 0);
  for (int64_t s = 0; s < S; ++s) {
    bool p[3] = {false, false, false};
    if (!in.pbc.empty())
      for (int i = 0; i < 3; ++i) p[i] = in.pbc[size_t(3 * s + i)] != 0;
    bool ib = false;
    polar::system_mode(handling, p, true, &ib);
    in_box[size_t(s)] = ib;
    want_box = want_box || ib;
  }
  if (want_box && pos && S) {
    G.ext.ensure(size_t(3 * S));
    k_extent<<<unsigned(S), 128, 6 * 128 * sizeof(double), E.stream>>>(sysdev(E, G), E.g.node_perm.p, pos, G.ext.p);
    CK(cudaMemcpyAsync(box.data(), G.ext.p, sizeof(double) * size_t(3 * S), cudaMemcpyDeviceToHost, E.stream));
    CK(cudaStreamSynchronize(E.stream));
    for (int64_t s = 0; s < S; ++s)
      for (int c = 0; c < 3; ++c)
        box[size_t(3 * s + c)] = in_box[size_t(s)] ? box[size_t(3 * s + c)] + 2 * E.r_max_d + 1 : 0.0;
  } else if (want_box) {
    box = G.box;  // the ops' geometry(): the box lengths this call's lr_prepare built
    box.resize(size_t(3 * std::max<int64_t>(S, 1)), 0.0);
  }
  if (want_box && E.halo.on)
    throw std::invalid_argument(
        "polar: mace-torch's box around an open system (an open system under pbc_handling 'mixed_periodic' or "
        "'molecule_in_box', or under 'pbc' / 'slab' without polar_open_cell='given') is not supported with a domain "
        "decomposition");
  const bool same = G.epoch == E.graph_epoch && G.kc == kc && G.handling == handling && G.cells == in.cells &&
                    G.pbc == in.pbc && int64_t(G.mode.size()) == S && (!want_box || box == G.box) &&
                    G.mesh_key[0] == double(G.mesh_opt.min_atoms) && G.mesh_key[1] == G.mesh_opt.order &&
                    G.mesh_key[2] == G.mesh_opt.oversample;
  if (!same) {
    G.epoch = -1;  // set when rebuilt: a system refused below (system_mode, kvectors) must not leave a valid cache
    G.kc = kc;
    G.handling = handling;
    G.cells = in.cells;
    G.pbc = in.pbc;
    G.box = box;
    G.any_box = want_box;
    G.sys_ptr.assign(size_t(S + 1), 0);
    if (S) {
      // Device graph construction can still be writing these offsets on a non-blocking caller stream.
      CK(cudaMemcpyAsync(G.sys_ptr.data(), E.g.sys_node_ptr.p, sizeof(int64_t) * size_t(S + 1),
                         cudaMemcpyDeviceToHost, E.stream));
      CK(cudaStreamSynchronize(E.stream));
    }
    G.mode.assign(size_t(S), 0);
    G.k0.assign(size_t(S), 0);
    G.nk.assign(size_t(S), 0);
    G.nm.assign(size_t(3 * std::max<int64_t>(S, 1)), 0);
    G.t0.assign(size_t(std::max<int64_t>(S, 1)), 0);
    G.T = 0;
    std::vector<double> kv, k2, vol(size_t(S), 0.0), rb(size_t(9 * std::max<int64_t>(S, 1)), 0.0);
    std::vector<int32_t> ksys, kn;
    std::vector<LesMeshC> old_mesh = std::move(G.mesh);  // plans and buffers are reused when a mesh is unchanged
    G.mesh.clear();
    for (int64_t s = 0; s < S; ++s) {
      bool p[3] = {false, false, false};
      if (!in.pbc.empty())
        for (int i = 0; i < 3; ++i) p[i] = in.pbc[size_t(3 * s + i)] != 0;
      bool ib = false;
      G.mode[size_t(s)] = polar::system_mode(handling, p, true, &ib);
      G.k0[size_t(s)] = int64_t(k2.size());
      G.t0[size_t(s)] = G.T;
      if (G.mode[size_t(s)] == polar::S_REAL || G.sys_ptr[size_t(s + 1)] == G.sys_ptr[size_t(s)]) continue;
      double bcell[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      if (ib)  // mace-torch's box, not the given cell
        for (int a = 0; a < 3; ++a) bcell[4 * a] = box[size_t(3 * s + a)];
      else if (in.cells.empty())
        throw std::invalid_argument("polar: periodic systems need their cells (set_system_inputs)");
      const int64_t natoms = G.sys_ptr[size_t(s + 1)] - G.sys_ptr[size_t(s)];
      if (handling == polar::H_LES && G.mode[size_t(s)] == polar::S_K && !ib && G.mesh_opt.use(natoms)) {
        if (E.halo.on)
          throw std::invalid_argument("lr_les: the particle-mesh path (TM_LES_MESH) does not support a domain "
                                      "decomposition");
        LesMeshC m;
        m.s = s;
        const double* cell = in.cells.data() + 9 * s;
        m.vol = std::abs(polar::reciprocal_rows(cell, m.rc, s, p));
        vol[size_t(s)] = m.vol;
        std::copy(m.rc, m.rc + 9, rb.begin() + 9 * s);
        const auto d = lesmesh::mesh_dims(cell, m.rc, kc, G.mesh_opt.oversample);
        m.order = G.mesh_opt.order;
        for (int a = 0; a < 3; ++a) m.K[a] = d[size_t(a)];
        les_mesh_buffers(m, old_mesh);
        G.mesh.push_back(std::move(m));
        continue;  // no k-vectors
      }
      const polar::KCell c = polar::kvectors(ib ? bcell : in.cells.data() + 9 * s, kc, kv, k2, kn, s, p,
                                             handling == polar::H_LES ? polar::kLesSphereTol : -1.0);
      vol[size_t(s)] = c.vol;
      std::copy(c.rc, c.rc + 9, rb.begin() + 9 * s);
      G.nk[size_t(s)] = int64_t(k2.size()) - G.k0[size_t(s)];
      for (int a = 0; a < 3; ++a) G.nm[size_t(3 * s + a)] = c.nmax[a];
      if (G.nk[size_t(s)])
        G.T += int64_t(c.nmax[0] + c.nmax[1] + c.nmax[2]) * (G.sys_ptr[size_t(s + 1)] - G.sys_ptr[size_t(s)]);
      ksys.resize(k2.size(), int32_t(s));
    }
    G.any_mol = std::any_of(G.mode.begin(), G.mode.end(), [](int32_t m) { return m == polar::S_KMOL; });
    G.K = int64_t(k2.size());
    if (G.K == 0) {  // keep valid pointers
      kv.assign(3, 0.0);
      k2.assign(1, 0.0);
      ksys.assign(1, 0);
      kn.assign(3, 0);
    }
    G.kv.upload(kv);
    G.k2.upload(k2);
    G.ksys.upload(ksys);
    G.kn.upload(kn);
    G.vol.upload(vol);
    G.rb.upload(rb);
    G.dmode.upload(G.mode);
    G.dk0.upload(G.k0);
    G.dnk.upload(G.nk);
    G.dnm.upload(G.nm);
    G.dt0.upload(G.t0);
    G.mesh_w.ensure(size_t(9 * std::max<int64_t>(S, 1)));
    G.mesh_key[0] = double(G.mesh_opt.min_atoms);
    G.mesh_key[1] = G.mesh_opt.order;
    G.mesh_key[2] = G.mesh_opt.oversample;
    G.epoch = E.graph_epoch;
  }
  upload_cached(in.field, 0.0, 3 * S, G.h_field, G.field);
  G.bary.ensure(size_t(std::max<int64_t>(3 * S, 1)));
  G.tab.ensure(size_t(std::max<int64_t>(G.T, 1)));
  return G;
}

bool any_real(const LrGeomC& G) {
  return std::any_of(G.mode.begin(), G.mode.end(), [](int32_t m) { return m == polar::S_REAL; });
}

// the parameters as the CPU reads them (polar_common.hpp), packed into the by-value kernel constants; the
// per-thread arrays take at most kMaxF / 4 = 4 widths
LrK read_consts(const Params& p, double& kc, int& handling) {
  const polar::LrParams q = polar::read_lr_params(p, kMaxF / 4, "polar (CUDA): at most 4 GTO widths");
  LrK K{};
  K.ld = q.ld;
  K.lf = q.lf;
  handling = q.mode;
  kc = q.kc;
  K.C = q.C;
  K.sigma_d = q.sigma_d;
  K.dens = q.dens;
  K.feat = q.feat;
  K.nw = K.feat.nw;
  K.nd = (K.ld + 1) * (K.ld + 1);
  K.nf = (K.lf + 1) * (K.lf + 1);
  K.F = K.nw * K.nf;
  K.field_si = int(q.field_si);
  K.energy_si = int(q.energy_si);
  for (size_t i = 0; i < q.si_feat.size(); ++i) K.si_feat[i / size_t(K.nw)][i % size_t(K.nw)] = q.si_feat[i];
  for (size_t i = 0; i < q.si_energy.size() && i < 2; ++i) K.si_energy[i] = q.si_energy[i];
  K.rs_off_f = q.rs_off_f;
  K.rs_off_e = q.rs_off_e;
  for (int w = 0; w < K.nw; ++w) {
    K.rs_l0[w] = q.rs_l0[size_t(w)];
    K.rs_l1[w] = q.rs_l1[size_t(w)];
    K.rs_tau[w] = q.rs_tau[size_t(w)];
  }
  for (int o = 0; o < K.F; ++o) {
    for (int j = 0; j < 4; ++j) K.ext[o][j] = q.ext[size_t(4 * o + j)];
    K.norms[o] = q.norms[size_t(o)];
  }
  return K;
}

template <int NC>
void launch_sfac(int64_t Kt, const SysDev& D, int64_t N, const double* Q, double* Sre, double* Sim, cudaStream_t st) {
  if (Kt) k_sfac<NC><<<unsigned(Kt), 128, 2 * NC * 128 * sizeof(double), st>>>(D, N, Q, Sre, Sim);
}
// grid of the per-atom k-space sums (kchunk): about 2^17 threads, chunks of at least 8 k-vectors, at most 64
dim3 kgrid(int64_t N, const LrGeomC& G) {
  const int64_t kmax = G.nk.empty() ? 0 : *std::max_element(G.nk.begin(), G.nk.end());
  const int64_t nch = std::clamp<int64_t>(std::min((int64_t(1) << 17) / std::max<int64_t>(N, 1), kmax / 8), 1, 64);
  return dim3(nblocks(N, 128), unsigned(nch));
}
void chunk_sum(int64_t N, int W, const dim3& kg, double* part, cudaStream_t st) {
  if (kg.y > 1 && N * W) k_chunk_sum<<<nblocks(N * W, 256), 256, 0, st>>>(N, W, int(kg.y), part);
}

// --------------------------------------------------------------------------------------------- ops
struct CFukui : COp {
  Irreps ir;
  DBuf<double> fhat, R, A, sums, charge, spin;
  std::vector<double> h_charge, h_spin;
  explicit CFukui(const Params& p) : ir(Irreps::from(p.ints("irreps"))) {}
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
    E.lr = true;
  }
  size_t workspace_bytes() const override { return (fhat.n + R.n + A.n + sums.n + charge.n + spin.n) * sizeof(double); }
  int64_t off(int c) const { return ir.b[size_t(c * int(ir.b.size() / 2))].off; }
  SysDev nodes(CudaEngineImpl& E) const {  // only the per-system atom lists (the geometry may not exist yet)
    SysDev D{};
    D.ptr = E.g.sys_node_ptr.p;
    D.nodes = E.g.sys_nodes.p;
    D.system = E.g.system.p;
    D.ghost = E.halo.on ? E.halo.ghost.p : nullptr;
    return D;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    const SysDev D = nodes(E);
    upload_cached(E.sysin.charge, 0.0, S, h_charge, charge);
    upload_cached(E.sysin.spin, 1.0, S, h_spin, spin);
    const fp* x = E.val(in[0]).data.p;
    const fp* f = E.val(in[1]).data.p;
    fp* o = E.val(out).data.p;
    fhat.ensure(size_t(2 * std::max<int64_t>(N, 1)));
    R.ensure(size_t(2 * std::max<int64_t>(S, 1)));
    A.ensure(size_t(2 * std::max<int64_t>(S, 1)));
    sums.ensure(size_t(4 * std::max<int64_t>(S, 1)));
    if (S) {
      k_fukui_sums<<<unsigned(S), 128, 4 * 128 * sizeof(double), E.stream>>>(D, N, x, off(0), off(1), f, nullptr,
                                                                             nullptr, nullptr, 0, sums.p);
      lr_allreduce(E, sums.p, 4 * S);  // over a domain decomposition's ranks
      k_fukui_targets<<<nblocks(S, 64), 64, 0, E.stream>>>(S, sums.p, charge.p, spin.p, R.p, A.p);
    }
    const int64_t tot = std::max<int64_t>(N * ir.dim, N);
    if (tot) k_fukui_fwd<<<nblocks(tot, 256), 256, 0, E.stream>>>(N, ir.dim, E.g.system.p, x, off(0), off(1), f, R.p,
                                                                   A.p, fhat.p, o);
    if (N) k_fukui_fwd2<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.g.system.p, off(0), off(1), R.p, fhat.p, o);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    const SysDev D = nodes(E);
    const fp* go = E.val(out).grad.p;
    DValue& X = E.val(in[0]);
    DValue& F = E.val(in[1]);
    if (S)
      k_fukui_sums<<<unsigned(S), 128, 4 * 128 * sizeof(double), E.stream>>>(D, N, nullptr, off(0), off(1), nullptr,
                                                                             go, fhat.p, R.p, 1, sums.p);
    lr_allreduce(E, sums.p, 4 * S);
    if (X.needs_grad && N * ir.dim)
      k_add_grad<<<nblocks(N * ir.dim, 256), 256, 0, E.stream>>>(N * ir.dim, go, X.grad.p);
    if (N)
      k_fukui_bwd<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.g.system.p, off(0), off(1), go, fhat.p, R.p, A.p, sums.p,
                                                         X.needs_grad ? X.grad.p : nullptr,
                                                         F.needs_grad ? F.grad.p : nullptr,
                                                         E.halo.on ? E.halo.ghost.p : nullptr);
  }
};

struct CUvu : COp {
  bool dot;
  Irreps ir1, ir2, iro;
  std::vector<std::array<int, 3>> paths;
  std::vector<DBuf<fp>> W;
  std::vector<DBuf<fp>> zs;
  DBuf<fp> gz;
  CUvu(const Params& p, bool d)
      : dot{d}, ir1(Irreps::from(p.ints("irreps_in1"))), ir2(Irreps::from(p.ints("irreps_in2"))),
        iro(Irreps::from(p.ints("irreps_out"))) {
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 3; ++k) {
      paths.push_back({int(pp[3 * k]), int(pp[3 * k + 1]), int(pp[3 * k + 2])});
      DBuf<fp> w;
      w.upload(p.reals("w" + std::to_string(k)));
      W.push_back(std::move(w));
    }
    zs.resize(paths.size());
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = iro;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override {
    size_t b = gz.n * sizeof(fp);
    for (const auto& z : zs) b += z.n * sizeof(fp);
    return b;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    const fp* x1 = E.val(in[0]).data.p;
    const fp* x2 = E.val(in[1]).data.p;
    fp* o = E.val(out).data.p;
    if (N * iro.dim) CK(cudaMemsetAsync(o, 0, sizeof(fp) * size_t(N * iro.dim), E.stream));
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& pq = paths[k];
      const auto& Bi = ir1.b[size_t(pq[0])];
      const auto& Bj = ir2.b[size_t(pq[1])];
      const auto& Bo = iro.b[size_t(pq[2])];
      const int d = 2 * Bi.l + 1, C = Bi.mul;
      const int64_t rows = N * (dot ? d : 1);
      zs[k].ensure(size_t(std::max<int64_t>(rows * C, 1)));
      E.gemm(false, false, rows, C, Bj.mul, 1.0, x2 + N * Bj.off, Bj.mul, W[k].p, C, 0.0, zs[k].p, C);
      if (dot) {
        if (N * C) k_uvu_dot<<<nblocks(N * C, 256), 256, 0, E.stream>>>(N, d, C, x1 + N * Bi.off, zs[k].p, o + N * Bo.off);
      } else if (N * d * C) {
        k_uvu_scale<<<nblocks(N * d * C, 256), 256, 0, E.stream>>>(N, d, C, x1 + N * Bi.off, zs[k].p, o + N * Bo.off);
      }
    }
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    DValue& X1 = E.val(in[0]);
    DValue& X2 = E.val(in[1]);
    const fp* x1 = X1.data.p;
    const fp* go = E.val(out).grad.p;
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& pq = paths[k];
      const auto& Bi = ir1.b[size_t(pq[0])];
      const auto& Bj = ir2.b[size_t(pq[1])];
      const auto& Bo = iro.b[size_t(pq[2])];
      const int d = 2 * Bi.l + 1, C = Bi.mul;
      const int64_t zr = dot ? N * d : N;
      gz.ensure(size_t(std::max<int64_t>(zr * C, 1)));
      fp* ga = X1.needs_grad ? X1.grad.p + N * Bi.off : nullptr;
      if (dot) {
        if (N * d * C)
          k_uvu_dot_bwd<<<nblocks(N * d * C, 256), 256, 0, E.stream>>>(N, d, C, x1 + N * Bi.off, zs[k].p, go + N * Bo.off,
                                                                       ga, gz.p);
      } else if (N * C) {
        k_uvu_scale_bwd<<<nblocks(N * C, 256), 256, 0, E.stream>>>(N, d, C, x1 + N * Bi.off, zs[k].p, go + N * Bo.off,
                                                                   ga, gz.p);
      }
      if (X2.needs_grad)
        E.gemm(false, true, zr, Bj.mul, C, 1.0, gz.p, C, W[k].p, C, 1.0, X2.grad.p + N * Bj.off, Bj.mul);
    }
  }
};

// --------------------------------------------------------------------------------------------- field_tp
// A MACEField field block's coupling of the node features to the field, any l (cpu/polar.cpp has the
// formulation). The coupling M_n = C . E_n is formed in the kernels from the field_input value on the device, so a
// replayed CUDA graph reads the field of the call. Sums in double.
__device__ inline double ftp_m(const double* C, const fp* e, int a, int b, int dd) {
  const double* c = C + size_t(a) * 3 * dd + b;
  return c[0] * double(e[0]) + c[dd] * double(e[1]) + c[2 * dd] * double(e[2]);
}
// t[n, b, u] = sum_a M_n[a, b] h[n, a, u]
__global__ void k_ftp_contract(int64_t N, int di, int dd, int mi, const fp* h, const fp* f, const double* C, fp* t) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * dd * mi) return;
  const int64_t n = i / (int64_t(dd) * mi);
  const int b = int((i / mi) % dd), u = int(i % mi);
  double acc = 0;
  for (int a = 0; a < di; ++a) acc += ftp_m(C, f + 3 * n, a, b, dd) * double(h[(n * di + a) * mi + u]);
  t[i] = fp(acc);
}
// gh[n, a, u] += sum_b M_n[a, b] gt[n, b, u]; G[n, a, b] = sum_u h[n, a, u] gt[n, b, u]
__global__ void k_ftp_bwd_h(int64_t N, int di, int dd, int mi, const fp* f, const double* C, const fp* gt, fp* gh) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * di * mi) return;
  const int64_t n = i / (int64_t(di) * mi);
  const int a = int((i / mi) % di), u = int(i % mi);
  double acc = 0;
  for (int b = 0; b < dd; ++b) acc += ftp_m(C, f + 3 * n, a, b, dd) * double(gt[(n * dd + b) * mi + u]);
  gh[i] += fp(acc);
}
__global__ void k_ftp_bwd_g(int64_t N, int di, int dd, int mi, const fp* h, const fp* gt, double* G) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * di * dd) return;
  const int64_t n = i / (int64_t(di) * dd);
  const int a = int((i / dd) % di), b = int(i % dd);
  const fp* ha = h + (n * di + a) * mi;
  const fp* tb = gt + (n * dd + b) * mi;
  double acc = 0;
  for (int u = 0; u < mi; ++u) acc += double(ha[u]) * double(tb[u]);
  G[i] = acc;
}
// gE[n, mu] += sum_{a, b} C[a, mu, b] G[n, a, b]
__global__ void k_ftp_bwd_e(int64_t N, int di, int dd, const double* C, const double* G, fp* gf) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * 3) return;
  const int64_t n = i / 3;
  const int mu = int(i % 3);
  const double* g = G + n * di * dd;
  double acc = 0;
  for (int a = 0; a < di; ++a)
    for (int b = 0; b < dd; ++b) acc += C[size_t((a * 3 + mu) * dd + b)] * g[a * dd + b];
  gf[i] += fp(acc);
}

struct CFieldTp : COp {
  struct Path {
    int i = 0, o = 0, di = 0, dd = 0, mi = 0, mo = 0;
    DBuf<fp> K;
    DBuf<double> C;
  };
  Irreps iri, iro;
  std::vector<Path> P;
  DBuf<fp> t, gt;
  DBuf<double> G;
  explicit CFieldTp(const Params& p) : iri(Irreps::from(p.ints("irreps_in"))), iro(Irreps::from(p.ints("irreps_out"))) {
    const auto& pp = p.ints("paths");
    P.resize(pp.size() / 2);
    for (size_t k = 0; k < P.size(); ++k) {
      Path& q = P[k];
      q.i = int(pp[2 * k]);
      q.o = int(pp[2 * k + 1]);
      if (q.i < 0 || size_t(q.i) >= iri.b.size() || q.o < 0 || size_t(q.o) >= iro.b.size())
        throw std::runtime_error("field_tp: path block index out of range");
      const auto& Bi = iri.b[size_t(q.i)];
      const auto& Bo = iro.b[size_t(q.o)];
      q.di = 2 * Bi.l + 1;
      q.dd = 2 * Bo.l + 1;
      q.mi = Bi.mul;
      q.mo = Bo.mul;
      const auto& K = p.reals("w" + std::to_string(k));
      const auto& C = p.reals("c" + std::to_string(k));
      if (int64_t(K.size()) != int64_t(q.mi) * q.mo || int64_t(C.size()) != int64_t(q.di) * 3 * q.dd)
        throw std::runtime_error("field_tp: weight sizes do not match the path's blocks");
      q.K.upload(K);
      q.C.upload(C);
    }
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = iro;
  }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  size_t workspace_bytes() const override { return (t.n + gt.n) * sizeof(fp) + G.n * sizeof(double); }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    const fp* x = E.val(in[0]).data.p;
    const fp* f = E.val(in[1]).data.p;
    fp* o = E.val(out).data.p;
    if (N * iro.dim) CK(cudaMemsetAsync(o, 0, sizeof(fp) * size_t(N * iro.dim), E.stream));
    for (auto& q : P) {
      const int64_t n = N * q.dd * q.mi;
      t.ensure(size_t(std::max<int64_t>(n, 1)));
      if (n)
        k_ftp_contract<<<nblocks(n, 256), 256, 0, E.stream>>>(N, q.di, q.dd, q.mi, x + N * iri.b[size_t(q.i)].off, f,
                                                              q.C.p, t.p);
      E.gemm(false, false, N * q.dd, q.mo, q.mi, 1.0, t.p, q.mi, q.K.p, q.mo, 1.0, o + N * iro.b[size_t(q.o)].off, q.mo);
    }
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    DValue& X = E.val(in[0]);
    DValue& F = E.val(in[1]);
    const fp* go = E.val(out).grad.p;
    for (auto& q : P) {
      const fp* h = X.data.p + N * iri.b[size_t(q.i)].off;
      gt.ensure(size_t(std::max<int64_t>(N * q.dd * q.mi, 1)));
      E.gemm(false, true, N * q.dd, q.mi, q.mo, 1.0, go + N * iro.b[size_t(q.o)].off, q.mo, q.K.p, q.mo, 0.0, gt.p,
             q.mi);
      if (X.needs_grad && N * q.di * q.mi)
        k_ftp_bwd_h<<<nblocks(N * q.di * q.mi, 256), 256, 0, E.stream>>>(N, q.di, q.dd, q.mi, F.data.p, q.C.p, gt.p,
                                                                         X.grad.p + N * iri.b[size_t(q.i)].off);
      if (F.needs_grad && N) {
        G.ensure(size_t(std::max<int64_t>(N * q.di * q.dd, 1)));
        k_ftp_bwd_g<<<nblocks(N * q.di * q.dd, 256), 256, 0, E.stream>>>(N, q.di, q.dd, q.mi, h, gt.p, G.p);
        k_ftp_bwd_e<<<nblocks(N * 3, 256), 256, 0, E.stream>>>(N, q.di, q.dd, q.C.p, G.p, F.grad.p);
      }
    }
  }
};

struct CNodeMlp : COp {
  std::vector<int64_t> widths;
  struct Layer {
    DBuf<fp> w, b, lng, lnb;
    int64_t in = 0, out = 0;
    int act = -1;
    fp cst = 1;
    double eps = -1;
  };
  std::vector<Layer> L;
  std::vector<DBuf<fp>> H, Z, Yv, rstd;
  DBuf<fp> dh, dz;
  explicit CNodeMlp(const Params& p) : widths(p.ints("widths")) {
    const auto& acts = p.ints("acts");
    const auto& csts = p.reals("csts");
    const auto& flags = p.ints("lflags");
    const auto& eps = p.reals("ln_eps");
    L.resize(acts.size());
    for (size_t j = 0; j < acts.size(); ++j) {
      Layer& y = L[j];
      const std::string js = std::to_string(j);
      y.w.upload(p.reals("w" + js));
      y.in = p.shape.at("w" + js).at(0);
      y.out = p.shape.at("w" + js).at(1);
      if (flags[2 * j]) y.b.upload(p.reals("b" + js));
      if (flags[2 * j + 1]) {
        y.lng.upload(p.reals("lng" + js));
        y.lnb.upload(p.reals("lnb" + js));
        y.eps = eps[j];
      }
      y.act = int(acts[j]);
      y.cst = fp(csts[j]);
    }
    H.resize(L.size() + 1);
    Z.resize(L.size());
    Yv.resize(L.size());
    rstd.resize(L.size());
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = Irreps::from({L.back().out, 0, 1});
  }
  size_t workspace_bytes() const override {
    size_t b = (dh.n + dz.n) * sizeof(fp);
    for (auto* v : {&H, &Z, &Yv, &rstd})
      for (auto& x : *v) b += x.n * sizeof(fp);
    return b;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    int64_t din = 0;
    for (auto w : widths) din += w;
    H[0].ensure(size_t(std::max<int64_t>(N * din, 1)));
    int64_t c0 = 0;
    for (size_t q = 0; q < in.size(); ++q) {
      const int64_t w = widths[q];
      if (N * w) k_concat<<<nblocks(N * w, 256), 256, 0, E.stream>>>(N, int(w), int(din), int(c0), E.val(in[q]).data.p, H[0].p);
      c0 += w;
    }
    for (size_t j = 0; j < L.size(); ++j) {
      const Layer& y = L[j];
      const size_t n = size_t(std::max<int64_t>(N * y.out, 1));
      Z[j].ensure(n);
      Yv[j].ensure(n);
      H[j + 1].ensure(n);
      rstd[j].ensure(size_t(std::max<int64_t>(N, 1)));
      E.gemm(false, false, N, y.out, y.in, 1.0, H[j].p, y.in, y.w.p, y.out, 0.0, Z[j].p, y.out);
      if (N)
        k_mlp_row<<<nblocks(N * 32, 128), 128, 0, E.stream>>>(N, int(y.out), y.b.p, y.lng.p, y.lnb.p, y.eps, y.act, y.cst,
                                                              Z[j].p, Yv[j].p, H[j + 1].p, rstd[j].p);
    }
    if (N * L.back().out)
      CK(cudaMemcpyAsync(E.val(out).data.p, H[L.size()].p, sizeof(fp) * size_t(N * L.back().out),
                         cudaMemcpyDeviceToDevice, E.stream));
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    int64_t wmax = 0, din = 0;
    for (const auto& y : L) wmax = std::max({wmax, y.in, y.out});
    for (auto w : widths) din += w;
    dh.ensure(size_t(std::max<int64_t>(N * wmax, 1)));
    dz.ensure(size_t(std::max<int64_t>(N * wmax, 1)));
    if (N * L.back().out)
      CK(cudaMemcpyAsync(dh.p, E.val(out).grad.p, sizeof(fp) * size_t(N * L.back().out), cudaMemcpyDeviceToDevice,
                         E.stream));
    for (size_t jj = L.size(); jj-- > 0;) {
      const Layer& y = L[jj];
      if (N)
        k_mlp_row_bwd<<<nblocks(N * 32, 128), 128, 0, E.stream>>>(N, int(y.out), y.lng.p, y.eps, y.act, y.cst, Z[jj].p,
                                                                  Yv[jj].p, rstd[jj].p, dh.p, dz.p);
      E.gemm(false, true, N, y.in, y.out, 1.0, dz.p, y.out, y.w.p, y.out, 0.0, dh.p, y.in);
    }
    int64_t c0 = 0;
    for (size_t q = 0; q < in.size(); ++q) {
      const int64_t w = widths[q];
      DValue& X = E.val(in[q]);
      if (X.needs_grad && N * w)
        k_unconcat<<<nblocks(N * w, 256), 256, 0, E.stream>>>(N, int(w), int(din), int(c0), dh.p, X.grad.p);
      c0 += w;
    }
  }
};

struct CLrFeat : COp {
  LrK K;
  double kc = 0;
  int handling = 0;
  Irreps ir_in, ir_out;
  DBuf<double> Sre, Sim, A, B, gA, gB, dSr, dSi, Wk, Ez, sysb, vterm, dsc, gp_np, rs_sc, rs_bwd;
  DBuf<double> Qc, Gc;  // charges and feature gradients in columns
  DBuf<double> momf, momb, molx;  // molecule in a box: moments [S,2,5], their gradients [S,2,5], volume term [S]
  explicit CLrFeat(const Params& p)
      : ir_in(Irreps::from(p.ints("irreps_in"))), ir_out(Irreps::from(p.ints("irreps_out"))) {
    K = read_consts(p, kc, handling);
    polar::check_lr_irreps("lr_feat", "irreps_in", ir_in, 2, K.ld, 1);  // layout() reads at most 8 block offsets
    polar::check_lr_irreps("lr_feat", "irreps_out", ir_out, 2, K.lf, K.nw);
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
    E.val(out).needs_grad = true;
    E.lr = true;
    E.lr_kc = kc;
    E.lr_handling = handling;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override {
    size_t b = 0;
    for (auto* d : {&Sre, &Sim, &A, &B, &gA, &gB, &dSr, &dSi, &Wk, &Ez, &sysb, &vterm, &dsc, &gp_np, &rs_sc, &rs_bwd,
                    &Qc, &Gc, &momf, &momb, &molx})
      b += d->n * 8;
    return b;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    LrGeomC& G = geometry(E, kc, handling);
    const SysDev D = sysdev(E, G);
    const BLay Lq = layout(ir_in, K.ld + 1), Lo = layout(ir_out, K.lf + 1);
    momf.ensure(size_t(std::max<int64_t>(10 * S, 1)));
    const fp* x = E.val(in[0]).data.p;
    const int64_t Kt = G.K, nc = 2 * K.nd, F2 = 2 * K.F;
    for (auto* d : {&Sre, &Sim}) d->ensure(size_t(std::max<int64_t>(Kt * nc, 1)));
    for (auto* d : {&A, &B}) d->ensure(size_t(std::max<int64_t>(Kt * F2, 1)));
    const dim3 kg = kgrid(N, G);
    const int nch = int(kg.y);
    Qc.ensure(size_t(std::max<int64_t>(nc * N, 1)));
    G.part.ensure(size_t(std::max<int64_t>(nch * F2 * N, 1)));
    double* fk = G.part.p;
    Ez.ensure(size_t(std::max<int64_t>(2 * S, 1)));
    if (S) {
      k_bary<<<unsigned(S), 128, 3 * 128 * sizeof(double), E.stream>>>(D, G.bary.p);
      k_slab_ez<<<unsigned(S), 128, 2 * 128 * sizeof(double), E.stream>>>(D, Lq, N, x, 2, K.ld, K.C, Ez.p);
      if (G.any_mol)  // (no extra launch in a graph that was captured without molecule-in-box systems)
        k_mol_moments<<<unsigned(S), 128, 10 * 128 * sizeof(double), E.stream>>>(D, Lq, N, x, 2, K.ld, momf.p);
    }
    if (N) k_load_q<<<nblocks(N, 128), 128, 0, E.stream>>>(N, D, Lq, x, 2, K.ld, Qc.p);
    E.mark("lr_feat: S_k sums");  // (TM_PROFILE only)
    if (K.nd == 1) launch_sfac<2>(Kt, D, N, Qc.p, Sre.p, Sim.p, E.stream);
    else launch_sfac<8>(Kt, D, N, Qc.p, Sre.p, Sim.p, E.stream);
    E.unmark();
    lr_allreduce(E, Sre.p, Kt * nc);  // over a domain decomposition's ranks
    lr_allreduce(E, Sim.p, Kt * nc);
    if (Kt) k_feat_coeff<<<nblocks(Kt, 64), 64, 0, E.stream>>>(Kt, K, D, Sre.p, Sim.p, A.p, B.p);
    rs_sc.ensure(size_t(std::max<int64_t>(N * 8 * kRsW, 1)));
    if (N && any_real(G))
      k_rs_feat<<<unsigned(N), kRsT, 8 * kRsW * kRsT * sizeof(double), E.stream>>>(N, K, D, Lq, x, rs_sc.p);
    if (N) {  // every k-space atom, also of systems without k-vectors (zeros)
      const int f2 = int(F2);
      E.mark("lr_feat: per-(k, atom) A_k B_k sum");
      if (F2 <= 8) k_feat_ksum<8><<<kg, 128, 0, E.stream>>>(N, f2, D, A.p, B.p, fk);
      else if (F2 <= 16) k_feat_ksum<16><<<kg, 128, 0, E.stream>>>(N, f2, D, A.p, B.p, fk);
      else k_feat_ksum<32><<<kg, 128, 0, E.stream>>>(N, f2, D, A.p, B.p, fk);
      chunk_sum(N, f2, kg, fk, E.stream);
      E.unmark();
      k_feat_node<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Lq, Lo, x, fk, Ez.p, rs_sc.p, momf.p,
                                                           E.val(out).data.p);
    }
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    LrGeomC& G = geometry(E, kc, handling);
    const SysDev D = sysdev(E, G);
    const BLay Lq = layout(ir_in, K.ld + 1), Lo = layout(ir_out, K.lf + 1);
    DValue& X = E.val(in[0]);
    const fp* go = E.val(out).grad.p;
    const int64_t Kt = G.K, nc = 2 * K.nd, F2 = 2 * K.F;
    for (auto* d : {&gA, &gB}) d->ensure(size_t(std::max<int64_t>(Kt * F2, 1)));
    for (auto* d : {&dSr, &dSi}) d->ensure(size_t(std::max<int64_t>(Kt * nc, 1)));
    Wk.ensure(size_t(std::max<int64_t>(9 * Kt, 1)));
    sysb.ensure(size_t(std::max<int64_t>(5 * S, 1)));
    vterm.ensure(size_t(std::max<int64_t>(S, 1)));
    dsc.ensure(size_t(std::max<int64_t>(N * 8 * K.nw, 1)));
    gp_np.ensure(size_t(std::max<int64_t>(3 * N, 1)));
    Gc.ensure(size_t(std::max<int64_t>(F2 * N, 1)));
    const dim3 kg = kgrid(N, G);
    const int nch = int(kg.y);
    G.part.ensure(size_t(std::max<int64_t>(nch * (nc + 3) * N, 1)));
    double* kb = G.part.p;
    const int f2 = int(F2);
    if (N) k_load_g<<<nblocks(N, 128), 128, 0, E.stream>>>(N, K, D, Lo, go, Gc.p);
    if (Kt) {
      E.mark("lr_feat bwd: gA gB sums (per k, over atoms)");
      if (F2 <= 8) k_feat_gsum<8><<<unsigned(Kt), 64, 2 * 8 * 64 * sizeof(double), E.stream>>>(D, f2, N, Gc.p, gA.p, gB.p);
      else if (F2 <= 16) k_feat_gsum<16><<<unsigned(Kt), 64, 2 * 16 * 64 * sizeof(double), E.stream>>>(D, f2, N, Gc.p, gA.p, gB.p);
      else k_feat_gsum<32><<<unsigned(Kt), 32, 2 * 32 * 32 * sizeof(double), E.stream>>>(D, f2, N, Gc.p, gA.p, gB.p);
      E.unmark();
      lr_allreduce(E, gA.p, Kt * F2);  // over a domain decomposition's ranks
      lr_allreduce(E, gB.p, Kt * F2);
      E.mark("lr_feat bwd: per-k coefficients");
      k_feat_kback<<<nblocks(Kt, 64), 64, 0, E.stream>>>(Kt, K, D, Sre.p, Sim.p, gA.p, gB.p, A.p, B.p, dSr.p, dSi.p, Wk.p);
      E.unmark();
    }
    momb.ensure(size_t(std::max<int64_t>(10 * S, 1)));
    molx.ensure(size_t(std::max<int64_t>(S, 1)));
    if (S) {
      k_feat_sys_bwd<<<unsigned(S), 128, 3 * 128 * sizeof(double), E.stream>>>(D, K, N, Gc.p, Ez.p, sysb.p);
      if (G.any_mol)
        k_mol_feat_bwd_sys<<<unsigned(S), 128, 18 * 128 * sizeof(double), E.stream>>>(D, K, N, Gc.p, momf.p, momb.p,
                                                                                       molx.p);
      k_feat_vterm<<<nblocks(S, 64), 64, 0, E.stream>>>(S, sysb.p, G.dmode.p, molx.p, vterm.p);
    }
    rs_bwd.ensure(size_t(std::max<int64_t>(N * 11, 1)));
    if (N && any_real(G)) {
      k_feat_dsc<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Lo, go, dsc.p);
      k_rs_feat_bwd<<<unsigned(N), kRsT, 11 * kRsT * sizeof(double), E.stream>>>(N, K, D, Lq, X.data.p, dsc.p, rs_bwd.p);
    }
    if (N) {
      E.mark("lr_feat bwd: per-(k, atom) sums");
      const auto ksum = [&](auto f2c, auto ncc) {
        k_feat_ksum_bwd<decltype(f2c)::value, decltype(ncc)::value><<<kg, 128, 0, E.stream>>>(
            N, f2, D, A.p, B.p, dSr.p, dSi.p, Qc.p, Gc.p, kb);
      };
      const auto with_nc = [&](auto f2c) {
        if (nc == 2) ksum(f2c, std::integral_constant<int, 2>{});
        else ksum(f2c, std::integral_constant<int, 8>{});
      };
      if (F2 <= 8) with_nc(std::integral_constant<int, 8>{});
      else if (F2 <= 16) with_nc(std::integral_constant<int, 16>{});
      else with_nc(std::integral_constant<int, 32>{});
      chunk_sum(N, int(nc + 3), kg, kb, E.stream);
      E.unmark();
      k_feat_node_bwd<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Lq, Lo, X.data.p, go, kb, sysb.p, rs_bwd.p,
                                                           momf.p, momb.p, X.needs_grad ? X.grad.p : nullptr,
                                                           E.g_pos.p, gp_np.p);
    }
    if (S)
      k_lr_strain<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(D, Kt ? Wk.p : nullptr, gp_np.p, vterm.p,
                                                                             lr_once(E), E.g_strain.p);
  }
};

struct CLrEnergy : COp {
  LrK K;
  double kc = 0;
  int handling = 0;
  Irreps ir_in;
  DBuf<double> Sre, Sim, dSr, dSi, Ez, P, Wk, gamma, vterm, gp_np, rs_phi, rs_g;
  DBuf<double> Qc;    // charges in columns
  DBuf<double> mome;  // molecule in a box: the moments [S,5]
  explicit CLrEnergy(const Params& p) : ir_in(Irreps::from(p.ints("irreps_in"))) {
    K = read_consts(p, kc, handling);
    polar::check_lr_irreps("lr_energy", "irreps_in", ir_in, 1, K.ld, 1);
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    E.val(out).needs_grad = true;
    E.lr = true;
    E.lr_kc = kc;
    E.lr_handling = handling;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override {
    size_t b = 0;
    for (auto* d : {&Sre, &Sim, &dSr, &dSi, &Ez, &P, &Wk, &gamma, &vterm, &gp_np, &rs_phi, &rs_g, &Qc, &mome})
      b += d->n * 8;
    return b;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    LrGeomC& G = geometry(E, kc, handling);
    const SysDev D = sysdev(E, G);
    const BLay Lq = layout(ir_in, K.ld + 1);
    const fp* x = E.val(in[0]).data.p;
    const int64_t Kt = G.K, nd = K.nd;
    for (auto* d : {&Sre, &Sim, &dSr, &dSi}) d->ensure(size_t(std::max<int64_t>(Kt * nd, 1)));
    Ez.ensure(size_t(std::max<int64_t>(S, 1)));
    mome.ensure(size_t(std::max<int64_t>(5 * S, 1)));
    P.ensure(size_t(std::max<int64_t>(N * nd, 1)));
    Qc.ensure(size_t(std::max<int64_t>(N * nd, 1)));
    const dim3 kg = kgrid(N, G);
    const int nch = int(kg.y);
    G.part.ensure(size_t(std::max<int64_t>(nch * N * nd, 1)));
    double* pk = G.part.p;
    if (S) {
      k_bary<<<unsigned(S), 128, 3 * 128 * sizeof(double), E.stream>>>(D, G.bary.p);
      k_slab_ez<<<unsigned(S), 128, 2 * 128 * sizeof(double), E.stream>>>(D, Lq, N, x, 1, K.ld, K.C, Ez.p);
      if (G.any_mol)
        k_mol_moments<<<unsigned(S), 128, 10 * 128 * sizeof(double), E.stream>>>(D, Lq, N, x, 1, K.ld, mome.p);
    }
    if (N) k_load_q<<<nblocks(N, 128), 128, 0, E.stream>>>(N, D, Lq, x, 1, K.ld, Qc.p);
    if (nd == 1) launch_sfac<1>(Kt, D, N, Qc.p, Sre.p, Sim.p, E.stream);
    else launch_sfac<4>(Kt, D, N, Qc.p, Sre.p, Sim.p, E.stream);
    lr_allreduce(E, Sre.p, Kt * nd);  // over a domain decomposition's ranks
    lr_allreduce(E, Sim.p, Kt * nd);
    if (Kt) k_en_coeff<<<nblocks(Kt, 64), 64, 0, E.stream>>>(Kt, K, D, Sre.p, Sim.p, dSr.p, dSi.p);
    rs_phi.ensure(size_t(std::max<int64_t>(N * 4, 1)));
    if (N && any_real(G))
      k_rs_en_phi<<<unsigned(N), kRsT, 4 * kRsT * sizeof(double), E.stream>>>(N, K, D, Lq, x, rs_phi.p);
    if (N) {
      E.mark("lr_energy: per-(k, atom) sum");
      if (nd == 1) k_en_ksum<1><<<kg, 128, 0, E.stream>>>(N, D, dSr.p, dSi.p, pk);
      else k_en_ksum<4><<<kg, 128, 0, E.stream>>>(N, D, dSr.p, dSi.p, pk);
      chunk_sum(N, int(nd), kg, pk, E.stream);
      E.unmark();
      k_en_node<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Lq, x, pk, Ez.p, rs_phi.p, mome.p, P.p,
                                                       E.val(out).data.p);
    }
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    LrGeomC& G = geometry(E, kc, handling);
    const SysDev D = sysdev(E, G);
    const BLay Lq = layout(ir_in, K.ld + 1);
    DValue& X = E.val(in[0]);
    const fp* go = E.val(out).grad.p;
    const int64_t Kt = G.K;
    Wk.ensure(size_t(std::max<int64_t>(9 * Kt, 1)));
    gamma.ensure(size_t(std::max<int64_t>(S, 1)));
    vterm.ensure(size_t(std::max<int64_t>(S, 1)));
    gp_np.ensure(size_t(std::max<int64_t>(3 * N, 1)));
    const dim3 kg = kgrid(N, G);
    const int nch = int(kg.y);
    G.part.ensure(size_t(std::max<int64_t>(nch * 3 * N, 1)));
    double* gk = G.part.p;
    if (S) k_en_sys_bwd<<<nblocks(S, 64), 64, 0, E.stream>>>(S, D, go, Ez.p, mome.p, K.C, gamma.p, vterm.p);
    rs_g.ensure(size_t(std::max<int64_t>(N * 3, 1)));
    if (N && any_real(G))
      k_rs_en_force<<<unsigned(N), kRsT, 3 * kRsT * sizeof(double), E.stream>>>(N, K, D, Lq, X.data.p, rs_g.p);
    if (N) {
      E.mark("lr_energy bwd: per-(k, atom) phase forces");
      if (K.nd == 1) k_en_ksum_bwd<1><<<kg, 128, 0, E.stream>>>(N, D, dSr.p, dSi.p, Qc.p, gk);
      else k_en_ksum_bwd<4><<<kg, 128, 0, E.stream>>>(N, D, dSr.p, dSi.p, Qc.p, gk);
      chunk_sum(N, 3, kg, gk, E.stream);
      E.unmark();
      k_en_node_bwd<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Lq, X.data.p, go, P.p, gk, Ez.p, rs_g.p,
                                                         gamma.p, mome.p, X.needs_grad ? X.grad.p : nullptr,
                                                         E.g_pos.p, gp_np.p);
    }
    if (Kt) k_en_kstrain<<<nblocks(Kt, 64), 64, 0, E.stream>>>(Kt, K, D, Sre.p, Sim.p, gamma.p, Wk.p);
    if (S)
      k_lr_strain<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(D, Kt ? Wk.p : nullptr, gp_np.p, vterm.p,
                                                                             lr_once(E), E.g_strain.p);
  }
};

// MACELES latent Ewald summation: the CPU op's formulation (cpu/polar.cpp LesOp) on the polar ops' geometry,
// power tables, structure factors and per-atom k-space sums, with handling polar::H_LES (fully periodic: k-space,
// fully open: the erf pair sum, else refused when the geometry is built, before any capture)
// Opt-in particle-mesh path (TM_LES_MESH, read when the op is built): the periodic systems it selects have no
// k-vectors; their potentials, k-space forces and strain derivatives come from their meshes (LesMeshC), written over
// the per-atom k-space sums' (zero) results for their atoms.
struct CLrLes : COp {
  LesK K{};
  double kc = 0;
  DBuf<double> Sre, Sim, dSr, dSi, P, Wk, gamma, gp_np, rs_phi, rs_g, Qc;
  lesmesh::Options mopt = lesmesh::Options::from_env();
  // the kernel constants of mesh system m of the call
  MeshK mesh_consts(const CudaEngineImpl& E, const LrGeomC& G, const LesMeshC& m) const {
    MeshK M{};
    M.K0 = m.K[0];
    M.K1 = m.K[1];
    M.K2 = m.K[2];
    M.H = m.K[2] / 2 + 1;
    M.p = m.order;
    M.q0 = G.sys_ptr[size_t(m.s)];
    M.n = G.sys_ptr[size_t(m.s + 1)] - M.q0;
    for (int c = 0; c < 9; ++c) {
      M.rc[c] = m.rc[c];
      M.inv[c] = m.rc[c] / (2 * polar::kPi);
    }
    M.vol = m.vol;
    M.sigma = K.sigma;
    M.C = K.C;
    M.k2max = kc * kc * (1.0 + polar::kLesSphereTol);
    return M;
  }
  explicit CLrLes(const Params& p) {
    const double sigma = p.f("sigma"), dl = p.f("dl"), C = p.f("coulomb");
    if (!(std::isfinite(sigma) && sigma > 0 && std::isfinite(dl) && dl > 0 && std::isfinite(C)))
      throw std::runtime_error("lr_les: sigma and dl must be finite and positive, the Coulomb constant finite");
    K.sigma = sigma;
    K.C = C;
    K.cs = C / (std::sqrt(2 * polar::kPi) * sigma);
    K.ra = 1.0 / (std::sqrt(2.0) * sigma);
    kc = 2 * polar::kPi / dl;
  }
  void declare(CudaEngineImpl& E) override {
    if (E.val(in[0]).width() != 1)
      throw std::runtime_error("lr_les: the latent charges must be one scalar per atom (1x0e), got width " +
                               std::to_string(E.val(in[0]).width()));
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    E.val(out).needs_grad = true;
    E.val(in[0]).needs_grad = true;  // backward runs also for charges independent of the positions (as on the CPU)
    E.lr = true;
    E.lr_kc = kc;
    E.lr_handling = polar::H_LES;
    if (!E.lr_geom) E.lr_geom = std::make_shared<LrGeomC>();
    static_cast<LrGeomC*>(E.lr_geom.get())->mesh_opt = mopt;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override {
    size_t b = 0;
    for (auto* d : {&Sre, &Sim, &dSr, &dSi, &P, &Wk, &gamma, &gp_np, &rs_phi, &rs_g, &Qc}) b += d->n * 8;
    return b;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    LrGeomC& G = geometry(E, kc, polar::H_LES);
    const SysDev D = sysdev(E, G);
    const BLay Lq = layout(E.val(in[0]).ir, 1);
    const int64_t Kt = G.K;
    for (auto* d : {&Sre, &Sim, &dSr, &dSi}) d->ensure(size_t(std::max<int64_t>(Kt, 1)));
    for (auto* d : {&P, &Qc, &rs_phi}) d->ensure(size_t(std::max<int64_t>(N, 1)));
    const dim3 kg = kgrid(N, G);
    G.part.ensure(size_t(std::max<int64_t>(int64_t(kg.y) * N, 1)));
    double* pk = G.part.p;
    if (N) k_load_q<<<nblocks(N, 128), 128, 0, E.stream>>>(N, D, Lq, E.val(in[0]).data.p, 1, 0, Qc.p);
    launch_sfac<1>(Kt, D, N, Qc.p, Sre.p, Sim.p, E.stream);
    lr_allreduce(E, Sre.p, Kt);
    lr_allreduce(E, Sim.p, Kt);
    if (Kt) k_les_coeff<<<nblocks(Kt, 64), 64, 0, E.stream>>>(Kt, K, D, Sre.p, Sim.p, dSr.p, dSi.p);
    if (N && any_real(G)) k_les_rs_phi<<<unsigned(N), kRsT, kRsT * sizeof(double), E.stream>>>(N, K, D, Qc.p, rs_phi.p);
    if (N) {
      E.mark("lr_les: per-(k, atom) sum");
      k_en_ksum<1><<<kg, 128, 0, E.stream>>>(N, D, dSr.p, dSi.p, pk);
      chunk_sum(N, 1, kg, pk, E.stream);
      E.unmark();
      for (auto& m : G.mesh) {  // the mesh systems' potentials (their k-space sums above are empty)
        const MeshK M = mesh_consts(E, G, m);
        if (M.n == 0) continue;
        E.mark("lr_les: particle mesh");
        const int64_t Mh = int64_t(M.K0) * M.K1 * M.H;
        CK(cudaMemsetAsync(m.grid.p, 0, sizeof(double) * size_t(M.K0) * M.K1 * M.K2, E.stream));
        k_mesh_spread<<<dim3(nblocks(M.n, 128), unsigned(M.p)), 128, 0, E.stream>>>(M, D, Qc.p, m.grid.p);
        cufft_check(cufftSetStream(m.r2c->h, E.stream), "set stream");
        cufft_check(cufftExecD2Z(m.r2c->h, m.grid.p, reinterpret_cast<cufftDoubleComplex*>(m.spec.p)), "D2Z");
        const unsigned nb = nblocks(Mh, kMeshT);
        k_mesh_kspace<<<nb, kMeshT, 7 * kMeshT * sizeof(double), E.stream>>>(M, m.bmod.p, m.spec.p, m.part.p);
        k_mesh_reduce<<<1, 32, 0, E.stream>>>(int64_t(nb), m.part.p, m.s, G.mesh_w.p);
        cufft_check(cufftSetStream(m.c2r->h, E.stream), "set stream");
        cufft_check(cufftExecZ2D(m.c2r->h, reinterpret_cast<cufftDoubleComplex*>(m.spec.p), m.grid.p), "Z2D");
        k_mesh_phi<<<nblocks(M.n, 128), 128, 0, E.stream>>>(M, D, m.grid.p, pk);
        E.unmark();
      }
      k_les_node<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Qc.p, pk, rs_phi.p, P.p, E.val(out).data.p);
    }
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N, S = E.g.S;
    LrGeomC& G = geometry(E, kc, polar::H_LES);
    const SysDev D = sysdev(E, G);
    DValue& X = E.val(in[0]);
    const BLay Lq = layout(X.ir, 1);
    const int64_t Kt = G.K;
    Wk.ensure(size_t(std::max<int64_t>(9 * Kt, 1)));
    gamma.ensure(size_t(std::max<int64_t>(S, 1)));
    gp_np.ensure(size_t(std::max<int64_t>(3 * N, 1)));
    rs_g.ensure(size_t(std::max<int64_t>(3 * N, 1)));
    const dim3 kg = kgrid(N, G);
    G.part.ensure(size_t(std::max<int64_t>(int64_t(kg.y) * 3 * N, 1)));
    double* gk = G.part.p;
    if (S) k_les_gamma<<<nblocks(S, 64), 64, 0, E.stream>>>(S, D, E.val(out).grad.p, gamma.p);
    if (N && any_real(G))
      k_les_rs_force<<<unsigned(N), kRsT, 3 * kRsT * sizeof(double), E.stream>>>(N, K, D, Qc.p, rs_g.p);
    if (N) {
      E.mark("lr_les bwd: per-(k, atom) phase forces");
      k_en_ksum_bwd<1><<<kg, 128, 0, E.stream>>>(N, D, dSr.p, dSi.p, Qc.p, gk);
      chunk_sum(N, 3, kg, gk, E.stream);
      E.unmark();
      for (auto& m : G.mesh) {  // the mesh systems' k-space forces at fixed charges (the mesh potential of forward)
        const MeshK M = mesh_consts(E, G, m);
        if (M.n) k_mesh_grad<<<nblocks(M.n, 128), 128, 0, E.stream>>>(M, D, N, Qc.p, m.grid.p, gk);
      }
      k_les_node_bwd<<<nblocks(N, 64), 64, 0, E.stream>>>(N, K, D, Lq, Qc.p, P.p, gk, rs_g.p, gamma.p,
                                                          X.needs_grad ? X.grad.p : nullptr, E.g_pos.p, gp_np.p);
    }
    if (Kt) k_les_kstrain<<<nblocks(Kt, 64), 64, 0, E.stream>>>(Kt, K, D, Sre.p, Sim.p, gamma.p, Wk.p);
    if (S)
      k_lr_strain<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(D, Kt ? Wk.p : nullptr, gp_np.p, nullptr,
                                                                             lr_once(E), E.g_strain.p);
    for (auto& m : G.mesh)
      if (G.sys_ptr[size_t(m.s + 1)] > G.sys_ptr[size_t(m.s)])
        k_mesh_strain<<<1, 32, 0, E.stream>>>(m.s, gamma.p, G.mesh_w.p, E.g_strain.p);
  }
};

}  // namespace

std::unique_ptr<COp> make_cuda_polar_op(const std::string& kind, const Params& p) {
  if (kind == "fukui") return std::make_unique<CFukui>(p);
  if (kind == "dot_uvu") return std::make_unique<CUvu>(p, true);
  if (kind == "scale_uvu") return std::make_unique<CUvu>(p, false);
  if (kind == "field_tp") return std::make_unique<CFieldTp>(p);
  if (kind == "node_mlp") return std::make_unique<CNodeMlp>(p);
  if (kind == "lr_feat") return std::make_unique<CLrFeat>(p);
  if (kind == "lr_energy") return std::make_unique<CLrEnergy>(p);
  if (kind == "lr_les") return std::make_unique<CLrLes>(p);
  return nullptr;
}

// before a call's pipeline (direct or captured): the host part of the long-range geometry
// (pos: the call's positions in input order, on the device, for mace-torch's box around an open system)
void lr_prepare(CudaEngineImpl& E, const double* pos) {
  if (E.lr) geometry_host(E, E.lr_kc, E.lr_handling, pos);
}
// some system of the call runs in mace-torch's box (its k-vectors follow the positions): no CUDA graph, whose
// captured k-vector count and phase tables would be stale on replay
bool lr_boxed(const CudaEngineImpl& E) {
  return E.lr_geom && static_cast<const LrGeomC*>(E.lr_geom.get())->any_box;
}

// positions in internal order (forward) and the zeroed position / strain gradients (backward)
void lr_begin(CudaEngineImpl& E, const double* pos) {
  const int64_t N = E.g.N;
  E.lr_pos.ensure(size_t(std::max<int64_t>(3 * N, 1)));
  if (N) k_gather_pos<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.g.node_perm.p, pos, E.lr_pos.p);
  ++E.call_id;
}
void lr_backward_begin(CudaEngineImpl& E) {
  const int64_t N = E.g.N, S = E.g.S;
  E.g_pos.ensure(size_t(std::max<int64_t>(3 * N, 1)));
  E.g_strain.ensure(size_t(std::max<int64_t>(9 * S, 1)));
  if (N) CK(cudaMemsetAsync(E.g_pos.p, 0, sizeof(double) * size_t(3 * N), E.stream));
  if (S) CK(cudaMemsetAsync(E.g_strain.p, 0, sizeof(double) * size_t(9 * S), E.stream));
}
size_t lr_geom_bytes(const CudaEngineImpl& E) {
  return E.lr_geom ? static_cast<const LrGeomC*>(E.lr_geom.get())->bytes() : 0;
}

}  // namespace TM_NS
}  // namespace turbomace
