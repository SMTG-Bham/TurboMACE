// Long-range (polar) ops of the CPU backend, for mace-torch's PolarMACE (MACE-POLAR):
//   fukui      Fukui-weighted charge equilibration of the two spin channels to each system's charge and spin
//   dot_uvu    sparse uvu tensor product l x l -> 0 (per-channel dot products)
//   scale_uvu  sparse uvu tensor product l x 0 -> l (per-channel scaling by mixed scalars)
//   field_tp   a MACEField field block's coupling of the node features to the uniform field, any l (#641)
//   node_mlp   per-atom MLP (Linear + LayerNorm + activation stacks) on concatenated scalar inputs
//   lr_feat    GTO potential features of the spin-resolved multipoles (k-space, or displaced point charges for
//              open systems), slab correction, external field and normalisation
//   lr_energy  per-atom Coulomb energy of the total multipoles plus the external field times the dipole
// The electrostatics run in float64 in both builds. Forces and the strain derivative are accumulated into the
// engine's g_pos / g_strain (internal node order; see Engine::need_positions). k-space terms depend on the cell
// through the k-vectors k = n . 2 pi cell^-T and on the volume; under a strain eps, r -> r (1 + eps) and
// k -> k (1 - eps) leave every phase k.r unchanged, so their strain derivative is -sum_k k (x) dE/dk at fixed
// phases plus the volume term (the phase parts of the position and k derivatives cancel in the symmetric part).
// Terms that depend on the positions otherwise (real space, slab, external field) add r (x) dE/dr.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../mesh/les_mesh.hpp"
#include "../polar_common.hpp"
#include "ops_common.hpp"
#include "polar_gemm.hpp"
#include "turbomace/env.hpp"

#if defined(__linux__)
#include <unistd.h>
#endif

namespace turbomace {

TM_PREC_BEGIN

// --------------------------------------------------------------------------------------------- shared geometry
struct LrSys {
  int mode = 0;            // polar::SysMode: 0 real space, 1 k-space, 2 + slab dipole correction, 3 + molecule in box
  int64_t k0 = 0, nk = 0;  // k-vectors [k0, k0 + nk) of LrGeom::k
  int64_t t0 = 0;          // phase tables at t0 (cached: [n, nk] node-major)
  double vol = 0;
  double rc[9] = {};       // reciprocal rows b_a
  int32_t nm[3] = {0, 0, 0};  // power-table extents (polar::KCell::nmax)
  double bary[3] = {0, 0, 0};
  bool mesh = false;       // lr_les: the particle-mesh path (#544; no k-vectors), with the cell below
  double cell[9] = {};
};

struct LrGeom {
  int64_t call_id = -1;
  double kc = 0;
  int mode_attr = -1;
  std::vector<int64_t> ptr, nodes;  // nodes of system s: nodes[ptr[s] .. ptr[s+1]) (internal order)
  std::vector<LrSys> sys;
  std::vector<double> k, k2;        // [K,3], [K]
  std::vector<int32_t> kn;          // [K,3] integer triplets: k = n1 b1 + n2 b2 + n3 b3
  bool cached = false;              // phase tables kept for the whole call
  std::vector<double> cs, sn;       // cos / sin of k . r per system, [n_s, nk_s] at sys[s].t0
  size_t bytes() const {
    return (ptr.capacity() + nodes.capacity()) * sizeof(int64_t) + sys.capacity() * sizeof(LrSys) +
           (k.capacity() + k2.capacity() + cs.capacity() + sn.capacity()) * sizeof(double) +
           kn.capacity() * sizeof(int32_t);
  }
};

int64_t lr_geom_bytes(const LrGeom* geom) { return geom ? int64_t(geom->bytes()) : 0; }

namespace {

using polar::kPi;
using polar::GtoBasis;
using polar::basis_eval;
using polar::basis_grad;
using polar::rs_kernel;
using polar::rs_charges;
using polar::rs_charges_bwd;
using polar::sub_pos;

int64_t lr_budget(Engine& eng) {
  if (eng.lr_budget_bytes >= 0) return eng.lr_budget_bytes;
  if (const char* v = std::getenv("TM_LR_MB")) return int64_t(std::atoll(v)) << 20;
  int64_t mem = int64_t(8) << 30;
#if defined(__linux__) && defined(_SC_PHYS_PAGES)
  const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page > 0) mem = int64_t(pages) * int64_t(page);
#endif
  return mem / 4;
}

// deterministic per-system sums of ncol columns: fixed chunks (independent of the thread count), partials added
// in chunk order. Over a domain decomposition (#641, Engine::lr_domain): this rank's owned atoms (ghosts masked),
// then summed over the ranks.
template <class F>
void system_sums(const Engine& eng, const Graph& g, int ncol, F&& val, std::vector<double>& out) {
  const int64_t N = g.N, S = g.S;
  const int64_t nchunk = std::max<int64_t>(1, std::min<int64_t>(64, N / 4096));
  std::vector<double> part(size_t(nchunk * S * ncol), 0.0);
  TM_PARALLEL_FOR
  for (int64_t c = 0; c < nchunk; ++c) {
    double* P = part.data() + c * S * ncol;
    for (int64_t n = N * c / nchunk; n < N * (c + 1) / nchunk; ++n) {
      if (eng.lr_ghost(n)) continue;
      for (int q = 0; q < ncol; ++q) P[g.system[size_t(n)] * ncol + q] += val(n, q);
    }
  }
  out.assign(size_t(S * ncol), 0.0);
  for (int64_t c = 0; c < nchunk; ++c)
    for (int64_t i = 0; i < S * ncol; ++i) out[size_t(i)] += part[size_t(c * S * ncol + i)];
  eng.lr_allreduce(out.data(), S * ncol);
}

// The rows of system s (w doubles each, in its node order) with a domain decomposition's ghost rows zeroed (#641): the
// charges of the sums over this rank's owned atoms. Without one, Q itself.
const double* owned_rows(const Engine& eng, const LrGeom& G, int64_t s, const std::vector<double>& Q, int64_t w,
                         std::vector<double>& buf) {
  if (eng.lr_domain.ghost.empty()) return Q.data();
  buf = Q;
  const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
  for (int64_t i = 0; i < n; ++i)
    if (eng.lr_ghost(G.nodes[size_t(a + i)])) std::fill(buf.begin() + i * w, buf.begin() + (i + 1) * w, 0.0);
  return buf.data();
}

// The energy gradient of system s's atoms (the energy op seeds every atom of a system alike; a domain's ghosts get
// none): the first owned atom's, checked against the other owned atoms (op: the name for the error).
double system_gamma(const Engine& eng, const LrGeom& G, int64_t s, const real* go, const char* op) {
  const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
  int64_t first = 0;
  while (first < n && eng.lr_ghost(G.nodes[size_t(a + first)])) ++first;
  if (first == n) return 0.0;
  const double gam = double(go[G.nodes[size_t(a + first)]]);
  for (int64_t i = first + 1; i < n; ++i)
    if (!eng.lr_ghost(G.nodes[size_t(a + i)]) && double(go[G.nodes[size_t(a + i)]]) != gam)
      throw std::runtime_error(std::string(op) + ": per-atom energy gradients must be equal within a system");
  return gam;
}

double sys_charge(const Engine& e, int64_t s) { return e.systems.charge ? e.systems.charge[s] : 0.0; }
double sys_spin(const Engine& e, int64_t s) { return e.systems.spin ? e.systems.spin[s] : 1.0; }
const double* sys_field(const Engine& e, int64_t s) {
  static const double zero[3] = {0, 0, 0};
  return e.systems.field ? e.systems.field + 3 * s : zero;
}

// cos / sin of k.r of one atom at r for the system's k-vectors, from its power tables (cos, sin)(m b_a.r), m < nm[a]
// (polar::KCell) instead of a cos and a sin per k-vector: z1^n1 z2^n2 is kept while (n1, n2) repeats (n3 runs
// innermost), so most k-vectors cost one complex product
void phase_row(const LrGeom& G, const LrSys& Y, const double* r, double* c, double* sv) {
  std::vector<double> pw(size_t(2 * (Y.nm[0] + Y.nm[1] + Y.nm[2])));
  double* t[3] = {pw.data(), pw.data() + 2 * Y.nm[0], pw.data() + 2 * (Y.nm[0] + Y.nm[1])};
  for (int a = 0; a < 3; ++a) {
    const double* b = Y.rc + 3 * a;
    const double th = b[0] * r[0] + b[1] * r[1] + b[2] * r[2];
    for (int m = 0; m < Y.nm[a]; ++m) {
      t[a][2 * m] = std::cos(double(m) * th);
      t[a][2 * m + 1] = std::sin(double(m) * th);
    }
  }
  int32_t n1 = -1, n2 = 0;
  double zr = 0, zi = 0;
  for (int64_t q = 0; q < Y.nk; ++q) {
    const int32_t* n = G.kn.data() + 3 * (Y.k0 + q);
    if (n[0] != n1 || n[1] != n2) {
      n1 = n[0];
      n2 = n[1];
      const double* z1 = t[0] + 2 * n1;
      const double* z2 = t[1] + 2 * std::abs(n2);
      polar::cmul(z1[0], z1[1], z2[0], n2 < 0 ? -z2[1] : z2[1], zr, zi);
    }
    const double* z3 = t[2] + 2 * std::abs(n[2]);
    polar::cmul(zr, zi, z3[0], n[2] < 0 ? -z3[1] : z3[1], c[q], sv[q]);
  }
}

// The geometry the polar ops share in one call: built by the first of them to run.
// mesh (lr_les only): the opt-in particle-mesh path, for the periodic systems it selects (#544)
LrGeom& geometry(Engine& eng, const Graph& g, double kc, int mode, const lesmesh::Options* mesh = nullptr) {
  if (!eng.lr) eng.lr = std::make_shared<LrGeom>();
  LrGeom& G = *eng.lr;
  if (G.call_id == eng.call_id) {
    if (G.kc != kc || G.mode_attr != mode)
      throw std::runtime_error("polar ops with different k-space cutoffs or periodic handling");
    return G;
  }
  G.call_id = eng.call_id;
  G.kc = kc;
  G.mode_attr = mode;
  const int64_t N = g.N, S = g.S;
  G.ptr.assign(size_t(S + 1), 0);
  for (int64_t n = 0; n < N; ++n) G.ptr[size_t(g.system[size_t(n)] + 1)]++;
  for (int64_t s = 0; s < S; ++s) G.ptr[size_t(s + 1)] += G.ptr[size_t(s)];
  G.nodes.resize(size_t(N));
  {
    std::vector<int64_t> cur(G.ptr.begin(), G.ptr.end() - 1);
    for (int64_t n = 0; n < N; ++n) G.nodes[size_t(cur[size_t(g.system[size_t(n)])]++)] = n;
  }
  G.sys.assign(size_t(S), LrSys{});
  G.k.clear();
  G.k2.clear();
  G.kn.clear();
  const SystemData& D = eng.systems;
  // a domain decomposition (#641, as CUDA's #427): fully periodic k-space systems only (their sums are over each rank's
  // owned atoms, summed over the ranks), every rank with every system's k-vectors (the same sums), no field (its
  // energy depends on the positions relative to the structure's barycentre, which the ranks see wrapped differently)
  const bool split = eng.lr_split(N);
  if (split && mesh && mesh->min_atoms > 0)
    throw std::invalid_argument("lr_les: the particle-mesh path (TM_LES_MESH) does not support a domain decomposition");
  for (int64_t s = 0; s < S; ++s) {
    LrSys& Y = G.sys[size_t(s)];
    bool p[3] = {false, false, false};
    if (D.pbc)
      for (int i = 0; i < 3; ++i) p[i] = D.pbc[3 * s + i] != 0;
    bool in_box = false;
    Y.mode = polar::system_mode(mode, p, true, &in_box);
    if (split) {
      if (Y.mode != polar::S_K || in_box)
        throw std::invalid_argument("polar: a domain decomposition runs fully periodic systems only (open, slab and "
                                    "molecule-in-box systems need every atom on one rank)");
      if (D.field && (D.field[3 * s] != 0 || D.field[3 * s + 1] != 0 || D.field[3 * s + 2] != 0))
        throw std::invalid_argument("polar: an external field is not supported with a domain decomposition");
    }
    const int64_t a = G.ptr[size_t(s)], b = G.ptr[size_t(s + 1)];
    double bary[3] = {0, 0, 0};
    for (int64_t i = a; i < b; ++i)
      for (int c = 0; c < 3; ++c) bary[c] += eng.pos[size_t(3 * G.nodes[size_t(i)] + c)];
    for (int c = 0; c < 3; ++c) Y.bary[c] = b > a ? bary[c] / double(b - a) : 0.0;
    Y.k0 = int64_t(G.k2.size());
    if (Y.mode == 0 || (b == a && !split)) continue;
    double box[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    const double* cell = D.cells ? D.cells + 9 * s : nullptr;
    if (in_box) {
      // an open system (molecule in a box, or under 'pbc' / 'slab' by default): mace-torch's box (its
      // get_neighborhood, the cell its AtomicData carries), the atoms' extent along x, y, z plus 2 r_max + 1; the
      // given cell is not used (#511). Forces are at a fixed box; a strain strains it with the atoms.
      for (int c = 0; c < 3; ++c) {
        double lo = eng.pos[size_t(3 * G.nodes[size_t(a)] + c)], hi = lo;
        for (int64_t i = a; i < b; ++i) {
          const double x = eng.pos[size_t(3 * G.nodes[size_t(i)] + c)];
          lo = std::min(lo, x);
          hi = std::max(hi, x);
        }
        box[4 * c] = (hi - lo) + 2 * eng.r_max + 1;
      }
      cell = box;
    }
    if (!cell) throw std::invalid_argument("polar: periodic systems need their cells (set_systems)");
    if (mesh && Y.mode == polar::S_K && !in_box && mesh->use(b - a)) {
      double rc[9];
      Y.vol = std::abs(polar::reciprocal_rows(cell, rc, s, p));
      std::copy(cell, cell + 9, Y.cell);
      Y.mesh = true;
      continue;  // Y.nk = 0
    }
    const polar::KCell c = polar::kvectors(cell, kc, G.k, G.k2, G.kn, s, p, mode == polar::H_LES ? polar::kLesSphereTol : -1.0);
    Y.vol = c.vol;
    std::copy(c.rc, c.rc + 9, Y.rc);
    std::copy(c.nmax, c.nmax + 3, Y.nm);
    Y.nk = int64_t(G.k2.size()) - Y.k0;
  }
  int64_t cells = 0;
  for (int64_t s = 0; s < S; ++s) {
    G.sys[size_t(s)].t0 = cells;
    cells += G.sys[size_t(s)].nk * (G.ptr[size_t(s + 1)] - G.ptr[size_t(s)]);
  }
  // (2 cells doubles within the budget, compared without multiplying: cells can reach about 2^62, #490)
  const int64_t budget = lr_budget(eng);
  G.cached = budget >= 0 && cells <= budget / int64_t(2 * sizeof(double));
  if (!G.cached) {
    eng.notify("polar: the k-space phase tables exceed TM_LR_MB; recomputing them in every pass (slower)");
    std::vector<double>().swap(G.cs);
    std::vector<double>().swap(G.sn);
    return G;
  }
  G.cs.resize(size_t(cells));
  G.sn.resize(size_t(cells));
  for (int64_t s = 0; s < S; ++s) {
    const LrSys& Y = G.sys[size_t(s)];
    if (Y.nk == 0) continue;
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    TM_PARALLEL_FOR
    for (int64_t i = 0; i < n; ++i)
      phase_row(G, Y, eng.pos.data() + 3 * G.nodes[size_t(a + i)], G.cs.data() + Y.t0 + i * Y.nk,
                G.sn.data() + Y.t0 + i * Y.nk);
  }
  return G;
}

// Phase tables of nodes [i0, i1) of system s: pointers into the cache, or computed into the scratch (row stride nk).
struct Phases {
  const double *c = nullptr, *s = nullptr;
  std::vector<double> bc, bs;
};
void phases(const Engine& eng, const LrGeom& G, int64_t s, int64_t i0, int64_t i1, Phases& P) {
  const LrSys& Y = G.sys[size_t(s)];
  if (G.cached) {
    P.c = G.cs.data() + Y.t0 + i0 * Y.nk;
    P.s = G.sn.data() + Y.t0 + i0 * Y.nk;
    return;
  }
  P.bc.resize(size_t((i1 - i0) * Y.nk));
  P.bs.resize(size_t((i1 - i0) * Y.nk));
  const int64_t a = G.ptr[size_t(s)];
  TM_PARALLEL_FOR
  for (int64_t i = i0; i < i1; ++i)
    phase_row(G, Y, eng.pos.data() + 3 * G.nodes[size_t(a + i)], P.bc.data() + (i - i0) * Y.nk,
              P.bs.data() + (i - i0) * Y.nk);
  P.c = P.bc.data();
  P.s = P.bs.data();
}
// node blocks of system s for one pass: the whole system when cached, else blocks of about 32 MB of tables
int64_t node_block(const LrGeom& G, int64_t s, int64_t n) {
  if (G.cached) return std::max<int64_t>(n, 1);
  const int64_t nk = std::max<int64_t>(G.sys[size_t(s)].nk, 1);
  return std::max<int64_t>(64, (int64_t(1) << 21) / nk);
}

// k-chunked transposed products: out[nk, m] (+)= sign * T^T[nk, nb] X[nb, m] for a node-major table T [nb, nk]
void tgemm(int64_t nb, int64_t nk, int64_t m, double sign, const double* T, const double* X, double beta,
           double* out) {
  const int64_t nchunk = std::max<int64_t>(1, std::min<int64_t>(tm_max_threads(), nk / 32));
  TM_PARALLEL_FOR
  for (int64_t c = 0; c < nchunk; ++c) {
    const int64_t q0 = nk * c / nchunk, q1 = nk * (c + 1) / nchunk;
    blas::gemm(true, false, q1 - q0, m, nb, sign, T + q0, nk, X, m, beta, out + q0 * m, m);
  }
}

// ------------------------------------------------------------------------------------------- op helpers
// gather spin-resolved multipoles of system s into Q[n, 2 nd] (column c * nd + d)
void gather_multipoles(const Irreps& ir, int ld, const real* x, int64_t N, const LrGeom& G, int64_t s, int nchan,
                       std::vector<double>& Q) {
  const int nd = (ld + 1) * (ld + 1);
  const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
  Q.assign(size_t(n * nchan * nd), 0.0);
  for (int c = 0; c < nchan; ++c)
    for (int l = 0; l <= ld; ++l) {
      const auto& B = ir.b[size_t(c * (ld + 1) + l)];
      const real* src = x + N * B.off;
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        for (int m = 0; m < 2 * l + 1; ++m)
          Q[size_t((i * nchan + c) * nd + l * l + m)] = double(src[node * (2 * l + 1) + m]);
      }
    }
}

}  // namespace

// --------------------------------------------------------------------------------------------- fukui
namespace {
struct FukuiOp : Op {
  Irreps ir;
  std::vector<double> fhat, R, A;  // [N, 2], [S, 2], [S, 2] (saved for backward)
  explicit FukuiOp(const Params& p) : ir(Irreps::from(p.ints("irreps"))) {
    if (ir.b.size() % 2 || ir.b.empty()) throw std::runtime_error("fukui: two spin channels expected");
  }
  std::string name() const override { return "fukui"; }
  void bwd_reads(std::vector<int>&) const override {}  // saved
  size_t workspace_bytes() const override { return (fhat.capacity() + R.capacity() + A.capacity()) * sizeof(double); }
  void release_workspace() override {
    std::vector<double>().swap(fhat);
    std::vector<double>().swap(R);
    std::vector<double>().swap(A);
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir;
  }
  int b0(int c) const { return c * int(ir.b.size() / 2); }  // the l = 0 block of channel c
  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, S = g.S;
    const real* x = eng.val(in[0]).data.data();
    const real* f = eng.val(in[1]).data.data();  // [N, 2]
    real* o = eng.val(out).data.data();
    std::copy(x, x + N * ir.dim, o);
    system_sums(eng, g, 2, [&](int64_t n, int c) { return double(f[2 * n + c]); }, A);
    std::vector<double> D;
    system_sums(eng, g, 2, [&](int64_t n, int c) { return double(x[N * ir.b[size_t(b0(c))].off + n]); }, D);
    R.resize(size_t(2 * S));
    for (int64_t s = 0; s < S; ++s) {
      const double Q = sys_charge(eng, s), Sp = sys_spin(eng, s);
      R[size_t(2 * s)] = 0.5 * (Q + Sp - 1) - D[size_t(2 * s)];
      R[size_t(2 * s + 1)] = 0.5 * (Q - Sp + 1) - D[size_t(2 * s + 1)];
    }
    fhat.resize(size_t(2 * N));
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < N; ++n) {
      const int64_t s = g.system[size_t(n)];
      for (int c = 0; c < 2; ++c) {
        const double a = A[size_t(2 * s + c)];
        const double fh = double(f[2 * n + c]) / (a == 0 ? 1.0 : a);
        fhat[size_t(2 * n + c)] = fh;
        real& v = o[N * ir.b[size_t(b0(c))].off + n];
        v = real(double(v) + fh * R[size_t(2 * s + c)]);
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    const real* go = eng.val(out).grad.data();
    Value& X = eng.val(in[0]);
    Value& F = eng.val(in[1]);
    std::vector<double> H;  // sum over the system of g_c0 fhat_c
    system_sums(eng, g, 2, [&](int64_t n, int c) { return double(go[N * ir.b[size_t(b0(c))].off + n]) * fhat[size_t(2 * n + c)]; }, H);
    if (X.needs_grad) {
      real* gx = X.grad.data();
      TM_PARALLEL_FOR
      for (int64_t i = 0; i < N * ir.dim; ++i) gx[i] += go[i];
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n) {
        if (eng.lr_ghost(n)) continue;  // a domain's ghost took no part in the sums (#641)
        for (int c = 0; c < 2; ++c) gx[N * ir.b[size_t(b0(c))].off + n] -= real(H[size_t(2 * g.system[size_t(n)] + c)]);
      }
    }
    if (F.needs_grad) {
      // dfhat = g_c0 R; df = (dfhat - sum(dfhat fhat)) / A (A != 0), else dfhat
      std::vector<double> T;
      system_sums(eng, g, 2, [&](int64_t n, int c) {
        return double(go[N * ir.b[size_t(b0(c))].off + n]) * R[size_t(2 * g.system[size_t(n)] + c)] * fhat[size_t(2 * n + c)];
      }, T);
      real* gf = F.grad.data();
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n) {
        if (eng.lr_ghost(n)) continue;
        const int64_t s = g.system[size_t(n)];
        for (int c = 0; c < 2; ++c) {
          const double a = A[size_t(2 * s + c)];
          const double d = double(go[N * ir.b[size_t(b0(c))].off + n]) * R[size_t(2 * s + c)];
          gf[2 * n + c] += real(a == 0 ? d : (d - T[size_t(2 * s + c)]) / a);
        }
      }
    }
  }
};

// --------------------------------------------------------------------------------------------- uvu products
// As for the polar MLP, keep the channel mixes and path sums in double. Rounding an
// intermediate SGEMM differently for short and long batches can change the equilibrated charges.
struct UvuOp : Op {
  bool dot;  // l x l -> 0 (else l x 0 -> l)
  Irreps ir1, ir2, iro;
  std::vector<std::array<int, 3>> paths;
  std::vector<std::vector<double>> W;  // [mul2, mul1]
  std::vector<double> z, mix_input, output, gz, dx1, dx2;
  std::vector<blas::PolarGemm> mixes;
  std::vector<std::vector<double>> zs;  // z of every path from the forward pass, read by backward
  UvuOp(const Params& p, bool d)
      : dot(d), ir1(Irreps::from(p.ints("irreps_in1"))), ir2(Irreps::from(p.ints("irreps_in2"))),
        iro(Irreps::from(p.ints("irreps_out"))) {
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 3; ++k) {
      paths.push_back({int(pp[3 * k]), int(pp[3 * k + 1]), int(pp[3 * k + 2])});
      W.push_back(p.reals("w" + std::to_string(k)));
      mixes.emplace_back();
    }
  }
  std::string name() const override { return dot ? "dot_uvu" : "scale_uvu"; }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  size_t workspace_bytes() const override {
    size_t b = (z.capacity() + mix_input.capacity() + output.capacity() + gz.capacity() +
                dx1.capacity() + dx2.capacity()) * sizeof(double);
    for (const auto& v : zs) b += v.capacity() * sizeof(double);
    for (const auto& mix : mixes) b += mix.workspace_bytes();
    return b;
  }
  void release_workspace() override {
    std::vector<double>().swap(z);
    std::vector<double>().swap(mix_input);
    std::vector<double>().swap(output);
    std::vector<double>().swap(gz);
    std::vector<double>().swap(dx1);
    std::vector<double>().swap(dx2);
    std::vector<std::vector<double>>().swap(zs);
    for (auto& mix : mixes) mix.release_workspace();
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = iro;
  }
  // z = x2_j @ W (dot: [N d, mul2] -> [N d, mul1]; scale: [N, mul2] -> [N, mul1])
  void mix(const Graph& g, const real* x2, const std::array<int, 3>& pq, size_t k) {
    const auto& Bi = ir1.b[size_t(pq[0])];
    const auto& Bj = ir2.b[size_t(pq[1])];
    const int64_t rows = g.N * (dot ? 2 * Bi.l + 1 : 1);
    z.resize(size_t(rows * Bi.mul));
#ifdef TM_CPU_F32
    mix_input.assign(x2 + g.N * Bj.off, x2 + g.N * Bj.off + rows * Bj.mul);
    const double* x = mix_input.data();
#else
    const double* x = x2 + g.N * Bj.off;
#endif
#ifdef TM_CPU_F32
    mixes[k].run(false, rows, Bi.mul, Bj.mul, x, Bj.mul, W[k].data(), Bi.mul, 0.0, z.data(), Bi.mul);
#else
    blas::gemm_rows(false, rows, Bi.mul, Bj.mul, 1.0, x, Bj.mul, W[k].data(), Bi.mul, 0.0, z.data(),
                    Bi.mul);
#endif
  }
  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    const real* x1 = eng.val(in[0]).data.data();
    const real* x2 = eng.val(in[1]).data.data();
#ifdef TM_CPU_F32
    output.resize(size_t(N * iro.dim));
    double* o = output.data();
#else
    double* o = eng.val(out).data.data();
#endif
    std::fill(o, o + N * iro.dim, 0.0);
    zs.resize(paths.size());
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& pq = paths[k];
      const auto& Bi = ir1.b[size_t(pq[0])];
      const auto& Bo = iro.b[size_t(pq[2])];
      const int d = 2 * Bi.l + 1, C = Bi.mul;
      mix(g, x2, pq, k);
      zs[k].swap(z);  // kept for backward
      const std::vector<double>& z = zs[k];
      const real* a = x1 + N * Bi.off;
      double* y = o + N * Bo.off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n)
        for (int m = 0; m < d; ++m)
          for (int u = 0; u < C; ++u) {
            const int64_t i = (n * d + m) * C + u;
            if (dot)
              y[n * C + u] += a[i] * z[size_t(i)];
            else
              y[i] += a[i] * z[size_t(n * C + u)];
          }
    }
#ifdef TM_CPU_F32
    std::copy(output.begin(), output.end(), eng.val(out).data.begin());
#endif
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    Value& X1 = eng.val(in[0]);
    Value& X2 = eng.val(in[1]);
    const real* x1 = X1.data.data();
    const real* x2 = X2.data.data();
    const real* go = eng.val(out).grad.data();
#ifdef TM_CPU_F32
    if (X1.needs_grad) dx1.assign(X1.grad.begin(), X1.grad.end());
    if (X2.needs_grad && in[0] != in[1]) dx2.assign(X2.grad.begin(), X2.grad.end());
    double* gx1 = dx1.data();
    double* gx2 = in[0] == in[1] ? gx1 : dx2.data();
#else
    double* gx1 = X1.grad.data();
    double* gx2 = X2.grad.data();
#endif
    for (size_t k = 0; k < paths.size(); ++k) {
      const auto& pq = paths[k];
      const auto& Bi = ir1.b[size_t(pq[0])];
      const auto& Bj = ir2.b[size_t(pq[1])];
      const auto& Bo = iro.b[size_t(pq[2])];
      const int d = 2 * Bi.l + 1, C = Bi.mul;
      if (k >= zs.size() || zs[k].empty()) {  // (a forward pass of this call always fills it)
        mix(g, x2, pq, k);
        if (zs.size() <= k) zs.resize(k + 1);
        zs[k].swap(z);
      }
      const std::vector<double>& z = zs[k];
      const real* a = x1 + N * Bi.off;
      const real* gy = go + N * Bo.off;
      double* ga = X1.needs_grad ? gx1 + N * Bi.off : nullptr;
      const int64_t zr = dot ? N * d : N;
      gz.assign(size_t(zr * C), 0.0);
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n)
        for (int m = 0; m < d; ++m)
          for (int u = 0; u < C; ++u) {
            const int64_t i = (n * d + m) * C + u;
            if (dot) {
              const double gg = gy[n * C + u];
              if (ga) ga[i] += gg * z[size_t(i)];
              gz[size_t(i)] = gg * a[i];
            } else {
              if (ga) ga[i] += gy[i] * z[size_t(n * C + u)];
              gz[size_t(n * C + u)] += double(gy[i]) * double(a[i]);
            }
          }
      if (X2.needs_grad) {
#ifdef TM_CPU_F32
        mixes[k].run(true, zr, Bj.mul, C, gz.data(), C, W[k].data(), C, 1.0, gx2 + N * Bj.off, Bj.mul);
#else
        blas::gemm_rows(true, zr, Bj.mul, C, 1.0, gz.data(), C, W[k].data(), C, 1.0, gx2 + N * Bj.off, Bj.mul);
#endif
      }
    }
#ifdef TM_CPU_F32
    if (X1.needs_grad) std::copy(dx1.begin(), dx1.end(), X1.grad.begin());
    if (X2.needs_grad && in[0] != in[1]) std::copy(dx2.begin(), dx2.end(), X2.grad.begin());
#endif
  }
};

// --------------------------------------------------------------------------------------------- field_tp
// A MACEField field block's coupling of the node features h to the system's uniform field E (#641 part 2b), for
// any hidden irreps: for each path p = (input block i, output block o),
//   y_o[n, m_o, w] += sum_u K_p[u, w] sum_{m_i, mu} C_p[m_i, mu, m_o] h_i[n, m_i, u] E[n, mu]
// with K_p [mul_i, mul_o] (the path's channel mixing) and C_p [2 l_i + 1, 3, 2 l_o + 1] (its fixed coupling to the
// 1o field), both read off the model at export time. Per path the forward pass forms M_n = C_p . E_n [d_i, d_o],
// t = h_i M_n [n, d_o, mul_i], then y_o += t K_p. In double in both builds, as the uvu products.
struct FieldTpOp : Op {
  static constexpr int kMaxPair = 121;  // (2 l_i + 1)(2 l_o + 1) for l <= 5
  struct Path {
    int i = 0, o = 0, di = 0, dd = 0, mi = 0, mo = 0;
    std::vector<double> K, C;  // [mi, mo], [di, 3, dd]
    blas::PolarGemm fwd, bwd;
  };
  Irreps iri, iro;
  std::vector<Path> P;
  std::vector<double> t, gt, gyd, output, dx1, dx2;
  explicit FieldTpOp(const Params& p) : iri(Irreps::from(p.ints("irreps_in"))), iro(Irreps::from(p.ints("irreps_out"))) {
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      Path q;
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
      q.K = p.reals("w" + std::to_string(k));
      q.C = p.reals("c" + std::to_string(k));
      if (q.di * q.dd > kMaxPair) throw std::runtime_error("field_tp: l > 5 is not supported");
      if (int64_t(q.K.size()) != int64_t(q.mi) * q.mo || int64_t(q.C.size()) != int64_t(q.di) * 3 * q.dd)
        throw std::runtime_error("field_tp: weight sizes do not match the path's blocks");
      P.push_back(std::move(q));
    }
  }
  std::string name() const override { return "field_tp"; }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  size_t workspace_bytes() const override {
    size_t b = (t.capacity() + gt.capacity() + gyd.capacity() + output.capacity() + dx1.capacity() + dx2.capacity()) *
               sizeof(double);
    for (const auto& q : P) b += q.fwd.workspace_bytes() + q.bwd.workspace_bytes();
    return b;
  }
  void release_workspace() override {
    for (auto* v : {&t, &gt, &gyd, &output, &dx1, &dx2}) std::vector<double>().swap(*v);
    for (auto& q : P) {
      q.fwd.release_workspace();
      q.bwd.release_workspace();
    }
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = iro;
  }
  static void coupling(const Path& q, const real* e, double* M) {  // M[a, b] = sum_mu C[a, mu, b] e[mu]
    for (int a = 0; a < q.di; ++a)
      for (int b = 0; b < q.dd; ++b) {
        const double* c = q.C.data() + size_t(a) * 3 * q.dd + b;
        M[a * q.dd + b] = c[0] * double(e[0]) + c[q.dd] * double(e[1]) + c[2 * q.dd] * double(e[2]);
      }
  }
  // t[n, b, u] = sum_a M_n[a, b] h_i[n, a, u]
  void contract(const Graph& g, const Path& q, const real* x, const real* f) {
    const int64_t N = g.N;
    const auto& Bi = iri.b[size_t(q.i)];
    t.assign(size_t(N * q.dd * q.mi), 0.0);
    const real* h = x + N * Bi.off;
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < N; ++n) {
      double Mp[kMaxPair];
      coupling(q, f + 3 * n, Mp);
      double* tn = t.data() + size_t(n * q.dd * q.mi);
      for (int a = 0; a < q.di; ++a) {
        const real* ha = h + (n * q.di + a) * q.mi;
        for (int b = 0; b < q.dd; ++b) {
          const double m = Mp[a * q.dd + b];
          if (m == 0.0) continue;
          double* tb = tn + b * q.mi;
          for (int u = 0; u < q.mi; ++u) tb[u] += m * double(ha[u]);
        }
      }
    }
  }
  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    const real* x = eng.val(in[0]).data.data();
    const real* f = eng.val(in[1]).data.data();  // [N, 3]
#ifdef TM_CPU_F32
    output.assign(size_t(N * iro.dim), 0.0);
    double* o = output.data();
#else
    double* o = eng.val(out).data.data();
    std::fill(o, o + N * iro.dim, 0.0);
#endif
    for (auto& q : P) {
      contract(g, q, x, f);
      double* y = o + N * iro.b[size_t(q.o)].off;
#ifdef TM_CPU_F32
      q.fwd.run(false, N * q.dd, q.mo, q.mi, t.data(), q.mi, q.K.data(), q.mo, 1.0, y, q.mo);
#else
      blas::gemm_rows(false, N * q.dd, q.mo, q.mi, 1.0, t.data(), q.mi, q.K.data(), q.mo, 1.0, y, q.mo);
#endif
    }
#ifdef TM_CPU_F32
    std::copy(output.begin(), output.end(), eng.val(out).data.begin());
#endif
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N;
    Value& X = eng.val(in[0]);
    Value& F = eng.val(in[1]);
    const real* x = X.data.data();
    const real* f = F.data.data();
    const real* go = eng.val(out).grad.data();
#ifdef TM_CPU_F32
    if (X.needs_grad) dx1.assign(X.grad.begin(), X.grad.end());
    if (F.needs_grad) dx2.assign(F.grad.begin(), F.grad.end());
    double* gx = dx1.data();
    double* gf = dx2.data();
#else
    double* gx = X.grad.data();
    double* gf = F.grad.data();
#endif
    for (auto& q : P) {
      const auto& Bi = iri.b[size_t(q.i)];
      const real* gy = go + N * iro.b[size_t(q.o)].off;
      gt.resize(size_t(N * q.dd * q.mi));  // gt[n, b, u] = sum_w gy[n, b, w] K[u, w]
#ifdef TM_CPU_F32
      gyd.assign(gy, gy + N * q.dd * q.mo);
      q.bwd.run(true, N * q.dd, q.mi, q.mo, gyd.data(), q.mo, q.K.data(), q.mo, 0.0, gt.data(), q.mi);
#else
      blas::gemm_rows(true, N * q.dd, q.mi, q.mo, 1.0, gy, q.mo, q.K.data(), q.mo, 0.0, gt.data(), q.mi);
#endif
      const real* h = x + N * Bi.off;
      double* gh = X.needs_grad ? gx + N * Bi.off : nullptr;
      const bool want_f = F.needs_grad;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n) {
        double Mv[kMaxPair], G[kMaxPair];
        coupling(q, f + 3 * n, Mv);
        const double* tn = gt.data() + size_t(n * q.dd * q.mi);
        for (int a = 0; a < q.di; ++a) {
          const real* ha = h + (n * q.di + a) * q.mi;
          double* ga = gh ? gh + (n * q.di + a) * q.mi : nullptr;
          for (int b = 0; b < q.dd; ++b) {
            const double* tb = tn + b * q.mi;
            const double m = Mv[a * q.dd + b];
            double s = 0.0;
            for (int u = 0; u < q.mi; ++u) {
              if (ga) ga[u] += m * tb[u];
              s += double(ha[u]) * tb[u];
            }
            G[a * q.dd + b] = s;  // dL/dM[a, b]
          }
        }
        if (want_f)
          for (int mu = 0; mu < 3; ++mu) {
            double s = 0.0;
            for (int a = 0; a < q.di; ++a)
              for (int b = 0; b < q.dd; ++b) s += q.C[size_t((a * 3 + mu) * q.dd + b)] * G[a * q.dd + b];
            gf[3 * n + mu] += s;
          }
      }
    }
#ifdef TM_CPU_F32
    if (X.needs_grad) std::copy(dx1.begin(), dx1.end(), X.grad.begin());
    if (F.needs_grad) std::copy(dx2.begin(), dx2.end(), F.grad.begin());
#endif
  }
};

// --------------------------------------------------------------------------------------------- node MLP
// Charge equilibration amplifies field-update rounding. Keep the weights, hidden layers and
// adjoints in double; the surrounding feature and gradient buffers retain the engine precision.
struct NodeMlpOp : Op {
  std::vector<int64_t> widths;
  struct Layer {
    std::vector<double> w, b, lng, lnb;
    blas::PolarGemm mix;
    int64_t in = 0, out = 0;
    int act = -1;
    double cst = 1;
    double eps = -1;  // < 0: no LayerNorm
  };
  std::vector<Layer> L;
  std::vector<std::vector<double>> H, Z, Yv, rstd;  // per layer: input, pre-LN, pre-activation, 1/std
  std::vector<double> dh, dz, dprev;
  explicit NodeMlpOp(const Params& p) : widths(p.ints("widths")) {
    const auto& acts = p.ints("acts");
    const auto& csts = p.reals("csts");
    const auto& flags = p.ints("lflags");
    const auto& eps = p.reals("ln_eps");
    for (size_t j = 0; j < acts.size(); ++j) {
      Layer y;
      const std::string js = std::to_string(j);
      y.w = p.reals("w" + js);
      const auto& sh = p.shape.at("w" + js);
      y.in = sh.at(0);
      y.out = sh.at(1);
      if (flags[2 * j]) y.b = p.reals("b" + js);
      if (flags[2 * j + 1]) {
        y.lng = p.reals("lng" + js);
        y.lnb = p.reals("lnb" + js);
        y.eps = eps[j];
      }
      y.act = int(acts[j]);
      y.cst = csts[j];
      L.push_back(std::move(y));
    }
  }
  std::string name() const override { return "node_mlp"; }
  void bwd_reads(std::vector<int>&) const override {}  // activations kept in the workspace
  size_t workspace_bytes() const override {
    size_t b = (dh.capacity() + dz.capacity() + dprev.capacity()) * sizeof(double);
    for (const auto& layer : L) b += layer.mix.workspace_bytes();
    for (auto* v : {&H, &Z, &Yv, &rstd})
      for (auto& x : *v) b += x.capacity() * sizeof(double);
    return b;
  }
  void release_workspace() override {
    for (auto* v : {&H, &Z, &Yv, &rstd}) std::vector<std::vector<double>>().swap(*v);
    for (auto* v : {&dh, &dz, &dprev}) std::vector<double>().swap(*v);
    for (auto& layer : L) layer.mix.release_workspace();
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = Irreps::from({L.back().out, 0, 1});
  }
  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, nl = int64_t(L.size());
    H.resize(size_t(nl + 1));
    Z.resize(size_t(nl));
    Yv.resize(size_t(nl));
    rstd.resize(size_t(nl));
    int64_t din = 0;
    for (auto w : widths) din += w;
    H[0].resize(size_t(N * din));
    int64_t c0 = 0;
    for (size_t q = 0; q < in.size(); ++q) {  // concatenate the scalar inputs
      const real* x = eng.val(in[q]).data.data();
      const int64_t w = widths[q];
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n)
        for (int64_t c = 0; c < w; ++c) H[0][size_t(n * din + c0 + c)] = x[n * w + c];
      c0 += w;
    }
    for (int64_t j = 0; j < nl; ++j) {
      Layer& y = L[size_t(j)];
      Z[size_t(j)].resize(size_t(N * y.out));
      double* z = Z[size_t(j)].data();
#ifdef TM_CPU_F32
      y.mix.run(false, N, y.out, y.in, H[size_t(j)].data(), y.in, y.w.data(), y.out, 0.0, z, y.out);
#else
      blas::gemm_rows(false, N, y.out, y.in, 1.0, H[size_t(j)].data(), y.in, y.w.data(), y.out, 0.0, z, y.out);
#endif
      if (!y.b.empty()) {
        TM_PARALLEL_FOR
        for (int64_t n = 0; n < N; ++n)
          for (int64_t c = 0; c < y.out; ++c) z[n * y.out + c] += y.b[size_t(c)];
      }
      std::vector<double>& Y = Yv[size_t(j)];
      Y.resize(size_t(N * y.out));
      if (y.eps >= 0) {
        rstd[size_t(j)].resize(size_t(N));
        TM_PARALLEL_FOR
        for (int64_t n = 0; n < N; ++n) {
          const double* zr = z + n * y.out;
          double mu = 0, var = 0;
          for (int64_t c = 0; c < y.out; ++c) mu += zr[c];
          mu /= double(y.out);
          for (int64_t c = 0; c < y.out; ++c) var += (zr[c] - mu) * (zr[c] - mu);
          const double rs = 1.0 / std::sqrt(var / double(y.out) + y.eps);
          rstd[size_t(j)][size_t(n)] = rs;
          for (int64_t c = 0; c < y.out; ++c)
            Y[size_t(n * y.out + c)] = (zr[c] - mu) * rs * y.lng[size_t(c)] + y.lnb[size_t(c)];
        }
      } else {
        std::copy(z, z + N * y.out, Y.begin());
      }
      H[size_t(j + 1)].resize(size_t(N * y.out));
      double* h = H[size_t(j + 1)].data();
      TM_PARALLEL_FOR
      for (int64_t i = 0; i < N * y.out; ++i) h[i] = y.act >= 0 ? y.cst * act_f(y.act, Y[size_t(i)]) : Y[size_t(i)];
    }
    std::copy(H[size_t(nl)].begin(), H[size_t(nl)].end(), eng.val(out).data.data());
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, nl = int64_t(L.size());
    const real* go = eng.val(out).grad.data();
    dh.assign(go, go + N * L.back().out);
    for (int64_t j = nl - 1; j >= 0; --j) {
      Layer& y = L[size_t(j)];
      const std::vector<double>& Y = Yv[size_t(j)];
      dz.resize(size_t(N * y.out));
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n) {
        double* d = dz.data() + n * y.out;
        for (int64_t c = 0; c < y.out; ++c) {
          const double v = Y[size_t(n * y.out + c)];
          d[c] = y.act >= 0 ? dh[size_t(n * y.out + c)] * y.cst * act_df(y.act, v) : dh[size_t(n * y.out + c)];
        }
        if (y.eps >= 0) {  // LayerNorm: dz = rstd (dxh - mean(dxh) - xh mean(dxh xh)), dxh = dy g
          const double* zr = Z[size_t(j)].data() + n * y.out;
          const double rs = rstd[size_t(j)][size_t(n)];
          double mu = 0;
          for (int64_t c = 0; c < y.out; ++c) mu += zr[c];
          mu /= double(y.out);
          double m1 = 0, m2 = 0;
          for (int64_t c = 0; c < y.out; ++c) {
            const double xh = (zr[c] - mu) * rs, dx = d[c] * y.lng[size_t(c)];
            m1 += dx;
            m2 += dx * xh;
          }
          m1 /= double(y.out);
          m2 /= double(y.out);
          for (int64_t c = 0; c < y.out; ++c) {
            const double xh = (zr[c] - mu) * rs, dx = d[c] * y.lng[size_t(c)];
            d[c] = rs * (dx - m1 - xh * m2);
          }
        }
      }
      dprev.resize(size_t(N * y.in));
#ifdef TM_CPU_F32
      y.mix.run(true, N, y.in, y.out, dz.data(), y.out, y.w.data(), y.out, 0.0, dprev.data(), y.in);
#else
      blas::gemm_rows(true, N, y.in, y.out, 1.0, dz.data(), y.out, y.w.data(), y.out, 0.0, dprev.data(), y.in);
#endif
      dh.swap(dprev);
    }
    int64_t din = 0;
    for (auto w : widths) din += w;
    int64_t c0 = 0;
    for (size_t q = 0; q < in.size(); ++q) {
      Value& X = eng.val(in[q]);
      const int64_t w = widths[q];
      if (X.needs_grad) {
        real* gx = X.grad.data();
        TM_PARALLEL_FOR
        for (int64_t n = 0; n < N; ++n)
          for (int64_t c = 0; c < w; ++c) gx[n * w + c] += dh[size_t(n * din + c0 + c)];
      }
      c0 += w;
    }
  }
};

// --------------------------------------------------------------------------------------------- long range
struct LrConsts : polar::LrParams {  // the parameters (polar_common.hpp) and the widths of the field features
  int nw = 0;
  int nd() const { return (ld + 1) * (ld + 1); }
  int nf() const { return (lf + 1) * (lf + 1); }
  int F() const { return nw * nf(); }
  explicit LrConsts(const Params& p)
      : polar::LrParams(polar::read_lr_params(p, polar::kMaxW, "polar: more than 8 GTO widths")), nw(feat.nw) {}
  // column of feature (l, w, m)
  int fcol(int l, int w, int m) const { return nw * l * l + w * (2 * l + 1) + m; }
  double si_f(int l, int w) const { return si_feat[size_t(l * nw + w)]; }
};

// strain derivative -sum_k k (x) D_k - delta E_V of system s into W[9]
inline void add_strain(double* W, const double* kv, const double* D, double EV) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) W[3 * a + b] -= kv[a] * D[b];
  for (int a = 0; a < 3; ++a) W[4 * a] -= EV;
}

// gph_i -= sum_k k [sin_ik (A_k . X_i) + cos_ik (B_k . X_i)] for the rows i0..i1 of a system, X_i = [X1_i, X2_i]
// (w1 + w2 columns; A, B [nk, w1 + w2])
void phase_forces(const LrGeom& G, const LrSys& Y, int64_t i0, int64_t i1, const Phases& P, const double* X1,
                  int64_t w1, const double* X2, int64_t wx2, const std::vector<double>& Aext,
                  const std::vector<double>& Bext, std::vector<double>& gph) {
  {
    const int64_t nk = Y.nk, w2 = w1 + wx2;
    const int64_t blk = 128;
    std::vector<double> Xb, PA, PB;
    for (int64_t b0 = i0; b0 < i1; b0 += blk) {
      const int64_t b1 = std::min(i1, b0 + blk), nb = b1 - b0;
      Xb.resize(size_t(nb * w2));
      for (int64_t i = b0; i < b1; ++i) {
        std::copy(X1 + i * w1, X1 + (i + 1) * w1, Xb.begin() + (i - b0) * w2);
        if (wx2) std::copy(X2 + i * wx2, X2 + (i + 1) * wx2, Xb.begin() + (i - b0) * w2 + w1);
      }
      PA.resize(size_t(nb * nk));
      PB.resize(size_t(nb * nk));
      blas::gemm_rows(true, nb, nk, w2, 1.0, Xb.data(), w2, Aext.data(), w2, 0.0, PA.data(), nk);
      blas::gemm_rows(true, nb, nk, w2, 1.0, Xb.data(), w2, Bext.data(), w2, 0.0, PB.data(), nk);
      TM_PARALLEL_FOR
      for (int64_t i = b0; i < b1; ++i) {
        const double* cs = P.c + (i - i0) * nk;
        const double* sn = P.s + (i - i0) * nk;
        const double* pa = PA.data() + (i - b0) * nk;
        const double* pb = PB.data() + (i - b0) * nk;
        double gx = 0, gy = 0, gz = 0;
        for (int64_t q = 0; q < nk; ++q) {
          const double t = sn[q] * pa[q] + cs[q] * pb[q];
          const double* kv = G.k.data() + 3 * (Y.k0 + q);
          gx += kv[0] * t;
          gy += kv[1] * t;
          gz += kv[2] * t;
        }
        gph[size_t(3 * i)] -= gx;
        gph[size_t(3 * i + 1)] -= gy;
        gph[size_t(3 * i + 2)] -= gz;
      }
    }
  }
}

struct LrFeatOp : Op {
  LrConsts K;
  Irreps ir_in, ir_out;
  // saved per call for backward (k-space systems): S [nk, 2 nd] complex (re, im) per system at LrSys::k0
  std::vector<double> Sre, Sim;
  explicit LrFeatOp(const Params& p)
      : K(p), ir_in(Irreps::from(p.ints("irreps_in"))), ir_out(Irreps::from(p.ints("irreps_out"))) {
    polar::check_lr_irreps("lr_feat", "irreps_in", ir_in, 2, K.ld, 1);
    polar::check_lr_irreps("lr_feat", "irreps_out", ir_out, 2, K.lf, K.nw);
  }
  std::string name() const override { return "lr_feat"; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override { return (Sre.capacity() + Sim.capacity()) * sizeof(double); }
  void release_workspace() override {
    std::vector<double>().swap(Sre);
    std::vector<double>().swap(Sim);
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir_out;
    v.needs_grad = true;
    eng.need_positions = true;
  }
  // per-k coefficients of the projection for both channels: A + iB = w conj(F), w = rho (2C/V) / k^2
  void coeffs(const LrGeom& G, const LrSys& Y, int64_t q, const double* sre, const double* sim, double* A,
              double* B, double* wr, double* wi) const {
    const int nd = K.nd(), F = K.F();
    const double* kv = G.k.data() + 3 * (Y.k0 + q);
    const double k2 = G.k2[size_t(Y.k0 + q)];
    double br[4], bi[4], fr[32], fi[32];
    basis_eval(K.dens, kv, k2, br, bi);
    basis_eval(K.feat, kv, k2, fr, fi);
    const double pre = 2 * K.C / (Y.vol * k2);
    for (int c = 0; c < 2; ++c) {
      double rr = 0, ri = 0;
      for (int d = 0; d < nd; ++d) {
        const double sr = sre[c * nd + d], si = sim[c * nd + d];
        rr += br[d] * sr - bi[d] * si;
        ri += br[d] * si + bi[d] * sr;
      }
      wr[c] = rr * pre;
      wi[c] = ri * pre;
      for (int o = 0; o < F; ++o) {
        A[c * F + o] = wr[c] * fr[o] + wi[c] * fi[o];
        B[c * F + o] = wi[c] * fr[o] - wr[c] * fi[o];
      }
    }
  }
  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, S = g.S;
    LrGeom& G = geometry(eng, g, K.kc, K.mode);
    const int nd = K.nd(), F = K.F(), nw = K.nw, lf = K.lf;
    const real* x = eng.val(in[0]).data.data();
    real* o = eng.val(out).data.data();
    Sre.assign(size_t(2 * nd * G.k2.size()), 0.0);
    Sim.assign(size_t(2 * nd * G.k2.size()), 0.0);
    std::vector<double> Q, f, Ab, Bb, Qm;
    Phases P;
    const bool split = eng.lr_split(N);  // a domain decomposition (#641): every rank sums every system
    for (int64_t s = 0; s < S; ++s) {
      const LrSys& Y = G.sys[size_t(s)];
      const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
      if (n == 0 && !split) continue;
      gather_multipoles(ir_in, K.ld, x, N, G, s, 2, Q);
      f.assign(size_t(n * 2 * F), 0.0);
      if (Y.mode == 0) {
        rs_features(eng, G, s, Q, f);
      } else if (Y.nk > 0) {
        double* sre = Sre.data() + 2 * nd * Y.k0;
        double* sim = Sim.data() + 2 * nd * Y.k0;
        const int64_t nbk = node_block(G, s, n);
        const double* Qo = owned_rows(eng, G, s, Q, 2 * nd, Qm);
        for (int64_t i0 = 0; i0 < n; i0 += nbk) {  // S_k = sum_j q_j e^{-i k r_j}
          const int64_t i1 = std::min(n, i0 + nbk);
          phases(eng, G, s, i0, i1, P);
          tgemm(i1 - i0, Y.nk, 2 * nd, 1.0, P.c, Qo + i0 * 2 * nd, 1.0, sre);
          tgemm(i1 - i0, Y.nk, 2 * nd, -1.0, P.s, Qo + i0 * 2 * nd, 1.0, sim);
        }
        eng.lr_allreduce(sre, 2 * nd * Y.nk);  // over a domain decomposition's ranks (#641)
        eng.lr_allreduce(sim, 2 * nd * Y.nk);
        Ab.resize(size_t(Y.nk * 2 * F));
        Bb.resize(size_t(Y.nk * 2 * F));
        TM_PARALLEL_FOR
        for (int64_t q = 0; q < Y.nk; ++q) {
          double wr[2], wi[2];
          coeffs(G, Y, q, sre + q * 2 * nd, sim + q * 2 * nd, Ab.data() + q * 2 * F, Bb.data() + q * 2 * F, wr, wi);
        }
        for (int64_t i0 = 0; i0 < n; i0 += nbk) {  // f_n = sum_k A cos(k r_n) - B sin(k r_n)
          const int64_t i1 = std::min(n, i0 + nbk);
          phases(eng, G, s, i0, i1, P);
          blas::gemm_rows(false, i1 - i0, 2 * F, Y.nk, 1.0, P.c, Y.nk, Ab.data(), 2 * F, 0.0, f.data() + i0 * 2 * F, 2 * F);
          blas::gemm_rows(false, i1 - i0, 2 * F, Y.nk, -1.0, P.s, Y.nk, Bb.data(), 2 * F, 1.0, f.data() + i0 * 2 * F, 2 * F);
        }
      }
      // self-interaction: subtracted from k-space features unless included (field_si), added to real-space ones
      const double si_sign = Y.mode == 0 ? (K.field_si ? 1.0 : 0.0) : (K.field_si ? 0.0 : -1.0);
      const double* E = sys_field(eng, s);
      const double nfE[4] = {0, E[2], E[0], E[1]};  // [V, E_z, E_x, E_y]
      double Ez[2] = {0, 0};
      if (Y.mode == 2)
        for (int c = 0; c < 2; ++c) {
          double mz = 0;
          for (int64_t i = 0; i < n; ++i)
            mz += eng.pos[size_t(3 * G.nodes[size_t(a + i)] + 2)] * Q[size_t((i * 2 + c) * nd)] +
                  (K.ld ? Q[size_t((i * 2 + c) * nd + 2)] : 0.0);
          Ez[c] = K.C * mz / Y.vol;
        }
      polar::MolMoments mm[2];  // molecule in box: each channel's moments (graph_longrange's feature correction)
      double ma = 0, mb = 0;
      if (Y.mode == polar::S_KMOL) {
        for (int c = 0; c < 2; ++c)
          mm[c] = polar::mol_moments(n, K.ld, Q.data() + c * nd, 2 * nd,
                                     [&](int64_t i) { return eng.pos.data() + 3 * G.nodes[size_t(a + i)]; });
        polar::mol_coeffs(K.C, Y.vol, 0.333333, ma, mb);
      }
      TM_PARALLEL_FOR
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        const double* r = eng.pos.data() + 3 * node;
        const double V = (r[0] - Y.bary[0]) * E[0] + (r[1] - Y.bary[1]) * E[1] + (r[2] - Y.bary[2]) * E[2];
        for (int c = 0; c < 2; ++c) {
          double* fi = f.data() + (i * 2 + c) * F;
          const double* q = Q.data() + (i * 2 + c) * nd;
          if (si_sign != 0)
            for (int l = 0; l <= std::min(K.ld, lf); ++l)
              for (int w = 0; w < nw; ++w)
                for (int m = 0; m < 2 * l + 1; ++m) fi[K.fcol(l, w, m)] += si_sign * K.si_f(l, w) * q[l * l + m];
          double mf[4] = {0, 0, 0, 0};  // [V, x, y, z]
          if (Y.mode == polar::S_KMOL) polar::mol_field(mm[c], ma, mb, r, mf);
          for (int col = 0; col < F; ++col) {
            const double* M = K.ext.data() + 4 * col;
            double v = 0.5 * (M[0] * V + M[1] * nfE[1] + M[2] * nfE[2] + M[3] * nfE[3]);
            if (Y.mode == 2) v += M[0] * Ez[c] * r[2] + M[1] * Ez[c];
            if (Y.mode == polar::S_KMOL) v += M[0] * mf[0] + M[1] * mf[3] + M[2] * mf[1] + M[3] * mf[2];
            fi[col] = (fi[col] + v) / K.norms[size_t(col)];
          }
        }
        for (int c = 0; c < 2; ++c)  // scatter into the blocks (l, width, m) of channel c
          for (int l = 0; l <= lf; ++l) {
            const auto& Bo = ir_out.b[size_t(c * (lf + 1) + l)];
            real* y = o + N * Bo.off + node * (2 * l + 1) * nw;
            for (int m = 0; m < 2 * l + 1; ++m)
              for (int w = 0; w < nw; ++w) y[m * nw + w] = real(f[size_t((i * 2 + c) * F + K.fcol(l, w, m))]);
          }
      }
    }
  }
  // real-space features of system s (both channels): f[n, 2F]
  void rs_features(Engine& eng, const LrGeom& G, int64_t s, const std::vector<double>& Q, std::vector<double>& f) {
    const int nd = K.nd(), F = K.F(), nw = K.nw;
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    const double c4 = K.C / (4 * kPi), dl = K.rs_off_f;
    const int nrs = K.lf ? 4 : 1;  // receiver points per atom
    TM_PARALLEL_FOR_DYN
    for (int64_t i = 0; i < n; ++i) {
      const double* ri = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
      double sc[2][4][16] = {};  // [channel][receiver point][width]
      for (int64_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double* rj = eng.pos.data() + 3 * G.nodes[size_t(a + j)];
        double Qs[2][4];
        int ns = 0;
        for (int c = 0; c < 2; ++c) ns = rs_charges(K.ld, Q.data() + (j * 2 + c) * nd, dl, Qs[c]);
        for (int bq = 0; bq < nrs; ++bq) {
          double pb[3];
          sub_pos(ri, bq, dl, pb);
          for (int aq = 0; aq < ns; ++aq) {
            double pa[3];
            sub_pos(rj, aq, dl, pa);
            const double d = std::sqrt((pa[0] - pb[0]) * (pa[0] - pb[0]) + (pa[1] - pb[1]) * (pa[1] - pb[1]) +
                                       (pa[2] - pb[2]) * (pa[2] - pb[2]));
            for (int w = 0; w < nw; ++w) {
              double kf, kd;
              rs_kernel(d, K.rs_tau[size_t(w)], c4, kf, kd);
              for (int c = 0; c < 2; ++c) sc[c][bq][w] += Qs[c][aq] * kf;
            }
          }
        }
      }
      for (int c = 0; c < 2; ++c) {
        double* fi = f.data() + (i * 2 + c) * F;
        for (int w = 0; w < nw; ++w) {
          fi[K.fcol(0, w, 0)] = K.rs_l0[size_t(w)] * sc[c][0][w];
          if (K.lf)
            for (int m = 0; m < 3; ++m)  // m: y, z, x <- receiver points 2, 3, 1
              fi[K.fcol(1, w, m)] = K.rs_l1[size_t(w)] * (sc[c][polar::perm(m) + 1][w] - sc[c][0][w]);
        }
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, S = g.S;
    LrGeom& G = geometry(eng, g, K.kc, K.mode);
    const int nd = K.nd(), F = K.F(), nw = K.nw, lf = K.lf;
    Value& X = eng.val(in[0]);
    const real* go = eng.val(out).grad.data();
    std::vector<double> Q, Gf, dq, Ab, Bb, gA, gB, dSr, dSi;
    Phases P;
    const bool split = eng.lr_split(N);  // a domain decomposition (#641): every rank sums every system
    const double once = eng.lr_once();   // the per-k strain terms, alike on every rank, count on one
    for (int64_t s = 0; s < S; ++s) {
      const LrSys& Y = G.sys[size_t(s)];
      const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
      if (n == 0 && !split) continue;
      double* W = eng.g_strain.data() + 9 * s;
      gather_multipoles(ir_in, K.ld, X.data.data(), N, G, s, 2, Q);
      Gf.assign(size_t(n * 2 * F), 0.0);  // dE/d(feature before normalisation), columns (channel, l, w, m)
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        if (eng.lr_ghost(node)) continue;  // a domain's ghost takes no part (its owner's rank adds it)
        for (int c = 0; c < 2; ++c)
          for (int l = 0; l <= lf; ++l) {
            const auto& Bo = ir_out.b[size_t(c * (lf + 1) + l)];
            const real* y = go + N * Bo.off + node * (2 * l + 1) * nw;
            for (int m = 0; m < 2 * l + 1; ++m)
              for (int w = 0; w < nw; ++w) {
                const int col = K.fcol(l, w, m);
                Gf[size_t((i * 2 + c) * F + col)] = double(y[m * nw + w]) / K.norms[size_t(col)];
              }
          }
      }
      dq.assign(size_t(n * 2 * nd), 0.0);
      std::vector<double> gp(size_t(3 * n), 0.0);   // non-phase position gradients (r (x) g into the strain)
      std::vector<double> gph(size_t(3 * n), 0.0);  // phase gradients (k-space)
      const double si_sign = Y.mode == 0 ? (K.field_si ? 1.0 : 0.0) : (K.field_si ? 0.0 : -1.0);
      const double* E = sys_field(eng, s);
      // external field: f += 0.5 M (r - bary) . E;  self-interaction;  slab correction
      {
        double amean = 0;
        std::vector<double> av(size_t(n), 0.0);
        for (int64_t i = 0; i < n; ++i) {
          double s0 = 0;
          for (int c = 0; c < 2; ++c)
            for (int col = 0; col < F; ++col) s0 += Gf[size_t((i * 2 + c) * F + col)] * K.ext[size_t(4 * col)];
          av[size_t(i)] = 0.5 * s0;
          amean += 0.5 * s0;
        }
        amean /= double(n);
        for (int64_t i = 0; i < n; ++i)
          for (int k = 0; k < 3; ++k) gp[size_t(3 * i + k)] += (av[size_t(i)] - amean) * E[k];
      }
      if (si_sign != 0)
        for (int64_t i = 0; i < n; ++i)
          for (int c = 0; c < 2; ++c)
            for (int l = 0; l <= std::min(K.ld, lf); ++l)
              for (int w = 0; w < nw; ++w)
                for (int m = 0; m < 2 * l + 1; ++m)
                  dq[size_t((i * 2 + c) * nd + l * l + m)] +=
                      si_sign * K.si_f(l, w) * Gf[size_t((i * 2 + c) * F + K.fcol(l, w, m))];
      if (Y.mode == 2) {
        for (int c = 0; c < 2; ++c) {
          double mz = 0, gam = 0;
          std::vector<double> az(static_cast<size_t>(n));
          for (int64_t i = 0; i < n; ++i) {
            const double z = eng.pos[size_t(3 * G.nodes[size_t(a + i)] + 2)];
            mz += z * Q[size_t((i * 2 + c) * nd)] + (K.ld ? Q[size_t((i * 2 + c) * nd + 2)] : 0.0);
            double s0 = 0, s1 = 0;
            for (int col = 0; col < F; ++col) {
              s0 += Gf[size_t((i * 2 + c) * F + col)] * K.ext[size_t(4 * col)];
              s1 += Gf[size_t((i * 2 + c) * F + col)] * K.ext[size_t(4 * col + 1)];
            }
            az[size_t(i)] = s0;
            gam += s0 * z + s1;
          }
          const double Ez = K.C * mz / Y.vol, dmz = gam * K.C / Y.vol;
          for (int64_t i = 0; i < n; ++i) {
            const double z = eng.pos[size_t(3 * G.nodes[size_t(a + i)] + 2)];
            dq[size_t((i * 2 + c) * nd)] += dmz * z;
            if (K.ld) dq[size_t((i * 2 + c) * nd + 2)] += dmz;
            gp[size_t(3 * i + 2)] += dmz * Q[size_t((i * 2 + c) * nd)] + Ez * az[size_t(i)];
          }
          for (int k = 0; k < 3; ++k) W[4 * k] -= gam * Ez;  // 1/V
        }
      }
      if (Y.mode == polar::S_KMOL) mol_backward(eng, G, s, Y, Q, Gf, dq, gp, W);
      if (Y.mode == 0) {
        rs_backward(eng, G, s, Q, Gf, dq, gp);
      } else if (Y.nk > 0) {
        const double* sre = Sre.data() + 2 * nd * Y.k0;
        const double* sim = Sim.data() + 2 * nd * Y.k0;
        const int64_t nk = Y.nk, nbk = node_block(G, s, n);
        Ab.resize(size_t(nk * 2 * F));
        Bb.resize(size_t(nk * 2 * F));
        std::vector<double> wr(size_t(2 * nk)), wi(size_t(2 * nk));
        TM_PARALLEL_FOR
        for (int64_t q = 0; q < nk; ++q)
          coeffs(G, Y, q, sre + q * 2 * nd, sim + q * 2 * nd, Ab.data() + q * 2 * F, Bb.data() + q * 2 * F,
                 wr.data() + 2 * q, wi.data() + 2 * q);
        gA.assign(size_t(nk * 2 * F), 0.0);
        gB.assign(size_t(nk * 2 * F), 0.0);
        for (int64_t i0 = 0; i0 < n; i0 += nbk) {  // gA = cos^T G, gB = -sin^T G
          const int64_t i1 = std::min(n, i0 + nbk);
          phases(eng, G, s, i0, i1, P);
          tgemm(i1 - i0, nk, 2 * F, 1.0, P.c, Gf.data() + i0 * 2 * F, 1.0, gA.data());
          tgemm(i1 - i0, nk, 2 * F, -1.0, P.s, Gf.data() + i0 * 2 * F, 1.0, gB.data());
        }
        eng.lr_allreduce(gA.data(), nk * 2 * F);  // over a domain decomposition's ranks (#641)
        eng.lr_allreduce(gB.data(), nk * 2 * F);
        dSr.assign(size_t(nk * 2 * nd), 0.0);
        dSi.assign(size_t(nk * 2 * nd), 0.0);
        std::vector<double> Wk(size_t(9 * nk), 0.0);
        TM_PARALLEL_FOR
        for (int64_t q = 0; q < nk; ++q) {
          const double* kv = G.k.data() + 3 * (Y.k0 + q);
          const double k2 = G.k2[size_t(Y.k0 + q)];
          const double pre = 2 * K.C / (Y.vol * k2);
          double br[4], bi[4], fr[32], fi[32];
          basis_eval(K.dens, kv, k2, br, bi);
          basis_eval(K.feat, kv, k2, fr, fi);
          double D[3] = {0, 0, 0}, Ek = 0;
          for (int c = 0; c < 2; ++c) {
            const double* ga = gA.data() + q * 2 * F + c * F;
            const double* gb = gB.data() + q * 2 * F + c * F;
            const double* sr = sre + q * 2 * nd + c * nd;
            const double* si = sim + q * 2 * nd + c * nd;
            // dw = sum_o (gA Fr - gB Fi) + i (gA Fi + gB Fr); X = pre sum_o conj(F) Z, Z = gA - i gB
            double dwr = 0, dwi = 0;
            for (int o = 0; o < F; ++o) {
              dwr += ga[o] * fr[o] - gb[o] * fi[o];
              dwi += ga[o] * fi[o] + gb[o] * fr[o];
              Ek += Ab[size_t(q * 2 * F + c * F + o)] * ga[o] + Bb[size_t(q * 2 * F + c * F + o)] * gb[o];
            }
            const double xr = pre * dwr, xi = -pre * dwi;  // X = pre (dwr - i dwi)
            for (int d = 0; d < nd; ++d) {                  // drho = dw pre;  dS = conj-mix with B
              dSr[size_t(q * 2 * nd + c * nd + d)] = pre * (dwr * br[d] + dwi * bi[d]);
              dSi[size_t(q * 2 * nd + c * nd + d)] = pre * (-dwr * bi[d] + dwi * br[d]);
            }
            // D_b = Re[(sum_d dB_d S_d) X] + Re[w sum_o conj(dF_o) Z] - 2 k_b E_k / k^2 (the last term below)
            for (int b = 0; b < 3; ++b) {
              double dbr[4], dbi[4], dfr[32], dfi[32];
              basis_grad(K.dens, kv, k2, b, dbr, dbi);
              basis_grad(K.feat, kv, k2, b, dfr, dfi);
              double tr = 0, ti = 0;
              for (int d = 0; d < nd; ++d) {
                tr += dbr[d] * sr[d] - dbi[d] * si[d];
                ti += dbr[d] * si[d] + dbi[d] * sr[d];
              }
              double ur = 0, ui = 0;  // sum_o conj(dF) Z
              for (int o = 0; o < F; ++o) {
                ur += dfr[o] * ga[o] - dfi[o] * gb[o];
                ui += -dfr[o] * gb[o] - dfi[o] * ga[o];
              }
              D[b] += tr * xr - ti * xi + wr[size_t(2 * q + c)] * ur - wi[size_t(2 * q + c)] * ui;
            }
          }
          for (int b = 0; b < 3; ++b) D[b] -= 2 * kv[b] * Ek / k2;
          add_strain(Wk.data() + 9 * q, kv, D, Ek);
        }
        for (int64_t q = 0; q < nk; ++q)
          for (int i = 0; i < 9; ++i) W[i] += once * Wk[size_t(9 * q + i)];
        // dq += cos dSr - sin dSi;  phase forces -sum_k k [sin (A.G + dSr.q) + cos (B.G + dSi.q)]
        const int w2 = 2 * F + 2 * nd;
        std::vector<double> Aext(size_t(nk * w2)), Bext(size_t(nk * w2)), Gext, PA, PB;
        for (int64_t q = 0; q < nk; ++q) {
          std::copy(Ab.begin() + q * 2 * F, Ab.begin() + (q + 1) * 2 * F, Aext.begin() + q * w2);
          std::copy(dSr.begin() + q * 2 * nd, dSr.begin() + (q + 1) * 2 * nd, Aext.begin() + q * w2 + 2 * F);
          std::copy(Bb.begin() + q * 2 * F, Bb.begin() + (q + 1) * 2 * F, Bext.begin() + q * w2);
          std::copy(dSi.begin() + q * 2 * nd, dSi.begin() + (q + 1) * 2 * nd, Bext.begin() + q * w2 + 2 * F);
        }
        for (int64_t i0 = 0; i0 < n; i0 += nbk) {
          const int64_t i1 = std::min(n, i0 + nbk);
          phases(eng, G, s, i0, i1, P);
          blas::gemm_rows(false, i1 - i0, 2 * nd, nk, 1.0, P.c, nk, dSr.data(), 2 * nd, 1.0, dq.data() + i0 * 2 * nd,
                          2 * nd);
          blas::gemm_rows(false, i1 - i0, 2 * nd, nk, -1.0, P.s, nk, dSi.data(), 2 * nd, 1.0, dq.data() + i0 * 2 * nd,
                          2 * nd);
          phase_forces(G, Y, i0, i1, P, Gf.data(), 2 * F, Q.data(), 2 * nd, Aext, Bext, gph);
        }
      }
      // scatter dq into the input gradient, positions into g_pos (and r (x) g of non-phase terms); none at a
      // domain's ghost (#641: its owner's rank adds it)
      if (X.needs_grad) {
        real* gx = X.grad.data();
        for (int64_t i = 0; i < n; ++i) {
          const int64_t node = G.nodes[size_t(a + i)];
          if (eng.lr_ghost(node)) continue;
          for (int c = 0; c < 2; ++c)
            for (int l = 0; l <= K.ld; ++l) {
              const auto& Bq = ir_in.b[size_t(c * (K.ld + 1) + l)];
              for (int m = 0; m < 2 * l + 1; ++m)
                gx[N * Bq.off + node * (2 * l + 1) + m] += real(dq[size_t((i * 2 + c) * nd + l * l + m)]);
            }
        }
      }
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        if (eng.lr_ghost(node)) continue;
        const double* r = eng.pos.data() + 3 * node;
        for (int k = 0; k < 3; ++k) eng.g_pos[size_t(3 * node + k)] += gp[size_t(3 * i + k)] + gph[size_t(3 * i + k)];
        for (int p = 0; p < 3; ++p)
          for (int k = 0; k < 3; ++k) W[3 * p + k] += r[p] * gp[size_t(3 * i + k)];
      }
    }
  }
  // molecule-in-box feature correction of system s (forward: f += ext [V, E_z, E_x, E_y] of polar::mol_field per
  // channel, before the normalisation): dq, the position gradients at fixed multipoles into gp (r (x) gp reaches the
  // strain with them) and the volume derivative into W
  void mol_backward(Engine& eng, const LrGeom& G, int64_t s, const LrSys& Y, const std::vector<double>& Q,
                    const std::vector<double>& Gf, std::vector<double>& dq, std::vector<double>& gp, double* W) {
    const int nd = K.nd(), F = K.F();
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    const double ex = 0.333333;  // graph_longrange's box length of the features, V^0.333333
    double ma = 0, mb = 0;
    polar::mol_coeffs(K.C, Y.vol, ex, ma, mb);
    const double fp = 4 * kPi * mb, tp = 2 * kPi * mb;
    const auto pos = [&](int64_t i) { return eng.pos.data() + 3 * G.nodes[size_t(a + i)]; };
    std::vector<double> g4(size_t(4 * n));  // dL/d[V, x, y, z] per atom
    for (int c = 0; c < 2; ++c) {
      const polar::MolMoments M = polar::mol_moments(n, K.ld, Q.data() + c * nd, 2 * nd, pos);
      double G0 = 0, R2 = 0, Gr = 0, Rg[3] = {0, 0, 0}, GE[3] = {0, 0, 0};
      for (int64_t i = 0; i < n; ++i) {
        const double* gi = Gf.data() + (i * 2 + c) * F;
        double v[4] = {0, 0, 0, 0};  // the ext columns V, E_z, E_x, E_y
        for (int col = 0; col < F; ++col)
          for (int j = 0; j < 4; ++j) v[j] += gi[col] * K.ext[size_t(4 * col + j)];
        double* g = g4.data() + 4 * i;
        g[0] = v[0];
        g[1] = v[2];
        g[2] = v[3];
        g[3] = v[1];
        const double* r = pos(i);
        G0 += g[0];
        R2 += g[0] * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        for (int k = 0; k < 3; ++k) {
          Rg[k] += g[0] * r[k];
          GE[k] += g[1 + k];
          Gr += g[1 + k] * r[k];
        }
      }
      // L = a Qt G0 + b (4 pi D.Rg - 2 pi T G0 - 2 pi Qt R2) + 4 pi b (D.GE - Qt Gr)
      const double DRg = M.D[0] * Rg[0] + M.D[1] * Rg[1] + M.D[2] * Rg[2];
      const double DGE = M.D[0] * GE[0] + M.D[1] * GE[1] + M.D[2] * GE[2];
      const double LA = ma * M.Qt * G0;
      const double LB = mb * (4 * kPi * DRg - 2 * kPi * M.T * G0 - 2 * kPi * M.Qt * R2) + fp * (DGE - M.Qt * Gr);
      const double dQt = ma * G0 - tp * R2 - fp * Gr, dT = -tp * G0;
      double dD[3];
      for (int k = 0; k < 3; ++k) dD[k] = fp * (Rg[k] + GE[k]);
      for (int64_t i = 0; i < n; ++i) {
        const double* r = pos(i);
        const double* q = Q.data() + (i * 2 + c) * nd;
        const double p[3] = {K.ld ? q[3] : 0.0, K.ld ? q[1] : 0.0, K.ld ? q[2] : 0.0};
        double* dqi = dq.data() + (i * 2 + c) * nd;
        dqi[0] += dQt + dD[0] * r[0] + dD[1] * r[1] + dD[2] * r[2] + dT * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        if (K.ld) {
          dqi[3] += dD[0] + 2 * dT * r[0];
          dqi[1] += dD[1] + 2 * dT * r[1];
          dqi[2] += dD[2] + 2 * dT * r[2];
        }
        const double* g = g4.data() + 4 * i;
        for (int k = 0; k < 3; ++k)  // explicit r in V and the field, then through D and T
          gp[size_t(3 * i + k)] += g[0] * fp * (M.D[k] - M.Qt * r[k]) - fp * M.Qt * g[1 + k] + dD[k] * q[0] +
                                   2 * dT * (q[0] * r[k] + p[k]);
      }
      for (int k = 0; k < 3; ++k) W[4 * k] -= ex * LA + LB;  // V dL/dV: a ~ V^-ex, b ~ 1/V
    }
  }
  // real-space backward of system s: dq, and position gradients into gp
  void rs_backward(Engine& eng, const LrGeom& G, int64_t s, const std::vector<double>& Q,
                   const std::vector<double>& Gf, std::vector<double>& dq, std::vector<double>& gp) {
    const int nd = K.nd(), F = K.F(), nw = K.nw;
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    const double c4 = K.C / (4 * kPi), dl = K.rs_off_f;
    const int nrs = K.lf ? 4 : 1;
    // dE/d(scalar feature) per receiver point: dsc[i][c][point][w]
    std::vector<double> dsc(size_t(n * 2 * 4 * nw), 0.0);
    for (int64_t i = 0; i < n; ++i)
      for (int c = 0; c < 2; ++c)
        for (int w = 0; w < nw; ++w) {
          const double* gi = Gf.data() + (i * 2 + c) * F;
          double* d = dsc.data() + ((i * 2 + c) * 4) * nw;
          d[w] += K.rs_l0[size_t(w)] * gi[K.fcol(0, w, 0)];
          if (K.lf)
            for (int m = 0; m < 3; ++m) {
              const double v = K.rs_l1[size_t(w)] * gi[K.fcol(1, w, m)];
              d[(polar::perm(m) + 1) * nw + w] += v;
              d[w] -= v;
            }
        }
    // pass over receivers i (their position gradients) and over sources j (charges and positions) in one loop per
    // atom: atom i collects the terms where it is the receiver and where it is the source
    TM_PARALLEL_FOR_DYN
    for (int64_t i = 0; i < n; ++i) {
      const double* ri = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
      double Qi[2][4];
      int nsi = 0;
      for (int c = 0; c < 2; ++c) nsi = rs_charges(K.ld, Q.data() + (i * 2 + c) * nd, dl, Qi[c]);
      double dQi[2][4] = {}, g[3] = {0, 0, 0};
      for (int64_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double* rj = eng.pos.data() + 3 * G.nodes[size_t(a + j)];
        double Qj[2][4];
        int nsj = 0;
        for (int c = 0; c < 2; ++c) nsj = rs_charges(K.ld, Q.data() + (j * 2 + c) * nd, dl, Qj[c]);
        // i as receiver of j's charges
        for (int bq = 0; bq < nrs; ++bq) {
          double pb[3];
          sub_pos(ri, bq, dl, pb);
          for (int aq = 0; aq < nsj; ++aq) {
            double pa[3], dv[3];
            sub_pos(rj, aq, dl, pa);
            for (int k = 0; k < 3; ++k) dv[k] = pb[k] - pa[k];
            const double d = std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
            double t = 0;
            for (int w = 0; w < nw; ++w) {
              double kf, kd;
              rs_kernel(d, K.rs_tau[size_t(w)], c4, kf, kd);
              for (int c = 0; c < 2; ++c) t += dsc[size_t(((i * 2 + c) * 4 + bq) * nw + w)] * Qj[c][aq] * kd;
            }
            if (d > 0)
              for (int k = 0; k < 3; ++k) g[k] += t * dv[k] / d;
          }
        }
        // i as source for j's receiver points
        for (int bq = 0; bq < nrs; ++bq) {
          double pb[3];
          sub_pos(rj, bq, dl, pb);
          for (int aq = 0; aq < nsi; ++aq) {
            double pa[3], dv[3];
            sub_pos(ri, aq, dl, pa);
            for (int k = 0; k < 3; ++k) dv[k] = pa[k] - pb[k];
            const double d = std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
            double t = 0;
            for (int w = 0; w < nw; ++w) {
              double kf, kd;
              rs_kernel(d, K.rs_tau[size_t(w)], c4, kf, kd);
              for (int c = 0; c < 2; ++c) {
                const double ds = dsc[size_t(((j * 2 + c) * 4 + bq) * nw + w)];
                dQi[c][aq] += ds * kf;
                t += ds * Qi[c][aq] * kd;
              }
            }
            if (d > 0)
              for (int k = 0; k < 3; ++k) g[k] += t * dv[k] / d;
          }
        }
      }
      for (int c = 0; c < 2; ++c) rs_charges_bwd(K.ld, dQi[c], dl, dq.data() + (i * 2 + c) * nd);
      for (int k = 0; k < 3; ++k) gp[size_t(3 * i + k)] += g[k];
    }
  }
};

struct LrEnergyOp : Op {
  LrConsts K;
  Irreps ir_in;
  std::vector<double> Sre, Sim;  // [K, nd] per call
  explicit LrEnergyOp(const Params& p) : K(p), ir_in(Irreps::from(p.ints("irreps_in"))) {
    polar::check_lr_irreps("lr_energy", "irreps_in", ir_in, 1, K.ld, 1);
  }
  std::string name() const override { return "lr_energy"; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override { return (Sre.capacity() + Sim.capacity()) * sizeof(double); }
  void release_workspace() override {
    std::vector<double>().swap(Sre);
    std::vector<double>().swap(Sim);
  }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeScalar;
    v.cols = 1;
    v.needs_grad = true;
    eng.need_positions = true;
  }
  // per k: u B_d = (2C / (V k^2)) conj(rho) B_d as (dSr, dSi) = (Re, -Im); E_k = (C / V) |rho|^2 / k^2
  void coeffs(const LrGeom& G, const LrSys& Y, int64_t q, const double* sr, const double* si, double* dSr,
              double* dSi, double& rr, double& ri) const {
    const int nd = K.nd();
    const double* kv = G.k.data() + 3 * (Y.k0 + q);
    const double k2 = G.k2[size_t(Y.k0 + q)];
    double br[4], bi[4];
    basis_eval(K.dens, kv, k2, br, bi);
    rr = ri = 0;
    for (int d = 0; d < nd; ++d) {
      rr += br[d] * sr[d] - bi[d] * si[d];
      ri += br[d] * si[d] + bi[d] * sr[d];
    }
    const double pre = 2 * K.C / (Y.vol * k2);
    for (int d = 0; d < nd; ++d) {
      dSr[d] = pre * (rr * br[d] + ri * bi[d]);
      dSi[d] = pre * (-rr * bi[d] + ri * br[d]);
    }
  }
  // potential P [n, nd] = dE/dq (the quadratic form's gradient) of system s and the system's energy pieces
  void potential(Engine& eng, LrGeom& G, int64_t s, const std::vector<double>& Q, std::vector<double>& Pn,
                 bool save) {
    const int nd = K.nd();
    const LrSys& Y = G.sys[size_t(s)];
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    Pn.assign(size_t(n * nd), 0.0);
    if (Y.mode == 0) {
      const double c4 = K.C / (4 * kPi), dl = K.rs_off_e;
      TM_PARALLEL_FOR_DYN
      for (int64_t i = 0; i < n; ++i) {
        const double* ri = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
        double phi[4] = {0, 0, 0, 0};
        const int nsi = K.ld ? 4 : 1;
        for (int64_t j = 0; j < n; ++j) {
          if (j == i) continue;
          const double* rj = eng.pos.data() + 3 * G.nodes[size_t(a + j)];
          double Qj[4];
          const int nsj = rs_charges(K.ld, Q.data() + j * nd, dl, Qj);
          for (int bq = 0; bq < nsi; ++bq) {
            double pb[3];
            sub_pos(ri, bq, dl, pb);
            for (int aq = 0; aq < nsj; ++aq) {
              double pa[3];
              sub_pos(rj, aq, dl, pa);
              const double d = std::sqrt((pa[0] - pb[0]) * (pa[0] - pb[0]) + (pa[1] - pb[1]) * (pa[1] - pb[1]) +
                                         (pa[2] - pb[2]) * (pa[2] - pb[2]));
              double kf, kd;
              rs_kernel(d, K.sigma_d, c4, kf, kd);
              phi[bq] += Qj[aq] * kf;
            }
          }
        }
        // dE/dq through the displaced charges: dq = chain(phi)
        double z[4] = {0, 0, 0, 0};
        rs_charges_bwd(K.ld, phi, dl, z);
        for (int d = 0; d < nd; ++d) Pn[size_t(i * nd + d)] = z[d];
      }
      if (K.energy_si) add_si(Q, Pn, n, 1.0);
      return;
    }
    if (!K.energy_si) add_si(Q, Pn, n, -1.0);
    if (Y.mode == 2) {
      double mz = 0;
      for (int64_t i = 0; i < n; ++i)
        mz += eng.pos[size_t(3 * G.nodes[size_t(a + i)] + 2)] * Q[size_t(i * nd)] + (K.ld ? Q[size_t(i * nd + 2)] : 0.0);
      const double Ez = K.C * mz / Y.vol;
      for (int64_t i = 0; i < n; ++i) {
        Pn[size_t(i * nd)] += Ez * eng.pos[size_t(3 * G.nodes[size_t(a + i)] + 2)];
        if (K.ld) Pn[size_t(i * nd + 2)] += Ez;
      }
    }
    if (Y.mode == polar::S_KMOL) {  // the molecule-in-box energy correction (homogeneous quadratic: E = q.P / 2)
      const auto pos = [&](int64_t i) { return eng.pos.data() + 3 * G.nodes[size_t(a + i)]; };
      const polar::MolMoments M = polar::mol_moments(n, K.ld, Q.data(), nd, pos);
      double ma = 0, mb = 0;
      polar::mol_coeffs(K.C, Y.vol, 0.3333, ma, mb);
      for (int64_t i = 0; i < n; ++i) {
        double mf[4];
        polar::mol_field(M, ma, mb, pos(i), mf);
        Pn[size_t(i * nd)] += mf[0];
        if (K.ld) {
          Pn[size_t(i * nd + 3)] += mf[1];
          Pn[size_t(i * nd + 1)] += mf[2];
          Pn[size_t(i * nd + 2)] += mf[3];
        }
      }
    }
    if (Y.nk == 0) return;
    double* sre = Sre.data() + nd * Y.k0;
    double* sim = Sim.data() + nd * Y.k0;
    const int64_t nbk = node_block(G, s, n);
    Phases P;
    if (save) {
      std::vector<double> Qm;
      const double* Qo = owned_rows(eng, G, s, Q, nd, Qm);  // a domain decomposition's owned atoms (#641)
      for (int64_t i0 = 0; i0 < n; i0 += nbk) {
        const int64_t i1 = std::min(n, i0 + nbk);
        phases(eng, G, s, i0, i1, P);
        tgemm(i1 - i0, Y.nk, nd, 1.0, P.c, Qo + i0 * nd, 1.0, sre);
        tgemm(i1 - i0, Y.nk, nd, -1.0, P.s, Qo + i0 * nd, 1.0, sim);
      }
      eng.lr_allreduce(sre, nd * Y.nk);  // over the ranks
      eng.lr_allreduce(sim, nd * Y.nk);
    }
    std::vector<double> dSr(size_t(Y.nk * nd)), dSi(size_t(Y.nk * nd));
    TM_PARALLEL_FOR
    for (int64_t q = 0; q < Y.nk; ++q) {
      double rr, ri;
      coeffs(G, Y, q, sre + q * nd, sim + q * nd, dSr.data() + q * nd, dSi.data() + q * nd, rr, ri);
    }
    for (int64_t i0 = 0; i0 < n; i0 += nbk) {
      const int64_t i1 = std::min(n, i0 + nbk);
      phases(eng, G, s, i0, i1, P);
      blas::gemm_rows(false, i1 - i0, nd, Y.nk, 1.0, P.c, Y.nk, dSr.data(), nd, 1.0, Pn.data() + i0 * nd, nd);
      blas::gemm_rows(false, i1 - i0, nd, Y.nk, -1.0, P.s, Y.nk, dSi.data(), nd, 1.0, Pn.data() + i0 * nd, nd);
    }
  }
  void add_si(const std::vector<double>& Q, std::vector<double>& Pn, int64_t n, double sign) const {
    const int nd = K.nd();
    for (int64_t i = 0; i < n; ++i)
      for (int l = 0; l <= K.ld; ++l)
        for (int m = 0; m < 2 * l + 1; ++m)
          Pn[size_t(i * nd + l * l + m)] += sign * K.si_energy[size_t(l)] * Q[size_t(i * nd + l * l + m)];
  }
  void forward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, S = g.S;
    LrGeom& G = geometry(eng, g, K.kc, K.mode);
    const int nd = K.nd();
    real* o = eng.val(out).data.data();
    Sre.assign(size_t(nd * G.k2.size()), 0.0);
    Sim.assign(size_t(nd * G.k2.size()), 0.0);
    std::vector<double> Q, Pn;
    const bool split = eng.lr_split(N);  // a domain decomposition (#641): every rank sums every system
    for (int64_t s = 0; s < S; ++s) {
      const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
      if (n == 0 && !split) continue;
      gather_multipoles(ir_in, K.ld, eng.val(in[0]).data.data(), N, G, s, 1, Q);
      potential(eng, G, s, Q, Pn, true);
      const double* E = sys_field(eng, s);
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        const double* r = eng.pos.data() + 3 * node;
        const double* q = Q.data() + i * nd;
        double e = 0;
        for (int d = 0; d < nd; ++d) e += 0.5 * q[d] * Pn[size_t(i * nd + d)];
        e += q[0] * (r[0] * E[0] + r[1] * E[1] + r[2] * E[2]);
        if (K.ld) e += q[3] * E[0] + q[1] * E[1] + q[2] * E[2];
        o[node] = real(e);
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t N = g.N, S = g.S;
    LrGeom& G = geometry(eng, g, K.kc, K.mode);
    const int nd = K.nd();
    Value& X = eng.val(in[0]);
    const real* go = eng.val(out).grad.data();
    std::vector<double> Q, Pn;
    const double once = eng.lr_once();  // a domain decomposition (#641): the per-k strain terms count on one rank
    for (int64_t s = 0; s < S; ++s) {
      const LrSys& Y = G.sys[size_t(s)];
      const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
      if (n == 0) continue;
      const double gam = system_gamma(eng, G, s, go, "lr_energy");
      if (gam == 0) continue;
      double* W = eng.g_strain.data() + 9 * s;
      gather_multipoles(ir_in, K.ld, X.data.data(), N, G, s, 1, Q);
      potential(eng, G, s, Q, Pn, false);
      const double* E = sys_field(eng, s);
      std::vector<double> gp(size_t(3 * n), 0.0), gph(size_t(3 * n), 0.0);
      for (int64_t i = 0; i < n; ++i) {
        const double* r = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
        Pn[size_t(i * nd)] += r[0] * E[0] + r[1] * E[1] + r[2] * E[2];
        if (K.ld) {
          Pn[size_t(i * nd + 3)] += E[0];
          Pn[size_t(i * nd + 1)] += E[1];
          Pn[size_t(i * nd + 2)] += E[2];
        }
        for (int k = 0; k < 3; ++k) gp[size_t(3 * i + k)] += Q[size_t(i * nd)] * E[k];
      }
      if (Y.mode == 0) {
        rs_forces(eng, G, s, Q, gp);
      } else {
        if (Y.mode == 2) {  // E_slab = C mz^2 / (2V)
          double mz = 0;
          for (int64_t i = 0; i < n; ++i)
            mz += eng.pos[size_t(3 * G.nodes[size_t(a + i)] + 2)] * Q[size_t(i * nd)] + (K.ld ? Q[size_t(i * nd + 2)] : 0.0);
          const double Ez = K.C * mz / Y.vol;
          for (int64_t i = 0; i < n; ++i) gp[size_t(3 * i + 2)] += Ez * Q[size_t(i * nd)];
          for (int k = 0; k < 3; ++k) W[4 * k] -= gam * 0.5 * Ez * mz;
        }
        if (Y.mode == polar::S_KMOL) {  // dE/dr = q (field) - 4 pi b Qt p at fixed multipoles; V dE/dV
          const auto pos = [&](int64_t i) { return eng.pos.data() + 3 * G.nodes[size_t(a + i)]; };
          const polar::MolMoments M = polar::mol_moments(n, K.ld, Q.data(), nd, pos);
          const double ex = 0.3333;
          double ma = 0, mb = 0;
          polar::mol_coeffs(K.C, Y.vol, ex, ma, mb);
          for (int64_t i = 0; i < n; ++i) {
            const double* q = Q.data() + i * nd;
            const double p[3] = {K.ld ? q[3] : 0.0, K.ld ? q[1] : 0.0, K.ld ? q[2] : 0.0};
            double mf[4];
            polar::mol_field(M, ma, mb, pos(i), mf);
            for (int k = 0; k < 3; ++k) gp[size_t(3 * i + k)] += q[0] * mf[1 + k] - 4 * kPi * mb * M.Qt * p[k];
          }
          const double D2 = M.D[0] * M.D[0] + M.D[1] * M.D[1] + M.D[2] * M.D[2];
          const double EV = -ex * 0.5 * ma * M.Qt * M.Qt - 2 * kPi * mb * (D2 - M.Qt * M.T);
          for (int k = 0; k < 3; ++k) W[4 * k] += gam * EV;
        }
        if (Y.nk > 0) {
          const double* sre = Sre.data() + nd * Y.k0;
          const double* sim = Sim.data() + nd * Y.k0;
          const int64_t nk = Y.nk, nbk = node_block(G, s, n);
          std::vector<double> dSr(size_t(nk * nd)), dSi(size_t(nk * nd)), Wk(size_t(9 * nk), 0.0);
          TM_PARALLEL_FOR
          for (int64_t q = 0; q < nk; ++q) {
            double rr, ri;
            coeffs(G, Y, q, sre + q * nd, sim + q * nd, dSr.data() + q * nd, dSi.data() + q * nd, rr, ri);
            const double* kv = G.k.data() + 3 * (Y.k0 + q);
            const double k2 = G.k2[size_t(Y.k0 + q)];
            const double Ek = K.C / Y.vol * (rr * rr + ri * ri) / k2;
            double D[3];
            for (int b = 0; b < 3; ++b) {
              double dbr[4], dbi[4];
              basis_grad(K.dens, kv, k2, b, dbr, dbi);
              double tr = 0, ti = 0;
              for (int d = 0; d < nd; ++d) {
                tr += dbr[d] * sre[q * nd + d] - dbi[d] * sim[q * nd + d];
                ti += dbr[d] * sim[q * nd + d] + dbi[d] * sre[q * nd + d];
              }
              D[b] = gam * (2 * K.C / Y.vol * (rr * tr + ri * ti) / k2 - 2 * kv[b] * Ek / k2);
            }
            add_strain(Wk.data() + 9 * q, kv, D, gam * Ek);
          }
          for (int64_t q = 0; q < nk; ++q)
            for (int i = 0; i < 9; ++i) W[i] += once * Wk[size_t(9 * q + i)];
          Phases P;
          for (int64_t i0 = 0; i0 < n; i0 += nbk) {
            const int64_t i1 = std::min(n, i0 + nbk);
            phases(eng, G, s, i0, i1, P);
            phase_forces(G, Y, i0, i1, P, Q.data(), nd, nullptr, 0, dSr, dSi, gph);
          }
        }
      }
      if (X.needs_grad) {  // none at a domain's ghost (#641: its owner's rank adds it)
        real* gx = X.grad.data();
        for (int64_t i = 0; i < n; ++i) {
          const int64_t node = G.nodes[size_t(a + i)];
          if (eng.lr_ghost(node)) continue;
          for (int l = 0; l <= K.ld; ++l) {
            const auto& Bq = ir_in.b[size_t(l)];
            for (int m = 0; m < 2 * l + 1; ++m)
              gx[N * Bq.off + node * (2 * l + 1) + m] += real(gam * Pn[size_t(i * nd + l * l + m)]);
          }
        }
      }
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        if (eng.lr_ghost(node)) continue;
        const double* r = eng.pos.data() + 3 * node;
        for (int k = 0; k < 3; ++k)
          eng.g_pos[size_t(3 * node + k)] += gam * (gp[size_t(3 * i + k)] + gph[size_t(3 * i + k)]);
        for (int p = 0; p < 3; ++p)
          for (int k = 0; k < 3; ++k) W[3 * p + k] += gam * r[p] * gp[size_t(3 * i + k)];
      }
    }
  }
  // real-space position gradients of E = 0.5 sum Q_a Q_b K(ab) (a, b on different atoms)
  void rs_forces(Engine& eng, const LrGeom& G, int64_t s, const std::vector<double>& Q, std::vector<double>& gp) {
    const int nd = K.nd();
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    const double c4 = K.C / (4 * kPi), dl = K.rs_off_e;
    TM_PARALLEL_FOR_DYN
    for (int64_t i = 0; i < n; ++i) {
      const double* ri = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
      double Qi[4];
      const int nsi = rs_charges(K.ld, Q.data() + i * nd, dl, Qi);
      double g[3] = {0, 0, 0};
      for (int64_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double* rj = eng.pos.data() + 3 * G.nodes[size_t(a + j)];
        double Qj[4];
        const int nsj = rs_charges(K.ld, Q.data() + j * nd, dl, Qj);
        for (int bq = 0; bq < nsi; ++bq) {
          double pb[3];
          sub_pos(ri, bq, dl, pb);
          for (int aq = 0; aq < nsj; ++aq) {
            double pa[3], dv[3];
            sub_pos(rj, aq, dl, pa);
            for (int k = 0; k < 3; ++k) dv[k] = pb[k] - pa[k];
            const double d = std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
            double kf, kd;
            rs_kernel(d, K.sigma_d, c4, kf, kd);
            if (d > 0)
              for (int k = 0; k < 3; ++k) g[k] += Qi[bq] * Qj[aq] * kd * dv[k] / d;
          }
        }
      }
      for (int k = 0; k < 3; ++k) gp[size_t(3 * i + k)] += g[k];
    }
  }
};

// --------------------------------------------------------------------------------------------- lr_les
// Latent Ewald summation of mace-torch's MACELES (#544; the formula of turbomace.reference's op_lr_les, from the paper
// and fitted to the les package as a black box): per-atom latent charges q (one scalar per atom), each a Gaussian of
// width sigma,
//   periodic: E = (1/V) sum over the half space 0 < |k| <= 2 pi / dl of 4 pi C g(k) |S(k)|^2 - c_s sum_i q_i^2,
//             g(k) = exp(-sigma^2 k^2 / 2) / k^2, S(k) = sum_i q_i e^{i k.r_i}, c_s = C / (sqrt(2 pi) sigma)
//   open:     E = C sum_{i<j} q_i q_j erf(r_ij / (sqrt(2) sigma)) / r_ij
// (no zero-mean shift, k = 0 dropped, the sphere inclusive: polar::kLesSphereTol). With the smooth potential phi_i
// (the quadratic form's gradient without the self term) the atom's energy is q_i phi_i / 2 - c_s q_i^2 and
// dE/dq_i = phi_i - 2 c_s q_i, which the backward pass hands to the charge readouts (the dE/dq dq/dr term of the forces
// and strain derivative), besides the position and strain derivatives at fixed charges. Slabs and other partially
// periodic systems are refused (polar::H_LES).
//
// Opt-in particle-mesh path (TM_LES_MESH, read when the op is built; mesh/les_mesh.hpp): the periodic systems it selects
// take the smooth-PME estimate of the k-space sum on the same sphere instead of the direct sum (no k-vectors or phase
// tables); open systems and the systems it does not select are unchanged.
struct LesOp : Op {
  double sigma = 0, dl = 0, C = 0, kc = 0, cs = 0, ra = 0;  // ra = 1 / (sqrt(2) sigma)
  std::vector<double> Sre, Sim;                              // [K] per call: sum q cos(k.r), -sum q sin(k.r)
  lesmesh::Options mopt;
  std::vector<lesmesh::HostSystem> meshes;                   // per system of the call (mesh systems only)
  std::vector<std::vector<double>> mphi;                     // their potentials from forward
  std::vector<std::array<double, 9>> mW;                     // their strain derivatives (gamma 1) from forward
  explicit LesOp(const Params& p)
      : sigma(p.f("sigma")), dl(p.f("dl")), C(p.f("coulomb")), mopt(lesmesh::Options::from_env()) {
    if (!(std::isfinite(sigma) && sigma > 0 && std::isfinite(dl) && dl > 0 && std::isfinite(C)))
      throw std::runtime_error("lr_les: sigma and dl must be finite and positive, the Coulomb constant finite");
    kc = 2 * kPi / dl;
    cs = C / (std::sqrt(2 * kPi) * sigma);
    ra = 1.0 / (std::sqrt(2.0) * sigma);
  }
  std::string name() const override { return "lr_les"; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  size_t workspace_bytes() const override {
    size_t b = (Sre.capacity() + Sim.capacity()) * sizeof(double);
    for (const auto& m : meshes) b += m.bytes();
    for (const auto& v : mphi) b += v.capacity() * sizeof(double);
    return b;
  }
  void release_workspace() override {
    std::vector<double>().swap(Sre);
    std::vector<double>().swap(Sim);
    for (auto& m : meshes) m.release();
    std::vector<std::vector<double>>().swap(mphi);
  }
  // the positions of system s in its node order [n x 3]
  void positions(const Engine& eng, const LrGeom& G, int64_t s, std::vector<double>& R) const {
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    R.resize(size_t(3 * n));
    for (int64_t i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c) R[size_t(3 * i + c)] = eng.pos[size_t(3 * G.nodes[size_t(a + i)] + c)];
  }
  void declare(Engine& eng) override {
    if (eng.val(in[0]).width() != 1)
      throw std::runtime_error("lr_les: the latent charges must be one scalar per atom (1x0e), got width " +
                               std::to_string(eng.val(in[0]).width()));
    auto& v = eng.val(out);
    v.kind = Kind::NodeScalar;
    v.cols = 1;
    v.needs_grad = true;
    eng.need_positions = true;
    // the engines run an op's backward only when an input needs a gradient: charges that do not depend on the
    // positions (a program of fixed charges, the kernel tests) would otherwise lose the position derivatives
    eng.val(in[0]).needs_grad = true;
  }
  // the charges of system s in its node order
  void gather(Engine& eng, const LrGeom& G, int64_t s, std::vector<double>& Q) {
    const real* x = eng.val(in[0]).data.data();
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    Q.resize(size_t(n));
    for (int64_t i = 0; i < n; ++i) Q[size_t(i)] = double(x[G.nodes[size_t(a + i)]]);
  }
  // per k of system s: (dSr, dSi) = w_k (Sre, Sim), w_k = 8 pi C g(k) / V = dE_k/d|S|^2 times 2 (E_k below)
  void coeffs(const LrGeom& G, const LrSys& Y, std::vector<double>& dSr, std::vector<double>& dSi) const {
    dSr.resize(size_t(Y.nk));
    dSi.resize(size_t(Y.nk));
    const double* sre = Sre.data() + Y.k0;
    const double* sim = Sim.data() + Y.k0;
    TM_PARALLEL_FOR
    for (int64_t q = 0; q < Y.nk; ++q) {
      const double k2 = G.k2[size_t(Y.k0 + q)];
      const double w = 8 * kPi * C * std::exp(-0.5 * sigma * sigma * k2) / (k2 * Y.vol);
      dSr[size_t(q)] = w * sre[q];
      dSi[size_t(q)] = w * sim[q];
    }
  }
  // the smooth potential phi [n] of system s (save: form the structure factors first)
  void potential(Engine& eng, LrGeom& G, int64_t s, const std::vector<double>& Q, std::vector<double>& phi, bool save,
                 std::vector<double>& dSr, std::vector<double>& dSi) {
    const LrSys& Y = G.sys[size_t(s)];
    const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
    phi.assign(size_t(n), 0.0);
    if (Y.mode == polar::S_REAL) {
      TM_PARALLEL_FOR_DYN
      for (int64_t i = 0; i < n; ++i) {
        const double* ri = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
        double v = 0;
        for (int64_t j = 0; j < n; ++j) {
          if (j == i) continue;
          const double* rj = eng.pos.data() + 3 * G.nodes[size_t(a + j)];
          const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
          const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
          v += Q[size_t(j)] * std::erf(ra * d) / d;
        }
        phi[size_t(i)] = C * v;
      }
      return;
    }
    if (Y.nk == 0) return;
    const int64_t nbk = node_block(G, s, n);
    Phases P;
    if (save) {
      std::vector<double> Qm;
      const double* Qo = owned_rows(eng, G, s, Q, 1, Qm);  // a domain decomposition's owned atoms (#641)
      for (int64_t i0 = 0; i0 < n; i0 += nbk) {
        const int64_t i1 = std::min(n, i0 + nbk);
        phases(eng, G, s, i0, i1, P);
        tgemm(i1 - i0, Y.nk, 1, 1.0, P.c, Qo + i0, 1.0, Sre.data() + Y.k0);
        tgemm(i1 - i0, Y.nk, 1, -1.0, P.s, Qo + i0, 1.0, Sim.data() + Y.k0);
      }
      eng.lr_allreduce(Sre.data() + Y.k0, Y.nk);  // over the ranks
      eng.lr_allreduce(Sim.data() + Y.k0, Y.nk);
    }
    coeffs(G, Y, dSr, dSi);
    for (int64_t i0 = 0; i0 < n; i0 += nbk) {
      const int64_t i1 = std::min(n, i0 + nbk);
      phases(eng, G, s, i0, i1, P);
      blas::gemm_rows(false, i1 - i0, 1, Y.nk, 1.0, P.c, Y.nk, dSr.data(), 1, 1.0, phi.data() + i0, 1);
      blas::gemm_rows(false, i1 - i0, 1, Y.nk, -1.0, P.s, Y.nk, dSi.data(), 1, 1.0, phi.data() + i0, 1);
    }
  }
  void forward(Engine& eng, const Graph& g) override {
    const int64_t S = g.S;
    LrGeom& G = geometry(eng, g, kc, polar::H_LES, &mopt);
    real* o = eng.val(out).data.data();
    Sre.assign(G.k2.size(), 0.0);
    Sim.assign(G.k2.size(), 0.0);
    if (mopt.min_atoms > 0) {
      if (int64_t(meshes.size()) < S) meshes.resize(size_t(S));
      mphi.resize(size_t(S));
      mW.resize(size_t(S));
    }
    std::vector<double> Q, phi, dSr, dSi, R;
    const bool split = eng.lr_split(g.N);  // a domain decomposition (#641): every rank sums every system
    for (int64_t s = 0; s < S; ++s) {
      const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
      if (n == 0 && !split) continue;
      gather(eng, G, s, Q);
      if (G.sys[size_t(s)].mesh) {
        positions(eng, G, s, R);
        mphi[size_t(s)].resize(size_t(n));
        meshes[size_t(s)].forward(n, R.data(), Q.data(), G.sys[size_t(s)].cell, s, sigma, C, kc, mopt,
                                  mphi[size_t(s)].data(), mW[size_t(s)].data());
        phi = mphi[size_t(s)];
      } else {
        potential(eng, G, s, Q, phi, true, dSr, dSi);
      }
      const double self = G.sys[size_t(s)].mode == polar::S_REAL ? 0.0 : cs;
      for (int64_t i = 0; i < n; ++i) {
        const double q = Q[size_t(i)];
        o[G.nodes[size_t(a + i)]] = real(0.5 * q * phi[size_t(i)] - self * q * q);
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const int64_t S = g.S;
    LrGeom& G = geometry(eng, g, kc, polar::H_LES, &mopt);
    Value& X = eng.val(in[0]);
    const real* go = eng.val(out).grad.data();
    std::vector<double> Q, phi, dSr, dSi;
    const double once = eng.lr_once();  // a domain decomposition (#641): the per-k strain terms count on one rank
    for (int64_t s = 0; s < S; ++s) {
      const LrSys& Y = G.sys[size_t(s)];
      const int64_t a = G.ptr[size_t(s)], n = G.ptr[size_t(s + 1)] - a;
      if (n == 0) continue;
      const double gam = system_gamma(eng, G, s, go, "lr_les");
      if (gam == 0) continue;
      gather(eng, G, s, Q);
      if (Y.mesh)
        phi = mphi[size_t(s)];
      else
        potential(eng, G, s, Q, phi, false, dSr, dSi);
      std::vector<double> gp(size_t(3 * n), 0.0);  // dE/dr at fixed charges
      double* W = eng.g_strain.data() + 9 * s;
      if (Y.mesh) {
        // the mesh energy's strain derivative at fixed fractional coordinates (from forward) and its forces
        for (int i = 0; i < 9; ++i) W[i] += gam * mW[size_t(s)][size_t(i)];
        meshes[size_t(s)].backward(n, Q.data(), gp.data());
      } else if (Y.mode == polar::S_REAL) {
        TM_PARALLEL_FOR_DYN
        for (int64_t i = 0; i < n; ++i) {
          const double* ri = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
          double gx = 0, gy = 0, gz = 0;
          for (int64_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const double* rj = eng.pos.data() + 3 * G.nodes[size_t(a + j)];
            const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double ar = ra * d;
            // d/dd of erf(ra d) / d, over d (the direction's norm)
            const double f = (2 * ra / std::sqrt(kPi) * std::exp(-ar * ar) - std::erf(ar) / d) / (d * d);
            const double t = Q[size_t(j)] * f;
            gx += t * dx;
            gy += t * dy;
            gz += t * dz;
          }
          const double c = C * Q[size_t(i)];
          gp[size_t(3 * i)] = c * gx;
          gp[size_t(3 * i + 1)] = c * gy;
          gp[size_t(3 * i + 2)] = c * gz;
        }
        for (int64_t i = 0; i < n; ++i) {  // r (x) dE/dr: the open sum depends on the positions only
          const double* r = eng.pos.data() + 3 * G.nodes[size_t(a + i)];
          for (int p = 0; p < 3; ++p)
            for (int k = 0; k < 3; ++k) W[3 * p + k] += gam * r[p] * gp[size_t(3 * i + k)];
        }
      } else if (Y.nk > 0) {
        // strain at fixed phases: -sum_k k (x) dE_k/dk - delta E_k, E_k = 4 pi C g(k) |S|^2 / V (k and -k),
        // dE_k/dk = E_k (-sigma^2 - 2 / k^2) k
        const double* sre = Sre.data() + Y.k0;
        const double* sim = Sim.data() + Y.k0;
        std::vector<double> Wk(size_t(9 * Y.nk), 0.0);
        TM_PARALLEL_FOR
        for (int64_t q = 0; q < Y.nk; ++q) {
          const double* kv = G.k.data() + 3 * (Y.k0 + q);
          const double k2 = G.k2[size_t(Y.k0 + q)];
          const double Ek = 4 * kPi * C * std::exp(-0.5 * sigma * sigma * k2) / (k2 * Y.vol) *
                            (sre[q] * sre[q] + sim[q] * sim[q]);
          const double c = gam * Ek * (-sigma * sigma - 2.0 / k2);
          const double D[3] = {c * kv[0], c * kv[1], c * kv[2]};
          add_strain(Wk.data() + 9 * q, kv, D, gam * Ek);
        }
        for (int64_t q = 0; q < Y.nk; ++q)
          for (int i = 0; i < 9; ++i) W[i] += once * Wk[size_t(9 * q + i)];
        const int64_t nbk = node_block(G, s, n);
        Phases P;
        for (int64_t i0 = 0; i0 < n; i0 += nbk) {
          const int64_t i1 = std::min(n, i0 + nbk);
          phases(eng, G, s, i0, i1, P);
          phase_forces(G, Y, i0, i1, P, Q.data(), 1, nullptr, 0, dSr, dSi, gp);
        }
      }
      const double self2 = Y.mode == polar::S_REAL ? 0.0 : 2 * cs;
      real* gx = X.needs_grad ? X.grad.data() : nullptr;
      for (int64_t i = 0; i < n; ++i) {
        const int64_t node = G.nodes[size_t(a + i)];
        if (eng.lr_ghost(node)) continue;  // none at a domain's ghost (#641: its owner's rank adds it)
        if (gx) gx[node] += real(gam * (phi[size_t(i)] - self2 * Q[size_t(i)]));
        for (int k = 0; k < 3; ++k) eng.g_pos[size_t(3 * node + k)] += gam * gp[size_t(3 * i + k)];
      }
    }
  }
};

}  // namespace

std::unique_ptr<Op> make_polar_op(const std::string& kind, const Params& p) {
  if (kind == "fukui") return std::make_unique<FukuiOp>(p);
  if (kind == "dot_uvu") return std::make_unique<UvuOp>(p, true);
  if (kind == "scale_uvu") return std::make_unique<UvuOp>(p, false);
  if (kind == "field_tp") return std::make_unique<FieldTpOp>(p);
  if (kind == "node_mlp") return std::make_unique<NodeMlpOp>(p);
  if (kind == "lr_feat") return std::make_unique<LrFeatOp>(p);
  if (kind == "lr_energy") return std::make_unique<LrEnergyOp>(p);
  if (kind == "lr_les") return std::make_unique<LesOp>(p);
  return nullptr;
}

TM_PREC_END

}  // namespace turbomace
