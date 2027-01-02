#pragma once
// Host-side radial functions: exact MLP (forward-mode d/dr) and the adaptive
// cubic-Hermite tables built from it. Shared by the CPU and GPU backends.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>

#include "../common/bspline_grid.hpp"
#include "../common/lanes.hpp"
#include "ops_common.hpp"
#include "turbomace/env.hpp"

namespace turbomace {

TM_PREC_BEGIN
// Host-side radial setup is float64 in every build; only eval() writes the feature type.
struct Layer {
  int64_t n_in, n_out;
  std::vector<double> W;  // [n_in, n_out]
  std::vector<double> b;  // bias (optional)
  std::vector<double> ln_g, ln_b;  // LayerNorm (optional)
  double ln_eps = 0;
  int act = -1;         // -1: none
  double cst = 1;
  std::vector<float> Wf, bf, ln_gf, ln_bf;  // float copies for the batched float evaluation
};
struct Group {
  std::vector<Layer> layers;
  int post = 0;  // 0 none, 1 tanh(x^2)
  int64_t col = 0, ncol = 0;
  bool pair_inputs = false;     // input = [basis, src[Z_s], tgt[Z_t]]
  std::vector<double> src, tgt;   // [n_el, width]
  int64_t pair_w = 0;
  std::vector<float> srcf, tgtf;
};

enum Basis { BASIS_BESSEL = 0, BASIS_GAUSSIAN = 1, BASIS_CHEBYSHEV = 2 };
enum Transform { TRANSFORM_NONE = 0, TRANSFORM_AGNESI = 1, TRANSFORM_SOFT = 2 };

// The packed-weight kernel of the linear layers (linear_kernel.hpp) for the last layer of the blocked exact
// MLP. radial.cpp, a CPU engine source, registers it when the module is loaded; builds without that source
// (the HIP host, the native test harnesses) leave it empty and the layer runs through blas::gemm.
typedef std::vector<real, AlignedAlloc<real>> RexPacked;
struct RexKernel {
  void (*pack)(const real* W, int64_t K, int64_t n, RexPacked& out) = nullptr;  // W [K, n] row-major
  // C [m, n] = X [m, K] P, every element one sum over k = 0..K-1 in order, whatever the rows of the call
  void (*gemm)(const real* P, int64_t K, const real* X, int64_t ldx, int64_t m, int64_t n, real* C,
               int64_t ldc) = nullptr;
  bool dflt = false;  // on by default in this ISA build (TM_REX_KERNEL=0 / 1 forces)
  // A layer's bias, LayerNorm and activation for n rows with the activation through act_eval, for the hidden
  // layers of the blocked path (RadialOp::rex_layer_v). Registered by radial.cpp too, so that the GPU hosts, which
  // compile this header but never run the op's forward, see the same inline functions as the CPU sources.
  void (*act_layer)(const Layer& L, int64_t n, real* zv, int64_t ldv, real* zd, int64_t ldd) = nullptr;
};
inline RexKernel& rex_kernel() {
  static RexKernel k;
  return k;
}

struct RadialOp : Op, RadialFn {
  int basis = BASIS_BESSEL;
  std::vector<double> bw;  // bessel frequencies / gaussian centres
  double prefactor = 1, gcoeff = 0;
  int64_t n_basis = 0;
  int cut_p;
  double cut_rmax;
  int transform;
  double tq = 0, tp = 0, ta = 0, talpha = 0;
  std::vector<double> radii;
  bool apply_cutoff;
  std::vector<Group> groups;
  int64_t n_out;
  int64_t max_width = 0;
  int64_t hidden_width = 0;  // widest layer input (the batched evaluation's scratch width)
  bool pair_dependent = false;  // any group with element-pair inputs

  // spline tables: [0, r_max) is split into kSeg equal segments, each with its
  // own power-of-two number of uniform intervals (adaptive knot density: the
  // trained radial MLPs are far rougher at short range than near r_max).
  static constexpr int kSeg = 32;
  // the CPU exact MLP's cost in the fallback notice, text only (CUDA replaces this part of the message with its own,
  // found by this text up to the next ')', so it holds none)
  static constexpr const char* kExactCostCpu = "about 1.8-2.3x on MACE-OMAT-0 medium on the CPU";
  bool use_spline = false;
  int64_t n_int = 0;                 // total intervals per table
  double seg_len = 0, inv_seg_len = 0;
  int64_t seg_start[kSeg + 1] = {};  // first interval of each segment
  int32_t seg_n[kSeg] = {};          // intervals in each segment
  double seg_inv_h[kSeg] = {};
  // Match CPU feature precision. CUDA can request float-rounded coefficients
  // in the double host copy before converting them on upload.
  // Non-initialising resize: the table build's parallel fill tasks write (and first-touch) every entry, instead of
  // one thread zeroing up to 1.8 GB first (TM_TABLE_PAR=0 zeroes, A/B). AlignedAlloc (turbomace/aligned_alloc.hpp):
  // 64-byte aligned memory; TM_ALIGN=0: plain.
  std::vector<real, AlignedAlloc<real, true>> table;  // [n_tables][n_int][4][n_out]
  // Packed fp64 CPU table (TM_SPLINE_PACK=0: the double table above, as main). The rows of `table` are
  // [A, B, C, D] in the interval's own variable t = (r - r_i) / h, so B, C and D already carry the factors h, h^2
  // and h^3. The fp64 CPU engine (prepare() only; the GPU backends call prepare_tables and keep `table`) builds
  // its rows with C and D rounded to float (prepare_tables' hi_float: the grid search and the stored-table error
  // both measure that rounding) and stores each row in `packed` as [double A][double B][float C][float D] (24 bytes
  // per column instead of 32). The per-pair build writes the packed rows during its fill and never holds `table`
  // (a rebuild for a larger element set copies the packed rows it keeps); TM_TABLE_PACK_FILL=0 fills `table`
  // first and packs it after, as before. Packing is lossless (unpack_table gives the same `table` back), so the
  // values, and every result, are the same either way. B stays double: its float rounding is a relative 6e-8 of dR/dr
  // at every knot, which used up most of the default spline_tol (MACE-OMAT-0 medium: 1.04e-7 > 1e-7); C and D are
  // O(h^2) and O(h^3), so their rounding is far below the tolerance. When the stored-table error with float C, D
  // still exceeds spline_tol, the table is rebuilt in double and pack_notice says so.
  std::vector<unsigned char, AlignedAlloc<unsigned char, true>> packed;
  // Float rows in a buffer of the caller (Metal): when set, prepare_tables asks it for room for n floats and writes the
  // rows there as [n_out][coefficient] with store_float, and `table` stays empty. The buffer of the last build
  // (float_rows) must stay valid during the next one, which copies the rows it keeps from it.
  std::function<float*(int64_t n)> float_buffer;
  const float* float_rows = nullptr;
  int64_t packed_stride = 0;  // bytes per packed row (0: no packed copy, spline_eval reads `table`)
  int64_t packed_rows = 0;
  bool hi_float_used = false;   // the last prepare_tables rounded C and D to float
  std::string pack_notice;      // the packed table was refused: its rounding exceeds spline_tol
  // read at every table build (not once per process), so a test can build a CPU reference with the double table of
  // the GPU backends beside packed engines in the same process
  static bool spline_pack_enabled() {
    return env_on_prefix("TM_SPLINE_PACK");
  }
  static int64_t packed_row_bytes(int64_t n_out) { return (24 * n_out + 63) / 64 * 64; }  // rows 64-byte aligned
  // one row [A, B, C, D] (C, D float values) to its packed form and back, both exact
  static void pack_row(const real* src, int64_t n_out, int64_t stride, unsigned char* p) {
    double* AB = reinterpret_cast<double*>(p);
    float* F = reinterpret_cast<float*>(p + 16 * n_out);
    for (int64_t c = 0; c < 2 * n_out; ++c) AB[c] = double(src[c]);
    for (int64_t c = 0; c < 2 * n_out; ++c) F[c] = float(src[2 * n_out + c]);  // exact: rounded to float already
    std::memset(p + 24 * n_out, 0, size_t(stride - 24 * n_out));
  }
  static void unpack_row(const unsigned char* p, int64_t n_out, real* dst) {
    const double* AB = reinterpret_cast<const double*>(p);
    const float* F = reinterpret_cast<const float*>(p + 16 * n_out);
    for (int64_t c = 0; c < 2 * n_out; ++c) dst[c] = real(AB[c]);
    for (int64_t c = 0; c < 2 * n_out; ++c) dst[2 * n_out + c] = real(F[c]);
  }
  void drop_packed() {
    std::decay_t<decltype(packed)>().swap(packed);
    packed_stride = packed_rows = 0;
  }
  // The packed copy of a filled `table` (TM_TABLE_PACK_FILL=0, and the transformed-distance table). By
  // default the per-pair build writes the packed rows during its fill and never holds the double table.
  void build_packed() {
    drop_packed();
    if (!use_spline || table.empty() || n_out <= 0) return;
    packed_rows = int64_t(table.size()) / (4 * n_out);
    packed_stride = packed_row_bytes(n_out);
    packed.resize(size_t(packed_rows * packed_stride));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < packed_rows; ++q)
      pack_row(table.data() + size_t(q) * 4 * size_t(n_out), n_out, packed_stride,
               packed.data() + size_t(q) * size_t(packed_stride));
    std::decay_t<decltype(table)>().swap(table);
  }
  // the double table back from the packed copy (lossless)
  void unpack_table() {
    if (!packed_stride) return;
    table.resize(size_t(packed_rows * 4 * n_out));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < packed_rows; ++q)
      unpack_row(packed.data() + size_t(q) * size_t(packed_stride), n_out, table.data() + size_t(q) * 4 * size_t(n_out));
    drop_packed();
  }
  // Interleaved fp32 CPU table (TM_SPLINE_ILV=0: `table` as before). `table` keeps the four coefficient arrays of
  // a row n_out apart ([4][n_out]), so a column slice is read from four streams 4 n_out bytes apart, and the conv's
  // forward slows with the table's total width (jobs 5988584: 1792 against 1344 columns, same columns read). The
  // interleaved row holds the columns in chunks of kIlvQ, each chunk [4][kIlvQ] (one 64-byte line per coefficient),
  // so the coefficients of a column sit 64 bytes apart. The values are the same floats and spline_eval and the tiled
  // kernel evaluate the same expression, so results are bit-identical to `table`. Built at the end of prepare(),
  // undone at its start (the table build and its cache read `table`).
  // Each group's columns start a new chunk: column c sits in slot ilv_slot[c] of the row, so that the tiled conv,
  // which reads whole vectors from an instruction's first column, keeps its kernel when a group starts off a multiple
  // of 16 (MACE-MPA-0: one-column density groups at 512 and 1793 put the layer-2 group at 513). Where every group
  // starts on a multiple of 16 the slots are the columns.
  static constexpr int64_t kIlvQ = 16;
  std::vector<real, AlignedAlloc<real, true>> ilv;
  int64_t ilv_stride = 0;  // reals per interleaved row (0: none, spline_eval reads `table`)
  int64_t ilv_rows = 0;
  std::vector<int64_t> ilv_slot;  // [n_out] column -> slot in the interleaved row
  std::vector<int32_t> ilv_run;   // [n_out] columns from c on in consecutive slots of one chunk
  static bool spline_ilv_enabled() { return env_on_prefix("TM_SPLINE_ILV"); }
  int64_t ilv_at(int64_t c, int k) const {
    const int64_t s = ilv_slot[size_t(c)];
    return (s / kIlvQ * 4 + k) * kIlvQ + s % kIlvQ;
  }
  // the slots: the groups in column order, each from a multiple of kIlvQ; columns outside every group after them.
  // TM_SPLINE_ILV_PAD=0: the slots are the columns, as before.
  int64_t build_ilv_slots() {
    ilv_slot.assign(size_t(n_out), -1);
    int64_t s = 0;
    if (env_on_prefix("TM_SPLINE_ILV_PAD")) {
      std::vector<std::pair<int64_t, int64_t>> spans;
      for (const Group& G : groups)
        if (G.ncol > 0 && G.col >= 0 && G.col + G.ncol <= n_out) spans.push_back({G.col, G.ncol});
      std::sort(spans.begin(), spans.end());
      for (const auto& [c0, nc] : spans) {
        s = (s + kIlvQ - 1) / kIlvQ * kIlvQ;
        for (int64_t c = c0; c < c0 + nc; ++c)
          if (ilv_slot[size_t(c)] < 0) ilv_slot[size_t(c)] = s++;
      }
    }
    for (int64_t c = 0; c < n_out; ++c)
      if (ilv_slot[size_t(c)] < 0) ilv_slot[size_t(c)] = s++;
    ilv_run.assign(size_t(n_out), 1);
    for (int64_t c = n_out - 2; c >= 0; --c) {
      const int64_t sc = ilv_slot[size_t(c)];
      if (ilv_slot[size_t(c + 1)] == sc + 1 && (sc + 1) % kIlvQ != 0) ilv_run[size_t(c)] = ilv_run[size_t(c + 1)] + 1;
    }
    return s;
  }
  void build_ilv() {
    unpack_ilv();
    if (!std::is_same_v<real, float> || !use_spline || xtab || table.empty() || n_out <= 0) return;
    ilv_rows = int64_t(table.size()) / (4 * n_out);
    const int64_t slots = build_ilv_slots();
    ilv_stride = (slots + kIlvQ - 1) / kIlvQ * 4 * kIlvQ;
    ilv.assign(size_t(ilv_rows * ilv_stride), real(0));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < ilv_rows; ++q) {
      const real* src = table.data() + size_t(q) * 4 * size_t(n_out);
      real* dst = ilv.data() + size_t(q) * size_t(ilv_stride);
      for (int k = 0; k < 4; ++k)
        for (int64_t c = 0; c < n_out; ++c) dst[ilv_at(c, k)] = src[k * n_out + c];
    }
    std::decay_t<decltype(table)>().swap(table);
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "radial: interleaved fp32 rows, %lld rows x %lld reals, %lld slots for %lld columns (base mod 64 = %d)\n",
              (long long)ilv_rows, (long long)ilv_stride, (long long)slots, (long long)n_out,
              int(reinterpret_cast<uintptr_t>(ilv.data()) % 64));
  }
  // Shared rows (Engine::adopt_tables): spline_eval and spline_row read the active rows (`packed` when packed_stride,
  // else `ilv` when ilv_stride, else `table`) at ext_rows when set, an identical copy the caller keeps alive, and the
  // active vector is then empty. share_restore copies them back (prepare() starts with it). The transformed-distance
  // table (xtab) is not shared.
  const unsigned char* ext_rows = nullptr;
  size_t ext_bytes = 0;
  const unsigned char* active_rows(size_t* n) const {
    if constexpr (std::is_same_v<real, double>)
      if (packed_stride) return *n = packed.size(), packed.data();
    if (ilv_stride) return *n = ilv.size() * sizeof(real), reinterpret_cast<const unsigned char*>(ilv.data());
    return *n = table.size() * sizeof(real), reinterpret_cast<const unsigned char*>(table.data());
  }
  const unsigned char* packed_rd() const { return ext_rows ? ext_rows : packed.data(); }
  const real* ilv_rd() const { return ext_rows ? reinterpret_cast<const real*>(ext_rows) : ilv.data(); }
  const real* table_rd() const { return ext_rows ? reinterpret_cast<const real*>(ext_rows) : table.data(); }
  const char* radial_mode(size_t& bytes) const override {
    bytes = 0;
    if (!use_spline) return "exact";
    if (ext_rows)
      bytes = ext_bytes;
    else
      active_rows(&bytes);
    return bspl ? "bspline" : xtab ? "xtable" : "cubic";
  }
  size_t table_rows(const void** p) const override {
    if (!use_spline || xtab) return 0;
    if (ext_rows) return *p = ext_rows, ext_bytes;
    size_t n = 0;
    *p = active_rows(&n);
    return n;
  }
  bool adopt_table_rows(const void* p, size_t n) override {
    if (!use_spline || xtab || ext_rows || !p) return false;
    size_t m = 0;
    const unsigned char* own = active_rows(&m);
    if (m == 0 || m != n || std::memcmp(own, p, n) != 0) return false;
    ext_rows = static_cast<const unsigned char*>(p);
    ext_bytes = n;
    bool done = false;
    if constexpr (std::is_same_v<real, double>)
      if (packed_stride) std::decay_t<decltype(packed)>().swap(packed), done = true;
    if (!done && ilv_stride) std::decay_t<decltype(ilv)>().swap(ilv), done = true;
    if (!done) std::decay_t<decltype(table)>().swap(table);
    return true;
  }
  void share_restore() {
    if (!ext_rows) return;
    bool done = false;
    if constexpr (std::is_same_v<real, double>)
      if (packed_stride) packed.resize(ext_bytes), std::memcpy(packed.data(), ext_rows, ext_bytes), done = true;
    if (!done && ilv_stride)
      ilv.resize(ext_bytes / sizeof(real)), std::memcpy(ilv.data(), ext_rows, ext_bytes), done = true;
    if (!done) table.resize(ext_bytes / sizeof(real)), std::memcpy(table.data(), ext_rows, ext_bytes);
    ext_rows = nullptr;
    ext_bytes = 0;
  }
  void unpack_ilv() {
    if (!ilv_stride) return;
    table.resize(size_t(ilv_rows * 4 * n_out));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < ilv_rows; ++q) {
      const real* src = ilv.data() + size_t(q) * size_t(ilv_stride);
      real* dst = table.data() + size_t(q) * 4 * size_t(n_out);
      for (int k = 0; k < 4; ++k)
        for (int64_t c = 0; c < n_out; ++c) dst[k * n_out + c] = src[ilv_at(c, k)];
    }
    std::decay_t<decltype(ilv)>().swap(ilv);
    ilv_stride = ilv_rows = 0;
  }
  // TM_TABLE_PACK_FILL=0 (A/B): the fp64 CPU build fills the double table, then packs it (both are held for a
  // moment) and unpacks it again before a rebuild for a larger element set, as before. Read at every table build.
  static bool pack_fill_enabled() { return env_on("TM_TABLE_PACK_FILL"); }
  std::vector<int32_t> pair_table;   // [n_el*n_el] -> table id (or -1)
  int n_el = 0;
  // Without element-pair inputs the MLP sees a pair only through the transform, which depends on radii[s] + radii[t].
  // pair_source(n)[s * n + t] is the pair whose radii the table of (s, t) is built from: the first pair of the model
  // with the same sum, so that pairs with one sum share one table (TM_PAIR_DEDUP=0: one table per unordered pair, for
  // A/B). Sums are compared to 2^-40 A: 1.32 + 0.66 and 1.22 + 0.76 A differ in their last bit and are one sum. Taken
  // over all elements of the model, present or not, so a table does not depend on the elements seen before.
  std::vector<int32_t> pair_source(int n) const {
    const bool dedup = env_on("TM_PAIR_DEDUP");
    std::vector<int32_t> source(size_t(n) * n);
    std::unordered_map<int64_t, int32_t> first;
    for (int s = 0; s < n; ++s)
      for (int t = s; t < n; ++t) {
        int32_t id = int32_t(s * n + t);
        if (dedup) {
          const double sum = (radii[size_t(s)] + radii[size_t(t)]) * 0x1p40;
          if (std::abs(sum) < 0x1p62) id = first.emplace(int64_t(std::nearbyint(sum)), id).first->second;
        }
        source[size_t(s) * n + t] = source[size_t(t) * n + s] = id;  // symmetric transform
      }
    return source;
  }
  // Per-pair grids (CPU/CUDA, TM_PAIR_GRID=0 disables; Metal keeps the shared grid): with several tables each
  // table chooses its own interval count per segment instead of the maximum over all pairs (the Agnesi and Soft
  // transforms move the rough short-range part of every pair to its own r0). Rows of table p, segment g start
  // at pseg_start[p * (nsp + 1) + g] (absolute, so n_int is then the total row count of all tables). The
  // per-pair grids use nsp segments (TM_PAIR_SEGS, default 128) of length pseg_len: the short-range part
  // needs up to ~1000 intervals per 0.19 A segment, the tail 12-32, so finer segments follow it more closely.
  bool per_pair = false;
  int nsp = kSeg;
  double pseg_len = 0, inv_pseg_len = 0;
  std::vector<int64_t> pseg_start;  // [P][nsp + 1]
  std::vector<int32_t> pseg_n;      // [P][nsp]
  std::vector<double> pseg_inv_h;   // [P][nsp]
  // the same per ordered element pair (s * n_el + t) and segment, packed in one 16-byte record: CUDA's locate
  // reads it with one load and skips the dependent pair_table load. Absent pairs: n = 1, start = 0.
  struct PairSeg {
    double inv_h;
    int32_t start, n;
  };
  std::vector<PairSeg> pseg_rec;  // [n_el * n_el][nsp]
  // One table in the transformed distance (CPU only). With apply_cutoff=False and no element-pair inputs,
  // R_st(r) = G(x_st(r)) cut(r): the MLP and its post-function G are the same for every pair, which enters only
  // through the distance transform x_st. So one table of G over the x range of the present pairs serves every pair,
  // and eval forms R = G cut and dR/dr = G' x' cut + G cut' per edge. It is 20-35x smaller than the per-pair tables
  // but up to 20% slower per call (the transform per edge and consumer, worst for the one-column density sums, and no
  // in-place rows for the conv), so by default it replaces only the exact-MLP fallback of
  // per-pair tables over the memory budget. Layout: the per-pair fields with
  // one table (per_pair, table 0) in u = x - xt0, segments of pseg_len. The GPU backends keep the per-pair tables.
  bool xtab = false;
  double xt0 = 0;
  std::string xtab_notice;  // the x-table replaced per-pair tables over the budget
  // TM_XTABLE: unset = over the budget only, 1 = always where it applies, 0 = never. Read at every table build, so a
  // test can compare both kinds of table in one process.
  static int xtable_mode() {
    const char* v = std::getenv("TM_XTABLE");
    if (!v || !*v) return -1;
    return std::string(v) == "0" ? 0 : 1;
  }
  bool xtable_eligible() const {
    return !pair_dependent && transform != TRANSFORM_NONE && !apply_cutoff && !groups.empty();
  }
  // Quintic B-spline tables (../common/bspline_grid.hpp): `table` holds the coefficients c of every row, one number
  // per column in fp64, and in fp32 also the differences D of successive rows, [c][D] with bs_pitch columns each. The
  // polynomial of an interval reads six rows from its own on. The per-pair fields (per_pair, nsp, pseg_*) locate a
  // distance as for the cubic tables. 8 (fp32) to 12 (packed fp64) times smaller than the cubic tables at the same
  // tolerance, with 24 and 48 instead of 16 and 24 bytes read per column.
  bool bspl = false;
  int64_t bs_pitch = 0, bs_stride = 0;  // columns of c with padding; reals per row
  std::string bspl_notice;              // the B-spline tables replaced cubic tables over the budget
  bspline::Build bs_build;              // the grids of the rows held, for a build with more elements
  // TM_BSPLINE: 1 = always, 0 = never; unset (-1) = on the CPU the tables of choice (prepare), on CUDA in place of
  // cubic tables over the memory budget. Read at every table build, so a test can compare both kinds in one process.
  static int bspline_mode() {
    const char* v = std::getenv("TM_BSPLINE");
    if (!v || !*v) return -1;
    return std::string(v) == "0" ? 0 : 1;
  }
  // What the last per-pair table build left behind (CPU): one entry per table with its grid, errors, column
  // maxima and rows. A later build for a larger element set reuses the entries of the pairs it already has when
  // every input of their grids is unchanged (the stored column scale, tolerance, rmin, precision), so only the new
  // pairs are searched and filled; the old rows are copied to their place in the new layout (TM_TABLE_INCR=0: always
  // rebuild everything).
  struct TableCacheEntry {
    int64_t a = 0, b = 0;  // pair key: (sender, receiver), or the bits of the radius sum (b = -1)
    std::vector<int32_t> nseg;
    std::vector<uint8_t> capped;
    std::vector<double> fail_min;  // per segment: smallest error among the levels that failed (at the stored scale)
    std::vector<double> cm;        // raw column maxima of |R| over the sampled radii
    std::vector<double> seg_sc;    // [segment][column]: largest stored-table difference measured, unscaled
    int64_t row0 = 0, rows = 0;    // first row and row count in `table`
  };
  struct TableCache {
    bool valid = false, store_float = false, hi_float = false, fine_steps = false, quintic = false;
    bool packed = false;  // the rows are in `packed` (pack_rows), else in `table` or
    bool floats = false;  // in the caller's float_rows
    double tol = 0, rmin = 0;
    int NS = 0;
    int64_t n_out = 0;
    int64_t rows = 0;     // rows of all tables
    std::vector<double> colmax;  // the column scales the grids were chosen with
    std::vector<TableCacheEntry> entries;
  } table_cache;
  std::string fallback_notice;  // set when the spline tables were dropped for the exact MLP
  std::string accuracy_notice;  // interpolation target not met at the interval cap
  std::string storage_notice;   // sampled error exceeds the target after coefficient storage
  bool quiet = false;           // prepare() says nothing: the caller looks at as_asked() (last_hidden)
  const char* label() const { return quiet ? "radial (hidden layer)" : "radial"; }  // in TM_DEBUG

  RadialOp(const Params& p) {
    basis = int(p.i("basis"));
    if (basis == BASIS_BESSEL) {
      bw = p.reals("basis_w");
      prefactor = p.f("prefactor");
      n_basis = int64_t(bw.size());
    } else if (basis == BASIS_GAUSSIAN) {
      bw = p.reals("basis_w");
      gcoeff = p.f("gcoeff");
      n_basis = int64_t(bw.size());
    } else {
      n_basis = p.i("n_basis");
    }
    cut_p = int(p.i("cutoff_p"));
    cut_rmax = p.f("cutoff_rmax");
    transform = int(p.i("transform"));
    if (transform == TRANSFORM_AGNESI) {
      tq = p.f("t_q");
      tp = p.f("t_p");
      ta = p.f("t_a");
    } else if (transform == TRANSFORM_SOFT) {
      talpha = p.f("t_alpha");
    }
    if (transform != TRANSFORM_NONE) radii = p.reals("radii");
    apply_cutoff = p.i("apply_cutoff") != 0;
    n_out = p.i("n_out");
    // per group: n_layers, post, col, ncol, pair_inputs
    const auto& gi = p.ints("groups");
    const auto& acts = p.ints("acts");      // per layer: fn (-1 none)
    const auto& csts = p.reals("csts");
    const auto& flags = p.ints("lflags");   // per layer: has_bias, has_ln
    const auto& eps = p.reals("ln_eps");    // per layer
    size_t li = 0;
    for (size_t g = 0; g < gi.size() / 5; ++g) {
      Group G;
      const int nl = int(gi[5 * g]);
      G.post = int(gi[5 * g + 1]);
      G.col = gi[5 * g + 2];
      G.ncol = gi[5 * g + 3];
      G.pair_inputs = gi[5 * g + 4] != 0;
      const std::string gs = "g" + std::to_string(g);
      if (G.pair_inputs) {
        G.src = p.reals(gs + "_src");
        G.tgt = p.reals(gs + "_tgt");
        G.pair_w = p.shape.at(gs + "_src")[1];
        G.srcf.assign(G.src.begin(), G.src.end());
        G.tgtf.assign(G.tgt.begin(), G.tgt.end());
        pair_dependent = true;
      }
      for (int j = 0; j < nl; ++j, ++li) {
        Layer L;
        const std::string js = std::to_string(j);
        L.W = p.reals(gs + "_w" + js);
        const auto& sh = p.shape.at(gs + "_w" + js);
        L.n_in = sh[0];
        L.n_out = sh[1];
        L.act = int(acts[li]);
        L.cst = csts[li];
        if (flags[2 * li]) L.b = p.reals(gs + "_b" + js);
        if (flags[2 * li + 1]) {
          L.ln_g = p.reals(gs + "_lng" + js);
          L.ln_b = p.reals(gs + "_lnb" + js);
          L.ln_eps = eps[li];
        }
        max_width = std::max({max_width, L.n_in, L.n_out});
        if (j + 1 < nl) hidden_width = std::max(hidden_width, L.n_out);
        L.Wf.assign(L.W.begin(), L.W.end());
        L.bf.assign(L.b.begin(), L.b.end());
        L.ln_gf.assign(L.ln_g.begin(), L.ln_g.end());
        L.ln_bf.assign(L.ln_b.begin(), L.ln_b.end());
        G.layers.push_back(std::move(L));
      }
      groups.push_back(std::move(G));
    }
    max_width = std::max(max_width, n_basis);
    for (const auto& G : groups) max_width = std::max(max_width, n_basis + 2 * G.pair_w);
    hidden_width = std::max(hidden_width, n_basis);
    for (const auto& G : groups) {
      hidden_width = std::max(hidden_width, n_basis + 2 * G.pair_w);
      if (!G.layers.empty() && G.layers.back().n_out != G.ncol)  // not written straight into the output
        hidden_width = std::max(hidden_width, G.layers.back().n_out);
    }
  }
  // Whether prepare() built the tables it was asked for: within the memory budget, and with an interpolation error within
  // the tolerance. Rounding may add more to float32 tables (storage_notice).
  bool as_asked() const {
    return use_spline && fallback_notice.empty() && xtab_notice.empty() && accuracy_notice.empty();
  }
  // The values that the last layer of the group with columns [col, col + ncol) multiplies, as a radial function of its
  // own, and that layer's weights [n_out, ncol]. Null where the group's columns are not such a product.
  std::unique_ptr<RadialOp> last_hidden(int64_t col, int64_t ncol, std::vector<double>& weights) const {
    for (const Group& G : groups) {
      if (G.col != col || G.ncol != ncol) continue;
      if (G.post != 0 || G.layers.size() < 2) return nullptr;
      const Layer& L = G.layers.back();
      if (L.act >= 0 || !L.b.empty() || !L.ln_g.empty() || L.n_out != ncol) return nullptr;
      weights = L.W;
      return std::unique_ptr<RadialOp>(new RadialOp(*this, G));
    }
    return nullptr;
  }

 private:
  RadialOp(const RadialOp& of, const Group& G)
      : basis(of.basis), bw(of.bw), prefactor(of.prefactor), gcoeff(of.gcoeff), n_basis(of.n_basis), cut_p(of.cut_p),
        cut_rmax(of.cut_rmax), transform(of.transform), tq(of.tq), tp(of.tp), ta(of.ta), talpha(of.talpha),
        radii(of.radii), apply_cutoff(of.apply_cutoff), groups{G}, pair_dependent(G.pair_inputs) {
    groups[0].layers.pop_back();
    groups[0].col = 0;
    n_out = groups[0].ncol = groups[0].layers.back().n_out;
    hidden_width = max_width = n_basis + 2 * G.pair_w;
    for (const Layer& L : groups[0].layers) max_width = hidden_width = std::max({hidden_width, L.n_in, L.n_out});
  }

 public:
  std::string name() const override { return "radial"; }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;  // never materialised
    v.provider = static_cast<RadialFn*>(this);
  }

  // transformed distance x(r) and dx/dr
  void transformed(double r, int s, int t, double& x, double& dx) const {
    x = r;
    dx = 1;
    if (transform == TRANSFORM_AGNESI) {
      const double r0 = 0.5 * (radii[s] + radii[t]);
      const double u = r / r0;
      const double A = ta * std::pow(u, tq), B = 1 + std::pow(u, tq - tp);
      const double dA = ta * tq * std::pow(u, tq - 1) / r0;
      const double dB = (tq - tp) * std::pow(u, tq - tp - 1) / r0;
      const double f = A / B, df = (dA * B - A * dB) / (B * B);
      x = 1 / (1 + f);
      dx = -df * x * x;
    } else if (transform == TRANSFORM_SOFT) {
      const double r0 = radii[s] + radii[t];
      const double p0 = 0.75 * r0, p1 = (4.0 / 3.0) * r0, m = 0.5 * (p0 + p1);
      const double al = talpha / (p1 - p0);
      const double th = std::tanh(al * (r - m));
      const double sx = 0.5 * (1 + th);
      x = p0 + (r - p0) * sx;
      dx = sx + (r - p0) * 0.5 * al * (1 - th * th);
    }
  }

  // basis values and d/dx at x
  void basis_eval(double x, double* b, double* db) const {
    if (basis == BASIS_BESSEL) {
      for (int64_t k = 0; k < n_basis; ++k) {
        const double wx = bw[k] * x;
        if (std::abs(wx) < 1e-6) {
          b[k] = prefactor * bw[k] * (1 - wx * wx / 6);
          db[k] = prefactor * bw[k] * (-bw[k] * wx / 3);
        } else {
          b[k] = prefactor * std::sin(wx) / x;
          db[k] = prefactor * (bw[k] * std::cos(wx) * x - std::sin(wx)) / (x * x);
        }
      }
    } else if (basis == BASIS_GAUSSIAN) {
      for (int64_t k = 0; k < n_basis; ++k) {
        const double d = x - bw[k];
        b[k] = std::exp(gcoeff * d * d);
        db[k] = 2 * gcoeff * d * b[k];
      }
    } else {  // Chebyshev T_n(x), n = 1..N; dT_n/dx = n U_{n-1}(x)
      double T0 = 1, T1 = x, U0 = 1, U1 = 2 * x;
      for (int64_t n = 1; n <= n_basis; ++n) {
        b[n - 1] = T1;
        db[n - 1] = double(n) * U0;
        const double T2 = 2 * x * T1 - T0, U2 = 2 * x * U1 - U0;
        T0 = T1;
        T1 = T2;
        U0 = U1;
        U1 = U2;
      }
    }
  }

  // ------------------------------------------------------------ exact
  // value and d/dr of all n_out columns at distance r for species (s, t)
  void exact(double r, int s, int t, double* out, double* dout) const {
    const size_t W = size_t(max_width);
    thread_local std::vector<double> h0, d0, h1, d1, hz, dz;  // no allocation per call
    for (auto* v : {&h0, &d0, &h1, &d1, &hz, &dz})
      if (v->size() < W) v->resize(W);
    double cut, dcut;
    poly_cutoff(r, cut_rmax, cut_p, cut, dcut);
    double x, dx;
    transformed(r, s, t, x, dx);
    const int64_t nb = n_basis;
    basis_eval(x, h0.data(), d0.data());
    for (int64_t k = 0; k < nb; ++k) {
      const double b = h0[k], db = d0[k] * dx;
      if (apply_cutoff) {
        h0[k] = b * cut;
        d0[k] = db * cut + b * dcut;
      } else {
        h0[k] = b;
        d0[k] = db;
      }
    }
    for (const Group& G : groups) {
      int64_t w = nb;
      std::copy(h0.begin(), h0.begin() + nb, h1.begin());
      std::copy(d0.begin(), d0.begin() + nb, d1.begin());
      if (G.pair_inputs) {  // constant in r
        for (int64_t k = 0; k < G.pair_w; ++k) {
          h1[w + k] = G.src[s * G.pair_w + k];
          h1[w + G.pair_w + k] = G.tgt[t * G.pair_w + k];
          d1[w + k] = d1[w + G.pair_w + k] = 0;
        }
        w += 2 * G.pair_w;
      }
      for (const Layer& L : G.layers) {
        for (int64_t o = 0; o < L.n_out; ++o) {
          hz[o] = L.b.empty() ? 0 : L.b[o];
          dz[o] = 0;
        }
        for (int64_t i = 0; i < w; ++i) {
          const double a = h1[i], da = d1[i];
          const double* Wr = L.W.data() + i * L.n_out;
          for (int64_t o = 0; o < L.n_out; ++o) {
            hz[o] += a * Wr[o];
            dz[o] += da * Wr[o];
          }
        }
        if (!L.ln_g.empty()) {  // LayerNorm with its forward-mode derivative
          double mu = 0, dmu = 0;
          for (int64_t o = 0; o < L.n_out; ++o) {
            mu += hz[o];
            dmu += dz[o];
          }
          mu /= L.n_out;
          dmu /= L.n_out;
          double var = 0, cov = 0;
          for (int64_t o = 0; o < L.n_out; ++o) {
            var += (hz[o] - mu) * (hz[o] - mu);
            cov += (hz[o] - mu) * (dz[o] - dmu);
          }
          var /= L.n_out;
          cov /= L.n_out;
          const double inv = 1 / std::sqrt(var + L.ln_eps);
          for (int64_t o = 0; o < L.n_out; ++o) {
            const double xh = (hz[o] - mu) * inv;
            const double dxh = (dz[o] - dmu) * inv - xh * cov * inv * inv;
            hz[o] = xh * L.ln_g[o] + L.ln_b[o];
            dz[o] = dxh * L.ln_g[o];
          }
        }
        for (int64_t o = 0; o < L.n_out; ++o) {
          if (L.act >= 0) {
            h1[o] = L.cst * act_f(L.act, hz[o]);
            d1[o] = L.cst * act_df(L.act, hz[o]) * dz[o];
          } else {
            h1[o] = hz[o];
            d1[o] = dz[o];
          }
        }
        w = L.n_out;
      }
      for (int64_t o = 0; o < G.ncol; ++o) {
        double v = h1[o], dv = d1[o];
        if (G.post == 1) {
          const double tt = std::tanh(v * v);
          dv = (1 - tt * tt) * 2 * v * dv;
          v = tt;
        }
        if (!apply_cutoff) {
          dv = dv * cut + v * dcut;
          v = v * cut;
        }
        out[G.col + o] = v;
        if (dout) dout[G.col + o] = dv;
      }
    }
  }

  // ------------------------------------------------------------ batched exact
  // The radial MLP of exact() for n distances at once, in forward mode in r: a [2n, w] activation per layer
  // (values in rows [0, n), d/dr in rows [n, 2n); only the values when dout is null), so one GEMM per layer carries
  // both, and the last layer's GEMM writes straight into out/dout. Species of row i: sp[i * sst], tp[i * sst]
  // (sst = 0: one pair for every row). Rows with r >= cut_rmax are zero (inactive edges), as eval().
  // T = double for the spline tables (host setup is float64 in every build), T = real for materialised weights.
  template <class T>
  struct RexBuf {
    std::vector<T> X, Z;
    std::vector<double> bv, bd, cu, dcu;
  };
  template <class T>
  static const T* tp_(const std::vector<double>& d, const std::vector<float>& f) {
    if constexpr (std::is_same_v<T, double>) return d.data();
    else return f.data();
  }
  // bias, LayerNorm and activation of one layer with their forward-mode derivatives, in place on value rows zv
  // (stride ldv) and derivative rows zd (stride ldd; null: values only)
  template <class T>
  static void rex_layer(const Layer& L, int64_t n, T* zv, int64_t ldv, T* zd, int64_t ldd) {
    const int64_t wo = L.n_out;
    const T* b = L.b.empty() ? nullptr : tp_<T>(L.b, L.bf);
    const bool ln = !L.ln_g.empty();
    const T* lg = ln ? tp_<T>(L.ln_g, L.ln_gf) : nullptr;
    const T* lb = ln ? tp_<T>(L.ln_b, L.ln_bf) : nullptr;
    const T cst = T(L.cst), eps = T(L.ln_eps);
    for (int64_t i = 0; i < n; ++i) {
      T* z = zv + i * ldv;
      T* dz = zd ? zd + i * ldd : nullptr;
      if (b)
        for (int64_t o = 0; o < wo; ++o) z[o] += b[o];
      if (ln) {
        T mu = 0, dmu = 0;
        for (int64_t o = 0; o < wo; ++o) mu += z[o];
        mu /= T(wo);
        if (dz) {
          for (int64_t o = 0; o < wo; ++o) dmu += dz[o];
          dmu /= T(wo);
        }
        T var = 0, cov = 0;
        for (int64_t o = 0; o < wo; ++o) var += (z[o] - mu) * (z[o] - mu);
        if (dz)
          for (int64_t o = 0; o < wo; ++o) cov += (z[o] - mu) * (dz[o] - dmu);
        var /= T(wo);
        cov /= T(wo);
        const T inv = T(1) / std::sqrt(var + eps);
        for (int64_t o = 0; o < wo; ++o) {
          const T xh = (z[o] - mu) * inv;
          if (dz) dz[o] = ((dz[o] - dmu) * inv - xh * cov * inv * inv) * lg[o];
          z[o] = xh * lg[o] + lb[o];
        }
      }
      if (L.act == ACT_SILU && dz) {  // act_df and act_f with one exponential for both
        for (int64_t o = 0; o < wo; ++o) {
          const T x = z[o], q = T(1) + std::exp(-x), g = T(1) / q;
          dz[o] = cst * (g * (T(1) + x * (T(1) - g))) * dz[o];
          z[o] = cst * (x / q);
        }
      } else if (L.act >= 0) {
        if (dz)
          for (int64_t o = 0; o < wo; ++o) dz[o] = cst * act_df(L.act, z[o]) * dz[o];
        for (int64_t o = 0; o < wo; ++o) z[o] = cst * act_f(L.act, z[o]);
      }
    }
  }
  // OpenBLAS single-threaded (it is called from inside our parallel loops); gemm_rows sets this on first use
  static void blas_serial() {
    static const bool once = [] {
      blas::gemm_rows(false, 0, 0, 0, 1.0, static_cast<const double*>(nullptr), 1, nullptr, 1, 0.0,
                      static_cast<double*>(nullptr), 1);
      return true;
    }();
    (void)once;
  }
  template <class T>
  void exact_rows(int64_t n, const double* r, const int32_t* sp, const int32_t* tp, int64_t sst, T* out,
                  int64_t ldo, T* dout, int64_t ldd, RexBuf<T>& buf) const {
    if (n <= 0) return;
    const int64_t nb = n_basis, R = dout ? 2 * n : n;
    buf.bv.resize(size_t(n * nb));
    buf.bd.resize(size_t(n * nb));
    buf.cu.resize(size_t(n));
    buf.dcu.resize(size_t(n));
    for (int64_t i = 0; i < n; ++i) {
      double cut, dcut, x, dx;
      poly_cutoff(r[i], cut_rmax, cut_p, cut, dcut);
      transformed(r[i], sp[i * sst], tp[i * sst], x, dx);
      double* h0 = buf.bv.data() + i * nb;
      double* d0 = buf.bd.data() + i * nb;
      basis_eval(x, h0, d0);
      for (int64_t k = 0; k < nb; ++k) {
        const double b = h0[k], db = d0[k] * dx;
        if (apply_cutoff) {
          h0[k] = b * cut;
          d0[k] = db * cut + b * dcut;
        } else {
          d0[k] = db;
        }
      }
      buf.cu[size_t(i)] = cut;
      buf.dcu[size_t(i)] = dcut;
    }
    buf.X.resize(size_t(R * hidden_width));
    buf.Z.resize(size_t(R * hidden_width));
    for (const Group& G : groups) {
      int64_t w = nb + 2 * G.pair_w;
      T* x = buf.X.data();
      T* z = buf.Z.data();
      const T* src = G.pair_inputs ? tp_<T>(G.src, G.srcf) : nullptr;
      const T* tgt = G.pair_inputs ? tp_<T>(G.tgt, G.tgtf) : nullptr;
      for (int64_t i = 0; i < n; ++i) {
        T* h = x + i * w;
        for (int64_t k = 0; k < nb; ++k) h[k] = T(buf.bv[size_t(i * nb + k)]);
        if (G.pair_inputs)  // constant in r
          for (int64_t k = 0; k < G.pair_w; ++k) {
            h[nb + k] = src[sp[i * sst] * G.pair_w + k];
            h[nb + G.pair_w + k] = tgt[tp[i * sst] * G.pair_w + k];
          }
        if (dout) {
          T* d = x + (n + i) * w;
          for (int64_t k = 0; k < nb; ++k) d[k] = T(buf.bd[size_t(i * nb + k)]);
          for (int64_t k = nb; k < w; ++k) d[k] = T(0);
        }
      }
      T* ov = out + G.col;
      T* od = dout ? dout + G.col : nullptr;
      const size_t nl = G.layers.size();
      bool written = false;
      for (size_t j = 0; j < nl; ++j) {
        const Layer& L = G.layers[j];
        const int64_t wo = L.n_out;
        const T* Wp = tp_<T>(L.W, L.Wf);
        if (j + 1 == nl && wo == G.ncol) {  // last layer: straight into the output columns
          blas::gemm(false, false, n, wo, w, 1.0, x, w, Wp, wo, 0.0, ov, ldo);
          if (od) blas::gemm(false, false, n, wo, w, 1.0, x + n * w, w, Wp, wo, 0.0, od, ldd);
          rex_layer<T>(L, n, ov, ldo, od, ldd);
          written = true;
        } else {
          blas::gemm(false, false, R, wo, w, 1.0, x, w, Wp, wo, 0.0, z, wo);
          rex_layer<T>(L, n, z, wo, dout ? z + n * wo : nullptr, wo);
          std::swap(x, z);
          w = wo;
        }
      }
      if (!written)
        for (int64_t i = 0; i < n; ++i)
          for (int64_t o = 0; o < G.ncol; ++o) {
            ov[i * ldo + o] = x[i * w + o];
            if (od) od[i * ldd + o] = x[(n + i) * w + o];
          }
      // post tanh(x^2), the output cutoff (when the basis carries none), zero past the cutoff
      for (int64_t i = 0; i < n; ++i) {
        T* v = ov + i * ldo;
        T* dv = od ? od + i * ldd : nullptr;
        if (r[i] >= cut_rmax) {
          std::fill(v, v + G.ncol, T(0));
          if (dv) std::fill(dv, dv + G.ncol, T(0));
          continue;
        }
        if (G.post == 1)
          for (int64_t o = 0; o < G.ncol; ++o) {
            const T tt = std::tanh(v[o] * v[o]);
            if (dv) dv[o] = (1 - tt * tt) * 2 * v[o] * dv[o];
            v[o] = tt;
          }
        if (!apply_cutoff) {
          const T c = T(buf.cu[size_t(i)]), dc = T(buf.dcu[size_t(i)]);
          for (int64_t o = 0; o < G.ncol; ++o) {
            if (dv) dv[o] = dv[o] * c + v[o] * dc;
            v[o] = v[o] * c;
          }
        }
      }
    }
  }

  // ------------------------------------------------------------ spline tables
  bool partial_grid = false;
  bool covers_distances(const Graph& g) const override {
    if (!partial_grid || !use_spline || xtab) return true;
    for (int64_t e = 0; e < g.E; ++e) {
      const double r = g.r[e];
      if (r >= cut_rmax) continue;
      const int tab = pair_table[g.species[g.sender[e]] * n_el + g.species[g.receiver[e]]];
      const int seg = std::min(nsp - 1, int(r * inv_pseg_len));
      if (tab < 0 || !pseg_n[size_t(tab) * nsp + seg]) return false;
    }
    return true;
  }

  void prepare(Engine& eng, const Graph& g) override {
    partial_grid = false;
    // fp64: the packed table; fp32 stores float coefficients and reads `table` as before
    const bool pack = std::is_same_v<real, double> && spline_pack_enabled();
    // the per-pair build writes the packed rows itself and reuses packed rows of an earlier build; else
    // (TM_TABLE_PACK_FILL=0, TM_SPLINE_PACK=0) a rebuild reuses the rows of the double table
    const bool pack_rows = pack && pack_fill_enabled();
    share_restore();
    xtab = false;
    xtab_notice.clear();
    bspl_notice.clear();
    pack_notice.clear();
    fallback_notice.clear();
    constexpr bool fp32 = std::is_same_v<real, float>;
    // One table in the transformed distance where it serves every pair: forced by TM_XTABLE=1, else in place of the
    // exact MLP when the per-pair tables exceed the memory budget.
    const int xmode = eng.opt.spline && xtable_eligible() ? xtable_mode() : 0;
    // Quintic B-spline tables, unless TM_BSPLINE=0 or another switch asks for a table that only the cubic build has.
    // Cubic tables follow where they cannot reach the tolerance (a segment at its interval cap), not where they
    // exceed the budget: cubic tables would need several times more.
    const int bset = bspline_mode();
    const bool bfirst = eng.opt.spline && (bset == 1 || (bset == -1 && xmode != 1 && !eng.reachable_tables));
    if (!bfirst || !prepare_bspline(eng.n_elements, eng.opt, eng.present, eng.last_spline_error, fp32)) {
      if (bspl) drop_bspline();
      const std::string over_bspline = fallback_notice;
      if (xmode != 1 ||
          !prepare_xtable(eng.n_elements, eng.opt, eng.present, eng.last_spline_error, fp32, pack)) {
        if (over_bspline.empty()) {
          if (!pack_rows) unpack_table();
          unpack_ilv();
          prepare_tables(eng.n_elements, eng.opt, eng.present, eng.last_spline_error, fp32, pair_grid_enabled(), true,
                         pack, pack_rows, eng.reachable_tables ? &g : nullptr);
        } else {
          fallback_notice = over_bspline;
        }
        if (xmode == -1 && !use_spline && !fallback_notice.empty()) {  // over the budget
          const std::string over = fallback_notice;
          if (prepare_xtable(eng.n_elements, eng.opt, eng.present, eng.last_spline_error, fp32, pack)) {
            const size_t cut = over.find(": falling back");
            xtab_notice = over.substr(0, cut) +
                          ": using one table in the transformed distance for every element pair instead (TM_XTABLE), "
                          "smaller and slower per call than the per-pair tables, faster than the exact MLP.";
          } else {
            fallback_notice = over;
            use_spline = false;
          }
        }
      }
    }
    if (!bspl) {
      if (pack && hi_float_used && !packed_stride) build_packed();  // not packed during the fill
      if (spline_ilv_enabled()) build_ilv();
    }
    if (quiet) return;
    if (!fallback_notice.empty()) eng.notify(fallback_notice);
    if (!xtab_notice.empty()) eng.notify(xtab_notice);
    if (!bspl_notice.empty()) eng.notify(bspl_notice);
    if (!pack_notice.empty()) eng.notify(pack_notice);
    if (!accuracy_notice.empty()) eng.notify(accuracy_notice);
    if (!storage_notice.empty()) eng.notify(storage_notice);
  }

  static double scaled_error(double difference, double scale) {
    if (!std::isfinite(difference) || !std::isfinite(scale))
      return std::numeric_limits<double>::infinity();
    if (scale == 0) return difference == 0 ? 0 : std::numeric_limits<double>::infinity();
    return std::abs(difference) / scale;
  }

  // Build spline tables for the present elements (host). Returns via use_spline
  // whether tables are in use; err is max-accumulated.
  static int pair_segments() {
    const int n = int(env_int("TM_PAIR_SEGS", 128));
    return std::min(std::max(n, 1), 4096);
  }
  static bool pair_grid_enabled() {
    return env_on("TM_PAIR_GRID");
  }

  // quintic (Metal): rows of six power-basis coefficients [6][n_out] instead of the cubic's four. The polynomial of an
  // interval matches R and dR/dr at both ends and at its midpoint, so R and dR/dr are continuous as with the cubic.
  // stop_over_budget: end the search once the tables cannot fit the memory budget, for a caller that then tries another
  // table (no fallback_notice). The outcome is that of the whole search.
  // pack_rows (fp64 CPU with hi_float): write the rows straight into `packed` during the fill (no double table)
  void prepare_tables(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                      double& last_err, bool store_float = std::is_same_v<real, float>,
                      bool pair_grid = false, bool incremental = false, bool hi_float = false,
                      bool pack_rows = false, const Graph* reach = nullptr, bool quintic = false,
                      bool stop_over_budget = false);
#ifdef __CUDACC__
  __host__ __device__
#endif
  static void quintic_coefs(double y0, double ym, double y1, double m0, double mm, double m1, double* a) {
    a[0] = y0;
    a[1] = m0;
    a[2] = 16 * (ym - y0) + 7 * (y1 - y0) - 6 * m0 - 8 * mm - m1;
    a[3] = -32 * (ym - y0) - 34 * (y1 - y0) + 13 * m0 + 32 * mm + 5 * m1;
    a[4] = 16 * (ym - y0) + 52 * (y1 - y0) - 12 * m0 - 40 * mm - 8 * m1;
    a[5] = -24 * (y1 - y0) + 4 * m0 + 16 * mm + 4 * m1;
  }
  // value and d/dt of a quintic whose coefficients are s apart
  template <class T>
#ifdef __CUDACC__
  __host__ __device__
#endif
  static double quintic_val(const T* a, int64_t s, double t) {
    return a[0] + t * (a[s] + t * (a[2 * s] + t * (a[3 * s] + t * (a[4 * s] + t * a[5 * s]))));
  }
  template <class T>
#ifdef __CUDACC__
  __host__ __device__
#endif
  static double quintic_der(const T* a, int64_t s, double t) {
    return a[s] + t * (2 * a[2 * s] + t * (3 * a[3 * s] + t * (4 * a[4 * s] + t * 5 * a[5 * s])));
  }
  // The table of G in the transformed distance (xtab). False, with nothing kept, when it does not apply (fewer
  // than two distinct pair transforms), would exceed the memory budget, has a segment capped at 4096 intervals, or its
  // check in r exceeds 1.5x the tolerance: the caller then keeps (or builds) the per-pair tables or the exact fallback.
  bool prepare_xtable(int n_elements, const Options& opt, const std::vector<int32_t>& present, double& last_err,
                      bool store_float, bool hi_float);
  // The quintic B-spline tables of the present pairs (bspl). False, with nothing kept, when they would exceed the
  // memory budget or a segment would need more than bspline::kMaxPerSeg intervals. align: columns with padding are a
  // multiple of it (0: 64-byte rows).
  bool prepare_bspline(int n_elements, const Options& opt, const std::vector<int32_t>& present, double& last_err,
                       bool store_float, int64_t align = 0);
  bool build_bspline(int n_elements, const Options& opt, double tol, const std::vector<int32_t>& present,
                     double& last_err, bool store_float, int64_t align);
  void print_table_hash(double stored_err, int64_t rows, int64_t tables) const;
  static std::string storage_error(double err, double tol, bool store_float);  // storage_notice's text
  std::string over_budget(int64_t tables, int64_t bytes, int64_t budget, bool store_float) const;  // fallback_notice's
  // The fields that locate a distance in those tables, from their runs (P pairs, segments of length cut_rmax / NS)
  void set_bspline_grid(const std::vector<bspline::Run>& runs, int64_t P, int NS, int64_t pitch, int64_t stride);
  void drop_bspline() {  // or any other tables
    bspl = use_spline = false;
    bs_pitch = bs_stride = 0;
    bs_build = {};
    table_cache.valid = false;
    std::decay_t<decltype(table)>().swap(table);
    std::decay_t<decltype(ilv)>().swap(ilv);
    ilv_stride = ilv_rows = 0;
    drop_packed();
  }
  // The element pairs that need a table of their own, in order, and pair_table; keys: the identity of each table, for
  // the reuse of an earlier build
  void assign_pairs(const std::vector<int32_t>& pres, std::vector<std::pair<int, int>>& pairs,
                    std::vector<std::pair<int64_t, int64_t>>& keys);
  // G(x) and dG/dx of every column at n transformed distances (rows of out/dout, stride n_out): exact_rows without
  // the transform, the cutoff and the zero past r_max, for models without element-pair inputs
  void xg_rows(int64_t n, const double* xs, double* out, double* dout, RexBuf<double>& buf) const;

  // the row of table tab that holds r (r < cut_rmax), t = s - i in the interval's own variable (double), and 1 / h:
  // the steps of spline_eval below, for the conv's edge-tiled forward kernel (spline_eval keeps its own copy,
  // so its code is the code of main)
  inline void spline_locate(int tab, double r, int64_t& row, double& ts, double& inv_h) const {
    int sgi;
    double s;
    int64_t base, nseg_i;
    if (per_pair) {
      sgi = int(r * inv_pseg_len);
      if (sgi >= nsp) sgi = nsp - 1;
      const size_t k = size_t(tab) * nsp + sgi;
      inv_h = pseg_inv_h[k];
      base = pseg_start[k + tab];
      nseg_i = pseg_n[k];
      if (nseg_i == 0) throw std::logic_error("radial spline: uncovered distance segment");
      s = (r - sgi * pseg_len) * inv_h;
    } else {
      sgi = int(r * inv_seg_len);
      if (sgi >= kSeg) sgi = kSeg - 1;
      inv_h = seg_inv_h[sgi];
      base = int64_t(tab) * n_int + seg_start[sgi];
      nseg_i = seg_n[sgi];
      s = (r - sgi * seg_len) * inv_h;
    }
    int64_t i = int64_t(s);
    if (i >= nseg_i) i = nseg_i - 1;
    row = base + i;
    ts = s - double(i);
  }

  template <class O>
  inline void spline_eval(int tab, double r, int64_t col0, int64_t ncol, O* out, O* dout) const {
    if (r >= cut_rmax) {
      std::fill(out, out + ncol, O(0));
      if (dout) std::fill(dout, dout + ncol, O(0));
      return;
    }
    spline_at(tab, r, col0, ncol, out, dout);
  }
  // R and dR/dr of pair (s, t) at r from the table in the transformed distance: G and dG/dx at x_st(r),
  // then R = G cut and dR/dr = G' x' cut + G cut'
  template <class O>
  __attribute__((noinline)) void xspline_eval(int s, int t, double r, int64_t col0, int64_t ncol, O* out,
                                              O* dout) const {
    if (r >= cut_rmax) {
      std::fill(out, out + ncol, O(0));
      if (dout) std::fill(dout, dout + ncol, O(0));
      return;
    }
    double x, dx, c, dc;
    if (transform == TRANSFORM_AGNESI) {  // transformed() with two pow instead of four (u^q = u u^(q-1))
      const double r0 = 0.5 * (radii[s] + radii[t]), u = r / r0;
      const double a1 = std::pow(u, tq - 1), b1 = std::pow(u, tq - tp - 1);
      const double A = ta * a1 * u, B = 1 + b1 * u, dA = ta * tq * a1 / r0, dB = (tq - tp) * b1 / r0;
      const double f = A / B, df = (dA * B - A * dB) / (B * B);
      x = 1 / (1 + f);
      dx = -df * x * x;
    } else {
      transformed(r, s, t, x, dx);
    }
    poly_cutoff(r, cut_rmax, cut_p, c, dc);
    spline_at(0, std::max(x - xt0, 0.0), col0, ncol, out, dout);
    const O oc = O(c), odc = O(dc);
    if (dout) {
      const O a = O(dx * c);
      for (int64_t k = 0; k < ncol; ++k) dout[k] = dout[k] * a + out[k] * odc;
    }
    for (int64_t k = 0; k < ncol; ++k) out[k] *= oc;
  }
  // the cubic of table tab at u (the table's variable: r, or x - xt0 for the transformed-distance table) and its
  // derivative in u
  template <class O>
  inline void spline_at(int tab, double r, int64_t col0, int64_t ncol, O* out, O* dout) const {
    int sgi;
    double inv_h, s;
    int64_t base, nseg_i;
    if (per_pair) {
      sgi = int(r * inv_pseg_len);
      if (sgi >= nsp) sgi = nsp - 1;
      const size_t k = size_t(tab) * nsp + sgi;
      inv_h = pseg_inv_h[k];
      base = pseg_start[k + tab];
      nseg_i = pseg_n[k];
      if (nseg_i == 0) throw std::logic_error("radial spline: uncovered distance segment");
      s = (r - sgi * pseg_len) * inv_h;
    } else {
      sgi = int(r * inv_seg_len);
      if (sgi >= kSeg) sgi = kSeg - 1;
      inv_h = seg_inv_h[sgi];
      base = int64_t(tab) * n_int + seg_start[sgi];
      nseg_i = seg_n[sgi];
      s = (r - sgi * seg_len) * inv_h;
    }
    int64_t i = int64_t(s);
    if (i >= nseg_i) i = nseg_i - 1;
    const O t = O(s - double(i));
    const O ih = O(inv_h);
    if constexpr (std::is_same_v<real, double>) {
      if (packed_stride) {  // packed fp64 rows: double A, B, float C, D (same values as the rounded table)
        const unsigned char* P = packed_rd() + size_t(base + i) * size_t(packed_stride);
        const double* A = reinterpret_cast<const double*>(P) + col0;
        const double* B = A + n_out;
        const float* C = reinterpret_cast<const float*>(P + 16 * n_out) + col0;
        const float* D = C + n_out;
        using CT = std::common_type_t<double, O>;  // the type the expression was evaluated in
        for (int64_t c = 0; c < ncol; ++c)
          out[c] = O(simd::madd<CT>(CT(t), simd::madd<CT>(CT(t), simd::madd<CT>(CT(t), CT(O(D[c])), CT(O(C[c]))), CT(B[c])),
                                    CT(A[c])));
        if (dout)
          for (int64_t c = 0; c < ncol; ++c) dout[c] = (B[c] + t * (2 * O(C[c]) + 3 * t * O(D[c]))) * ih;
        return;
      }
    }
    if (ilv_stride) {  // interleaved fp32 rows: the same values and expression as below, chunk by chunk (contiguous
                       // inner loops, which GCC vectorises; a per-column index does not)
      const real* R = ilv_rd() + size_t(base + i) * size_t(ilv_stride);
      using CT = std::common_type_t<real, O>;
      for (int64_t c0 = col0; c0 < col0 + ncol;) {
        const int64_t s = ilv_slot[size_t(c0)], n = std::min<int64_t>(ilv_run[size_t(c0)], col0 + ncol - c0);
        const real* A = R + (s / kIlvQ) * 4 * kIlvQ + s % kIlvQ;
        const real* B = A + kIlvQ;
        const real* C = A + 2 * kIlvQ;
        const real* D = A + 3 * kIlvQ;
        O* o = out + (c0 - col0);
        for (int64_t j = 0; j < n; ++j)
          o[j] = O(simd::madd<CT>(CT(t), simd::madd<CT>(CT(t), simd::madd<CT>(CT(t), CT(D[j]), CT(C[j])), CT(B[j])),
                                  CT(A[j])));
        if (dout) {
          O* od = dout + (c0 - col0);
          for (int64_t j = 0; j < n; ++j) od[j] = (B[j] + t * (2 * C[j] + 3 * t * D[j])) * ih;
        }
        c0 += n;
      }
      return;
    }
    const real* T = table_rd() + size_t(base + i) * 4 * n_out + col0;
    const real* A = T;
    const real* B = T + n_out;
    const real* C = T + 2 * n_out;
    const real* D = T + 3 * n_out;
    // A + t (B + t (C + t D)) with explicit multiply-adds, as the tiled conv kernel evaluates it (tile_w)
    using CT = std::common_type_t<real, O>;
    for (int64_t c = 0; c < ncol; ++c)
      out[c] = O(simd::madd<CT>(CT(t), simd::madd<CT>(CT(t), simd::madd<CT>(CT(t), CT(D[c]), CT(C[c])), CT(B[c])),
                                CT(A[c])));
    if (dout)
      for (int64_t c = 0; c < ncol; ++c) dout[c] = (B[c] + t * (2 * C[c] + 3 * t * D[c])) * ih;
  }

  // R and dR/dr from the B-spline rows. fp32: c of the third row plus the differences, smallest terms first
  template <class O>
  __attribute__((noinline)) void bspline_eval(int tab, double r, int64_t col0, int64_t ncol, O* out, O* dout) const {
    if (r >= cut_rmax) {
      std::fill(out, out + ncol, O(0));
      if (dout) std::fill(dout, dout + ncol, O(0));
      return;
    }
    int64_t row;
    double ts, inv_h;
    spline_locate(tab, r, row, ts, inv_h);
    using CT = std::common_type_t<real, O>;
    const real* T = table_rd() + size_t(row) * size_t(bs_stride) + col0;
    const int64_t st = bs_stride;
    double w[12];
    bspline_row_weights(ts, w, dout != nullptr);
    if constexpr (std::is_same_v<real, double>) {
      const CT w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
      for (int64_t c = 0; c < ncol; ++c)
        out[c] = O(simd::madd<CT>(
            w5, T[c + 5 * st],
            simd::madd<CT>(w0, T[c],
                           simd::madd<CT>(w4, T[c + 4 * st],
                                          simd::madd<CT>(w1, T[c + st],
                                                         simd::madd<CT>(w3, T[c + 3 * st], w2 * T[c + 2 * st]))))));
      if (!dout) return;
      for (int k = 6; k < 12; ++k) w[k] *= inv_h;
      const CT d0 = w[6], d1 = w[7], d2 = w[8], d3 = w[9], d4 = w[10], d5 = w[11];
      for (int64_t c = 0; c < ncol; ++c)
        dout[c] = O(simd::madd<CT>(
            d5, T[c + 5 * st],
            simd::madd<CT>(d0, T[c],
                           simd::madd<CT>(d4, T[c + 4 * st],
                                          simd::madd<CT>(d1, T[c + st],
                                                         simd::madd<CT>(d3, T[c + 3 * st], d2 * T[c + 2 * st]))))));
    } else {
      const real* Cv = T + 2 * st;
      const real* D = T + bs_pitch;
      const CT w0 = CT(w[0]), w1 = CT(w[1]), w2 = CT(w[2]), w3 = CT(w[3]), w4 = CT(w[4]);
      for (int64_t c = 0; c < ncol; ++c)
        out[c] = O(CT(Cv[c]) +
                   simd::madd<CT>(w2, D[c + 2 * st],
                                  simd::madd<CT>(w1, D[c + st],
                                                 simd::madd<CT>(w3, D[c + 3 * st],
                                                                simd::madd<CT>(w0, D[c], w4 * CT(D[c + 4 * st]))))));
      if (!dout) return;
      for (int k = 6; k < 11; ++k) w[k] *= inv_h;
      const CT q0 = CT(w[6]), q1 = CT(w[7]), q2 = CT(w[8]), q3 = CT(w[9]), q4 = CT(w[10]);
      for (int64_t c = 0; c < ncol; ++c)
        dout[c] = O(simd::madd<CT>(q2, D[c + 2 * st],
                                   simd::madd<CT>(q1, D[c + st],
                                                  simd::madd<CT>(q3, D[c + 3 * st],
                                                                 simd::madd<CT>(q0, D[c], q4 * CT(D[c + 4 * st]))))));
    }
  }

  void eval(const Graph& g, int64_t e, int64_t col0, int64_t ncol, real* out,
            real* dout) const override {
    const int s = g.species[g.sender[e]], t = g.species[g.receiver[e]];
    if (use_spline) {
      if (bspl) return bspline_eval(pair_table[s * n_el + t], g.r[e], col0, ncol, out, dout);
      if (xtab) return xspline_eval(s, t, g.r[e], col0, ncol, out, dout);
      spline_eval(pair_table[s * n_el + t], g.r[e], col0, ncol, out, dout);
      return;
    }
    eval_exact(g, e, s, t, col0, ncol, out, dout);
  }
  // the spline rows read in place by the conv's edge-tiled forward kernel: the layouts spline_eval reads
  // (none for the transformed-distance table, whose rows hold G, not R: the conv then evaluates through eval)
  int spline_layout(int64_t* n) const override {
    if (!use_spline || xtab) return 0;
    if (bspl) return *n = bs_stride, 4;
    *n = n_out;
    if constexpr (std::is_same_v<real, double>)
      if (packed_stride) return 1;
    if (ilv_stride) return 3;
    return 2;
  }
  int64_t spline_slot(int64_t col) const override { return ilv_stride ? ilv_slot[size_t(col)] : col; }
  const void* spline_row(const Graph& g, int64_t e, real* t) const override {
    return spline_row_d(g, e, t, nullptr);
  }
  const void* spline_row_d(const Graph& g, int64_t e, real* t, real* inv_h) const override {
    const double r = g.r[e];
    if (!use_spline || xtab || r >= cut_rmax) return nullptr;
    const int s = g.species[g.sender[e]], u = g.species[g.receiver[e]];
    int64_t row;
    double ts, ih;
    spline_locate(pair_table[s * n_el + u], r, row, ts, ih);
    if (bspl) {  // the row weights instead of t
      double w[12];
      bspline_row_weights(ts, w, inv_h != nullptr);
      for (int k = 0; k < 6; ++k) t[k] = real(w[k]);
      if (inv_h) {
        for (int k = 6; k < 12; ++k) t[k] = real(w[k] * ih);
        *inv_h = 1;
      }
      return table_rd() + size_t(row) * size_t(bs_stride);
    }
    *t = real(ts);
    if (inv_h) *inv_h = real(ih);
    if constexpr (std::is_same_v<real, double>)
      if (packed_stride) return packed_rd() + size_t(row) * size_t(packed_stride);
    if (ilv_stride) return ilv_rd() + size_t(row) * size_t(ilv_stride);
    return table_rd() + size_t(row) * 4 * size_t(n_out);
  }
  void spline_rows(const Graph& g, const int64_t* e, int n, const void** rows, real* t, int64_t stride,
                   real* inv_h) const override {
    if (!bspl || !use_spline || xtab) return RadialFn::spline_rows(g, e, n, rows, t, stride, inv_h);
    for (int a = 0; a < n; a += kLanes) {
      const int m = std::min(kLanes, n - a);
      lanes ts = {}, ih = {}, w[12];
      for (int i = 0; i < m; ++i) {
        const int64_t q = e[a + i];
        const double r = g.r[q];
        rows[a + i] = nullptr;
        if (r >= cut_rmax) continue;
        int64_t row;
        double x, y;
        spline_locate(pair_table[g.species[g.sender[q]] * n_el + g.species[g.receiver[q]]], r, row, x, y);
        ts[i] = x, ih[i] = y;
        rows[a + i] = table_rd() + size_t(row) * size_t(bs_stride);
      }
      bspline_row_weights(ts, w, inv_h != nullptr);
      if (inv_h)
        for (int k = 6; k < 12; ++k) w[k] *= ih;
      for (int i = 0; i < m; ++i) {
        for (int k = 0; k < (inv_h ? 12 : 6); ++k) t[(a + i) * stride + k] = real(w[k][i]);
        if (inv_h) inv_h[(a + i) * stride] = 1;
      }
    }
  }
  void eval_column(const Graph& g, int64_t e, int64_t n, int64_t col, real* out, real* dout) const override {
    if (!bspl || !use_spline || xtab) return RadialFn::eval_column(g, e, n, col, out, dout);
    constexpr int M = 16, K = 12;
    int64_t id[M];
    const void* rows[M];
    real t[M * K], inv_h[M * K];
    const int64_t st = bs_stride;
    for (int64_t a = 0; a < n; a += M) {
      const int m = int(std::min<int64_t>(M, n - a));
      for (int i = 0; i < m; ++i) id[i] = e + a + i;
      spline_rows(g, id, m, rows, t, K, dout ? inv_h : nullptr);
      for (int i = 0; i < m; ++i) {
        real v = 0, d = 0;
        if (rows[i]) {
          const real* const T = static_cast<const real*>(rows[i]) + col;
          const auto sum = [&](const real* w) {  // (the sums of bspline_eval)
            if constexpr (std::is_same_v<real, double>) {
              const real s = simd::madd<real>(w[3], T[3 * st], w[2] * T[2 * st]);
              return simd::madd<real>(w[5], T[5 * st], simd::madd<real>(w[0], T[0], simd::madd<real>(w[4], T[4 * st], simd::madd<real>(w[1], T[st], s))));
            } else {
              const real* const D = T + bs_pitch;
              const real s = simd::madd<real>(w[3], D[3 * st], simd::madd<real>(w[0], D[0], w[4] * D[4 * st]));
              return simd::madd<real>(w[2], D[2 * st], simd::madd<real>(w[1], D[st], s));
            }
          };
          v = sum(t + i * K);
          if constexpr (!std::is_same_v<real, double>) v = T[2 * st] + v;
          if (dout) d = sum(t + i * K + 6);
        }
        out[a + i] = v;
        if (dout) dout[a + i] = d;
      }
    }
  }
  // The row weights of layout 4: fp64 the six of c, fp32 the five of D. One copy out of line: inlined into bspline_eval
  // and spline_row the compiler may contract the polynomials differently, and the two must agree to the bit.
  // slope: the weights of dR/dt too, from w[6]. Every path takes kLanes edges, or fills up with zeros.
  static constexpr int kLanes = 8;
  typedef Lanes<double, kLanes>::vec lanes;  // (nvcc drops a vector_size that is written in this class)
  __attribute__((noinline)) static void bspline_row_weights(const lanes& t, lanes* w, bool slope) {
    w[5] = lanes{};
    if constexpr (std::is_same_v<real, double>) bspline::weights(t, w);
    else bspline::value_weights(t, w);
    if (!slope) return;
    w[11] = lanes{};
    if constexpr (std::is_same_v<real, double>) bspline::derivative_weights(t, w + 6);
    else bspline::slope_weights(t, w + 6);
  }
  static void bspline_row_weights(double t, double* w, bool slope) {
    lanes v[12], first{};
    first[0] = t;
    bspline_row_weights(first, v, slope);
    for (int k = 0; k < (slope ? 12 : 6); ++k) w[k] = v[k][0];
  }
  // exact mode, out of line so that eval's spline path stays as small as before
  __attribute__((noinline)) void eval_exact(const Graph& g, int64_t e, int s, int t, int64_t col0, int64_t ncol,
                                            real* out, real* dout) const {
    if (rex_rows == g.E && (rex_d || !dout)) {  // materialised by forward()
      std::memcpy(out, Wm.data() + size_t(e * n_out + col0), size_t(ncol) * sizeof(real));
      if (dout) std::memcpy(dout, dWm.data() + size_t(e * n_out + col0), size_t(ncol) * sizeof(real));
      return;
    }
    if (g.r[e] >= cut_rmax) {  // inactive edge (Verlet skin)
      std::fill(out, out + ncol, double(0));
      if (dout) std::fill(dout, dout + ncol, double(0));
      return;
    }
    if (rex_hrows == g.E && (rex_hd || !dout)) {  // the last layer per block of edges
      rex_eval_blocked(g, e, col0, ncol, out, dout);
      return;
    }
    // per-edge evaluation (TM_REX=0): every column
    thread_local std::vector<double> y, d;
    y.resize(size_t(n_out));
    d.resize(size_t(n_out));
    exact(g.r[e], s, t, y.data(), dout ? d.data() : nullptr);
    std::copy(y.begin() + col0, y.begin() + col0 + ncol, out);
    if (dout) std::copy(d.begin() + col0, d.begin() + col0 + ncol, dout);
  }

  // the exact weights materialised by forward() (Wm, dWm), read in place by the CPU conv
  const real* materialised_rows(const Graph& g, int64_t& stride, const real** drows) const override {
    if (use_spline || rex_rows != g.E) return nullptr;
    stride = n_out;
    *drows = rex_d ? dWm.data() : nullptr;
    return Wm.data();
  }

  // pair-dependent groups use ordered (sender, receiver) inputs; the distance transforms are symmetric
  bool direction_symmetric() const override { return !pair_dependent; }
  double cutoff() const override { return cut_rmax; }

  // ------------------------------------------------------------ materialised exact weights
  // TM_REX_BLOCK=0: forward() evaluates the radial MLP of every edge with
  // exact_rows (blocks of kRexRows edges per task, GEMMs per layer) into Wm/dWm [E, n_out], which eval() then copies.
  // Memory 2 E n_out values per radial op (OMAT-0 medium: 30 KB per edge fp64); above TM_REX_MB (default: a quarter
  // of the physical memory) the blocked path below runs instead. TM_REX=0: every
  // consumer evaluates the whole MLP of one edge per call in float64 (conv forward, receiver and sender passes and
  // edge_sum: 4-6 times per edge and call), the reference.
  static constexpr int64_t kRexRows = 64;
  std::vector<real> Wm, dWm;
  int64_t rex_rows = -1;  // edges materialised in this call (-1: none)
  bool rex_d = false;     // dWm filled too
  static int64_t rex_budget() {
    static const int64_t b = [] {
      if (const char* v = std::getenv("TM_REX_MB")) return int64_t(std::atof(v) * 1048576.0);
      int64_t phys = 0;
#ifdef _SC_PHYS_PAGES
      phys = int64_t(sysconf(_SC_PHYS_PAGES)) * int64_t(sysconf(_SC_PAGE_SIZE));
#endif
      return phys > 0 ? phys / 4 : int64_t(4) << 30;
    }();
    return b;
  }
  size_t workspace_bytes() const override {
    size_t n = Wm.capacity() + dWm.capacity();
    for (const RexHidden& h : rex_h) n += h.x.capacity() + h.dx.capacity();
    return n * sizeof(real);
  }
  void rex_free_weights() {
    std::vector<real>().swap(Wm);
    std::vector<real>().swap(dWm);
    rex_rows = -1;
  }
  void release_workspace() override {
    rex_free_weights();
    std::vector<RexHidden>().swap(rex_h);
    rex_hrows = -1;
  }

  // ------------------------------------------------------------ blocked exact weights
  // Exact mode on the CPU, the default: forward() runs the MLP up to the input of each group's last layer and keeps
  // that for every edge (rex_h: values and d/dr, [E, w] each; w = 64 on OMAT-0 medium, 2 KB per edge in fp64 for its
  // two groups against 30 KB of weights), in the 64-edge GEMM blocks of the materialised path. The last layer, which
  // is most of the MLP's arithmetic and all of its output, is evaluated by eval() for a block of edges
  // of one node at a time, just before the consumer reads them, into a buffer of the calling thread that stays in
  // cache (rex_row). So no [E, n_out] array is written to memory and read back, and nothing depends on a budget.
  //   Blocks: the edges of a node below the cutoff (the receiver's row; in the conv's sender pass the sender's
  //   list, sender_order), in order, split evenly into the fewest blocks of at most rex_rows_max() edges. A block
  //   depends on the graph and on whether d/dr is asked for, never on the thread count or the schedule.
  //   Rounding: the stored input is the materialised path's, GEMM call for GEMM call, when the activations are
  //   scalar (TM_ACT_SIMD=0); the last layer is one GEMM over the block's rows instead of two over a 64-edge block,
  //   so the weights are bit-identical to the materialised ones when the BLAS rounds a row independently of the
  //   other rows of the call. By default the hidden activations run through act_eval, a few ulp from the
  //   scalar ones.
  struct RexHidden {
    std::vector<real, AlignedAlloc<real, true>> x, dx;  // [E, w]: input of the last layer, and its d/dr
    int64_t w = 0;
    bool gemm = false;  // the last layer writes the group's columns; else x holds them after every layer
  };
  std::vector<RexHidden> rex_h;   // per group
  std::vector<std::vector<RexPacked>> rex_pk;  // [group][layer]: weights packed for the kernel (none: blas::gemm)
  int64_t rex_hrows = -1;         // edges stored in this call (-1: none)
  bool rex_hd = false;            // d/dr stored too
  bool rex_tiled = false;         // the groups cover every column once
  uint64_t rex_epoch = 0;         // unique per forward(): a thread's block belongs to one call of one op
  mutable bool rex_snd = false;   // sender_order
  void sender_order(bool on) const override { rex_snd = on; }
  static bool rex_blocked() {
    static const bool on = env_on("TM_REX_BLOCK");
    return on;
  }
  // Edges per block of the last layer: its matrix product has at most TM_REX_ROWS rows, one per edge, or two where
  // d/dr is asked for (0: all of a node's edges in one block). Default 48 rows on the packed-weight kernel, which
  // sweeps the packed weights once per 48 rows with the rows' inputs in L1; 128 through the BLAS, whose calls each
  // pack the weights again (16 edges per block are slower than 64).
  static int64_t rex_rows_max(bool want_d) {
    static const int64_t n = [] {
      const long long x = env_int("TM_REX_ROWS", rex_kernel_on() ? 48 : 128);
      return int64_t(x < 0 ? 0 : x);
    }();
    return want_d ? (n + 1) / 2 : n;
  }
  // width of a group's stored row (the input of its last layer), and of all groups: values kept per edge
  int64_t rex_width(const Group& G) const {
    const size_t nl = G.layers.size();
    if (nl == 0 || G.layers.back().n_out != G.ncol) return G.ncol;
    return nl > 1 ? G.layers[nl - 2].n_out : n_basis + 2 * G.pair_w;
  }
  int64_t rex_stored_width() const {
    int64_t w = 0;
    for (const Group& G : groups) w += rex_width(G);
    return w;
  }
  // the last layer on the packed-weight kernel instead of blas::gemm (TM_REX_KERNEL; default per ISA build, as
  // TM_LIN_KERNEL: the x86 builds with FMA)
  static bool rex_kernel_on() {
    static const bool on = [] {
      const RexKernel& k = rex_kernel();
      if (!k.gemm || !k.pack) return false;
      const char* v = std::getenv("TM_REX_KERNEL");
      if (!v || !*v) return k.dflt;
      return std::string(v) != "0";
    }();
    return on;
  }
  static uint64_t rex_next_epoch() {
    static std::atomic<uint64_t> c{0};
    return ++c;
  }

  // rex_layer with each row's activation through act_eval (whole vectors, one exponential for the value and the
  // derivative; RexKernel::act_layer, registered by radial.cpp). TM_ACT_SIMD=0, or a build without radial.cpp: rex_layer
  // itself. CPU only: the table build and the materialised path keep rex_layer.
  static void rex_layer_v(const Layer& L, int64_t n, real* zv, int64_t ldv, real* zd, int64_t ldd) {
    const RexKernel& k = rex_kernel();
    if (L.act < 0 || !k.act_layer || !act_simd_enabled()) return rex_layer<real>(L, n, zv, ldv, zd, ldd);
    k.act_layer(L, n, zv, ldv, zd, ldd);
  }

  // exact_rows up to the input of each group's last layer, for the n edges from e0 (species sp, tp per row), into
  // rex_h: the same basis, the same GEMM calls ([2n, w] activations when want_d) and, with scalar activations, the
  // same values as exact_rows has there
  void rex_hidden_rows(int64_t e0, int64_t n, const double* r, const int32_t* sp, const int32_t* tp, bool want_d,
                       RexBuf<real>& buf) {
    const int64_t nb = n_basis, R = want_d ? 2 * n : n;
    buf.bv.resize(size_t(n * nb));
    buf.bd.resize(size_t(n * nb));
    for (int64_t i = 0; i < n; ++i) {
      double cut, dcut, x, dx;
      poly_cutoff(r[i], cut_rmax, cut_p, cut, dcut);
      transformed(r[i], sp[i], tp[i], x, dx);
      double* h0 = buf.bv.data() + i * nb;
      double* d0 = buf.bd.data() + i * nb;
      basis_eval(x, h0, d0);
      for (int64_t k = 0; k < nb; ++k) {
        const double b = h0[k], db = d0[k] * dx;
        if (apply_cutoff) {
          h0[k] = b * cut;
          d0[k] = db * cut + b * dcut;
        } else {
          d0[k] = db;
        }
      }
    }
    buf.X.resize(size_t(R * hidden_width));
    buf.Z.resize(size_t(R * hidden_width));
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const Group& G = groups[gi];
      RexHidden& Hh = rex_h[gi];
      int64_t w = nb + 2 * G.pair_w;
      real* x = buf.X.data();
      real* z = buf.Z.data();
      const real* src = G.pair_inputs ? tp_<real>(G.src, G.srcf) : nullptr;
      const real* tgt = G.pair_inputs ? tp_<real>(G.tgt, G.tgtf) : nullptr;
      for (int64_t i = 0; i < n; ++i) {
        real* h = x + i * w;
        for (int64_t k = 0; k < nb; ++k) h[k] = real(buf.bv[size_t(i * nb + k)]);
        if (G.pair_inputs)  // constant in r
          for (int64_t k = 0; k < G.pair_w; ++k) {
            h[nb + k] = src[sp[i] * G.pair_w + k];
            h[nb + G.pair_w + k] = tgt[tp[i] * G.pair_w + k];
          }
        if (want_d) {
          real* d = x + (n + i) * w;
          for (int64_t k = 0; k < nb; ++k) d[k] = real(buf.bd[size_t(i * nb + k)]);
          for (int64_t k = nb; k < w; ++k) d[k] = real(0);
        }
      }
      const size_t nh = G.layers.size() - (Hh.gemm ? 1 : 0);
      for (size_t j = 0; j < nh; ++j) {
        const Layer& L = G.layers[j];
        const int64_t wo = L.n_out;
        if (!rex_pk[gi].empty())  // packed-weight kernel
          rex_kernel().gemm(rex_pk[gi][j].data(), w, x, w, R, wo, z, wo);
        else
          blas::gemm(false, false, R, wo, w, 1.0, x, w, tp_<real>(L.W, L.Wf), wo, 0.0, z, wo);
        rex_layer_v(L, n, z, wo, want_d ? z + n * wo : nullptr, wo);
        std::swap(x, z);
        w = wo;
      }
      for (int64_t i = 0; i < n; ++i) {
        std::memcpy(Hh.x.data() + (e0 + i) * Hh.w, x + i * w, size_t(Hh.w) * sizeof(real));
        if (want_d) std::memcpy(Hh.dx.data() + (e0 + i) * Hh.w, x + (n + i) * w, size_t(Hh.w) * sizeof(real));
      }
    }
  }

  void rex_forward_hidden(const Graph& g, bool need_d) {
    const int64_t E = g.E;
    rex_h.resize(groups.size());
    int64_t next = 0;
    rex_tiled = true;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const Group& G = groups[gi];
      RexHidden& Hh = rex_h[gi];
      const size_t nl = G.layers.size();
      Hh.gemm = nl > 0 && G.layers.back().n_out == G.ncol;
      Hh.w = rex_width(G);
      if (rex_pk.size() < groups.size()) rex_pk.resize(groups.size());
      if (rex_pk[gi].empty() && rex_kernel_on()) {
        rex_pk[gi].resize(nl);
        for (size_t j = 0; j < nl; ++j) {
          const Layer& L = G.layers[j];
          rex_kernel().pack(tp_<real>(L.W, L.Wf), L.n_in, L.n_out, rex_pk[gi][j]);
        }
      }
      Hh.x.resize(size_t(E * Hh.w));
      if (need_d) Hh.dx.resize(size_t(E * Hh.w));
      rex_tiled = rex_tiled && G.col == next;
      next = G.col + G.ncol;
    }
    rex_tiled = rex_tiled && next == n_out;
    const int64_t nblk = (E + kRexRows - 1) / kRexRows;
    blas_serial();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int64_t b = 0; b < nblk; ++b) {
      const int64_t e0 = b * kRexRows, n = std::min(kRexRows, E - e0);
      thread_local RexBuf<real> buf;
      thread_local std::vector<int32_t> ss, tt;
      ss.resize(size_t(n));
      tt.resize(size_t(n));
      for (int64_t i = 0; i < n; ++i) {
        ss[size_t(i)] = g.species[size_t(g.sender[size_t(e0 + i)])];
        tt[size_t(i)] = g.species[size_t(g.receiver[size_t(e0 + i)])];
      }
      rex_hidden_rows(e0, n, g.r.data() + e0, ss.data(), tt.data(), need_d, buf);
    }
    rex_epoch = rex_next_epoch();
    rex_snd = false;
    rex_hrows = E;
    rex_hd = need_d;
  }

  // The last layer of group G for m edges below the cutoff: X [R, w] is its input (values, then d/dr when want_d;
  // R = 2m or m), rr the m distances; out [R, G.ncol] gets the weights (rows [0, m)) and their d/dr ([m, 2m)).
  void rex_last_rows(const Group& G, bool gemm, const real* P, int64_t m, bool want_d, const real* X, int64_t w,
                     const double* rr, real* out) const {
    const int64_t nc = G.ncol, R = want_d ? 2 * m : m;
    real* ov = out;
    real* od = want_d ? out + m * nc : nullptr;
    if (gemm) {
      const Layer& L = G.layers.back();
      if (P)  // packed-weight kernel
        rex_kernel().gemm(P, w, X, w, R, nc, out, nc);
      else
        blas::gemm(false, false, R, nc, w, 1.0, X, w, tp_<real>(L.W, L.Wf), nc, 0.0, out, nc);
      rex_layer_v(L, m, ov, nc, od, nc);
    } else {
      std::memcpy(out, X, size_t(R * nc) * sizeof(real));  // w == nc
    }
    // post tanh(x^2) and the output cutoff (when the basis carries none), as exact_rows
    for (int64_t i = 0; i < m; ++i) {
      real* v = ov + i * nc;
      real* dv = od ? od + i * nc : nullptr;
      if (G.post == 1)
        for (int64_t o = 0; o < nc; ++o) {
          const real tt = std::tanh(v[o] * v[o]);
          if (dv) dv[o] = (1 - tt * tt) * 2 * v[o] * dv[o];
          v[o] = tt;
        }
      if (!apply_cutoff) {
        double cut, dcut;
        poly_cutoff(rr[i], cut_rmax, cut_p, cut, dcut);
        const real c = real(cut), dc = real(dcut);
        for (int64_t o = 0; o < nc; ++o) {
          if (dv) dv[o] = dv[o] * c + v[o] * dc;
          v[o] = v[o] * c;
        }
      }
    }
  }

  // One block of a thread: the weights (and d/dr) of m edges of one node for one group
  struct RexBlock {
    const void* op = nullptr;
    uint64_t epoch = 0;
    bool snd = false, has_d = false;
    int64_t m = 0, cur = 0;         // rows; row of the last edge asked for
    std::vector<int64_t> ids, act;  // the rows' edges; scratch: the node's edges below the cutoff
    std::vector<double> rr;
    std::vector<real, AlignedAlloc<real, true>> X, W;  // [R, w] input, [R, ncol] output
  };
  static std::vector<RexBlock>& rex_blocks() {
    static thread_local std::vector<RexBlock> v;
    return v;
  }
  // The weights of edge e (below the cutoff) for group gi, ncol values, in the calling thread's block; *dv their d/dr
  // (want_d). A block is kept until the thread asks for an edge outside it, and is only used for the kind of request
  // (want_d, receiver or sender order) it was evaluated for, so that a row's rounding never depends on what the
  // thread did before.
  const real* rex_row(const Graph& g, int64_t e, size_t gi, bool want_d, const real** dv) const {
    std::vector<RexBlock>& blocks = rex_blocks();
    if (blocks.size() <= gi) blocks.resize(gi + 1);
    RexBlock& B = blocks[gi];
    const Group& G = groups[gi];
    const int64_t nc = G.ncol;
    if (B.op == this && B.epoch == rex_epoch && B.snd == rex_snd && B.has_d == want_d) {
      for (int64_t k = 0; k < B.m; ++k) {
        int64_t j = B.cur + k;
        if (j >= B.m) j -= B.m;
        if (B.ids[size_t(j)] == e) {
          B.cur = j;
          if (want_d) *dv = B.W.data() + (B.m + j) * nc;
          return B.W.data() + j * nc;
        }
      }
    }
    B.op = nullptr;
    // the node's edges below the cutoff, and the block of them that holds e
    B.act.clear();
    if (rex_snd) {
      const int64_t s = g.sender[size_t(e)];
      for (int64_t q = g.send_ptr[size_t(s)]; q < g.send_ptr[size_t(s) + 1]; ++q)
        if (g.r[size_t(g.send_edges[size_t(q)])] < cut_rmax) B.act.push_back(g.send_edges[size_t(q)]);
    } else {
      const int64_t n = g.receiver[size_t(e)];
      for (int64_t q = g.row_ptr[size_t(n)]; q < g.row_ptr[size_t(n) + 1]; ++q)
        if (g.r[size_t(q)] < cut_rmax) B.act.push_back(q);
    }
    int64_t na = int64_t(B.act.size()), a = 0;
    while (a < na && B.act[size_t(a)] != e) ++a;
    if (a == na) {  // not in its node's list (cannot happen on a consistent graph): a block of its own
      B.act.assign(1, e);
      na = 1;
      a = 0;
    }
    const int64_t cap = rex_rows_max(want_d);
    const int64_t nblk = cap > 0 ? (na + cap - 1) / cap : 1;
    int64_t b = a * nblk / na;  // block b holds [na b / nblk, na (b + 1) / nblk)
    while (na * b / nblk > a) --b;
    while (na * (b + 1) / nblk <= a) ++b;
    const int64_t lo = na * b / nblk, m = na * (b + 1) / nblk - lo;
    const RexHidden& Hh = rex_h[gi];
    const int64_t w = Hh.w, R = want_d ? 2 * m : m;
    B.ids.assign(B.act.begin() + lo, B.act.begin() + lo + m);
    B.rr.resize(size_t(m));
    B.X.resize(size_t(R * w));
    B.W.resize(size_t(R * nc));
    for (int64_t k = 0; k < m; ++k) {
      const int64_t q = B.ids[size_t(k)];
      B.rr[size_t(k)] = g.r[size_t(q)];
      std::memcpy(B.X.data() + k * w, Hh.x.data() + q * w, size_t(w) * sizeof(real));
      if (want_d) std::memcpy(B.X.data() + (m + k) * w, Hh.dx.data() + q * w, size_t(w) * sizeof(real));
    }
    rex_last_rows(G, Hh.gemm, rex_pk[gi].empty() ? nullptr : rex_pk[gi].back().data(), m, want_d, B.X.data(), w,
                  B.rr.data(), B.W.data());
    B.op = this;
    B.epoch = rex_epoch;
    B.snd = rex_snd;
    B.has_d = want_d;
    B.m = m;
    B.cur = a - lo;
    if (want_d) *dv = B.W.data() + (m + B.cur) * nc;
    return B.W.data() + B.cur * nc;
  }
  // eval() of an edge below the cutoff from the blocks
  void rex_eval_blocked(const Graph& g, int64_t e, int64_t col0, int64_t ncol, real* out, real* dout) const {
    if (!rex_tiled) {
      std::fill(out, out + ncol, real(0));
      if (dout) std::fill(dout, dout + ncol, real(0));
    }
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const Group& G = groups[gi];
      const int64_t a = std::max(col0, G.col), b = std::min(col0 + ncol, G.col + G.ncol);
      if (a >= b) continue;
      const real* dv = nullptr;
      const real* v = rex_row(g, e, gi, dout != nullptr, &dv);
      std::memcpy(out + (a - col0), v + (a - G.col), size_t(b - a) * sizeof(real));
      if (dout) std::memcpy(dout + (a - col0), dv + (a - G.col), size_t(b - a) * sizeof(real));
    }
  }
  bool has_blocks(const Graph& g) const override { return !use_spline && rex_hrows == g.E; }
  // the same row in place, for a consumer whose columns lie in one group (the conv)
  const real* block_row(const Graph& g, int64_t e, int64_t col0, int64_t ncol, bool want_d,
                        const real** drow) const override {
    if (use_spline || rex_hrows != g.E || (want_d && !rex_hd) || g.r[size_t(e)] >= cut_rmax) return nullptr;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const Group& G = groups[gi];
      if (col0 < G.col || col0 + ncol > G.col + G.ncol) continue;
      const real* dv = nullptr;
      const real* v = rex_row(g, e, gi, want_d, &dv);
      if (want_d) *drow = dv + (col0 - G.col);
      return v + (col0 - G.col);
    }
    return nullptr;
  }

  // (the exact network's rows; a table is read by the ops that use it)
  bool reads_edges(const Graph& g) const override {
    static const bool on = env_on("TM_REX");
    return !use_spline && on && g.E != 0 && !groups.empty();
  }
  void forward(Engine& eng, const Graph& g) override {
    rex_rows = -1;
    rex_hrows = -1;
    const int64_t E = g.E;
    if (!reads_edges(g)) return;
    const bool need_d = eng.val(eng.r_id).needs_grad;
    if (rex_blocked()) return rex_forward_hidden(g, need_d);
    const int64_t bytes = (need_d ? 2 : 1) * E * n_out * int64_t(sizeof(real));
    if (bytes > rex_budget()) {  // over TM_REX_MB: the blocked path
      rex_free_weights();
      return rex_forward_hidden(g, need_d);
    }
    Wm.resize(size_t(E * n_out));
    if (need_d) dWm.resize(size_t(E * n_out));
    const int64_t nblk = (E + kRexRows - 1) / kRexRows;
    blas_serial();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int64_t b = 0; b < nblk; ++b) {
      const int64_t e0 = b * kRexRows, n = std::min(kRexRows, E - e0);
      thread_local RexBuf<real> buf;
      thread_local std::vector<int32_t> ss, tt;
      ss.resize(size_t(n));
      tt.resize(size_t(n));
      for (int64_t i = 0; i < n; ++i) {
        ss[size_t(i)] = g.species[size_t(g.sender[size_t(e0 + i)])];
        tt[size_t(i)] = g.species[size_t(g.receiver[size_t(e0 + i)])];
      }
      exact_rows<real>(n, g.r.data() + e0, ss.data(), tt.data(), 1, Wm.data() + e0 * n_out, n_out,
                       need_d ? dWm.data() + e0 * n_out : nullptr, n_out, buf);
    }
    rex_rows = E;
    rex_d = need_d;
  }

  void debug(const std::vector<double>& rs, int s, int t, bool spline, std::vector<double>& out,
             std::vector<double>& dout) const override {
    out.assign(rs.size() * n_out, 0);
    dout.assign(rs.size() * n_out, 0);
    if (spline && use_spline && partial_grid &&
        (s < 0 || s >= n_el || t < 0 || t >= n_el || pair_table[s * n_el + t] < 0))
      throw std::invalid_argument("radial spline: unprepared pair");
    for (size_t i = 0; i < rs.size(); ++i) {
      if (spline && use_spline && partial_grid && !(std::isfinite(rs[i]) && rs[i] >= 0))
        throw std::invalid_argument("radial spline: invalid distance");
      if (spline && use_spline && xtab)
        xspline_eval(s, t, rs[i], 0, n_out, &out[i * n_out], &dout[i * n_out]);
      else if (spline && use_spline)
        spline_eval(pair_table[s * n_el + t], rs[i], 0, n_out, &out[i * n_out], &dout[i * n_out]);
      else
        exact(rs[i], s, t, &out[i * n_out], &dout[i * n_out]);
    }
  }
};


TM_PREC_END

}  // namespace turbomace
