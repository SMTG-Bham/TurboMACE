// Plain-old-data views passed by value to kernels.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

// CUDA 13 deprecates double4 for the explicitly aligned double4_16a and
// double4_32a. CUDA 12 has neither, so define the 32-byte one with CUDA 13's
// layout and alignment.
#if CUDART_VERSION < 13000
struct alignas(32) double4_32a {
  double x, y, z, w;
};

__host__ __device__ inline double4_32a make_double4_32a(double x, double y, double z, double w) {
  return {x, y, z, w};
}
#endif

namespace vanderfast::cuda {

constexpr int kRefPad = 8;  // reference arrays are padded to 8 entries
constexpr int kC6Block = kRefPad * kRefPad;

// Species-pair constants, computed once on the host in upstream operation order.
struct alignas(16) PairConst {
  double rc_cn;   // rcov_i + rcov_j (bohr)
  double kappa;   // 3 r4r2_i r4r2_j
  double r0_6;    // (a1 sqrt(kappa) + a2)^6
  double r0_8;    // (a1 sqrt(kappa) + a2)^8
  double r0_atm;  // ATM radius: rs9 rvdw_ij (D3) or a1 sqrt(kappa) + a2 (D4)
  double aux;     // model-specific: the D4 electronegativity factor of the CN; unused by D3
  double damp_atm;  // r0_atm^(alp_eff / 3), the pair's factor in the damping of a triangle
};

struct ModelView {
  int n_species;
  int max_nref;
  const int* nref;             // [S]
  const double* cnref;         // [S * kRefPad]
  const unsigned* maxmask;     // [S] bit a set iff cnref[a] equals the maximum valid cnref
  const double* c6ref;         // [S * S * kC6Block], block (s, t) rows for s
  const PairConst* pair;       // [S * S]
  const float4* single;        // [S * S] kKcn rc_cn, s8 kappa, r0_6 and r0_8 (D3 only)
  double s6, s8, s9;
  double alp_eff;              // ATM exponent: alp + 2 (D3) or alp (D4)
  double alp3;                 // alp_eff / 3
  double cn_cutoff2, disp2_cutoff2, disp3_cutoff2;
  double atm_c6_floor;         // ATM triangles with any |C6| below this are skipped
  int damping;                 // pair damping: 0 rational (BJ), 1 zero, 2 DFT-D2
  double alpha6, alpha8, steep;  // zero damping exponents; D2 steepness
};

struct GeometryView {
  std::int32_t n;
  const double4_32a* pos;  // x, y, z (bohr) and species index in w
  double cell[9];      // lattice vectors as rows (bohr)
};

// The sites ``(j, n)`` of a graph as integers of as few bits as its atoms and images need: j, then n0, n1 and n2, each
// from its bound on. The bits beyond 32, which few graphs need, lie in an array of their own.
struct SiteCode {
  int atom = 0;              // bits of j
  int bits[3] = {0, 0, 0};   // of n0, n1 and n2
  int at[3] = {0, 0, 0};     // their first bits
  int range[3] = {0, 0, 0};  // bounds of |n0|, |n1| and |n2|

  template <class Word>
  __host__ __device__ int4 decode(Word word) const {
    int4 site;
    int n[3];
    for (int k = 0; k < 3; ++k) n[k] = static_cast<int>((word >> at[k]) & ((Word(1) << bits[k]) - 1)) - range[k];
    site.x = static_cast<int>(word & ((Word(1) << atom) - 1));
    site.y = n[0];
    site.z = n[1];
    site.w = n[2];
    return site;
  }

  __host__ __device__ unsigned long long encode(const int4& site) const {
    const int n[3] = {site.y, site.z, site.w};
    unsigned long long word = static_cast<unsigned long long>(site.x);
    for (int k = 0; k < 3; ++k) word |= static_cast<unsigned long long>(n[k] + range[k]) << at[k];
    return word;
  }
};

// Directed edges ``(i -> j, n)`` in CSR form. Each row is ordered by radius
// band so that the CN and ATM views are prefixes of the row.
struct GraphView {
  const long long* row_ptr;  // [N + 1]
  const unsigned* sites;     // {j, n0, n1, n2} in the bits of ``code``
  const unsigned* high;      // their bits from 32 on; null if all are 0
  SiteCode code;
  const int* len_cn;    // [N] row prefix length of the CN view
  const int* len_pair;  // [N] row prefix length of the pair view
  const int* len_atm;   // [N] row prefix length of the ATM view
  const int* upper;     // [P] row-relative offsets of canonical upper ATM sites; null if they are the end of the row
  const int* counts;    // [4N] per-row band counts; counts[4 i + 3] upper ATM sites
};

// Outer sites of a work item of the three-body term, without and with BandSpec::canonical_atm.
constexpr int kAtmItemWidth = 32, kAtmCanonicalWidth = 64;
// Inner sites of a work item with BandSpec::canonical_atm. Work is short then, so that little of the GPU is idle at the end
// of a launch.
constexpr int kAtmPiece = 512;

// Work items of the outer sites from ``first`` on, whose inner sites are those from ``first`` to the end of the row.
__host__ __device__ constexpr int atm_pieces(int sites, int first) {
  return sites <= first ? 0 : (sites - first + kAtmPiece - 1) / kAtmPiece;
}

// With fewer atoms than this the three-body term adds to copies of their sums, about this many together.
constexpr int kAtmCopied = 2048;

// Per-atom accumulation arena, reset once per evaluation.
struct AccumView {
  double* atm_split;  // [N] ATM energy split 1/3 per vertex (atomic energies only)
  double* grad;    // [3N] dE/dx
  double* g;       // [N] dE/dCN
  double* e_pair;  // [N]
  double* e_atm;   // [N]
  double* vir;     // [6N] SoA: xx, yy, zz, yz, xz, xy
  std::int32_t n;
  double* gq;      // [N] dE/dq (D4 only; null for D3)
};

// Species-contracted weights (optional; null in the literal variant).
struct ContractedView {
  const double* u;   // [N * S * kRefPad]
  const double* du;  // [N * S * kRefPad], null for energy-only evaluations
  const double* dq = nullptr;  // [N * S * kRefPad] charge derivative (D4 only)
};

}  // namespace vanderfast::cuda
