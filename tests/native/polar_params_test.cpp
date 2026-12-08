// read_lr_params / read_gto_basis (polar_common.hpp) against a minimal Params: every field lands where the CPU and
// CUDA long-range ops read it, the width limit and its message are the caller's, a missing key throws, and l above 1
// or an array of another size than the exporter writes is refused (#478).
#include "polar_common.hpp"

#include <cassert>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct FakeParams {
  std::map<std::string, std::vector<int64_t>> I;
  std::map<std::string, std::vector<double>> F;
  const std::vector<double>& reals(const std::string& k) const {
    auto it = F.find(k);
    if (it == F.end()) throw std::out_of_range("missing " + k);
    return it->second;
  }
  int64_t i(const std::string& k) const { return I.at(k).at(0); }
  double f(const std::string& k) const { return reals(k).at(0); }
};

FakeParams make(int n_dens, int n_feat) {
  FakeParams p;
  p.I = {{"multipoles_l", {1}}, {"field_l", {0}}, {"mode", {3}}, {"field_si", {2}}, {"energy_si", {0}}};
  p.F["kspace_cutoff"] = {1.25};
  p.F["field_constant"] = {0.5};
  p.F["density_width"] = {0.75};
  for (const char* pre : {"dens", "feat"}) {
    const int n = std::string(pre) == "dens" ? n_dens : n_feat;
    for (int w = 0; w < n; ++w) {
      p.F[std::string(pre) + "_sigma2"].push_back(0.1 * (w + 1) + (pre[0] == 'f' ? 10 : 0));
      p.F[std::string(pre) + "_pref"].push_back(w + 0.25);
      p.F[std::string(pre) + "_pref"].push_back(w + 0.5);
    }
  }
  // the sizes the exporter writes for multipoles_l = 1, field_l = 0: one value per l <= min(1, 0) and feature width,
  // per l <= 1, per width, 4 and 1 per feature column (n_feat columns)
  p.F["si_energy"] = {4, 5};
  p.F["rs_feat_offset"] = {0.125};
  p.F["rs_energy_offset"] = {0.0625};
  for (int w = 0; w < n_feat; ++w) {
    p.F["si_feat"].push_back(1 + w);
    p.F["rs_l0"].push_back(10 + w);
    p.F["rs_l1"].push_back(20 + w);
    p.F["rs_tau"].push_back(30 + w);
    p.F["norms"].push_back(60 + w);
    for (int j = 0; j < 4; ++j) p.F["ext_matrix"].push_back(40 + 4 * w + j);
  }
  return p;
}

bool throws_with(const FakeParams& p, int max_widths, const std::string& message) {
  try {
    turbomace::polar::read_lr_params(p, max_widths, "too many widths");
  } catch (const std::exception& e) {
    return e.what() == message;
  }
  return false;
}
}  // namespace

int main() {
  using turbomace::polar::read_lr_params;
  const auto q = read_lr_params(make(2, 3), 4, "too many widths");
  assert(q.ld == 1 && q.lf == 0 && q.mode == 3);
  assert(q.kc == 1.25 && q.C == 0.5 && q.sigma_d == 0.75);
  assert(q.dens.lmax == 1 && q.dens.nw == 2 && q.feat.lmax == 0 && q.feat.nw == 3);
  assert(q.dens.sigma2[1] == 0.1 * 2 && q.feat.sigma2[2] == 0.1 * 3 + 10);
  assert(q.dens.pref[1][0] == 1.25 && q.dens.pref[1][1] == 1.5 && q.feat.pref[2][1] == 2.5);
  assert(q.field_si && !q.energy_si);
  assert((q.si_feat == std::vector<double>{1, 2, 3}) && (q.si_energy == std::vector<double>{4, 5}));
  assert(q.rs_off_f == 0.125 && q.rs_off_e == 0.0625);
  assert((q.rs_l0 == std::vector<double>{10, 11, 12}) && (q.rs_l1 == std::vector<double>{20, 21, 22}));
  assert((q.rs_tau == std::vector<double>{30, 31, 32}));
  assert(q.ext.size() == 12 && q.ext[0] == 40 && q.ext[11] == 51);
  assert((q.norms == std::vector<double>{60, 61, 62}));
  // the limit is the caller's: 4 widths pass at 4, 5 fail at 4 (dens or feat) and pass at 8
  read_lr_params(make(4, 4), 4, "too many widths");
  assert(throws_with(make(5, 1), 4, "too many widths"));
  assert(throws_with(make(1, 5), 4, "too many widths"));
  read_lr_params(make(5, 8), 8, "too many widths");
  // widths are checked before later keys are read; a missing key throws the Params error
  auto missing = make(5, 1);
  missing.F.erase("norms");
  assert(throws_with(missing, 4, "too many widths"));
  assert(throws_with(missing, 8, "missing norms"));
  // l above 1 is refused before any array sized by l is read, and every array must have the exported size (#478)
  auto l2 = make(2, 3);
  l2.I["field_l"] = {2};
  assert(throws_with(l2, 4, "polar: multipoles and field features up to l = 1 are supported, got multipoles_l = 1, "
                            "field_l = 2"));
  auto short_rs = make(2, 3);
  short_rs.F["rs_l0"].pop_back();
  assert(throws_with(short_rs, 4, "polar: rs_l0 has 2 values; expected 3 (one per width)"));
  auto long_ext = make(2, 3);
  long_ext.F["ext_matrix"].push_back(0);
  assert(throws_with(long_ext, 4, "polar: ext_matrix has 13 values; expected 12 (4 per field feature column)"));
  auto si = make(2, 3);
  si.F["si_energy"] = {4};
  assert(throws_with(si, 4, "polar: si_energy has 1 values; expected 2 (one per l = 0..multipoles_l)"));

  // kvectors (#490): a 1e4 A cube at a 1.25 cutoff is in range along each direction (1990 < 2^30) but spans
  // 1990 x 3980 x 3980 = 3.2e10 integer triplets (about 1.6e10 k-vectors, 700 GB here): refused before anything is
  // appended. A 10 A cube is enumerated as before.
  {
    std::vector<double> k, k2;
    std::vector<int32_t> n;
    const double big[9] = {1e4, 0, 0, 0, 1e4, 0, 0, 0, 1e4};
    std::string what;
    try {
      turbomace::polar::kvectors(big, 1.25, k, k2, n, 7);
    } catch (const std::runtime_error& e) {
      what = e.what();
    }
    const std::string want = "polar: system 7 needs too many k-vectors: its k-space cutoff spans 3.15e+10 integer "
                             "triplets (1990 x 3980 x 3980), more than 2^31 - 1";
    assert(what == want);
    assert(k.empty() && k2.empty() && n.empty());
    const double small[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    const auto c = turbomace::polar::kvectors(small, 1.25, k, k2, n, 0);
    assert(!k2.empty() && k.size() == 3 * k2.size() && n.size() == 3 * k2.size());
    assert(c.nmax[0] >= 1 && c.vol == 1000.0);
  }
  return 0;
}
