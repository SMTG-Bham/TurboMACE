// read_lr_params / read_gto_basis (polar_common.hpp) against a minimal Params: every field lands where the CPU and
// CUDA long-range ops read it, the width limit and its message are the caller's, and a missing key throws.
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
  p.F["si_feat"] = {1, 2, 3};
  p.F["si_energy"] = {4, 5};
  p.F["rs_feat_offset"] = {0.125};
  p.F["rs_energy_offset"] = {0.0625};
  p.F["rs_l0"] = {6, 7};
  p.F["rs_l1"] = {8, 9};
  p.F["rs_tau"] = {10, 11};
  p.F["ext_matrix"] = {12, 13, 14, 15};
  p.F["norms"] = {16};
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
  assert((q.rs_l0 == std::vector<double>{6, 7}) && (q.rs_l1 == std::vector<double>{8, 9}));
  assert((q.rs_tau == std::vector<double>{10, 11}));
  assert((q.ext == std::vector<double>{12, 13, 14, 15}) && (q.norms == std::vector<double>{16}));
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
  return 0;
}
