#include "hip_dispersion_profile.hpp"

#include <cassert>
#include <stdexcept>
#include <thread>

using turbomace::hip_detail::DispersionProfile;

struct Timer {
  int marks = 0;
  void mark(const std::string& stage) {
    assert(stage == "reduce");
    ++marks;
  }
  void collect(std::map<std::string, double>& out) { out["eeq_solve"] = .023456; }
};

struct Stream {
  int syncs = 0;
  void synchronize() { ++syncs; }
};

int main() {
  unsetenv("TM_HIP_DISPERSION_PROFILE");
  DispersionProfile off;
  setenv("TM_HIP_DISPERSION_PROFILE", "1", 1);
  DispersionProfile on;
  unsetenv("TM_HIP_DISPERSION_PROFILE");
  Timer timer;
  Stream stream;
  {
    DispersionProfile::Scope scope(on);
    {
      DispersionProfile::Scope nested(off);
      DispersionProfile::stages(timer, stream);
      assert(timer.marks == 0 && stream.syncs == 0);
    }
    std::thread other([] { assert(DispersionProfile::active == nullptr); });
    other.join();
    DispersionProfile::stages(timer, stream);
    struct {
      std::string solver;
      int matrix_bytes, forward_iterations, adjoint_iterations;
    } info{"minres", 128, 11, 6};
    DispersionProfile::charge(info);
    assert(timer.marks == 1 && stream.syncs == 1);
  }
  assert(DispersionProfile::active == nullptr);
  assert(on.last.at("eeq_solve_ns") == 23456 && on.last.at("eeq_matrix_bytes") == 128);
  assert(on.last.at("eeq_minres") == 1 && on.last.at("eeq_adjoint_iterations") == 6);
  try {
    DispersionProfile::Scope reset(on);
    assert(on.last.empty());
    throw std::runtime_error("bad geometry");
  } catch (const std::runtime_error&) {
    assert(DispersionProfile::active == nullptr);
  }
}
