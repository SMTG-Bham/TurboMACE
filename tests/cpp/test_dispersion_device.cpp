// Host/resident D4 parity for direct, dense/packed MINRES, and periodic EEQ.
// Enable with -DTURBOMACE_BUILD_DISPERSION_TESTS=ON and run ctest from the
// build's cpp/dispersion directory. Requires a supported CUDA GPU.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "vanderfast/d4_context.hpp"
#include "vanderfast/error.hpp"

using namespace vanderfast;
void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
struct Buffer {
  double* ptr = nullptr;
  explicit Buffer(std::size_t n) { check(cudaMalloc(&ptr, std::max<std::size_t>(n, 1) * sizeof(double))); }
  ~Buffer() { cudaFree(ptr); }
  std::uintptr_t address() const { return reinterpret_cast<std::uintptr_t>(ptr); }
};
double error(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("wrong output size");
  double maximum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(b[i])) throw std::runtime_error("nonfinite output");
    maximum = std::max(maximum, std::abs(a[i] - b[i]));
  }
  return maximum;
}
D4Parameters parameters(bool atm) {
  D4Parameters p;
  p.s8 = .95948085; p.a1 = .38574991; p.a2 = 4.80688534; p.s9 = atm ? 1 : 0;
  p.cutoffs = {12, 16, 10};
  return p;
}

void parity(const char* name, std::vector<std::int32_t> numbers, std::vector<double> positions,
            std::array<double, 9> cell, bool periodic, ChargeSolver solver, bool atm,
            double charge = 0, bool packed = false, EwaldMode mode = EwaldMode::Upstream) {
  ContextOptions opts; opts.skin = 2;
  EeqOptions eeq; eeq.solver = solver; eeq.ewald = mode;
  D4Context host(numbers.data(), numbers.size(), parameters(atm), opts, charge, eeq);
  D4Context device(numbers.data(), numbers.size(), parameters(atm), opts, charge, eeq);
  if (packed) { host.testing_set_packed_min_atoms(1); device.testing_set_packed_min_atoms(1); }
  const auto n = numbers.size();
  Buffer x(3 * n), e(1), g(3 * n), v(9), a(n), q(n);
  cudaStream_t stream; check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const auto stream_ptr = reinterpret_cast<std::uintptr_t>(stream);
  DeviceResult out{e.address(), g.address(), v.address(), a.address(), q.address()};
  constexpr unsigned all = kEnergy | kGradient | kVirial | kAtomEnergies;
  for (int step = 0; step < 4; ++step) {
    if (step == 1) for (std::size_t i = 0; i < positions.size(); ++i) positions[i] += .003 * std::sin(double(i));
    if (step == 2 && periodic) {
      for (auto& value : cell) value *= 1.0002;
      for (auto& value : positions) value *= 1.0002;
    }
    if (step == 3) for (std::size_t i = 0; i < positions.size(); ++i) positions[i] += .012 * std::cos(double(i));
    Geometry geom{positions.data(), n, cell, {periodic, periodic, periodic}};
    const auto expected = host.evaluate(geom, all);
    if (!positions.empty()) check(cudaMemcpyAsync(x.ptr, positions.data(), positions.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    geom.positions = nullptr;
    device.evaluate_device(geom, x.address(), all, out, stream_ptr);
    std::vector<double> he(1), hg(3 * n), hv(9), ha(n), hq(n);
    auto copy = [&](const Buffer& src, std::vector<double>& dst) {
      if (!dst.empty()) check(cudaMemcpyAsync(dst.data(), src.ptr, dst.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    };
    copy(e, he); copy(g, hg); copy(v, hv); copy(a, ha); copy(q, hq);
    check(cudaStreamSynchronize(stream));
    if (!std::isfinite(he[0])) throw std::runtime_error("nonfinite energy");
    const double de = std::abs(he[0] - expected.energy);
    const double dg = error(expected.gradient, hg);
    const double dv = error({expected.virial.begin(), expected.virial.end()}, hv);
    const double da = error(expected.atom_energies, ha);
    const double dq = error(expected.charges, hq);
    if (std::max({de, dg, dv, da, dq}) > 2e-10) {
      std::ostringstream message;
      message << name << " parity failure: " << std::scientific << std::max({de, dg, dv, da, dq});
      throw std::runtime_error(message.str());
    }
    std::cout << name << " step=" << step << " dE=" << de << " dG=" << dg << " dV=" << dv
              << " dA=" << da << " dQ=" << dq << " rebuilds=" << device.stats().rebuilds << '\n';
  }
  // The optional outputs are genuinely optional, including all derivative buffers.
  Geometry geom{nullptr, n, cell, {periodic, periodic, periodic}};
  DeviceResult energy_only{e.address(), 0, 0, 0, 0};
  device.evaluate_device(geom, x.address(), kEnergy, energy_only, stream_ptr);
  check(cudaStreamSynchronize(stream));
  if (n) {
    auto bad = positions;
    bad[0] = std::numeric_limits<double>::quiet_NaN();
    check(cudaMemcpyAsync(x.ptr, bad.data(), bad.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    bool rejected = false;
    try { device.evaluate_device(geom, x.address(), kEnergy, energy_only, stream_ptr); }
    catch (const Error& ex) { rejected = ex.code() == ErrorCode::InvalidGeometry; }
    if (!rejected) throw std::runtime_error("nonfinite resident positions not rejected");
    check(cudaMemcpyAsync(x.ptr, positions.data(), positions.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    device.evaluate_device(geom, x.address(), kEnergy, energy_only, stream_ptr);
    check(cudaStreamSynchronize(stream));
  }
  check(cudaStreamDestroy(stream));
}

int main() {
  try {
    parity("water-direct-atm", {8, 1, 1}, {0, 0, 0, 1.43, 1.1, 0, -1.43, 1.1, 0}, {}, false, ChargeSolver::Direct, true);
    const std::array<double, 9> cell{20, 0, 0, 2, 21, 0, -1, 3, 23};
    std::vector<double> positions{-4, 4, 5, -2.57, 5.1, 5, -5.43, 5.1, 5, 22, 15, 14, 23.43, 16.1, 14, 20.57, 16.1, 14};
    parity("triclinic-direct-atm", {8, 1, 1, 8, 1, 1}, positions, cell, true, ChargeSolver::Direct, true, 1);
    parity("triclinic-converged", {8, 1, 1, 8, 1, 1}, positions, cell, true, ChargeSolver::Direct, false, -.5, false, EwaldMode::Converged);
    std::vector<std::int32_t> numbers;
    positions.clear();
    for (int i = 0; i < 40; ++i) {
      double x = 6 * (i % 4), y = 6 * ((i / 4) % 5), z = 6 * (i / 20);
      numbers.insert(numbers.end(), {8, 1, 1});
      positions.insert(positions.end(), {x, y, z, x + 1.43, y + 1.1, z, x - 1.43, y + 1.1, z});
    }
    parity("water-cluster-minres", numbers, positions, {}, false, ChargeSolver::Iterative, false, .5);
    parity("water-cluster-packed", numbers, positions, {}, false, ChargeSolver::Iterative, false, .5, true);
    parity("empty", {}, {}, {}, false, ChargeSolver::Auto, false);
    std::cout << "D4 device parity checks passed\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n'; return 1;
  }
}
