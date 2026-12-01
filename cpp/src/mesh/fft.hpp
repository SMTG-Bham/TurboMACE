#pragma once
// A self-contained mixed-radix FFT for the host mesh codes (FourierD3 #551, the MACELES mesh path #544): Stockham
// passes of radix 4, 2, 3, 5 and a generic radix for other prime factors (O(n p) per factor p: sizes with large prime
// factors are slow, not wrong), and 3D real-to-complex / complex-to-real transforms of channel batches, OpenMP-parallel
// over lines. Built once per CPU module as its own static library (turbomace_mesh, CMakeLists.txt), so the FourierD3
// host library and the CPU engine share one copy compiled with the same flags.

#include <complex>
#include <cstddef>
#include <vector>

namespace turbomace::fft {

using cplx = std::complex<double>;

class Fft1d {
 public:
  explicit Fft1d(int n = 1);
  int size() const noexcept { return n_; }
  // In place, unnormalised: sign -1 forward (exp(-2 pi i j k / n)), +1 backward. work holds n values.
  void run(cplx* data, cplx* work, int sign) const;

 private:
  struct Pass {
    int radix, ns;
    std::size_t twiddle;  // offset of ns * radix twiddles exp(-2 pi i r k / (ns radix)), index k * radix + r
    std::size_t roots;    // offset of radix roots exp(-2 pi i q / radix) (generic radix)
  };
  int n_;
  std::vector<Pass> passes_;
  std::vector<cplx> twiddles_, roots_;
};

// 3D transforms of `channels` real arrays [n0][n1][n2] (contiguous, channel-major) to the half spectra
// [n0][n1][n2/2+1] and back. Unnormalised; the inverse treats the spectra as Hermitian (C2R semantics) and may
// overwrite its input.
class Fft3d {
 public:
  Fft3d() = default;
  Fft3d(int n0, int n1, int n2);
  void forward(const double* real, cplx* spectrum, int channels) const;
  void backward(cplx* spectrum, double* real, int channels) const;
  int half() const noexcept { return n_[2] / 2 + 1; }

 private:
  int n_[3] = {0, 0, 0};
  Fft1d axis_[3];
};

}  // namespace turbomace::fft
