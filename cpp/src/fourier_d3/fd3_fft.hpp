#pragma once
// The host FourierD3's FFT is the shared mesh FFT (cpp/src/mesh/fft.hpp, also used by the MACELES mesh path);
// this header keeps its names in turbomace::fd3.

#include "../mesh/fft.hpp"

namespace turbomace::fd3 {

using fft::cplx;
using fft::Fft1d;
using fft::Fft3d;

}  // namespace turbomace::fd3
