#pragma once
#include "engine_binding.hpp"

void bind_host_fourier_d3(nb::module_& m);  // HostFourierD3Context and testing hooks (TURBOMACE_HOST_DISPERSION)
#ifdef TURBOMACE_FOURIER_D3_CUDA
void bind_cuda_fourier_d3(nb::module_& m);  // CudaFourierD3Context (CUDA builds)
#endif
