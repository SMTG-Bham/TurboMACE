#pragma once
// Host/device annotation for math shared between the CPU and CUDA backends.
#if defined(__CUDACC__)
#define TM_HD __host__ __device__
#else
#define TM_HD
#endif
