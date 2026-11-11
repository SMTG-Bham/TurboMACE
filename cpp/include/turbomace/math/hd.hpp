#pragma once
// Host/device annotation for math shared between the CPU and CUDA backends.
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define TM_HD __host__ __device__
#else
#define TM_HD
#endif
