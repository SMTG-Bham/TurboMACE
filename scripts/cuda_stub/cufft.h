#pragma once
#include "cuda_runtime.h"
typedef int cufftHandle;
typedef double2 cufftDoubleComplex;
typedef double cufftDoubleReal;
enum cufftResult { CUFFT_SUCCESS = 0, CUFFT_ALLOC_FAILED = 2 };
enum cufftType { CUFFT_D2Z = 0x6a, CUFFT_Z2D = 0x6c };
cufftResult cufftPlan3d(cufftHandle*, int, int, int, cufftType);
cufftResult cufftDestroy(cufftHandle);
cufftResult cufftSetStream(cufftHandle, cudaStream_t);
cufftResult cufftExecD2Z(cufftHandle, cufftDoubleReal*, cufftDoubleComplex*);
cufftResult cufftExecZ2D(cufftHandle, cufftDoubleComplex*, cufftDoubleReal*);
