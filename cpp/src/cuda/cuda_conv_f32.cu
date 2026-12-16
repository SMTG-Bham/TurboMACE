// fp32 feature build of cuda_conv.cu: the same source compiled with float features (see cuda_engine_f32.cu).
#define TM_REAL float
#define TM_NS f32
#define TM_ENGINE CudaEngineF32
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
#define TM_BASIS_SM100_F32
#endif
#include "cuda_conv.cu"
