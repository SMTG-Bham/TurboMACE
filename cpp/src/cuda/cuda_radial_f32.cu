// fp32 feature build of cuda_radial.cu: the same source compiled with float features (see cuda_engine_f32.cu).
#define TM_REAL float
#define TM_NS f32
#define TM_ENGINE CudaEngineF32
#include "cuda_radial.cu"
