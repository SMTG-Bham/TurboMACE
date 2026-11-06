// fp32 feature build of cuda_node_ops.cu: the same source compiled with float features (see cuda_engine_f32.cu).
#define TM_REAL float
#define TM_NS f32
#define TM_ENGINE CudaEngineF32
#include "cuda_node_ops.cu"
