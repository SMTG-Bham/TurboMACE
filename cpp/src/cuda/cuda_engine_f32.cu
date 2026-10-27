// fp32 feature build of the CUDA engine: the same source as cuda_engine.cu compiled with float features.
// Geometry (positions, r, vec) and outputs (energy, forces, virial) remain float64.
#define TM_REAL float
#define TM_NS f32
#define TM_ENGINE CudaEngineF32
#include "cuda_engine.cu"
