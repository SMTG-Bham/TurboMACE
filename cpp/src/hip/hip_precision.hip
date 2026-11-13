// Compile the allocation templates in both feature precisions with the real HIP
// compiler. This is build coverage, not an inference implementation or GPU test.
#include "hip_buffer.hpp"
#include "hip_resources.hpp"
#include "hip_subgroup.hpp"
#include "turbomace/hip_runtime.hpp"

#ifdef TM_HIP_F32
template struct turbomace::hip_detail::DeviceBuffer<float>;
namespace turbomace::hip_backend {
size_t fp32_feature_bytes() { return sizeof(float); }
}
#else
template struct turbomace::hip_detail::DeviceBuffer<double>;
namespace turbomace::hip_backend {
size_t fp64_feature_bytes() { return sizeof(double); }
}
#endif
