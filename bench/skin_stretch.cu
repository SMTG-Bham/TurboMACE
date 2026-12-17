// Standalone benchmark entry point for both displacement rules.
#include "../cpp/src/cuda/cuda_md_stretch.cuh"

extern "C" int run_bound(const double *pos, const double *anchor, const int64_t *system,
                         const double *inv, const double *ref, const double *cell,
                         double *out, int n, int m, double radius, int stretch, cudaStream_t stream) {
    using namespace turbomace::md_stretch;
    bound<<<m, NT, 0, stream>>>(pos, anchor, system, inv, ref, cell, out, n, radius, stretch);
    return cudaGetLastError();
}
