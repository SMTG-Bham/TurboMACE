// launch_floor.cu -- bound for a persistent per-layer kernel (#502): what a kernel boundary costs in a replayed CUDA
// graph against a grid-wide sync inside one cooperative kernel, at the grid sizes of the small-N call.
//
//   nvcc -O3 -arch=sm_80 -o launch_floor launch_floor.cu && ./launch_floor
//
// (1) graph: K dependent launches of a kernel that does almost nothing (each block writes one word), replayed;
//     per launch = (replay time) / K. (2) coop: one cooperative launch of the same grid doing K grid.sync()
//     (cooperative_groups), per sync = time / K. (3) work: the same K launches each doing W dependent FMAs per thread,
//     to show the boundary cost is additive. A persistent kernel replaces each boundary (1) by one sync (2); its gain
//     is bounded by K x ((1) - (2)) and is negative when a grid sync costs more than a graph kernel boundary.
#include <cooperative_groups.h>
#include <cstdio>
#include <vector>
namespace cg = cooperative_groups;

__global__ void k_tiny(int* p) {
  if (threadIdx.x == 0) p[blockIdx.x] += 1;
}
__global__ void k_coop(int* p, int K) {
  cg::grid_group g = cg::this_grid();
  for (int k = 0; k < K; ++k) {
    if (threadIdx.x == 0) p[blockIdx.x] += 1;
    g.sync();
  }
}
__global__ void k_coop_nosync(int* p, int K) {
  for (int k = 0; k < K; ++k)
    if (threadIdx.x == 0) p[blockIdx.x] += 1;
}

#define CK(x)                                                                    \
  do {                                                                           \
    cudaError_t e_ = (x);                                                        \
    if (e_ != cudaSuccess) {                                                     \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

int main() {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);
  int* p;
  CK(cudaMalloc(&p, 1 << 20));
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  const int K = 78, REP = 200;
  for (int blocks : {32, 64, 108, 216}) {
    for (int threads : {128, 256}) {
      // (1) graph of K launches
      cudaGraph_t gr;
      cudaGraphExec_t ge;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int k = 0; k < K; ++k) k_tiny<<<blocks, threads, 0, st>>>(p);
      CK(cudaStreamEndCapture(st, &gr));
      CK(cudaGraphInstantiate(&ge, gr, 0));
      for (int r = 0; r < 20; ++r) CK(cudaGraphLaunch(ge, st));
      CK(cudaEventRecord(e0, st));
      for (int r = 0; r < REP; ++r) CK(cudaGraphLaunch(ge, st));
      CK(cudaEventRecord(e1, st));
      CK(cudaEventSynchronize(e1));
      float ms_g = 0;
      CK(cudaEventElapsedTime(&ms_g, e0, e1));
      // (2) one cooperative kernel with K grid syncs (needs every block resident)
      int per_sm = 0;
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_coop, threads, 0));
      float ms_c = -1, ms_n = -1;
      if (per_sm * prop.multiProcessorCount >= blocks) {
        int Kk = K;
        void* args[] = {&p, &Kk};
        for (int r = 0; r < 20; ++r)
          CK(cudaLaunchCooperativeKernel((void*)k_coop, blocks, threads, args, 0, st));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < REP; ++r)
          CK(cudaLaunchCooperativeKernel((void*)k_coop, blocks, threads, args, 0, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms_c, e0, e1));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < REP; ++r) k_coop_nosync<<<blocks, threads, 0, st>>>(p, Kk);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms_n, e0, e1));
      }
      const double us_g = 1e3 * ms_g / REP / K;
      const double us_c = ms_c < 0 ? -1 : 1e3 * (ms_c - ms_n) / REP / K;  // the syncs alone
      printf("blocks %4d threads %3d: graph %.2f us per kernel boundary, cooperative %.2f us per grid sync "
             "(whole coop call %.1f us, no-sync body %.1f us); K = %d bound %.1f us per call\n",
             blocks, threads, us_g, us_c, 1e3 * ms_c / REP, 1e3 * ms_n / REP, K, K * (us_g - us_c));
      CK(cudaGraphExecDestroy(ge));
      CK(cudaGraphDestroy(gr));
    }
  }
  return 0;
}
