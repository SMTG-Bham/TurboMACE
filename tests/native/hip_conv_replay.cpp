// Threads execute the emitted code, including the workgroup barriers.
// The HIP compiler and a real AMD device still need separate tests.
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cmath>
#include <thread>
#include <vector>
#define __global__
#define __device__
#define __host__
#define __constant__ constexpr
#define __shared__ static
#define __launch_bounds__(x)
#define __forceinline__ inline

struct double2 { double x,y; };
struct float4 { float x,y,z,w; };
struct int2 { int x,y; };
template <class T> T __ldg(const T* x) { return *x; }
struct Dim { unsigned x=0, y=1; };
thread_local Dim threadIdx, blockIdx, blockDim, gridDim;
std::barrier<>* workgroup;
void __syncthreads() { workgroup->arrive_and_wait(); }
#include "kernels.inc"

constexpr int C = TEST_CHANNELS, N = 3, NH = 4, E = 5, W = 2*C+1;
constexpr int B = C <= 64 ? 64 : 128;
constexpr int Y = 4;
long long ptr[] = {0,0,2,5};
int sender[] = {3,1,2,0,3}, species[] = {0,1,1,0}, pair_table[] = {0,1,2,3};
double distance[] = {.25,1.5,32.,2.75,3.25};

template <class Kernel>
void launch(int blocks, Kernel kernel) {
  std::barrier wait(B);
  workgroup = &wait;
  std::vector<std::thread> threads;
  for (unsigned lane = 0; lane < B; ++lane) threads.emplace_back([&,lane] {
    threadIdx.x = lane;
    blockDim.x = B;
    gridDim.x = blocks;
    for (int i=0; i<blocks; ++i) {
      blockIdx.x = i;
      kernel();
      __syncthreads();
    }
  });
  for (auto& thread : threads) thread.join();
}

int main() {
  std::vector<fp> table(4*32*W*4), weight(E*W), x(NH*3*C), y(E*Y);
  auto fill = [](auto& v, int mod) {
    for (size_t i=0; i<v.size(); ++i) v[i] = fp(int(i%mod)-mod/2) / 8;
  };
  fill(table,13); fill(weight,11); fill(x,7); fill(y,5);
  RowRange rows{ptr,ptr+1};
  for (bool materialised : {false,true}) {
    Spline sp{};
    sp.r_cut = sp.n_int = 32;
    sp.n_el = 2; sp.n_out = W;
    sp.table = table.data(); sp.pair_table = pair_table;
    sp.seg_len = sp.inv_seg_len = 1;
    for (int i=0; i<32; ++i) {
      sp.seg_n[i] = 1; sp.seg_start[i] = i; sp.seg_inv_h[i] = 1;
    }
    Weights ws{};
    ws.wstride = W;
    if (materialised) ws.Wm = weight.data();
    std::vector<fp> out(N*3*C, NAN), expected(N*3*C);
    for (int n=0; n<N; ++n) for (int e=ptr[n]; e<ptr[n+1]; ++e) {
      const int s = sender[e];
      if (!materialised && distance[e] >= 32) continue;
      auto w = [&](int col) {
        if (materialised) return weight[e*W+col];
        const int q = int(distance[e]);
        const fp t = distance[e]-q;
        const fp* a = &table[4*((pair_table[2*species[s]+species[n]]*32+q)*W+col)];
        return a[0]+t*a[1]+t*t*a[2]+t*t*t*a[3];
      };
      for (int u=0; u<C; ++u) {
        const fp a = x[3*s*C+u], b = x[(3*s+1)*C+u], v = y[Y*e], t = y[Y*e+1];
        expected[3*n*C+u] += w(u)*((.5*v-.25*t)*a+.75*t*b)+w(u+C)*v*a;
        expected[(3*n+1)*C+u] += w(u+C)*.5*t*b;
      }
    }
    launch(N*((C+B-1)/B), [&] {
      run_forward(N,NH,sp,ws,rows,sender,species,species,distance,y.data(),Y,x.data(),out.data());
    });
    assert(out == expected);
  }
}
