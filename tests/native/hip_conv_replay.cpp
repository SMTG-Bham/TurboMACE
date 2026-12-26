// Threads execute the emitted code, including the workgroup barriers.
// The HIP compiler and a real AMD device still need separate tests.
#include <algorithm>
#include "hip_block_barrier.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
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
HipHostBarrier* workgroup;
void __syncthreads() { workgroup->arrive_and_wait(); }
// Shuffles are independent within each designated set of 32 threads.
HipHostBarrier group0, group1;
double shuttle[64];
template <class T> T __shfl_down(T x, unsigned delta, int width) {
  const unsigned u = threadIdx.x;
  assert(width == 32 && u < 64);
  auto& group = u < 32 ? group0 : group1;
  shuttle[u] = x;
  group.arrive_and_wait();
  T result = u%32 + delta < 32 ? T(shuttle[u+delta]) : x;
  group.arrive_and_wait();
  return result;
}
#include "kernels.inc"
using DSpline = Spline;
#include "hip_conv_locations.cuh"

constexpr int C = TEST_CHANNELS, N = 3, NH = 4, E = 5, W = 2*C+1;
constexpr int B = C <= 64 ? 64 : 128;
constexpr int Y = 4;
long long ptr[] = {0,0,2,5};
int sender[] = {3,1,2,0,3}, species[] = {0,1,1,0}, pair_table[] = {0,1,2,3};
double distance[] = {.25,1.5,32.,2.75,3.25};

template <class Kernel>
void launch(int blocks, Kernel kernel, int threads_per_block = B) {
  HipHostBarrier wait(threads_per_block);
  workgroup = &wait;
  std::vector<std::thread> threads;
  for (unsigned lane = 0; lane < unsigned(threads_per_block); ++lane) threads.emplace_back([&,lane] {
    threadIdx.x = lane;
    blockDim.x = threads_per_block;
    gridDim.x = blocks;
    for (int i=0; i<blocks; ++i) {
      blockIdx.x = i;
      kernel();
      __syncthreads();
    }
  });
  for (auto& thread : threads) thread.join();
}

// Dense enough to require a second trip round the block, plus an empty
// receiver. Change the geometry without changing any of the row pointers.
void check_boundaries(Spline sp) {
  constexpr int M = 259;
  long long offsets[] = {0, 0, M};
  int snd[M], q[M];
  fp ti[2*M];
  double r[M];
  for (int i=0; i<M; ++i) {
    const double edge = (i/3)%33;
    snd[i] = i%4;
    r[i] = i%3 == 0 ? std::nextafter(edge,0.) : i%3 == 1 ? edge : std::nextafter(edge,33.);
  }
  for (int attempt=0; attempt<2; ++attempt) {
    launch(2, [&] {
      k_hip_conv_locations(sp,{offsets,offsets+1},snd,species,species,r,q,ti);
    },128);
    for (int i=0; i<M; ++i) {
      const fp* row = nullptr;
      fp t = 0, ih = 0;
      bool live = sp.locate(species[snd[i]],species[1],r[i],row,t,ih);
      assert(live == (r[i] < sp.r_cut));
      assert(q[i] == (live ? (row-sp.table)/(4*W) : -1));
      assert(ti[2*i] == t && ti[2*i+1] == ih);
    }
    std::reverse(r,r+M);
  }
}

#if !TEST_LOCATIONS
// Compare the generated reverse pass with the original per-edge input
// derivatives summed by sender. Include an empty row, an incomplete final
// pair of receivers, opposite odd harmonics and an exact cutoff image.
void check_reverse(Spline sp, const std::vector<fp>& x) {
  long long offsets[] = {0,0,3,6};
  int snd[] = {2,2,2,1,1,1}, element[] = {0,0,1}, tables[] = {0,1,1,3};
  double r[] = {.5,2.25,32.,.5,2.25,32.};
  sp.pair_table = tables;
  RowRange rows{offsets,offsets+1};
  std::vector<fp> go(N*3*C), y(6*Y), gy(6*Y,.125), gr(6,-.25), gh(N*3*C,.25), edge(6*3*C);
  for (int j=0; j<N*3*C; ++j) go[j] = fp(j%7-3)/8;
  for (int i=0; i<6; ++i) {
    y[Y*i] = .25;
    y[Y*i+1] = fp(i%3+1)*(i<3 ? .125 : -.125);
  }
  auto ry=gy, rr=gr, rh=gh;
  launch(N,[&] {
    run_buffered(N,N,sp,Weights{},rows,snd,element,element,r,y.data(),1,x.data(),
                 go.data(),ry.data(),rr.data(),edge.data());
  },64);
  for (int e=0; e<6; ++e)
    for (int j=0; j<3*C; ++j) rh[snd[e]*3*C+j] += edge[e*3*C+j];
  launch((N+1)/2,[&] {
    run_reverse(N,N,sp,Weights{},rows,snd,element,element,r,y.data(),1,x.data(),
                go.data(),gy.data(),gr.data(),gh.data());
  },64);
  assert(ry==gy && rr==gr && rh==gh);
  assert(std::any_of(gh.begin(),gh.end(),[](fp v){return v!=.25;}));
}
#endif

int main() {
  std::vector<fp> table(4*64*W*4), weight(E*W), x(NH*3*C), y(E*Y);
  auto fill = [](auto& v, int mod) {
    for (size_t i=0; i<v.size(); ++i) v[i] = fp(int(i%mod)-mod/2) / 8;
  };
  fill(table,13); fill(weight,11); fill(x,7); fill(y,5);
  RowRange rows{ptr,ptr+1};
  // Run materialised weights and a direct fallback through the optional
  // signature too. For cached calls a null distance array catches any
  // accidental reads, including the receiver's look-ahead.
  for (int path=0; path<(TEST_LOCATIONS ? 4 : 2); ++path) {
    const bool materialised = path == 1, per_pair = path == 3;
    Spline sp{};
    sp.r_cut = sp.n_int = 32;
    sp.n_el = 2; sp.n_out = W;
    sp.table = table.data(); sp.pair_table = pair_table;
    sp.seg_len = sp.inv_seg_len = 1;
    for (int i=0; i<32; ++i) {
      sp.seg_n[i] = 1; sp.seg_start[i] = i; sp.seg_inv_h[i] = 1;
    }
    double2 records[4*16];
    if (per_pair) {
      for (int pair=0; pair<4; ++pair) for (int j=0; j<16; ++j) {
        auto& rec = records[pair*16+j];
        rec.x = (pair+1)*.5;
        const int2 sn{pair*64+j*4,pair+1};
        std::memcpy(&rec.y,&sn,sizeof(sn));
      }
      sp.pseg = records;
      sp.nsp = 16; sp.pseg_len = 2; sp.inv_pseg_len = .5;
    }
    std::vector<fp> planes;
    if constexpr (sizeof(fp)==8) {
      planes.resize(table.size());
      sp.cstride = 2; sp.cdoff = 2*W;
      for (int q=0; q<4*64; ++q) for (int col=0; col<W; ++col) for (int k=0; k<4; ++k)
        planes[4*q*W+2*col+(k/2)*2*W+k%2] = table[4*(q*W+col)+k];
      sp.table = planes.data();
    }
#if !TEST_LOCATIONS
    if (!materialised) check_reverse(sp,x);
#endif
    const double* r = distance;
#if TEST_LOCATIONS
    int q[E];
    fp ti[2*E];
    cached_q = nullptr;
    cached_t = nullptr;
    if (path >= 2) {
      check_boundaries(sp);
      launch(N, [&] {
        k_hip_conv_locations(sp,rows,sender,species,species,distance,q,ti);
      },128);
      cached_q = q;
      cached_t = ti;
      r = nullptr;
    }
#endif
    Weights ws{};
    ws.wstride = W;
    if (materialised) ws.Wm = weight.data();
    auto spline = [&](int e, int n, int col, bool derivative) {
      const int pair = pair_table[2*species[sender[e]]+species[n]];
      const int segment = int(distance[e]/(per_pair ? 2 : 1));
      const fp ih = per_pair ? (pair+1)*.5 : 1;
      const fp x = (distance[e]-segment*(per_pair ? 2 : 1))*ih;
      const int row = (per_pair ? pair*64+segment*4 : pair*32+segment)+int(x);
      const fp t = x-int(x);
      const fp* a = &table[4*(row*W+col)];
      if (derivative) return (a[1]+2*t*a[2]+3*t*t*a[3])*ih;
      return a[0]+t*a[1]+t*t*a[2]+t*t*t*a[3];
    };
    std::vector<fp> out(N*3*C, NAN), expected(N*3*C);
    for (int n=0; n<N; ++n) for (int e=ptr[n]; e<ptr[n+1]; ++e) {
      const int s = sender[e];
      if (!materialised && distance[e] >= 32) continue;
      auto w = [&](int col) {
        if (materialised) return weight[e*W+col];
        return spline(e,n,col,false);
      };
      for (int u=0; u<C; ++u) {
        const fp a = x[3*s*C+u], b = x[(3*s+1)*C+u], v = y[Y*e], t = y[Y*e+1];
        expected[3*n*C+u] += w(u)*((.5*v-.25*t)*a+.75*t*b)+w(u+C)*v*a;
        expected[(3*n+1)*C+u] += w(u+C)*.5*t*b;
      }
    }
    launch(N*((C+B-1)/B), [&] {
      run_forward(N,NH,sp,ws,rows,sender,species,species,r,y.data(),Y,x.data(),out.data());
    });
    assert(out == expected);

    std::vector<fp> go(N*3*C), dw(E*W);
    fill(go,9); fill(dw,17);
    // Check the spline derivative, the materialised radial derivative and
    // attention gradients in both overwrite and accumulation modes.
    for (int mode=0; mode<(materialised ? 3 : 1); ++mode) {
      std::vector<fp> gy(E*Y,.25), gw(E*W,.125), gr(E,-.25);
      auto ry = gy, rw = gw, rr = gr;
      std::vector<fp> edge(E*3*C), ref_edge(edge);
      auto by = gy, bw = gw, br = gr;
      ws.dWm = materialised && mode == 0 ? dw.data() : nullptr;
      ws.gWm = mode ? gw.data() : nullptr;
      ws.ovw = mode == 2;
      for (int n=0; n<N; ++n) for (int e=ptr[n]; e<ptr[n+1]; ++e) {
        const int s = sender[e];
        if (!materialised && distance[e] >= 32) continue;
        auto coeff = [&](int col, bool derivative) {
          if (materialised) return (derivative ? dw : weight)[e*W+col];
          return spline(e,n,col,derivative);
        };
        for (int u=0; u<C; ++u) {
          fp a=x[3*s*C+u], b=x[(3*s+1)*C+u], v=y[Y*e], t=y[Y*e+1];
          fp g=go[3*n*C+u], h=go[(3*n+1)*C+u];
          fp w0=coeff(u,false), w1=coeff(u+C,false);
          fp q0=((.5*v-.25*t)*a+.75*t*b)*g, q1=v*a*g+.5*t*b*h;
          ref_edge[3*e*C+u] = ((.5*v-.25*t)*w0+v*w1)*g;
          ref_edge[(3*e+1)*C+u] = t*(.75*w0*g+.5*w1*h);
          ry[Y*e] += (.5*w0+w1)*a*g;
          ry[Y*e+1] += w0*(-.25*a+.75*b)*g+.5*w1*b*h;
          if (mode) {
            rw[e*W+u] = q0 + (mode == 2 ? 0 : .125);
            rw[e*W+u+C] = q1 + (mode == 2 ? 0 : .125);
          } else rr[e] += q0*coeff(u,true)+q1*coeff(u+C,true);
        }
      }
      int groups = mode ? 4 : 1;
      launch(N*groups, [&] {
        run_receiver(N,NH,sp,ws,rows,sender,species,species,r,y.data(),groups,
                     x.data(),go.data(),gy.data(),gr.data());
      },64);
      assert(gy == ry && gw == rw && gr == rr);
      if (mode) ws.gWm = bw.data();
      launch(N*groups, [&] {
        run_buffered(N,NH,sp,ws,rows,sender,species,species,r,y.data(),groups,
                     x.data(),go.data(),by.data(),br.data(),edge.data());
      },64);
      assert(gy == by && gw == bw && gr == br && edge == ref_edge);
    }
  }
}
