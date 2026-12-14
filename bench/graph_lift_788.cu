// Exact lattice prototype, one warp per receiving atom, at most 64 incoming images.
// All caller tensors and launches use one current CUDA stream. Endpoints here
// are the transpose of the symmetric CUDA search, hence the negated shift.
#include <cuda_runtime.h>
#include <cstdint>

constexpr unsigned mask = 0xffffffffu;
__global__ void order_rows(const int* off, const int* sender, const double* x,
                           const double* shift, int* dir, int* nbr, int* flags) {
    int i = blockIdx.x, lane = threadIdx.x;
    int lo = off[i], deg = off[i + 1] - lo;
    if (deg > 64 || deg < 0) {
        if (!lane) atomicOr(flags, 1);
        return;
    }
    __shared__ int codes[64];
    for (int k = lane; k < deg; k += 32) {
        int e = lo + k, j = sender[e], code = 0;
        for (int d = 0; d < 3; ++d) {
            double v = (x[3*i+d] - x[3*j+d] - shift[3*e+d]) * 64.;
            if (!(v >= -511. && v <= 511. && v == trunc(v))) {
                atomicOr(flags, 2);
                v = 0;
            }
            code = (code << 10) | (int(v) + 512);
        }
        codes[k] = code;
    }
    __syncwarp();
    for (int k = lane; k < deg; k += 32) {
        int code = codes[k], rank = 0;
        for (int t = 0; t < deg; ++t) {
            int a = codes[t];
            rank += (a < code) || (a == code && t < k);
            if (a == code && t != k) atomicOr(flags, 4);
        }
        dir[lo+rank] = code;
        nbr[lo+rank] = sender[lo+k];
    }
}

__device__ unsigned mix(unsigned v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

__global__ void refine(const int* off, const int* dir, const int* nbr, const int* prev,
                       int* slots, unsigned slots_mask, int* next, int* unique, const int* flags) {
    if (*flags || (unique != flags + 1 && flags[1] * 10 >= int(gridDim.x) * 9)) return;
    int i = blockIdx.x, t = threadIdx.x, a = off[i], deg = off[i+1] - a;
    unsigned h = t ? 0 : mix(prev[i]);
    for (int k = t; k < deg; k += 32)
        h += mix(dir[a+k] ^ mix(prev[nbr[a+k]]));
    for (int step = 16; step; step >>= 1) h += __shfl_down_sync(mask, h, step);
    unsigned slot = __shfl_sync(mask, h, 0) & slots_mask;
    // Concurrent representatives are read only from immutable previous-round
    // data. A hash hit never merges labels until the whole row matches.
    for (;;) {
        int j = 0;
        if (!t) j = atomicCAS(&slots[slot], -1, i);
        j = __shfl_sync(mask, j, 0);
        if (j < 0) {
            if (!t) { next[i] = i; atomicAdd(unique, 1); }
            return;
        }
        int b = off[j];
        if (prev[i] == prev[j] && deg == off[j+1] - b) {
            bool ok = true;
            for (int k = t; k < deg; k += 32)
                ok &= dir[a+k] == dir[b+k] && prev[nbr[a+k]] == prev[nbr[b+k]];
            if (__all_sync(mask, ok)) {
                if (!t) next[i] = j;
                return;
            }
        }
        slot = (slot + 1) & slots_mask;
    }
}

extern "C" int classify(int n, int slots_n, const int* off, const int* sender, const double* x,
                        const double* shift, const int* species, int* dir, int* nbr, int* slots,
                        int* temp, int* label, int* fourth, int* status, cudaStream_t stream) {
    order_rows<<<n,32,0,stream>>>(off,sender,x,shift,dir,nbr,status);
    for (int r = 0; r < 6; r++) {
        if (r == 4) {
            auto copy = cudaMemcpyAsync(fourth, label, n*sizeof(int), cudaMemcpyDeviceToDevice, stream);
            if (copy != cudaSuccess) return int(copy);
        }
        auto err = cudaMemsetAsync(slots, 255, slots_n*sizeof(int), stream);
        if (err != cudaSuccess) return int(err);
        refine<<<n,32,0,stream>>>(off,dir,nbr,r==0?species:(r%2?temp:label),slots,slots_n-1,
                                   r%2?label:temp,status+r+1,status);
    }
    return int(cudaGetLastError());
}
