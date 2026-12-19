// CUDA exact environment refinement (#788). One warp owns a complete receiver row.
#include "turbomace/cuda_repeated.hpp"
#include "cuda_buffer.hpp"

#include <cuda/atomic>
#include <stdexcept>

namespace turbomace {
namespace {

constexpr unsigned kMask = 0xffffffffu;
constexpr int kSmall = 128;

// Test a construction, not proximity to a lattice. Per axis, the entire
// array must be reproducible by one recipe: k*h, or a cell translation
// plus a basis offset in halves or quarters. ASE repeats use the latter.
// A single mismatched coordinate rules out that recipe for the whole axis.
__global__ void lattice_axes(int n, const double* pos, double* ticks, double* pitch, int* failed) {
  const int d = blockIdx.x, t = threadIdx.x;
  __shared__ double minima[256];
  double h = 7.;
  for (int i = t; i < n; i += 256) {
    const double x = pos[3*i+d];
    if (x > 0. && x < h) h = x;
  }
  minima[t] = h;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (t < stride) minima[t] = fmin(minima[t], minima[t+stride]);
    __syncthreads();
  }
  h = minima[0];
  int recipes = 7;
  if (h >= 0.5 && h <= 6.) {
    for (int i = t; i < n; i += 256) {
      const double x = pos[3*i+d];
      if (!(x >= 0. && x <= 256.)) { recipes = 0; break; }
      const int k = int(x/h + 0.5);
      ticks[3*i+d] = k;
      if (x != __dmul_rn(k, h)) recipes &= ~1;
      if (x != __dadd_rn(__dmul_rn(k & ~1, h), __dmul_rn(k & 1, h))) recipes &= ~2;
      if (x != __dadd_rn(__dmul_rn(k & ~3, h), __dmul_rn(k & 3, h))) recipes &= ~4;
      if (!recipes) break;
    }
  } else {
    recipes = 0;
  }
  const bool direct = __syncthreads_and(recipes & 1);
  const bool halves = __syncthreads_and(recipes & 2);
  const bool quarters = __syncthreads_and(recipes & 4);
  if (!t) {
    const bool ok = direct || halves || quarters;
    pitch[d] = ok ? h : 0.;
    if (!ok) atomicOr(failed, 1);
  }
}

// Even a verified lattice can straddle a radial cutoff after cancellation
// of large coordinates. Bound the component error and reject a changed
// vector near the cutoff or at short range before using the compact graph.
__global__ void lattice_images(int n, int e, const int* src, const int* dst, const double* pos,
                               const double* shift, const double* ticks, const double* pitch,
                               double* images, int* failed) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= e || !pitch[0] || !pitch[1] || !pitch[2]) return;
  const int i = dst[q], j = src[q];
  if (unsigned(i) >= unsigned(n) || unsigned(j) >= unsigned(n)) { atomicOr(failed, 1); return; }
  double r2 = 0.;
  bool changed = false;
  for (int d = 0; d < 3; ++d) {
    const double s = shift[3LL*q+d], h = pitch[d];
    if (!(fabs(s) <= 256.)) { atomicOr(failed, 1); return; }
    const double k = nearbyint(s/h);
    const double v = pos[3*i+d] - pos[3*j+d] + s;
    const double grid = (ticks[3*i+d] - ticks[3*j+d] + k)*h;
    if (k*h != s || fabs(v-grid) > 0x1p-44) { atomicOr(failed, 1); return; }
    changed |= v != grid;
    r2 += grid*grid;
    images[3LL*q+d] = k;
  }
  if (changed && (r2 < 1. || fabs(r2-36.) < 1.e-10)) atomicOr(failed, 1);
}

__device__ unsigned mix(unsigned v) {
  v ^= v >> 16;
  v *= 0x7feb352du;
  v ^= v >> 15;
  v *= 0x846ca68bu;
  return v ^ (v >> 16);
}

// The ordinary engine constructs v in double even for fp32 features. Use
// exact magnitudes from those same operations. A signed index into this
// axis dictionary keeps each component in ten bits, with zero at index
// 512. Each component has its own ten-bit field, so an unrelated axis
// need not compete for the same 511 magnitudes.
constexpr int kWords = 512;
// Stop after 512 distinct magnitudes, well before the hash table fills.
// Keep a dense insertion list for the small rank kernel below.
constexpr int kSlots = 2048;
constexpr int kScratch = 3 * (kSlots + kWords);
using Word = unsigned long long;
__global__ void collect(int n, int e, const int* sender, const int* receiver, const double* pos,
                        const double* shifts, Word* keys, int* status) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= e) return;

  const int i = receiver[q], j = sender[q];
  if (unsigned(i) >= unsigned(n) || unsigned(j) >= unsigned(n)) return;
  for (int d = 0; d < 3; ++d) {
    cuda::atomic_ref<int, cuda::thread_scope_device> count(status[7+d]);
    if (count.load(cuda::memory_order_relaxed) >= kWords) return;
    const double v = fabs(pos[3*i+d] - pos[3*j+d] + shifts[3LL*q+d]);
    if (!isfinite(v)) { atomicOr(status, 2); return; }
    if (!v) continue;
    const Word val = __double_as_longlong(v);
    unsigned ix = mix(unsigned(val) ^ unsigned(val >> 32));
    for (int step = 0; step < kSlots; ++step) {
      cuda::atomic_ref<Word, cuda::thread_scope_device> slot(keys[d*kSlots + ((ix+step) & (kSlots-1))]);
      // Common values are already present. A read avoids serialising
      // millions of successful probes on a few global addresses.
      Word old = slot.load(cuda::memory_order_relaxed);
      if (!old && slot.compare_exchange_strong(old, val, cuda::memory_order_relaxed)) {
        const int index = count.fetch_add(1, cuda::memory_order_relaxed);
        if (index < kWords) keys[3*kSlots + d*kWords + index] = val;
        break;
      }
      if (old == val) break;
      if ((step & 7) == 7 && count.load(cuda::memory_order_relaxed) >= kWords) return;
    }
  }
}

// Sorting the small dictionary by magnitude keeps the same canonical row
// order regardless of insertion races or the input edge permutation.
__global__ void ranks(const Word* keys, double* dict, int* status) {
  const int t = threadIdx.x;
  const int axis = blockIdx.x;
  keys += axis*kWords;
  dict += axis*kWords;
  if (status[7+axis] >= kWords) {
    if (!t) atomicOr(status, 2);
    return;
  }
  __shared__ double vals[kWords];
  const double x = vals[t] = __longlong_as_double(keys[t]);
  __syncthreads();
  if (!t) dict[0] = 0;
  if (!x) return;
  int rank = 1;
  for (int j = 0; j < kWords; ++j) rank += vals[j] > 0 && vals[j] < x;
  dict[rank] = x;
}

__device__ int encode(int i, int j, int e, const double* pos, const double* shift,
                      const double* dict, int* status) {
  int code = 0;
  for (int d = 0; d < 3; ++d) {
    const double v = pos[3*i+d] - pos[3*j+d] + shift[3LL*e+d];
    const double x = fabs(v);
    int a = 0, b = status[7+d];
    const double* sorted = dict + d*kWords;
    while (a < b) {
      const int m = (a+b)/2;
      if (sorted[m] < x) a = m+1;
      else b = m;
    }
    if (sorted[a] != x) { atomicOr(status, 2); return 0; }
    code = (code << 10) | (v < 0 ? 512-a : 512+a);
  }
  return code;
}

// Sort long rows in place in the output buffers. Merge two ascending runs by
// comparing mirrored pairs first, then halve the stride as in bitonic merge.
// Every comparison puts the smaller key first. Missing lanes in the trailing
// run behave as +infinity, so there is no padding or extra per-edge scratch.
__device__ void sort_long(int* codes, int* nbr, unsigned degree, int* status) {
  for (unsigned width = 1; width < degree; width <<= 1) {
    for (unsigned d = width; d; d >>= 1) {
      const unsigned flip = d == width ? 2*d - 1 : d;
      for (unsigned a = threadIdx.x; a < degree; a += 32) {
        if (a & d) continue;
        const unsigned b = a ^ flip;
        if (b < degree && codes[a] > codes[b]) {
          const int key = codes[a], node = nbr[a];
          codes[a] = codes[b];
          nbr[a] = nbr[b];
          codes[b] = key;
          nbr[b] = node;
        }
      }
      __syncwarp();
    }
  }
  for (unsigned k = threadIdx.x + 1; k < degree; k += 32)
    if (codes[k] == codes[k - 1]) atomicOr(status, 4);
}

// Group unsorted edges into rows without loading a general GPU sort library.
// Rejected edges are omitted from both passes, so no invalid index reaches
// any row kernel. The direction sort below makes scatter order immaterial.
__global__ void count_rows(int n, int e, int ns, const int* species, const int* system, const double* x,
                           const int* sender, const int* receiver, int* counts, int* flags) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) {
    if (system[k] || unsigned(species[k]) >= unsigned(ns)) atomicOr(flags, 1);
    for (int d = 0; d < 3; ++d)
      if (!isfinite(x[3*k+d])) atomicOr(flags, 2);
  }
  if (k < e) {
    if (unsigned(sender[k]) >= unsigned(n) || unsigned(receiver[k]) >= unsigned(n)) atomicOr(flags, 1);
    else atomicAdd(counts + receiver[k], 1);
  }
}

// One block scans contiguous strips. The one-million-row admission cap
// keeps the largest product (256*n), population and 3*n within signed int.
__global__ void offsets_of(int n, int* counts, int* off) {
  __shared__ int totals[256];
  const int t = threadIdx.x, begin = (t*n)/256, end = ((t+1)*n)/256;
  int sum = 0;
  for (int i = begin; i < end; ++i) sum += counts[i];
  totals[t] = sum;
  __syncthreads();
  for (int d = 1; d < 256; d *= 2) {
    int prev = t < d ? 0 : totals[t-d];
    __syncthreads();
    totals[t] += prev;
    __syncthreads();
  }
  if (t == 255) off[n] = totals[t];
  int base = totals[t] - sum;
  for (int i = begin; i < end; ++i) {
    const int size = counts[i];
    off[i] = counts[i] = base;
    base += size;
  }
}

__global__ void index_rows(int n, int e, const int* sender, const int* receiver, int* cursors, int* order) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < e && unsigned(sender[k]) < unsigned(n) && unsigned(receiver[k]) < unsigned(n))
    order[atomicAdd(cursors + receiver[k], 1)] = k;
}

__global__ void order_rows(const int* off, const int* order, const int* sender, const double* pos, const double* shift,
                           const double* dict, int* direction, int* nbr, int* status) {
  if (status[7] >= kWords || status[8] >= kWords || status[9] >= kWords) return;
  const int i = blockIdx.x, lane = threadIdx.x;
  const int lo = off[i], hi = off[i + 1];
  if (lo < 0 || hi < lo || (!i && lo)) {
    if (!lane) atomicOr(status, 1);
    return;
  }
  const int degree = hi - lo;
  if (degree > kSmall) {
    for (unsigned k = lane; k < unsigned(degree); k += 32) {
      const int e = lo + k;
      direction[e] = encode(i, sender[order[e]], order[e], pos, shift, dict, status);
      nbr[e] = sender[order[e]];
    }
    __syncwarp();
    sort_long(direction + lo, nbr + lo, degree, status);
    return;
  }

  // Short rows rank directly in shared memory. The original index breaks
  // ties so even a rejected row never writes the same output slot twice.
  __shared__ int codes[kSmall];
  for (int k = lane; k < degree; k += 32)
    codes[k] = encode(i, sender[order[lo+k]], order[lo+k], pos, shift, dict, status);
  __syncwarp();
  for (int k = lane; k < degree; k += 32) {
    const int code = codes[k];
    int rank = 0;
    for (int t = 0; t < degree; ++t) {
      const int a = codes[t];
      rank += a < code || (a == code && t < k);
      if (a == code && t != k) atomicOr(status, 4);
    }
    direction[lo+rank] = code;
    nbr[lo+rank] = sender[order[lo+k]];
  }
}

// Each row has unique directions after order_rows. An opposite vector with
// the opposite endpoints must exist, including for repeated periodic images.
__global__ void verify_reverse(const int* off, const int* dir, const int* nbr, int* status) {
  if (status[7] >= kWords || status[8] >= kWords || status[9] >= kWords) return;
  const int i = blockIdx.x;
  for (int k = off[i] + threadIdx.x; k < off[i+1]; k += 32) {
    const int j = nbr[k], end = off[j+1];
    const int want = (1024 << 20) + (1024 << 10) + 1024 - dir[k];
    int lo = off[j], hi = end;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (dir[mid] < want) lo = mid + 1;
      else hi = mid;
    }
    if (lo == end || dir[lo] != want || nbr[lo] != i) atomicOr(status, 8);
  }
}

// Check all six arrays in one pass and one host synchronization. A bit
// difference (even the sign of zero) is a conservative cache miss.
struct Fields {
  const unsigned* p[6];
};
__global__ void compare_fields(Fields x, Fields ref, int n, int e, int* changed) {
  const unsigned sizes[6] = {6u*n, unsigned(n), unsigned(n), unsigned(e), unsigned(e), 6u*e};
  unsigned long long b = blockIdx.x;
  for (int f = 0; f < 6; ++f) {
    const unsigned blocks = (unsigned(sizes[f]) + blockDim.x - 1) / blockDim.x;
    if (b < blocks) {
      const unsigned k = b * blockDim.x + threadIdx.x;
      const bool diff = k < unsigned(sizes[f]) && x.p[f][k] != ref.p[f][k];
      if (__syncthreads_or(diff) && !threadIdx.x) atomicOr(changed, 1);
      return;
    }
    b -= blocks;
  }
}

__global__ void refine(const int* off, const int* dir, const int* nbr, const int* prev,
                       int* slots, unsigned mask, int* next, int* status, int round) {
  if (status[0] || (round > 1 && 10LL * status[1] >= 9LL * gridDim.x)) return;
  const int i = blockIdx.x, lane = threadIdx.x, a = off[i];
  // The signature includes the old label. Equality of class counts
  // therefore proves the partition is already stable.
  if (round > 2 && status[round-1] == status[round-2]) {
    if (!lane) {
      next[i] = prev[i];
      if (!i) status[round] = status[round-1];
    }
    return;
  }
  const unsigned degree = off[i+1] - a;
  unsigned h = lane ? 0 : mix(prev[i]);
  for (unsigned k = lane; k < degree; k += 32)
    h += mix(dir[a+k] ^ mix(prev[nbr[a+k]]));
  for (int step = 16; step; step >>= 1) h += __shfl_down_sync(kMask, h, step);
  unsigned slot = __shfl_sync(kMask, h, 0) & mask;
  // Every representative points into immutable previous-round data. Resolve
  // collisions by comparing the complete signature, including multiplicities.
  for (;;) {
    int j = 0;
    if (!lane) j = atomicCAS(&slots[slot], -1, i);
    j = __shfl_sync(kMask, j, 0);
    if (j < 0) {
      if (!lane) {
        next[i] = i;
        atomicAdd(status + round, 1);
      }
      return;
    }
    const int b = off[j];
    if (prev[i] == prev[j] && degree == unsigned(off[j+1] - b)) {
      bool ok = true;
      for (unsigned k = lane; k < degree; k += 32)
        ok &= dir[a+k] == dir[b+k] && prev[nbr[a+k]] == prev[nbr[b+k]];
      if (__all_sync(kMask, ok)) {
        if (!lane) next[i] = j;
        return;
      }
    }
    slot = (slot + 1) & mask;
  }
}

// Gather only representative rows and rebuild their exact shifts.
__global__ void compact_rows(const int* off, const int* roots, const int* inverse, const int* dest,
                             const int* dir, const int* nbr, const double* dict, int* src, int* dst, double* shifts) {
  int i = blockIdx.x, r = roots[i];
  for (int k = off[r] + threadIdx.x; k < off[r+1]; k += 32) {
    int a = dest[i] + k - off[r];
    src[a] = inverse[nbr[k]];
    dst[a] = i;
    for (int d = 0; d < 3; ++d) {
      const int index = ((dir[k] >> (20-10*d)) & 1023) - 512;
      shifts[3LL*a+d] = index < 0 ? -dict[d*kWords-index] : dict[d*kWords+index];
    }
  }
}

// Include each representative in a fixed order, once per force class.
// Accumulate in double, then expand to the original atom order on device.
__global__ void reduce_forces(int groups, const int* starts, const int* order, const double* f, double* out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 3*groups) return;
  const int i = t/3, d = t%3;
  double sum = 0;
  for (int j = starts[i]; j < starts[i+1]; ++j) sum += f[3*order[j]+d];
  out[t] = sum;
}

__global__ void lift(int n, const int* group, const int* owner, const double* mass, const double* f,
                     const double* energy, double* forces, double* site) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (forces) {
    const int j = group[i];
    for (int d = 0; d < 3; ++d)
      forces[3*i+d] = mass ? f[3*j+d] / mass[j] : f[3*j+d];
  }
  if (site) site[i] = energy[owner[i]];
}

}  // namespace

void cuda_repeated_lattice(int n, int e, uintptr_t src, uintptr_t dst, uintptr_t pos, uintptr_t shift,
                           uintptr_t ticks, uintptr_t images, uintptr_t pitch, uintptr_t failed, uintptr_t stream) {
  using cuda_detail::check_buffer_cuda;
  if (n <= 0 || n > (1<<20) || e <= 0 || e >= (1<<29) || !src || !dst || !pos || !shift ||
      !ticks || !images || !pitch || !failed)
    throw std::invalid_argument("repeated lattice: invalid sizes or null device array");
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto xyz = reinterpret_cast<const double*>(pos);
  auto units = reinterpret_cast<double*>(ticks);
  auto step = reinterpret_cast<double*>(pitch);
  auto flag = reinterpret_cast<int*>(failed);
  check_buffer_cuda(cudaMemsetAsync(flag, 0, sizeof(int), s), "repeated lattice reset");
  lattice_axes<<<3, 256, 0, s>>>(n, xyz, units, step, flag);
  lattice_images<<<(e+255)/256, 256, 0, s>>>(n, e, reinterpret_cast<const int*>(src),
      reinterpret_cast<const int*>(dst), xyz, reinterpret_cast<const double*>(shift), units, step,
      reinterpret_cast<double*>(images), flag);
  check_buffer_cuda(cudaGetLastError(), "repeated lattice check");
}

void cuda_repeated_lift(int n, int groups, uintptr_t group, uintptr_t owner, uintptr_t mass,
                        uintptr_t starts, uintptr_t order, uintptr_t scratch, uintptr_t f, uintptr_t energy,
                        uintptr_t forces, uintptr_t site, uintptr_t stream) {
  using cuda_detail::check_buffer_cuda;
  if (n <= 0 || n > (1 << 20) || groups < 0 || groups > n || (forces && (!group || !f)) ||
      (site && (!owner || !energy)) || (groups && (!starts || !order || !scratch || !f)))
    throw std::invalid_argument("repeated lift: invalid arrays");
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto values = reinterpret_cast<const double*>(f);
  if (groups) {
    auto sums = reinterpret_cast<double*>(scratch);
    reduce_forces<<<(3*groups+255)/256, 256, 0, s>>>(groups, reinterpret_cast<const int*>(starts),
        reinterpret_cast<const int*>(order), values, sums);
    check_buffer_cuda(cudaGetLastError(), "repeated force reduction");
    values = sums;
  }
  lift<<<(n+255)/256, 256, 0, s>>>(n, reinterpret_cast<const int*>(group), reinterpret_cast<const int*>(owner),
      reinterpret_cast<const double*>(mass), values, reinterpret_cast<const double*>(energy),
      reinterpret_cast<double*>(forces), reinterpret_cast<double*>(site));
  check_buffer_cuda(cudaGetLastError(), "repeated lift");
}

void cuda_repeated_compact(int count, uintptr_t off, uintptr_t roots, uintptr_t inverse, uintptr_t dest,
                           uintptr_t dir, uintptr_t nbr, uintptr_t dict, uintptr_t src, uintptr_t dst, uintptr_t shifts,
                           uintptr_t stream) {
  if (count <= 0 || !off || !roots || !inverse || !dest || !dir || !nbr || !dict || !src || !dst || !shifts)
    throw std::invalid_argument("repeated rows: missing inputs");
  compact_rows<<<count, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const int*>(off), reinterpret_cast<const int*>(roots), reinterpret_cast<const int*>(inverse),
      reinterpret_cast<const int*>(dest), reinterpret_cast<const int*>(dir), reinterpret_cast<const int*>(nbr),
      reinterpret_cast<const double*>(dict), reinterpret_cast<int*>(src), reinterpret_cast<int*>(dst), reinterpret_cast<double*>(shifts));
  cuda_detail::check_buffer_cuda(cudaGetLastError(), "repeated rows compact");
}

void cuda_repeated_changed(int n, int e, uintptr_t pos, uintptr_t sp, uintptr_t sys, uintptr_t src,
                           uintptr_t dst, uintptr_t shift, uintptr_t x0, uintptr_t s0, uintptr_t y0,
                           uintptr_t a0, uintptr_t b0, uintptr_t h0, uintptr_t changed, uintptr_t stream) {
  using cuda_detail::check_buffer_cuda;
  if (n <= 0 || n > (1 << 20) || e <= 0 || e >= (1<<29) || !changed)
    throw std::invalid_argument("repeated inputs: invalid sizes or status");
  const uintptr_t inputs[] = {pos, sp, sys, src, dst, shift, x0, s0, y0, a0, b0, h0};
  Fields x, ref;
  for (int i = 0; i < 6; ++i) {
    if (!inputs[i] || !inputs[i+6])
      throw std::invalid_argument("repeated inputs: null pointer");
    x.p[i] = reinterpret_cast<const unsigned*>(inputs[i]);
    ref.p[i] = reinterpret_cast<const unsigned*>(inputs[i+6]);
  }
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto flag = reinterpret_cast<int*>(changed);
  check_buffer_cuda(cudaMemsetAsync(flag, 0, sizeof(int), s), "repeated inputs clear");
  const unsigned blocks = (6u*n+255)/256 + 2*((n+255)/256) + 2*((e+255)/256) + (6u*e+255)/256;
  compare_fields<<<blocks, 256, 0, s>>>(x, ref, n, e, flag);
  check_buffer_cuda(cudaGetLastError(), "repeated inputs compare");
}

void cuda_repeated_classes(int n, int e, int ns, int cap, uintptr_t system, uintptr_t receiver, uintptr_t order,
                           uintptr_t off, uintptr_t sender, uintptr_t pos, uintptr_t shift,
                           uintptr_t species, uintptr_t direction, uintptr_t nbr, uintptr_t slots, uintptr_t temp,
                           uintptr_t label, uintptr_t fourth, uintptr_t dict, uintptr_t status, uintptr_t stream) {
  using cuda_detail::check_buffer_cuda;
  if (n <= 0 || n > (1 << 20) || e <= 0 || e >= (1<<29) || ns <= 0 || cap < 2*kScratch || cap <= n || (cap & (cap - 1)))
    throw std::invalid_argument("repeated classes: require positive n and power-of-two capacity at least 16384 and greater than n");
  if (!receiver || !order || !system || !off || !sender || !pos || !shift || !species || !direction || !nbr || !slots || !temp ||
      !label || !fourth || !dict || !status)
    throw std::invalid_argument("repeated classes: null device array");
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto offsets = reinterpret_cast<int*>(off);
  auto codes = reinterpret_cast<int*>(direction);
  auto nodes = reinterpret_cast<int*>(nbr);
  auto flags = reinterpret_cast<int*>(status);
  auto table = reinterpret_cast<int*>(slots);
  auto result = reinterpret_cast<int*>(label);
  auto scratch = reinterpret_cast<int*>(temp);
  check_buffer_cuda(cudaMemsetAsync(flags, 0, 10*sizeof(int), s), "repeated classes status");
  auto snd = reinterpret_cast<const int*>(sender);
  auto rec = reinterpret_cast<const int*>(receiver);
  auto perm = reinterpret_cast<int*>(order);
  auto xyz = reinterpret_cast<const double*>(pos);
  check_buffer_cuda(cudaMemsetAsync(scratch, 0, n*sizeof(int), s), "repeated row counts");
  count_rows<<<((e > n ? e : n)+255)/256, 256, 0, s>>>(n, e, ns, reinterpret_cast<const int*>(species),
      reinterpret_cast<const int*>(system), xyz, snd, rec, scratch, flags);
  offsets_of<<<1, 256, 0, s>>>(n, scratch, offsets);
  index_rows<<<(e+255)/256, 256, 0, s>>>(n, e, snd, rec, scratch, perm);
  check_buffer_cuda(cudaGetLastError(), "repeated classes row indices");
  check_buffer_cuda(cudaMemsetAsync(table, 0, kScratch*sizeof(Word), s), "repeated dictionary clear");
  auto keys = reinterpret_cast<Word*>(table);
  auto values = reinterpret_cast<double*>(dict);
  // Disordered inputs usually exhaust this table within the first few
  // hundred edges. Seed it before launching all the remaining probes to
  // avoid many concurrent linear scans on a saturated table.
  const int seed = e < 2048 ? e : 2048;
  auto shifts = reinterpret_cast<const double*>(shift);
  collect<<<(seed+255)/256, 256, 0, s>>>(n, seed, snd, rec, xyz, shifts, keys, flags);
  if (e > seed)
    collect<<<(e-seed+255)/256, 256, 0, s>>>(n, e-seed, snd+seed, rec+seed, xyz,
                                           shifts+3*seed, keys, flags);
  ranks<<<3, kWords, 0, s>>>(keys + 3*kSlots, values, flags);
  order_rows<<<n, 32, 0, s>>>(offsets, perm, snd, xyz,
                               reinterpret_cast<const double*>(shift), values, codes, nodes, flags);
  check_buffer_cuda(cudaGetLastError(), "repeated classes order rows");
  verify_reverse<<<n, 32, 0, s>>>(offsets, codes, nodes, flags);
  check_buffer_cuda(cudaGetLastError(), "repeated classes verify reverse");
  const int* prev = reinterpret_cast<const int*>(species);
  for (int round = 1; round <= 6; ++round) {
    int* next = (round & 1) ? scratch : result;
    check_buffer_cuda(cudaMemsetAsync(table, 255, size_t(cap)*sizeof(int), s), "repeated classes slots");
    refine<<<n, 32, 0, s>>>(offsets, codes, nodes, prev, table, unsigned(cap-1), next, flags, round);
    check_buffer_cuda(cudaGetLastError(), "repeated classes refine");
    if (round == 4)
      check_buffer_cuda(cudaMemcpyAsync(reinterpret_cast<int*>(fourth), result, size_t(n)*sizeof(int),
                                       cudaMemcpyDeviceToDevice, s), "repeated classes fourth");
    prev = next;
  }
}

}  // namespace turbomace
