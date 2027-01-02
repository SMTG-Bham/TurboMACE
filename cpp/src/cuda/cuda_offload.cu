// CUDA engine, host offload of tiled layers' conv inputs (engine.host_offload; see cuda_engine_impl.cuh).
//
// At the capacity limit of tiled runs the node arena holds a layer's input H, its gradient and a skip connection's
// gradient during that layer's backward. H cannot share memory with dE/dH: every tile's backward reads H at its
// senders (the replayed conv forward rebuilds what the symmetric contraction's backward reads, then the receiver
// pass), until the last tile. With the offload, H is copied to pinned host memory once its last forward reader has
// run (on a second stream, beside the rest of the forward pass), its device buffer ends there, and each tile of
// the layer's backward fetches the rows of its senders into a device cache: one slot per row, slots kept from tile
// to tile, so only rows the previous tiles did not hold cross PCIe (consecutive tiles share most senders). The conv
// reads H in the cache through each edge's sender remapped to its slot (CConv::h_in), so every sum keeps its order
// and the results are bit-identical.
//
// Prefetch (h_prefetch, TM_H_PREFETCH=0 for the serial fetch): before tile t computes, tile t+1's sender lists (and,
// with regen_edges, its edges) are built into a second set of tile buffers, its misses get slots that tile t does not
// read, and the copy of their rows runs on h_stream while tile t computes. The compute stream waits for that copy
// before the assignment of tile t+2 and before tile t+1 computes. Same host syncs per tile (tile_lists' one).

#include "cuda_engine_impl.cuh"

#include <sys/mman.h>

#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace turbomace {
using namespace TM_NS;

namespace {

constexpr int kHBlocks = 16;
struct HBlocks {  // irreps blocks of H: offsets in the host (N rows) and cache (cap rows) layouts, row widths
  int n = 0;
  int64_t src_off[kHBlocks], dst_off[kHBlocks], dim[kHBlocks];
  int vec[kHBlocks];  // the block's rows can be copied in 16-byte words
};

// distinct senders of one tile: mark[s] holds the last tile that counted s (tiles run one after another)
__global__ void k_hc_count(int64_t ne, const int32_t* __restrict__ snd, int32_t* mark, int32_t* cnt, int tid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  bool first = false;
  if (i < ne) first = atomicExch(&mark[snd[i]], tid) != tid;
  const unsigned m = __ballot_sync(0xffffffffu, first);
  if ((threadIdx.x & 31) == 0 && m) atomicAdd(cnt, __popc(m));
}

// the tile's senders already cached keep their slot (stamped with this tile); the others are misses
__global__ void k_hc_mark(int64_t nsnd, const int32_t* __restrict__ snodes, const int32_t* __restrict__ slot,
                          int32_t* stamp, int32_t* miss, int tid) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b > nsnd) return;
  if (b == nsnd) {  // so that the exclusive sum's last element is the miss count
    miss[b] = 0;
    return;
  }
  const int sl = slot[snodes[b]];
  if (sl >= 0) stamp[sl] = tid;
  miss[b] = sl < 0;
}

// slots no tile from keep_from on needs (empty, or holding rows of earlier tiles only; stamps only grow) are free;
// they are listed from the cache's head on (*head: the slot after the last one filled), so the rows fetched longest
// ago go first. keep_from is this tile (serial fetch) or the tile computing meanwhile (prefetch).
__global__ void k_hc_free(int64_t cap, const int32_t* __restrict__ stamp, const int32_t* __restrict__ head,
                          int32_t* fre, int keep_from) {
  const int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r < cap) fre[r] = stamp[(*head + r) % cap] < keep_from;
  else if (r == cap) fre[r] = 0;
}

__global__ void k_hc_flist(int64_t cap, const int32_t* __restrict__ fre, const int32_t* __restrict__ fidx,
                           const int32_t* __restrict__ head, int32_t* flist) {
  const int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r < cap && fre[r]) flist[fidx[r]] = int32_t((*head + r) % cap);
}

// the k-th miss takes the k-th free slot; its previous row (not a sender of this tile) loses it. owner[sl] = s
// exactly when slot[s] = sl, so an evicted row is never one of this tile's misses. The last miss moves the head.
// mrow[k] is the k-th miss's row, for the copy (which may run on another stream after this).
__global__ void k_hc_assign(int64_t nsnd, int64_t cap, const int32_t* __restrict__ snodes,
                            const int32_t* __restrict__ miss, const int32_t* __restrict__ midx,
                            const int32_t* __restrict__ flist, const int32_t* __restrict__ species, int32_t* slot,
                            int32_t* owner, int32_t* stamp, int32_t* csp, int32_t* head, unsigned long long* fetched,
                            int32_t* mrow, int tid) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nsnd || !miss[b]) return;
  const int s = snodes[b], sl = flist[midx[b]];
  const int old = owner[sl];
  if (old >= 0) slot[old] = -1;
  owner[sl] = s;
  slot[s] = sl;
  stamp[sl] = tid;
  csp[sl] = species[s];
  mrow[midx[b]] = s;
  if (midx[b] == midx[nsnd] - 1) {  // (nobody else reads the head in this kernel)
    *head = int32_t((sl + 1) % cap);
    *fetched += (unsigned long long)midx[nsnd];
  }
}

// rows of the misses from host memory (mapped, read over PCIe) into their slots: one warp per miss, a fixed grid
// striding over them (the count, *nmiss, is on the device), so beside the compute it occupies few SMs
__global__ void k_hc_copy(const int32_t* __restrict__ nmiss, const int32_t* __restrict__ mrow,
                          const int32_t* __restrict__ flist, HBlocks hb, const fp* __restrict__ host,
                          fp* __restrict__ cache) {
  const int lane = int(threadIdx.x & 31);
  const int64_t nw = int64_t(gridDim.x) * (blockDim.x >> 5), nm = *nmiss;
  for (int64_t m = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; m < nm; m += nw) {
    const int64_t s = mrow[m], sl = flist[m];
    for (int k = 0; k < hb.n; ++k) {
      const int64_t dim = hb.dim[k];
      const fp* src = host + hb.src_off[k] + s * dim;
      fp* dst = cache + hb.dst_off[k] + sl * dim;
      if (hb.vec[k]) {
        const int64_t n4 = dim * int64_t(sizeof(fp)) / 16;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int64_t j = lane; j < n4; j += 32) d4[j] = s4[j];
      } else {
        for (int64_t j = lane; j < dim; j += 32) dst[j] = src[j];
      }
    }
  }
}

// each tile edge's sender as its cache slot
__global__ void k_hc_remap(int64_t ne, const int32_t* __restrict__ snd, const int32_t* __restrict__ slot,
                           int32_t* csnd) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < ne) csnd[i] = slot[snd[i]];
}

int64_t read_i64(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return -1;
  char buf[64] = {0};
  const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
  std::fclose(f);
  if (!n || buf[0] < '0' || buf[0] > '9') return -1;  // "max": no limit at this level
  return std::strtoll(buf, nullptr, 10);
}

// Host memory this process can still use: MemAvailable, and the room under every memory limit of its cgroup and
// the cgroup's ancestors (a Slurm job's limit sits on an ancestor of the task's cgroup); -1 when unknown.
int64_t host_available() {
  int64_t avail = -1;
  if (FILE* f = std::fopen("/proc/meminfo", "r")) {
    char line[256];
    long long kb = 0;
    while (std::fgets(line, sizeof line, f))
      if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) {
        avail = int64_t(kb) * 1024;
        break;
      }
    std::fclose(f);
  }
  if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
    char line[4096];
    while (std::fgets(line, sizeof line, f)) {
      std::string s(line);
      while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
      const size_t a = s.find(':'), b = a == std::string::npos ? a : s.find(':', a + 1);
      if (b == std::string::npos) continue;
      const std::string ctl = "," + s.substr(a + 1, b - a - 1) + ",";
      std::string path = s.substr(b + 1), base, lim, use;
      if (ctl == ",,") {  // cgroup v2
        base = "/sys/fs/cgroup";
        lim = "/memory.max";
        use = "/memory.current";
      } else if (ctl.find(",memory,") != std::string::npos) {  // cgroup v1
        base = "/sys/fs/cgroup/memory";
        lim = "/memory.limit_in_bytes";
        use = "/memory.usage_in_bytes";
      } else {
        continue;
      }
      for (;;) {
        const std::string dir = base + (path == "/" ? "" : path);
        const int64_t L = read_i64(dir + lim), U = read_i64(dir + use);
        if (L > 0 && U >= 0 && L < (int64_t(1) << 60)) {
          const int64_t room = std::max<int64_t>(0, L - U);
          avail = avail < 0 ? room : std::min(avail, room);
        }
        if (path.empty() || path == "/") break;
        const size_t k = path.rfind('/');
        path = k == 0 || k == std::string::npos ? "/" : path.substr(0, k);
      }
    }
    std::fclose(f);
  }
  return avail;
}

}  // namespace

// The most distinct senders of any tile of `rows` receivers (the row cache's size), counted once per graph for
// this and every power-of-two size the tile chooser tries, from the stored senders. Without them (dropped for
// regeneration) the largest tile's edge count bounds it; a counts-only graph regenerates them first.
int64_t CudaEngineImpl::h_senders(int64_t R) {
  const int64_t NA = tile_cover(), N = g.N;
  if (h_nsnd_key[0] != graph_epoch || h_nsnd_key[1] != NA) {
    h_nsnd.clear();
    h_nsnd_key[0] = graph_epoch;
    h_nsnd_key[1] = NA;
  }
  if (auto it = h_nsnd.find(R); it != h_nsnd.end()) return it->second;
  if (R <= 0 || NA <= 0) return 0;
  // a counts-only graph (prepare_graph_counts) has no senders to count: regenerate them once (the plan drops them again
  // before the arena when it regenerates; only calls near the capacity limit get here)
  if (g.counts_only && cells_version == version && cl_xw.p) materialise_edges();
  if (!g.sender.p || int64_t(row_ptr_h.size()) < NA + 1) {
    int64_t b = 0;
    for (int64_t n0 = 0; n0 < NA && int64_t(row_ptr_h.size()) > NA; n0 += R)
      b = std::max(b, std::min(N, row_ptr_h[size_t(std::min(NA, n0 + R))] - row_ptr_h[size_t(n0)]));
    return int64_t(row_ptr_h.size()) > NA ? b : N;
  }
  std::vector<int64_t> want{R};
  for (int64_t r = 1024; r <= (int64_t(1) << 15); r *= 2)
    if (r != R && r < N && !h_nsnd.count(r)) want.push_back(r);
  int64_t T = 0;
  for (int64_t r : want) T += (NA + r - 1) / r;
  h_slot.ensure_exact(size_t(std::max<int64_t>(N, 1)));
  h_cnt.ensure_exact(size_t(std::max<int64_t>(T, 1)));
  CK(cudaMemsetAsync(h_slot.p, 0xff, size_t(N) * sizeof(int32_t), stream));
  CK(cudaMemsetAsync(h_cnt.p, 0, size_t(T) * sizeof(int32_t), stream));
  int tid = 0;
  for (int64_t r : want)
    for (int64_t n0 = 0; n0 < NA; n0 += r, ++tid) {
      const int64_t e0 = row_ptr_h[size_t(n0)], e1 = row_ptr_h[size_t(std::min(NA, n0 + r))];
      if (e1 > e0)
        k_hc_count<<<nblocks(e1 - e0, 256), 256, 0, stream>>>(e1 - e0, g.sender.p + e0, h_slot.p, h_cnt.p + tid, tid);
    }
  std::vector<int32_t> cnt(static_cast<size_t>(T));
  CK(cudaMemcpyAsync(cnt.data(), h_cnt.p, size_t(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  tid = 0;
  for (int64_t r : want) {
    int64_t m = 0;
    for (int64_t n0 = 0; n0 < NA; n0 += r) m = std::max<int64_t>(m, cnt[size_t(tid++)]);
    h_nsnd[r] = m;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "host offload: tiles of %lld rows have at most %lld senders\n", (long long)r, (long long)m);
  }
  return h_nsnd[R];
}

// The offload's second stream, at the highest priority: its row copies are light (a few blocks) and must get SMs
// while the compute stream's kernels fill the GPU, or the prefetch would wait for the compute to drain.
void CudaEngineImpl::h_make_stream() {
  int least = 0, greatest = 0;
  CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
  CK(cudaStreamCreateWithPriority(&h_stream, cudaStreamNonBlocking, greatest));
}

int64_t CudaEngineImpl::h_held() const {
  int64_t s = 0;
  for (const auto* b : {&h_slot, &h_owner, &h_stamp, &h_miss, &h_midx, &h_free, &h_fidx, &h_flist, &h_csp, &h_csnd,
                        &h_cnt, &h_head, &h_mrow})
    s += int64_t(b->n * sizeof(int32_t));
  return s + int64_t(h_tmp.n);
}

namespace {
void* hk_pinned_alloc(size_t bytes, int device, unsigned flags = cudaHostRegisterDefault);
}  // namespace

// chunk of the progressive registration of the offload's host buffer (TM_H_CHUNKED; as the host keep: a registration
// stalls kernel launches meanwhile). TM_H_CHUNK_KB: another size (tests: many chunks on a small buffer)
static size_t h_chunk_bytes() {
  static const size_t v = [] {
    const char* e = std::getenv("TM_H_CHUNK_KB");
    const long long kb = e && *e ? std::atoll(e) : 0;
    return kb > 0 ? ((size_t(kb) << 10) + 4095) / 4096 * 4096 : size_t(128) << 20;
  }();
  return v;
}

void CudaEngineImpl::h_release_pinned() {
  if (h_prog.joinable()) {
    h_prog_stop = true;
    h_prog.join();
  }
  if (h_chunked) {
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "host offload: chunks touched in %.2f s, registered in %.2f s; copies waited %.2f s\n", h_touch_s,
              h_reg_s, h_wait_s);
    for (const auto& r : h_regs) cudaHostUnregister(r.first);
    (void)cudaGetLastError();
    h_regs.clear();
    std::free(h_host);
    h_chunked = false;
    h_ready = 0;
    h_host = nullptr;
    h_host_reg = false;
    return;
  }
  if (h_host_reg) {
    cudaHostUnregister(h_host);
    std::free(h_host);
  } else {
    cudaFreeHost(h_host);
  }
  h_host = nullptr;
  h_host_reg = false;
}

// Ranks of one job sharing this node's host memory: TM_HOST_RANKS, else the launcher's tasks on this node
// (LOCAL_WORLD_SIZE, SLURM_STEP_TASKS_PER_NODE / SLURM_TASKS_PER_NODE: leading count, e.g. "3(x2)"), else 1.
static int host_ranks() {
  for (const char* k : {"TM_HOST_RANKS", "LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "SLURM_STEP_TASKS_PER_NODE",
                        "SLURM_TASKS_PER_NODE"})
    if (const char* e = std::getenv(k); e && *e >= '1' && *e <= '9') return std::max(1, std::atoi(e));
  return 1;
}

// Room for `bytes` of pinned host memory (counting what the offload already holds), keeping 4 GiB or a tenth free.
// With a domain halo the ranks on a node allocate at about the same time from one pool: each takes at most its share
// (1 / host_ranks) of what was available at its first offload decision, and leaves its share of the floor free.
bool CudaEngineImpl::h_host_room(int64_t bytes) const {
  const int64_t avail = host_available();
  if (avail < 0) return true;  // unknown: the pinned allocation decides
  const double held = double(h_host_n * sizeof(fp));
  const double room = double(avail) + held;
  if (halo.on) {
    const int r = host_ranks();
    static const double first = room;  // (per process: before the node's ranks allocate)
    const double share = first / r, floor = std::max(4.0 * 1073741824.0, 0.1 * first) / r;
    return double(bytes) + floor <= share && double(bytes) <= room;
  }
  return double(bytes) + std::max(4.0 * 1073741824.0, 0.1 * room) <= room;
}

bool CudaEngineImpl::h_ensure_host(int64_t bytes) {
  const size_t n = size_t(bytes) / sizeof(fp);
  if (h_host && h_host_n >= n) return true;
  if (!h_host_room(bytes)) return false;
  h_free_host();
  void* p = nullptr;
  // posix_memalign + parallel first touch + cudaHostRegister (as the host keep): the 64 GB at 24M atoms took about 10 s of
  // the first call with cudaHostAlloc; TM_H_ALLOC=1 keeps cudaHostAlloc (A/B)
  static const bool old_alloc = env_flag("TM_H_ALLOC");
  const size_t abytes = std::max<size_t>(size_t(bytes), 16);
  static const bool chunked = env_on("TM_H_CHUNKED");  // (default on; 0: one allocation before the call)
  int host_ptr_ok = 0;  // kernels may read registered memory at its host address (no per-chunk device pointers)
  if (chunked) (void)cudaDeviceGetAttribute(&host_ptr_ok, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
  if (chunked && !old_alloc && host_ptr_ok && abytes > 2 * h_chunk_bytes() && posix_memalign(&p, size_t(2) << 20, abytes) == 0) {
#ifdef MADV_HUGEPAGE
    madvise(p, abytes, MADV_HUGEPAGE);
#endif
    h_host = h_host_dev = static_cast<fp*>(p);
    h_host_n = n;
    h_host_reg = true;
    h_chunked = true;
    h_regs.clear();
    h_ready = 0;
    h_prog_stop = h_prog_failed = false;
    h_touch_s = h_reg_s = h_wait_s = 0;
    const int dev = device;
    h_prog = std::thread([this, p, abytes, dev] {
      (void)cudaSetDevice(dev);
      using clk = std::chrono::steady_clock;
      const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
      const size_t nt = std::max<size_t>(1, std::min<size_t>(16, hw > 1 ? hw - 1 : 1));
      for (size_t off = 0; off < abytes && !h_prog_stop.load();) {
        const size_t m = std::min(h_chunk_bytes(), abytes - off);
        char* const c = static_cast<char*>(p) + off;
        const auto t0 = clk::now();
        const size_t step = (m / nt + 4095) / 4096 * 4096;
        std::vector<std::thread> th;
        for (size_t k = 0; k < nt; ++k)
          th.emplace_back([=] {
            const size_t a = std::min(m, k * step), b = std::min(m, a + step);
            if (b > a) std::memset(c + a, 0, b - a);
          });
        for (auto& t : th) t.join();
        const auto t1 = clk::now();
        h_touch_s += std::chrono::duration<double>(t1 - t0).count();
        if (cudaHostRegister(c, m, cudaHostRegisterMapped) != cudaSuccess) {
          (void)cudaGetLastError();
          h_prog_failed = true;
          break;
        }
        h_reg_s += std::chrono::duration<double>(clk::now() - t1).count();
        h_regs.emplace_back(c, m);
        off += m;
        h_ready.store(off);
      }
      h_ready.store(abytes);
    });
    stale_graph();
    return true;
  }
  p = nullptr;
  bool reg = false;
  if (!old_alloc) {
    p = hk_pinned_alloc(abytes, device, cudaHostRegisterMapped);
    reg = p != nullptr;
  }
  if (!p && cudaHostAlloc(&p, abytes, cudaHostAllocMapped) != cudaSuccess) {
    (void)cudaGetLastError();  // not sticky: the call plans without the offload
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "host offload: pinned allocation of %.2f GiB failed\n", double(bytes) / 1073741824.0);
    return false;
  }
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    if (reg) {
      cudaHostUnregister(p);
      std::free(p);
    } else {
      cudaFreeHost(p);
    }
    return false;
  }
  h_host_reg = reg;
  h_host = static_cast<fp*>(p);
  h_host_dev = static_cast<fp*>(d);
  h_host_n = n;
  stale_graph();  // a captured graph copies to the old buffer
  return true;
}

void CudaEngineImpl::h_free_host() {
  if (stream) CK(cudaStreamSynchronize(stream));  // nothing may still read or fill these
  if (h_stream) CK(cudaStreamSynchronize(h_stream));
  if (h_host) h_release_pinned();
  h_host = h_host_dev = nullptr;
  h_host_n = 0;
  for (auto* b : {&h_slot, &h_owner, &h_stamp, &h_miss, &h_midx, &h_free, &h_fidx, &h_flist, &h_csp, &h_csnd,
                  &h_cnt, &h_head, &h_mrow})
    *b = DBuf<int32_t>();
  h_tmp = DBuf<char>();
  h_stat = DBuf<unsigned long long>();
  stale_graph();
}

// After op's forward (or the tiled block ending at op): an offloaded value whose producer this was is copied to
// host memory on h_stream, beside the next ops (which only read it); after its last forward reader the compute
// stream waits for the copy, so the buffer can be reused from there on.
void CudaEngineImpl::h_copy(size_t k) {
  const HOff& h = h_list[k];
  if (!h_stream) h_make_stream();
  while (h_ev.size() < 2 * h_list.size()) {
    cudaEvent_t e = nullptr;
    CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    h_ev.push_back(e);
  }
  CK(cudaEventRecord(h_ev[2 * k], stream));
  CK(cudaStreamWaitEvent(h_stream, h_ev[2 * k], 0));
  const size_t bytes = size_t(g.N * values[size_t(h.v)].width()) * sizeof(fp);
  if (!h_chunked) {
    CK(cudaMemcpyAsync(h_host + h.host_off, data_fwd[size_t(h.v)], bytes, cudaMemcpyDeviceToHost, h_stream));
  } else {  // one copy per registered chunk (a copy may not span two registrations), each once its chunk is ready
    const size_t off0 = size_t(h.host_off) * sizeof(fp);
    char* const dst = reinterpret_cast<char*>(h_host + h.host_off);
    const char* const src = reinterpret_cast<const char*>(data_fwd[size_t(h.v)]);
    for (size_t done = 0; done < bytes;) {
      const size_t m = std::min(bytes - done, h_chunk_bytes() - (off0 + done) % h_chunk_bytes());
      h_wait(off0 + done + m);
      CK(cudaMemcpyAsync(dst + done, src + done, m, cudaMemcpyDeviceToHost, h_stream));
      done += m;
    }
  }
  CK(cudaEventRecord(h_ev[2 * k + 1], h_stream));
}

void CudaEngineImpl::h_wait(size_t end_bytes) {
  if (!h_chunked) return;
  if (h_ready.load() < end_bytes) {
    const auto t0 = std::chrono::steady_clock::now();
    while (h_ready.load() < end_bytes) std::this_thread::sleep_for(std::chrono::microseconds(50));
    h_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  if (h_prog_failed.load()) throw cuda_detail::OutOfMemory("host offload: out of memory registering the pinned host buffer");
}

// Split at host registration boundaries. Same-stream copies finish before
// the producer reuses the tile, and before the consumer fetches its first rows.
void CudaEngineImpl::h_store_tile(const HOff& h, const Tile& t, const fp* src) {
  const auto& ir = values[size_t(h.v)].ir;
  const int64_t nt = t.n1 - t.n0;
  for (size_t k = 0; k < ir.b.size(); ++k) {
    const int64_t dim = ir.block_dim(int(k)), off = ir.b[k].off;
    size_t at = size_t(h.host_off + g.N * off + t.n0 * dim) * sizeof(fp);
    const char* p = reinterpret_cast<const char*>(src + nt * off);
    for (size_t left = size_t(nt * dim) * sizeof(fp); left;) {
      const size_t n = h_chunked ? std::min(left, h_chunk_bytes() - at % h_chunk_bytes()) : left;
      h_wait(at + n);
      CK(cudaMemcpyAsync(reinterpret_cast<char*>(h_host) + at, p, n, cudaMemcpyDeviceToHost, stream));
      left -= n;
      at += n;
      p += n;
    }
  }
}

void CudaEngineImpl::h_store(int op) {
  for (size_t k = 0; k < h_list.size(); ++k) {
    const HOff& h = h_list[k];
    if (h.direct) continue;
    if (h.from == op && !h.late) h_copy(k);
    if (h.after == op) CK(cudaStreamWaitEvent(stream, h_ev[2 * k + 1], 0));
  }
}

// With a domain halo the ghost rows of a conv input arrive in its layer's forward exchange, after its producer ran:
// the copy starts once they are in place (the conv's tiles read the value meanwhile; the join stays at `after`).
void CudaEngineImpl::h_store_value(int v) {
  for (size_t k = 0; k < h_list.size(); ++k)
    if (h_list[k].late && h_list[k].v == v) h_copy(k);
}

void CudaEngineImpl::h_begin(int /*k*/) {
  h_wait(h_host_n * sizeof(fp));  // (k_hc_copy reads the host buffer from here on)
  CK(cudaMemsetAsync(h_slot.p, 0xff, size_t(g.N) * sizeof(int32_t), stream));
  CK(cudaMemsetAsync(h_owner.p, 0xff, size_t(h_cap + 1) * sizeof(int32_t), stream));
  CK(cudaMemsetAsync(h_stamp.p, 0xff, size_t(h_cap + 1) * sizeof(int32_t), stream));
  CK(cudaMemsetAsync(h_head.p, 0, sizeof(int32_t), stream));
  CK(cudaMemsetAsync(h_stat.p, 0, sizeof(unsigned long long), stream));
}

void CudaEngineImpl::h_end(int k) {
  h_bound = -1;
  if (!env_flag("TM_DEBUG")) return;
  unsigned long long rows = 0;
  CK(cudaMemcpyAsync(&rows, h_stat.p, sizeof rows, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  const double w = double(values[size_t(h_list[size_t(k)].v)].width());
  fprintf(stderr, "host offload: value %d: %llu rows fetched (%.2f per row of the graph, %.2f GB), cache %lld rows\n",
          h_list[size_t(k)].v, rows, double(rows) / double(std::max<int64_t>(g.N, 1)),
          double(rows) * w * double(sizeof(fp)) / 1e9, (long long)h_cap);
}

// Tile tid's senders (snodes, nsnd of them) into the row cache: the misses get free slots (not stamped from keep_from
// on) and their rows are copied there, on h_stream when `side` (copy done: h_pev[tid & 1]), else on the compute stream.
void CudaEngineImpl::h_assign(const int32_t* snodes, int64_t nsnd, int tid, int keep_from, int k, bool side) {
  const HOff& h = h_list[size_t(k)];
  const DValue& d = values[size_t(h.v)];
  if (nsnd > h_cap) throw cuda_detail::RuntimeError("host offload: a tile has more senders than the row cache");
  // prefetch: the slots of the tile computing meanwhile stay taken, so both tiles' senders must fit (h_cap is at
  // least four tiles' senders, or every row)
  if (side && tid > 0 && h_cap < g.N && nsnd + h_last_nsnd > h_cap)
    throw cuda_detail::RuntimeError("host offload: two tiles have more senders than the row cache");
  h_last_nsnd = nsnd;
  fp* const cache = h_cache_glob[size_t(h.v)];
  if (side) {
    if (!h_stream) h_make_stream();
    for (auto& e : h_pev)
      if (!e) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
  cudaStream_t cs = side ? h_stream : stream;
  if (nsnd) {
    k_hc_mark<<<nblocks(nsnd + 1, 256), 256, 0, stream>>>(nsnd, snodes, h_slot.p, h_stamp.p, h_miss.p, tid);
    k_hc_free<<<nblocks(h_cap + 1, 256), 256, 0, stream>>>(h_cap, h_stamp.p, h_head.p, h_free.p, keep_from);
    size_t tb = h_tmp.n;
    CK(cub::DeviceScan::ExclusiveSum(h_tmp.p, tb, h_miss.p, h_midx.p, int(nsnd + 1), stream));
    tb = h_tmp.n;
    CK(cub::DeviceScan::ExclusiveSum(h_tmp.p, tb, h_free.p, h_fidx.p, int(h_cap + 1), stream));
    k_hc_flist<<<nblocks(h_cap, 256), 256, 0, stream>>>(h_cap, h_free.p, h_fidx.p, h_head.p, h_flist.p);
    k_hc_assign<<<nblocks(nsnd, 256), 256, 0, stream>>>(nsnd, h_cap, snodes, h_miss.p, h_midx.p, h_flist.p,
                                                         g.species.p, h_slot.p, h_owner.p, h_stamp.p, h_csp.p, h_head.p,
                                                         h_stat.p, h_mrow.p, tid);
    if (side) {
      CK(cudaEventRecord(h_pev[2], stream));
      CK(cudaStreamWaitEvent(h_stream, h_pev[2], 0));
    }
    const int64_t N = g.N;
    // one warp per miss (the misses are at most nsnd; their count is on the device). Serial: two blocks per SM.
    // Beside the compute: few blocks, since an SM waiting on PCIe reads also slows the compute kernels sharing it
    static const int64_t side_blocks = [] {
      const char* e = std::getenv("TM_H_COPY_BLOCKS");
      return e ? std::max<int64_t>(1, std::atoll(e)) : int64_t(16);
    }();
    const int64_t cap_blocks = side ? side_blocks : 2 * int64_t(n_sm);
    const unsigned blocks = unsigned(std::max<int64_t>(1, std::min<int64_t>(cap_blocks, (nsnd + 7) / 8)));
    auto aligned = [](int64_t elems) { return elems * int64_t(sizeof(fp)) % 16 == 0; };
    HBlocks hb;
    auto flush = [&] {
      if (hb.n)
        k_hc_copy<<<blocks, 256, 0, cs>>>(h_midx.p + nsnd, h_mrow.p, h_flist.p, hb, h_host_dev + h.host_off, cache);
      hb.n = 0;
    };
    auto add = [&](int64_t off, int64_t dim) {
      if (hb.n == kHBlocks) flush();
      hb.src_off[hb.n] = N * off;
      hb.dst_off[hb.n] = h_cap * off;
      hb.dim[hb.n] = dim;
      hb.vec[hb.n] = aligned(dim) && aligned(N * off) && aligned(h_cap * off) && aligned(h.host_off) &&
                     reinterpret_cast<uintptr_t>(cache) % 16 == 0 && reinterpret_cast<uintptr_t>(h_host_dev) % 16 == 0;
      ++hb.n;
    };
    if (d.kind == Kind::NodeFeat)
      for (size_t q = 0; q < d.ir.b.size(); ++q) add(d.ir.b[q].off, d.ir.block_dim(int(q)));
    else
      add(0, d.cols);
    flush();
  }
  if (side) CK(cudaEventRecord(h_pev[tid & 1], h_stream));
}

// Serial fetch (TM_H_PREFETCH=0): this tile's senders (gv.snodes, from its sender lists) into the row cache on the
// compute stream, and each edge's sender as its slot.
void CudaEngineImpl::h_tile(const Tile& t, int tid, int k) {
  const HOff& h = h_list[size_t(k)];
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  h_assign(gv.snodes.p, gv.n_snd, tid, tid, k, false);
  if (ne) k_hc_remap<<<nblocks(ne, 256), 256, 0, stream>>>(ne, gv.sender.p + e0, h_slot.p, h_csnd.p);
  h_bound = h.v;
  h_buf = h_cache_glob[size_t(h.v)];
  h_snd_v = h_csnd.p - e0;  // kernels index senders by the global edge id
}

// Prefetch, before tile tid - 1 computes: tile tid's edges (regen_edges) and sender lists (lazy) into set tid & 1 (the
// other set holds tile tid - 1's), then its misses into slots that neither tile tid - 1 nor tile tid reads, and the
// copy of their rows on h_stream. The compute stream first waits for tile tid - 1's copy, which reads the
// assignment's buffers (h_midx, h_mrow, h_flist) that this one overwrites.
void CudaEngineImpl::h_prepare(const Tile& t, int tid, int k) {
  const int b = tid & 1;
  const int32_t* snodes = nullptr;
  int64_t nsnd = 0;
  if (lazy_lists) {
    const int64_t e0 = row_ptr_h[size_t(t.n0)];
    tile_edges(t, b);
    tile_lists(t, b, regen_active ? (b ? tile_snd1 : tile_snd).p - e0 : g.sender.p);
    snodes = (b ? ts_snodes1 : ts_snodes).p;
    nsnd = ts_n[b];
  } else {
    snodes = t_snodes.p + t.snode_off;
    nsnd = t.nsnd;
  }
  if (tid > 0) CK(cudaStreamWaitEvent(stream, h_pev[(tid - 1) & 1], 0));
  h_assign(snodes, nsnd, tid, std::max(tid - 1, 0), k, true);  // (stamps start at -1: empty)
}

// Prefetch, after tile_view(t): tile tid's edges and lists from set tid & 1, its rows in the cache (the compute
// stream waits for their copy), and each edge's sender as its slot.
void CudaEngineImpl::h_bind(const Tile& t, int tid, int k) {
  const HOff& h = h_list[size_t(k)];
  const int b = tid & 1;
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  if (regen_active) {
    gv.sender.p = (b ? tile_snd1 : tile_snd).p - e0;  // kernels index senders by the global edge id
    cur_tile_sh = (b ? tile_sh1 : tile_sh).p;
  }
  if (lazy_lists) bind_lists(b);
  CK(cudaStreamWaitEvent(stream, h_pev[b], 0));
  if (ne) k_hc_remap<<<nblocks(ne, 256), 256, 0, stream>>>(ne, gv.sender.p + e0, h_slot.p, h_csnd.p);
  h_bound = h.v;
  h_buf = h_cache_glob[size_t(h.v)];
  h_snd_v = h_csnd.p - e0;
}

// ------------------------------------------------------------------ host keep of replaying tiled layers (W2)
// After the keep/geometry choices: when a tiled layer still replays its conv, plan with that layer's conv-consumer
// outputs in pinned host memory (TSeg::hkeep) if the dry-run plan with their two-tile device rings fits (choose_keep's
// reserve) and host memory has room (as the offload: 4 GiB or a tenth kept free). Not with the host offload (its
// PCIe traffic and host memory) nor a domain halo.
bool CudaEngineImpl::choose_hkeep(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!rows || !grads || hk_mode == 0 || h_offload || halo.on) return false;
  if (hk_key[0] == N && hk_key[1] == Ne && hk_key[2] == rows && hk_key[3] == int64_t(tile_keep) &&
      hk_key[4] == int64_t(checkpoint) && hk_key[5] == int64_t(geo_off))
    return hk_chosen;
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = room_held("hostkeep", free_b);
  const double total_room = double(int64_t(free_b) + held);
  const double avail = total_room - std::max(3.0 * 1073741824.0, 0.05 * total_room);
  const bool p0 = hk_plan;
  hk_plan = true;
  const double need = double(tiled_need(N, Ne, grads, rows));
  hk_plan = p0;
  const int64_t host = hk_need_dry * int64_t(sizeof(fp));  // every tile copied
  // host memory this process may still use, counting what the host keep holds or is preparing
  const int64_t ha = host_available();
  const int st = hk_state.load();
  const double room = ha < 0 ? -1.0
                             : double(ha) + double(hk_host_n * sizeof(fp)) +
                                   (st == 1 || st == 2 ? double(hk_pend_n * sizeof(fp)) : 0.0);
  const double floor_cap = room < 0 ? -1.0 : std::max(0.0, room - std::max(4.0 * 1073741824.0, 0.1 * room));
  const bool fixed = hk_mode == 1 || hk_frac >= 0;  // the fraction given: no budget, only the floor
  double budget = -1.0;
  if (!fixed) budget = hk_budget_mb >= 0 ? hk_budget_mb * 1048576.0 : room < 0 ? -1.0 : hk_share * room;
  double cap = floor_cap;
  if (budget >= 0) cap = cap < 0 ? budget : std::min(cap, budget);
  double frac = fixed ? (hk_frac >= 0 ? hk_frac : 1.0) : 1.0;
  if (cap >= 0 && host > 0) frac = std::min(frac, cap / double(host));
  bool ok = host > 0;
  const char* why = ok ? "" : " (nothing replays its conv)";
  if (ok && hk_mode != 1 && need > avail) {
    ok = false;
    why = " (device)";
  } else if (ok && !fixed && frac < 0.25) {  // under a quarter of the tiles: not worth the pinning
    ok = false;
    why = " (budget: under a quarter of the tiles)";
  } else if (ok && frac <= 0.0) {
    ok = false;
    why = " (host memory)";
  }
  hk_frac_run = std::min(1.0, frac);
  hk_cap = cap < 0 ? -1 : int64_t(cap);
  if (env_flag("TM_DEBUG"))
    fprintf(stderr,
            "tile host keep: all tiles %.2f GiB pinned, budget %s, floor cap %.2f GiB (host available %.2f GiB) -> "
            "fraction %.3f%s; plan needs %.2f GiB of %.2f GiB -> %s%s\n",
            double(host) / 1073741824.0,
            fixed ? (hk_mode == 1 && hk_frac < 0 ? "none (TM_TILE_HOST=1)" : "none (TM_TILE_HOST_FRAC)")
                  : (budget < 0 ? "unknown" : (std::to_string(budget / 1073741824.0) + " GiB").c_str()),
            floor_cap / 1073741824.0, room / 1073741824.0, hk_frac_run, fixed ? " (given)" : "", need / 1073741824.0,
            avail / 1073741824.0, ok ? "on" : "off", why);
  hk_key[0] = N;
  hk_key[1] = Ne;
  hk_key[2] = rows;
  hk_key[3] = int64_t(tile_keep);
  hk_key[4] = int64_t(checkpoint);
  hk_key[5] = int64_t(geo_off);
  hk_chosen = ok;
  return ok;
}

// Which tiles copy, per host-keep layer. The budget (hk_frac_run of all layers' bytes, within hk_cap bytes) goes to the
// layers in order of replay saved per kept byte (TSeg::hk_cost / hk_w: the layer with the wider conv first, so a
// budget under all tiles keeps one layer's tiles whole instead of both layers' tiles in part); a layer takes an even
// spread of the share of its tiles the remaining bytes cover. Layers' blocks follow each other in the pinned buffer
// (hk_base_l); within a layer the copied tiles' blocks follow each other (hk_rowoff_l).
void CudaEngineImpl::hk_select() {
  hk_sel_l.assign(tsegs.size(), {});
  hk_rowoff_l.assign(tsegs.size(), {});
  hk_base_l.assign(tsegs.size(), 0);
  hk_need = 0;
  hk_dsel_l.assign(tsegs.size(), {});
  hk_drowoff_l.assign(tsegs.size(), {});
  hk_dbase_l.assign(tsegs.size(), 0);
  hk_dev_need = hk_dev_tiles = 0;
  if (tiles.empty()) return;
  std::vector<size_t> order;
  double all = 0.0;
  int64_t rows_all = 0;
  for (const Tile& t : tiles) rows_all += t.n1 - t.n0;
  for (size_t l = 0; l < tsegs.size(); ++l)
    if (!tsegs[l].hkeep.empty() && tsegs[l].hk_w > 0) {
      order.push_back(l);
      all += double(rows_all) * double(tsegs[l].hk_w) * sizeof(fp);
    }
  if (order.empty()) return;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return tsegs[a].hk_cost * double(tsegs[b].hk_w) > tsegs[b].hk_cost * double(tsegs[a].hk_w);
  });
  double rem = hk_frac_run >= 1.0 ? all : hk_frac_run * all;
  if (hk_cap >= 0) rem = std::min(rem, double(hk_cap));
  std::vector<int64_t> rows_l(tsegs.size(), 0);
  for (size_t l : order) {
    const double row_b = double(tsegs[l].hk_w) * sizeof(fp);
    const double f = std::min(1.0, rem / (double(rows_all) * row_b));
    hk_sel_l[l].assign(tiles.size(), 0);
    hk_rowoff_l[l].assign(tiles.size(), 0);
    int64_t rows = 0;
    for (size_t t = 0; t < tiles.size(); ++t) {
      const int64_t nt = tiles[t].n1 - tiles[t].n0;
      bool on = f >= 1.0 || int64_t(double(t + 1) * f) > int64_t(double(t) * f);
      if (on && double(nt) * row_b > rem) on = false;
      hk_rowoff_l[l][t] = rows;
      if (on) {
        hk_sel_l[l][t] = 1;
        rows += nt;
        rem -= double(nt) * row_b;
      }
    }
    rows_l[l] = rows;
  }
  int64_t base = 0;
  for (size_t l = 0; l < tsegs.size(); ++l) {
    hk_base_l[l] = base;
    base += rows_l[l] * tsegs[l].hk_w;
  }
  // device keep (TM_TILE_DEV_KEEP round 2): the tiles left to replay, in the same layer order, while the device
  // budget lasts; a layer's device-kept blocks follow each other in hk_dev
  double drem = double(hk_dev_budget);
  int64_t dbase = 0;
  for (size_t l : order) {
    hk_dbase_l[l] = dbase;
    hk_dsel_l[l].assign(tiles.size(), 0);
    hk_drowoff_l[l].assign(tiles.size(), 0);
    const double row_b = double(tsegs[l].hk_w) * sizeof(fp);
    int64_t rows = 0;
    for (size_t t = 0; t < tiles.size() && drem > 0; ++t) {
      const int64_t nt = tiles[t].n1 - tiles[t].n0;
      hk_drowoff_l[l][t] = rows;
      if (!hk_sel_l[l][t] && double(nt) * row_b <= drem) {
        hk_dsel_l[l][t] = 1;
        rows += nt;
        drem -= double(nt) * row_b;
        ++hk_dev_tiles;
      }
    }
    dbase += rows * tsegs[l].hk_w;
  }
  hk_dev_need = dbase;
  if (env_flag("TM_DEBUG") && hk_dev_budget > 0)
    fprintf(stderr, "tile device keep: %lld tiles, %.2f GiB of a %.2f GiB budget\n", (long long)hk_dev_tiles,
            double(hk_dev_need) * sizeof(fp) / 1073741824.0, double(hk_dev_budget) / 1073741824.0);
  if (env_flag("TM_DEBUG"))
    for (size_t l : order) {
      int64_t n = 0;
      for (char c : hk_sel_l[l]) n += c;
      fprintf(stderr, "tile host keep: layer %zu (ops %d-%d) %lld of %zu tiles, %.2f GiB (replay cost per kept byte %.3g)\n", l,
              tsegs[l].first, tsegs[l].last, (long long)n, tiles.size(),
              double(rows_l[l]) * double(tsegs[l].hk_w) * sizeof(fp) / 1073741824.0,
              tsegs[l].hk_cost / double(tsegs[l].hk_w));
    }
  hk_need = base;
}

namespace {
// Page-locked host memory of `bytes`: aligned allocation (transparent huge pages where allowed), first touch split
// over several threads, then cudaHostRegister on `device`; nullptr on failure.
void* hk_pinned_alloc(size_t bytes, int device, unsigned flags) {
  void* p = nullptr;
  if (posix_memalign(&p, size_t(2) << 20, bytes) != 0) return nullptr;
#ifdef MADV_HUGEPAGE
  madvise(p, bytes, MADV_HUGEPAGE);
#endif
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const size_t nt = std::max<size_t>(1, std::min<size_t>({size_t(16), size_t(hw), bytes >> 28}));
  std::vector<std::thread> th;
  const size_t step = (bytes / nt + 4095) / 4096 * 4096;
  for (size_t k = 0; k < nt; ++k)
    th.emplace_back([=] {
      const size_t a = std::min(bytes, k * step), b = std::min(bytes, a + step);
      if (b > a) std::memset(static_cast<char*>(p) + a, 0, b - a);
    });
  for (auto& t : th) t.join();
  if (cudaSetDevice(device) != cudaSuccess || cudaHostRegister(p, bytes, flags) != cudaSuccess) {
    (void)cudaGetLastError();
    std::free(p);
    return nullptr;
  }
  return p;
}
}  // namespace

void CudaEngineImpl::hk_join() {
  if (hk_thread.joinable()) hk_thread.join();
  if (hk_state.load() == 3) hk_fail_n = hk_pend_n;  // not retried for this size or larger
  if (hk_state.load() == 2 && hk_pend) {
    if (!hk_host || hk_pend_n > hk_host_n) {  // adopt the new buffer
      hk_free_host();
      hk_host = static_cast<fp*>(hk_pend);
      hk_host_n = hk_pend_n;
      stale_graph();
    } else {
      cudaHostUnregister(hk_pend);
      std::free(hk_pend);
    }
  }
  hk_pend = nullptr;
  hk_pend_n = 0;
  hk_state = 0;
}

// Pinned host memory for `elems` values of the host keep: true when it is there now. Large buffers are prepared on a
// background thread (the calls before it is ready plan without the host keep); small ones, and forced host keep
// (TM_TILE_HOST=1), at once.
bool CudaEngineImpl::hk_ensure_host(int64_t elems) {
  if (hk_state.load() == 2 || hk_state.load() == 3) hk_join();
  if (hk_host && hk_host_n >= size_t(elems)) return true;
  if (hk_state.load() == 1) return false;  // still being prepared
  if (hk_fail_n && size_t(elems) >= hk_fail_n) return false;
  const size_t bytes = std::max<size_t>(size_t(elems) * sizeof(fp), 16);
  // The pinned buffer is allocated at once, so the first call keeps (W2 close-out: 10.0M atoms first call 32.9 -> 30.8 s,
  // second call 29.2 -> 27.9 s, no replay while a background thread prepares it); TM_HK_SYNC=0: the background thread
  static const bool hk_sync_env = env_on_prefix("TM_HK_SYNC");
  const bool sync = hk_mode == 1 || bytes <= (size_t(4) << 30) || hk_sync_env;
  hk_free_host();  // (too small: given back before the new one is made)
  static const size_t chunk = [] {
    const char* v = std::getenv("TM_HK_CHUNK_MB");
    // 128 MiB (was 1024): each cudaHostRegister holds the driver lock while it pins its chunk (about 40 ms per GiB), and
    // the kernel launches of the call wait behind it; 10.0M atoms fp32 first call 4.3% -> 2.8% over the steady call
    // in one job (32 MiB: 4.1%, registration overhead per chunk)
    const long mb = v && *v ? std::atol(v) : 128;
    return size_t(std::max(1L, mb)) << 20;
  }();
  static const bool progressive = env_on_prefix("TM_HK_PROGRESSIVE");
  if (sync && progressive && bytes > 2 * chunk) {  // prepared beside the call, chunk by chunk
    void* p = nullptr;
    if (posix_memalign(&p, size_t(2) << 20, bytes) != 0) {
      hk_fail_n = size_t(elems);
      return false;
    }
#ifdef MADV_HUGEPAGE
    madvise(p, bytes, MADV_HUGEPAGE);
#endif
    hk_host = static_cast<fp*>(p);
    hk_host_n = size_t(elems);
    hk_chunked = true;
    hk_chunk_b = chunk;
    hk_regs.clear();
    hk_ready = 0;
    hk_prog_stop = false;
    const int dev = device;
    hk_prog = std::thread([this, p, bytes, dev] {
      (void)cudaSetDevice(dev);
      // touch chunk k + 1 on nt threads while chunk k is registered (the first run was 8 threads, touch then
      // register: 5.45 s for 59 GiB against 2.3 s for the whole buffer on 16 threads, and the copies waited 4.3 s)
      const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
      const size_t nt = std::max<size_t>(1, std::min<size_t>(16, hw > 1 ? hw - 1 : 1));
      using clk = std::chrono::steady_clock;
      auto touch = [&](size_t off) {
        char* const c = static_cast<char*>(p) + off;
        const size_t n = std::min(chunk, bytes - off);
        const size_t step = (n / nt + 4095) / 4096 * 4096;
        std::vector<std::thread> th;
        for (size_t k = 0; k < nt; ++k)
          th.emplace_back([=] {
            const size_t a = std::min(n, k * step), b = std::min(n, a + step);
            if (b > a) std::memset(c + a, 0, b - a);
          });
        return th;
      };
      auto join = [&](std::vector<std::thread>& th) {
        const auto t0 = clk::now();
        for (auto& t : th) t.join();
        th.clear();
        hk_touch_s += std::chrono::duration<double>(clk::now() - t0).count();  // (the part not hidden by registration)
      };
      std::vector<std::thread> th = touch(0);
      size_t off = 0;
      while (off < bytes) {
        const size_t n = std::min(chunk, bytes - off);
        join(th);
        if (hk_prog_stop.load()) break;
        if (off + n < bytes) th = touch(off + n);
        const auto t1 = clk::now();
        char* const c = static_cast<char*>(p) + off;
        const bool ok = cudaHostRegister(c, n, cudaHostRegisterDefault) == cudaSuccess;
        hk_reg_s += std::chrono::duration<double>(clk::now() - t1).count();
        if (!ok) {
          (void)cudaGetLastError();  // the rest stays pageable: the copies remain correct, only slower
          break;
        }
        hk_regs.emplace_back(c, n);
        off += n;
        hk_ready.store(off);
      }
      join(th);
      hk_ready.store(bytes);
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "tile host keep: prepared %.2f GiB (touch %.2f s, register %.2f s; copies had waited %.2f s)\n",
                double(bytes) / 1073741824.0, hk_touch_s, hk_reg_s, hk_wait_s);
    });
    stale_graph();
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "tile host keep: %.2f GiB of pinned memory prepared beside the call in %.2f GiB chunks\n",
              double(bytes) / 1073741824.0, double(chunk) / 1073741824.0);
    return true;
  }
  if (sync) {
    void* p = hk_pinned_alloc(bytes, device);
    if (!p) {
      hk_fail_n = size_t(elems);
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "tile host keep: pinned allocation of %.2f GiB failed\n", double(bytes) / 1073741824.0);
      return false;
    }
    hk_host = static_cast<fp*>(p);
    hk_host_n = size_t(elems);
    stale_graph();
    return true;
  }
  hk_state = 1;
  hk_pend_n = size_t(elems);
  const int dev = device;
  hk_thread = std::thread([this, bytes, dev] {
    void* p = hk_pinned_alloc(bytes, dev);
    hk_pend = p;
    hk_state = p ? 2 : 3;
  });
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "tile host keep: preparing %.2f GiB of pinned memory in the background\n",
            double(bytes) / 1073741824.0);
  return false;
}

void CudaEngineImpl::hk_wait(const void* end) const {
  if (!hk_chunked) return;
  const size_t need = size_t(static_cast<const char*>(end) - reinterpret_cast<const char*>(hk_host));
  if (hk_ready.load() >= need) return;
  const auto t0 = std::chrono::steady_clock::now();
  while (hk_ready.load() < need) std::this_thread::sleep_for(std::chrono::microseconds(50));
  hk_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void CudaEngineImpl::hk_copy(void* dst, const void* src, size_t bytes, bool to_host) const {
  const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  if (!hk_chunked || hk_chunk_b == 0) {
    CK(cudaMemcpyAsync(dst, src, bytes, kind, hk_stream));
    return;
  }
  const size_t off0 = size_t(static_cast<const char*>(to_host ? dst : src) - reinterpret_cast<const char*>(hk_host));
  for (size_t done = 0; done < bytes;) {
    const size_t n = std::min(bytes - done, hk_chunk_b - (off0 + done) % hk_chunk_b);
    CK(cudaMemcpyAsync(static_cast<char*>(dst) + done, static_cast<const char*>(src) + done, n, kind, hk_stream));
    done += n;
  }
}

void CudaEngineImpl::hk_free_host() {  // (no throw: also used by the destructor)
  if (hk_prog.joinable()) {
    hk_prog_stop = true;
    hk_prog.join();
  }
  if (hk_chunked && env_flag("TM_DEBUG"))
    fprintf(stderr, "tile host keep: chunks touched in %.2f s, registered in %.2f s; copies waited %.2f s\n", hk_touch_s,
            hk_reg_s, hk_wait_s);
  if (!hk_host) return;
  if (stream) cudaStreamSynchronize(stream);
  if (hk_stream) cudaStreamSynchronize(hk_stream);
  if (hk_chunked) {
    for (const auto& r : hk_regs) cudaHostUnregister(r.first);
    hk_regs.clear();
    hk_chunked = false;
    hk_ready = 0;
  } else {
    cudaHostUnregister(hk_host);
  }
  (void)cudaGetLastError();
  std::free(hk_host);
  hk_host = nullptr;
  hk_host_n = 0;
  stale_graph();
}

void CudaEngineImpl::hk_events() {
  if (!hk_stream) CK(cudaStreamCreateWithFlags(&hk_stream, cudaStreamNonBlocking));
  for (auto& e : hk_ev)
    if (!e) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
}

}  // namespace turbomace
