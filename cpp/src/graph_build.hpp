#pragma once
// Parallel O(N + E) passes of the host graph build. Defined in common/graph.cpp, once per extension
// module (non-inline functions, no shared header-only state).

#include <cstdint>
#include <vector>

namespace turbomace {
struct Graph;
namespace detail {

// Minimum item count (atoms or edges) for a pass to run on all OpenMP threads. TM_PARALLEL_GRAPH=0
// keeps every pass serial (the previous path); a positive value sets the minimum (default 32768). Read on every
// call, so a test can switch it within one process.
constexpr int64_t kParallelGraphMin = 32768;
int64_t parallel_graph_min();
// true when a pass over n items runs in parallel: n >= min_parallel and more than one OpenMP thread
bool parallel_pass(int64_t n, int64_t min_parallel);
inline bool parallel_pass(int64_t n) { return parallel_pass(n, parallel_graph_min()); }

// Stable counting sort: out[ptr[k] + rank] = i for the items i in [0, n) with key key[i] in [0, K), ascending i
// within each key; ptr has K + 1 entries; out_key (optional) receives the sorted keys. The same permutation
// serially and on any number of threads: per-chunk bucket counts, prefix sums, a stable scatter by bucket, then
// each bucket (a contiguous key range) sorted by one thread into its own contiguous output range.
void stable_counting_sort(int64_t n, int64_t K, const int32_t* key, int64_t* ptr, int64_t* out, int32_t* out_key,
                          int64_t min_parallel);

// build_graph_host with an explicit minimum for the parallel passes (INT64_MAX: the serial build).
void build_graph_host_min(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                          std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E, int64_t S,
                          const int32_t* species, const int32_t* system, const int32_t* sender,
                          const int32_t* receiver, int64_t min_parallel, const int64_t* order = nullptr);

}  // namespace detail
}  // namespace turbomace
