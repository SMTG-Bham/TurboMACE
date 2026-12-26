#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace turbomace::hip_detail {

// Device sorting is a separate experiment from command graph replay.
// No measured crossover is assumed, including for the smallest inputs.
struct DeviceGraphPolicy {
  int64_t threshold = 0;
  bool verify = false;

  static DeviceGraphPolicy parse(const char* edges, const char* check) {
    DeviceGraphPolicy result;
    if (edges) {
      const std::string_view value(edges);
      auto [end, ec] = std::from_chars(value.begin(), value.end(), result.threshold);
      if (ec != std::errc() || end != value.end() || result.threshold < 0 ||
          result.threshold >= std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("TM_HIP_DEVICE_GRAPH_EDGES must be in [0, 2147483646]");
    }
    if (check) {
      const std::string_view value(check);
      if (value != "0" && value != "1")
        throw std::invalid_argument("TM_HIP_DEVICE_GRAPH_CHECK must be 0 or 1");
      result.verify = value == "1";
    }
    if (result.verify && !result.threshold)
      throw std::invalid_argument("TM_HIP_DEVICE_GRAPH_CHECK requires a positive TM_HIP_DEVICE_GRAPH_EDGES");
    return result;
  }
  static const DeviceGraphPolicy& environment() {
    static const auto value = parse(std::getenv("TM_HIP_DEVICE_GRAPH_EDGES"), std::getenv("TM_HIP_DEVICE_GRAPH_CHECK"));
    return value;
  }
  bool eligible(int64_t n, int64_t edges, int64_t systems, int64_t elements) const {
    // The sort uses int32 keys/ids. The optional scan consumes K+1 offsets.
    constexpr int64_t max = std::numeric_limits<int32_t>::max();
    return threshold > 0 && edges >= threshold && edges < max && n > 0 && n < max &&
           systems > 0 && systems < max && elements > 0 && elements < max;
  }
};

template <typename T, class Buffer, class Expected>
void verify_graph_array(const char* name, const Buffer& buffer, const Expected& expected) {
  std::vector<T> actual(expected.size());
  buffer.download(actual.data(), actual.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != expected[i])
      throw std::runtime_error(std::string("HIP device graph differs from host at ") + name + "[" +
                               std::to_string(i) + "]: " + std::to_string(actual[i]) + " vs " +
                               std::to_string(expected[i]));
  }
}

// Validation only. The caller has materialized the lazy lists and drained the
// compute stream. Compare before a prepared graph can discard its edge permutation.
template <class Engine>
void verify_device_graph(const Engine& e, const std::vector<int64_t>& snp, const std::vector<int64_t>& sep,
                         const std::vector<int32_t>& nodes, const std::vector<int32_t>& edges) {
  const auto& g = e.g;
  const auto& h = e.hg;
  if (g.elem_ptr_h != h.elem_ptr) throw std::runtime_error("HIP device graph element ranges differ from host");
  if (e.row_ptr_h != h.row_ptr) throw std::runtime_error("HIP device graph host row offsets differ from host build");
  verify_graph_array<int64_t>("node_perm", g.node_perm, e.node_perm);
  verify_graph_array<int32_t>("edge_perm", g.edge_perm, e.edge_perm);
  verify_graph_array<int32_t>("species", g.species, h.species);
  verify_graph_array<int32_t>("system", g.system, h.system);
  verify_graph_array<int32_t>("sender", g.sender, h.sender);
  verify_graph_array<int32_t>("receiver", g.receiver, h.receiver);
  verify_graph_array<int64_t>("row_ptr", g.row_ptr, h.row_ptr);
  verify_graph_array<int64_t>("send_ptr", g.send_ptr, h.send_ptr);
  verify_graph_array<int32_t>("send_edges", g.send_edges32, h.send_edges);
  verify_graph_array<int64_t>("sys_node_ptr", g.sys_node_ptr, snp);
  verify_graph_array<int64_t>("sys_edge_ptr", g.sys_edge_ptr, sep);
  verify_graph_array<int32_t>("sys_nodes", g.sys_nodes, nodes);
  verify_graph_array<int32_t>("sys_edges", g.sys_edges, edges);
}

}  // namespace turbomace::hip_detail
