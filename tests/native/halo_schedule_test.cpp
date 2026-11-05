#include "halo_schedule.hpp"

#include <cassert>
#include <string>

namespace {
struct Op { std::string kind; std::vector<int> in; };
}

int main() {
  const std::vector<Op> storage{
      {"embed", {}}, {"conv", {3, 0, 4}}, {"linear", {5}},
      {"edge_mlp", {4, 6, 7}}, {"conv", {6, 0, 8}},
      {"edge_mlp", {4, 7, 6}}, {"conv", {8, 0, 9}}, {"conv", {3, 0, 10}},
  };
  std::vector<const Op*> ops;
  for (const auto& op : storage) ops.push_back(&op);
  const std::vector<std::vector<int>> expected{{}, {}, {}, {6}, {}, {7}, {8}, {}};
  for (std::size_t i = 0; i < ops.size(); ++i) {
    // CPU op names are returned by value; CUDA tags are referenced in place.
    assert(turbomace::detail::halo_values(ops, i, [](const Op& op) { return op.kind; }) == expected[i]);
    assert(turbomace::detail::halo_values(ops, i, [](const Op& op) -> const std::string& { return op.kind; }) == expected[i]);
  }
  const Op first_mlp{"edge_mlp", {4, 6, 7}};
  const std::vector<const Op*> no_layer{&first_mlp};
  assert(turbomace::detail::halo_values(no_layer, 0, [](const Op& op) { return op.kind; }).empty());
}
