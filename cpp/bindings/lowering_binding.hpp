#pragma once
// Lowered metadata owns its arrays; weights reuse their normalized NumPy source objects.
#include <cstring>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "turbomace/tmace_reader.hpp"

namespace turbomace {
namespace lowering_binding {
namespace nb = nanobind;

inline constexpr const char* capsule_name = "turbomace.tmace.Lowered";
using NormalizedTensors = std::map<std::pair<std::string, bool>, nb::object>;

struct Owner {
  tmace::Lowered program;
  NormalizedTensors tensors;
};

inline nb::capsule own(tmace::Lowered&& program, NormalizedTensors tensors = {}) {
  return nb::capsule(new Owner{std::move(program), std::move(tensors)}, capsule_name,
                     [](void* p) noexcept { delete static_cast<Owner*>(p); });
}

inline Owner& owner_of(const nb::capsule& owner) {
  if (!owner.name() || std::strcmp(owner.name(), capsule_name) != 0)
    throw nb::type_error("expected a TurboMACE lowered-program capsule");
  return *static_cast<Owner*>(owner.data());
}

inline tmace::Lowered& get(const nb::capsule& owner) {
  return owner_of(owner).program;
}

inline nb::dict ids(const tmace::Lowered& program) {
  nb::dict result;
  for (const auto& [name, id] : program.value_ids) result[nb::str(name.data(), name.size())] = id;
  return result;
}

template <class T>
nb::ndarray<nb::numpy, T> array(std::vector<T>& values, const std::vector<int64_t>& shape, nb::handle owner) {
  static T empty = T(0);  // NumPy needs a non-null data pointer even for zero-sized arrays.
  std::vector<size_t> dims(shape.begin(), shape.end());
  return nb::ndarray<nb::numpy, T>(values.empty() ? &empty : values.data(), dims.size(), dims.data(), owner);
}

inline nb::list calls(const nb::capsule& owner) {
  auto& program = get(owner);
  const auto& tensors = owner_of(owner).tensors;
  nb::list result;
  for (auto& op : program.ops) {
    nb::dict ints, reals;
    for (auto& [name, values] : op.params.I)
      ints[nb::str(name.data(), name.size())] = array(values, op.params.shape.at(name), owner);
    for (auto& [name, values] : op.params.F)
      reals[nb::str(name.data(), name.size())] = array(values, op.params.shape.at(name), owner);
    for (const auto& [name, weight] : op.weights) {
      auto& values = weight.integer ? ints : reals;
      values[nb::str(name.data(), name.size())] = tensors.at({weight.source, weight.integer});
    }
    result.append(nb::make_tuple(op.kind, op.in, op.out, ints, reals));
  }
  return result;
}

}  // namespace lowering_binding
}  // namespace turbomace
