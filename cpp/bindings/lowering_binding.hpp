#pragma once
// A capsule crosses the independent nanobind domains of baseline/v3/v4 CPU modules without copying Params.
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

struct Owner {
  tmace::Lowered program;
  std::vector<nb::object> borrowed_owners;
  enum class State { Ready, ViewsExported, Consumed } state = State::Ready;
};

inline nb::capsule own(tmace::Lowered&& program, std::vector<nb::object> borrowed_owners = {}) {
  return nb::capsule(new Owner{std::move(program), std::move(borrowed_owners)}, capsule_name,
                     [](void* p) noexcept { delete static_cast<Owner*>(p); });
}

inline Owner& owner_of(const nb::capsule& owner) {
  if (!owner.name() || std::strcmp(owner.name(), capsule_name) != 0)
    throw nb::type_error("expected a TurboMACE lowered-program capsule");
  return *static_cast<Owner*>(owner.data());
}

inline tmace::Lowered& get(const nb::capsule& owner) {
  auto& value = owner_of(owner);
  if (value.state == Owner::State::Consumed) throw nb::value_error("lowered program already consumed");
  return value.program;
}

template <class Engine>
void add_ops(Engine& engine, const nb::capsule& owner) {
  auto& program = get(owner);
  auto& storage = owner_of(owner);
  const bool consume = storage.state == Owner::State::Ready;
  // Copy only the current op's borrowed weights into Params, then release those copies after the engine
  // consumes them. Recorder views instead retain their owned vectors until the capsule itself dies.
  if (consume) storage.state = Owner::State::Consumed;
  for (auto& op : program.ops) {
    tmace::materialize(op);
    engine.add_op(op.kind, op.in, op.out, op.params);
    if (consume) op.params = Params{};
  }
  storage.borrowed_owners.clear();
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
  tmace::materialize(program);
  owner_of(owner).borrowed_owners.clear();
  owner_of(owner).state = Owner::State::ViewsExported;
  nb::list result;
  for (auto& op : program.ops) {
    nb::dict ints, reals;
    for (auto& [name, values] : op.params.I)
      ints[nb::str(name.data(), name.size())] = array(values, op.params.shape.at(name), owner);
    for (auto& [name, values] : op.params.F)
      reals[nb::str(name.data(), name.size())] = array(values, op.params.shape.at(name), owner);
    result.append(nb::make_tuple(op.kind, op.in, op.out, ints, reals));
  }
  return result;
}

}  // namespace lowering_binding
}  // namespace turbomace
