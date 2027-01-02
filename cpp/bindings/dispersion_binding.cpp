#include "dispersion_binding.hpp"
#ifdef TURBOMACE_HIP_DISPERSION
#include "turbomace/hip_dispersion.hpp"
#include "turbomace/hip_runtime.hpp"
#include "../src/hip/hip_resident.hpp"
#else
#include "turbomace/dispersion_batch.hpp"
#endif

#include <array>
#include <nanobind/stl/function.h>

namespace {

nb::object as_array(std::vector<double>&& values, std::initializer_list<size_t> shape) {
  auto* data = new std::vector<double>(std::move(values));
  if (data->empty()) data->reserve(1);  // Keep a non-null pointer for empty arrays.
  nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
  return nb::cast(nb::ndarray<nb::numpy, double>(data->data(), shape, owner));
}

std::array<bool, 3> check_geometry(DispersionF64 cell, const std::vector<bool>& pbc) {
  turbomace::require_shape(cell, {3, 3}, "cell", "[3, 3]");
  if (pbc.size() != 3) throw nb::value_error("pbc must contain three flags");
  return {pbc[0], pbc[1], pbc[2]};
}

std::vector<int32_t> checked_indices(DispersionI32 numbers, nb::object indices) {
  if (numbers.ndim() != 1) throw nb::value_error("numbers must be one dimensional");
  std::vector<int32_t> idx;
  if (!indices.is_none()) {
    auto array = nb::cast<DispersionI32>(indices);
    if (array.ndim() != 1 || array.shape(0) != numbers.shape(0))
      throw nb::value_error("indices must have one entry per atom");
    idx.assign(array.data(), array.data() + array.size());
  }
  return idx;
}

template <class Context>
nb::dict evaluate_context(Context& ctx, DispersionF64 pos, DispersionF64 cell,
                          std::vector<bool> periodic, bool forces, bool virial, bool node_energy) {
  const auto pbc = check_geometry(cell, periodic);
  const size_t n = ctx.size();
  turbomace::require_shape(pos, {n, 3}, "positions", "[N, 3]");
  turbomace::DispersionResult result;
  {
    nb::gil_scoped_release release;
    result = ctx.evaluate(pos.data(), cell.data(), pbc.data(), forces, virial, node_energy);
  }
  nb::dict out;
  out["energy"] = result.energy;
  if (forces) out["forces"] = as_array(std::move(result.forces), {n, 3});
  if (virial) out["virial"] = as_array(std::move(result.virial), {3, 3});
  if (node_energy) out["node_energy"] = as_array(std::move(result.node_energy), {n});
  if (!result.charges.empty()) out["charges"] = as_array(std::move(result.charges), {n});
  return out;
}

}  // namespace

#if defined(TURBOMACE_DISPERSION) || defined(TURBOMACE_HIP_DISPERSION)
void bind_dispersion(nb::module_& m) {
#ifdef TURBOMACE_HIP_DISPERSION
  using DispersionContext = turbomace::HipDispersionContext;
#else
  using turbomace::DispersionContext;
#endif
  nb::class_<DispersionContext>(m, "DispersionContext")
      .def(
          "__init__",
          [](DispersionContext* self, DispersionI32 numbers, const std::string& model,
             std::map<std::string, double> parameters, int device, double skin,
             double charge, const std::string& ewald, nb::object indices, bool single_pairs,
             const std::vector<int32_t>& molecules) {
            auto idx = checked_indices(numbers, indices);
            std::vector<int32_t> z(numbers.data(), numbers.data() + numbers.size());
            nb::gil_scoped_release release;
#ifdef TURBOMACE_HIP_DISPERSION
            turbomace::hip_backend::check_device(device);
#endif
            new (self) DispersionContext(std::move(z), model, std::move(parameters), device,
                                        skin, charge, ewald, std::move(idx), single_pairs, molecules);
          },
          nb::arg("numbers"), nb::arg("model"), nb::arg("parameters"), nb::arg("device") = 0,
          nb::arg("skin") = 0.5, nb::arg("charge") = 0., nb::arg("ewald") = "upstream",
          nb::arg("indices") = nb::none(), nb::arg("single_pairs") = false,
          nb::arg("molecules") = std::vector<int32_t>())
      .def_prop_ro("stats", &DispersionContext::stats)
      .def("set_charge", &DispersionContext::set_charge, nb::call_guard<nb::gil_scoped_release>())
      .def("invalidate_neighbors", &DispersionContext::invalidate_neighbors,
           nb::call_guard<nb::gil_scoped_release>())
#ifndef TURBOMACE_HIP_DISPERSION
      .def(
          "prepare_ptr",
          [](DispersionContext& ctx, uintptr_t pos, DispersionF64 cell, std::vector<bool> periodic, uintptr_t stream) {
            const auto pbc = check_geometry(cell, periodic);
            nb::gil_scoped_release release;
            ctx.prepare_ptr(pos, cell.data(), pbc.data(), stream);
          },
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("stream"))
      .def("check", &DispersionContext::check, nb::call_guard<nb::gil_scoped_release>())
      .def("set_charges", &DispersionContext::set_charges, nb::call_guard<nb::gil_scoped_release>())
      .def_static("largest_molecule", &DispersionContext::largest_molecule, nb::arg("model"), nb::arg("device"))
      .def(
          "share",
          [](DispersionContext& ctx, DispersionI32 atoms, std::function<void(uintptr_t, size_t, bool)> sum) {
            ctx.share(std::vector<int32_t>(atoms.data(), atoms.data() + atoms.size()), std::move(sum));
          },
          nb::arg("atoms"), nb::arg("sum").none())
#endif
      .def(
          "compute_ptr",
          [](DispersionContext& ctx, uintptr_t pos, DispersionF64 cell,
             std::vector<bool> periodic, uintptr_t energy, uintptr_t forces,
             uintptr_t virial, uintptr_t node_energy, uintptr_t charges,
             uintptr_t stream, bool accumulate, bool prepared, bool deferred) {
            const auto pbc = check_geometry(cell, periodic);
            nb::gil_scoped_release release;
#ifdef TURBOMACE_HIP_DISPERSION
            using namespace turbomace::hip_detail;
            DeviceGuard guard(ctx.device());
            ResidentState(ctx.device()).caller(stream);
            const size_t n = static_cast<size_t>(ctx.max_index() + 1);
            std::vector<DeviceSpan> buffers;
            auto add = [&](uintptr_t ptr, size_t count) {
              auto span = device_span(ptr, sizeof(double) * count, alignof(double), ctx.device());
              for (const auto& other : buffers)
                if (overlaps(span, other)) throw std::invalid_argument("overlapping HIP dispersion buffers");
              buffers.push_back(span);
            };
            add(pos, 3 * n);
            add(energy, 1);
            if (forces) add(forces, 3 * n);
            if (virial) add(virial, 9);
            if (node_energy) add(node_energy, n);
            if (charges) add(charges, n);
#endif
            ctx.compute_ptr(pos, cell.data(), pbc.data(), energy, forces, virial,
                            node_energy, charges, stream, accumulate, prepared, deferred);
          },
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("energy"),
          nb::arg("forces"), nb::arg("virial"), nb::arg("node_energy"), nb::arg("charges"),
          nb::arg("stream"), nb::arg("accumulate") = false, nb::arg("prepared") = false, nb::arg("deferred") = false)
      .def(
          "evaluate",
          &evaluate_context<DispersionContext>,
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("forces") = true,
          nb::arg("virial") = false, nb::arg("node_energy") = false);

#ifndef TURBOMACE_HIP_DISPERSION
  // D3 of a whole batch in one set of kernels. Like the contexts, a trusted raw-buffer interface.
  using turbomace::DispersionBatch;
  nb::class_<DispersionBatch>(m, "DispersionBatch")
      .def(
          "__init__",
          [](DispersionBatch* self, DispersionI32 numbers, DispersionI32 system, int64_t n_systems,
             std::map<std::string, double> parameters, int device, bool single_pairs) {
            if (numbers.ndim() != 1 || system.ndim() != 1 || numbers.size() != system.size())
              throw nb::value_error("numbers and system must have one entry per atom");
            std::vector<int32_t> z(numbers.data(), numbers.data() + numbers.size());
            std::vector<int32_t> s(system.data(), system.data() + system.size());
            nb::gil_scoped_release release;
            new (self) DispersionBatch(z, s, n_systems, parameters, device, single_pairs);
          },
          nb::arg("numbers"), nb::arg("system"), nb::arg("n_systems"), nb::arg("parameters"), nb::arg("device") = 0,
          nb::arg("single_pairs") = false)
      .def_static("supports", &DispersionBatch::supports, nb::arg("parameters"))
      .def_static("max_atoms", &DispersionBatch::max_atoms, nb::arg("smallest"))
      .def_prop_ro("stats", &DispersionBatch::stats)
      .def(
          "set_cells",
          [](DispersionBatch& batch, DispersionF64 cells, DispersionBools pbc) {
            const auto S = static_cast<size_t>(batch.systems());
            turbomace::require_shape(cells, {S, 3, 3}, "cells", "[S, 3, 3]");
            turbomace::require_shape(pbc, {S, 3}, "pbc", "[S, 3]");
            nb::gil_scoped_release release;
            return batch.set_cells(cells.data(), pbc.data());
          },
          nb::arg("cells"), nb::arg("pbc"))
      .def("compute_ptr", &DispersionBatch::compute_ptr, nb::arg("positions"), nb::arg("energy"), nb::arg("forces"),
           nb::arg("virial"), nb::arg("node_energy"), nb::arg("stream"), nb::call_guard<nb::gil_scoped_release>())
      .def("check", &DispersionBatch::check, nb::call_guard<nb::gil_scoped_release>());
#endif
}
#endif  // GPU dispersion

#ifndef TURBOMACE_HIP_DISPERSION
void bind_host_dispersion(nb::module_& m) {
  using turbomace::HostDispersionContext;
  // The host twin of DispersionContext: the same constructor, and compute_ptr takes host
  // float64 pointers (stream ignored). Like the CUDA one, a trusted raw-buffer interface.
  nb::class_<HostDispersionContext>(m, "HostDispersionContext")
      .def(
          "__init__",
          [](HostDispersionContext* self, DispersionI32 numbers, const std::string& model,
             std::map<std::string, double> parameters, double skin, double charge,
             const std::string& ewald, nb::object indices) {
            auto idx = checked_indices(numbers, indices);
            std::vector<int32_t> z(numbers.data(), numbers.data() + numbers.size());
            nb::gil_scoped_release release;
            new (self) HostDispersionContext(std::move(z), model, std::move(parameters), skin, charge,
                                            ewald, std::move(idx));
          },
          nb::arg("numbers"), nb::arg("model"), nb::arg("parameters"), nb::arg("skin") = 0.5,
          nb::arg("charge") = 0., nb::arg("ewald") = "upstream", nb::arg("indices") = nb::none())
      .def_prop_ro("stats", &HostDispersionContext::stats)
      .def_prop_ro("info", &HostDispersionContext::info)
      .def_prop_ro("size", &HostDispersionContext::size)
      .def_prop_ro("max_index", &HostDispersionContext::max_index)
      .def("set_charge", &HostDispersionContext::set_charge, nb::call_guard<nb::gil_scoped_release>())
      .def("invalidate_neighbors", &HostDispersionContext::invalidate_neighbors,
           nb::call_guard<nb::gil_scoped_release>())
      .def(
          "compute_ptr",
          [](HostDispersionContext& ctx, uintptr_t pos, DispersionF64 cell, std::vector<bool> periodic,
             uintptr_t energy, uintptr_t forces, uintptr_t virial, uintptr_t node_energy,
             uintptr_t charges, uintptr_t /*stream*/, bool accumulate) {
            const auto pbc = check_geometry(cell, periodic);
            nb::gil_scoped_release release;
            ctx.compute(reinterpret_cast<const double*>(pos), cell.data(), pbc.data(),
                        reinterpret_cast<double*>(energy), reinterpret_cast<double*>(forces),
                        reinterpret_cast<double*>(virial), reinterpret_cast<double*>(node_energy),
                        reinterpret_cast<double*>(charges), accumulate);
          },
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("energy"),
          nb::arg("forces"), nb::arg("virial"), nb::arg("node_energy"), nb::arg("charges"),
          nb::arg("stream") = 0, nb::arg("accumulate") = false)
      .def(
          "evaluate",
          &evaluate_context<HostDispersionContext>,
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("forces") = true,
          nb::arg("virial") = false, nb::arg("node_energy") = false);
  m.def("_host_dispersion_options", &turbomace::host_dispersion_options);
  // The D3 reference tables of some elements, for the reciprocal-space FourierD3.
  m.def("_d3_reference_tables", [](DispersionI32 numbers) {
    std::vector<int32_t> z(numbers.data(), numbers.data() + numbers.size());
    auto t = turbomace::host_d3_reference_tables(z);
    const size_t s = z.size();
    nb::dict out;
    out["nref"] = as_array(std::vector<double>(t.nref.begin(), t.nref.end()), {s});
    out["ref_cn"] = as_array(std::move(t.ref_cn), {s, 7});
    out["rcov"] = as_array(std::move(t.rcov), {s});
    out["r4r2"] = as_array(std::move(t.r4r2), {s});
    out["c6"] = as_array(std::move(t.c6), {s, s, 7, 7});
    return out;
  });
  // Testing hook: the vector cube root of the host ATM kernel, as built for this module.
  m.def("_host_dispersion_cbrt", [](DispersionF64 x) {
    std::vector<double> out(x.size());
    turbomace::host_dispersion_testing_cbrt(x.data(), out.data(), out.size());
    const size_t count = out.size();
    return as_array(std::move(out), {count});
  });
  // D3 reference tables of the given elements (device ports such as the Gaudi backend).
  m.def(
      "d3_reference_tables",
      [](std::vector<int32_t> numbers) {
        const auto t = turbomace::d3_reference_tables(numbers);
        const size_t S = numbers.size(), R = static_cast<size_t>(t.max_ref);
        nb::dict out;
        out["max_ref"] = t.max_ref;
        out["k_cn"] = t.k_cn;
        out["nref"] = std::vector<int32_t>(t.nref);
        out["rcov"] = as_array(std::vector<double>(t.rcov), {S});
        out["r4r2"] = as_array(std::vector<double>(t.r4r2), {S});
        out["cnref"] = as_array(std::vector<double>(t.cnref), {S, R});
        out["c6"] = as_array(std::vector<double>(t.c6), {S, S, R, R});
        return out;
      },
      nb::arg("numbers"));
}
#endif
