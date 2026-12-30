// Python bindings of the native FourierD3. Host contexts go into every CPU module (_core and the ISA
// variants), the CUDA context into _core of a CUDA build. compute_ptr has the signature of the dispersion
// contexts' compute_ptr, so turbomace.dispersion._DispersionState drives both.

#include "fourier_d3_binding.hpp"

#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>

#include "turbomace/fourier_d3.hpp"

namespace {

using FdF64 = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using FdI32 = nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>;

turbomace::FourierD3Options options_from(const nb::dict& d) {
  turbomace::FourierD3Options o;
  for (auto [key, value] : d) {
    const std::string k = nb::cast<std::string>(key);
    if (k == "s6") o.s6 = nb::cast<double>(value);
    else if (k == "s8") o.s8 = nb::cast<double>(value);
    else if (k == "a1") o.a1 = nb::cast<double>(value);
    else if (k == "a2") o.a2 = nb::cast<double>(value);
    else if (k == "cn_cutoff") o.cn_cutoff = nb::cast<double>(value);
    else if (k == "mesh") {
      if (value.is_none()) continue;
      if (nb::isinstance<nb::int_>(value)) {
        const int k = nb::cast<int>(value);
        o.mesh = {k, k, k};
        continue;
      }
      auto m = nb::cast<std::vector<int>>(value);
      if (m.size() != 3) throw nb::value_error("mesh needs three dimensions");
      o.mesh = {m[0], m[1], m[2]};
    } else if (k == "mesh_spacing") {
      if (!value.is_none()) o.mesh_spacing = nb::cast<double>(value);
    } else if (k == "order") o.order = nb::cast<int>(value);
    else if (k == "rank_tol") o.rank_tol = nb::cast<double>(value);
    else if (k == "max_rank") o.max_rank = nb::cast<int>(value);
    else throw nb::value_error(("unknown FourierD3 option " + k).c_str());
  }
  try {
    turbomace::fourier_d3_check_options(o);
  } catch (const std::invalid_argument& e) {
    throw nb::value_error(e.what());
  }
  return o;
}

std::vector<int32_t> to_vector(FdI32 a) { return std::vector<int32_t>(a.data(), a.data() + a.size()); }

std::vector<int32_t> checked_indices(FdI32 numbers, nb::object indices) {
  if (numbers.ndim() != 1) throw nb::value_error("numbers must be one dimensional");
  if (indices.is_none()) return {};
  auto array = nb::cast<FdI32>(indices);
  if (array.ndim() != 1 || array.shape(0) != numbers.shape(0))
    throw nb::value_error("indices must have one entry per atom");
  return to_vector(array);
}

std::array<bool, 3> geometry(FdF64 cell, const std::vector<bool>& pbc) {
  if (cell.ndim() != 2 || cell.shape(0) != 3 || cell.shape(1) != 3) throw nb::value_error("cell must be [3, 3]");
  if (pbc.size() != 3) throw nb::value_error("pbc must contain three flags");
  return {pbc[0], pbc[1], pbc[2]};
}

// A [3, 3] cell, or null for None.
const double* optional_cell(const nb::object& value, FdF64& cell) {
  if (value.is_none()) return nullptr;
  cell = nb::cast<FdF64>(value);
  if (cell.ndim() != 2 || cell.shape(0) != 3 || cell.shape(1) != 3) throw nb::value_error("cell must be [3, 3]");
  return cell.data();
}

template <class F>
void translate(F&& f) {  // invalid input -> ValueError
  try {
    f();
  } catch (const std::invalid_argument& e) {
    throw nb::value_error(e.what());
  }
}

}  // namespace

void bind_host_fourier_d3(nb::module_& m) {
  using turbomace::HostFourierD3Context;
  nb::class_<HostFourierD3Context>(m, "HostFourierD3Context")
      .def(
          "__init__",
          [](HostFourierD3Context* self, FdI32 numbers, nb::dict options, nb::object indices) {
            auto idx = checked_indices(numbers, indices);
            auto o = options_from(options);
            auto z = to_vector(numbers);
            nb::gil_scoped_release release;
            translate([&] { new (self) HostFourierD3Context(std::move(z), o, std::move(idx)); });
          },
          nb::arg("numbers"), nb::arg("options"), nb::arg("indices") = nb::none())
      .def_prop_ro("info", &HostFourierD3Context::info)
      .def_prop_ro("size", &HostFourierD3Context::size)
      .def_prop_ro("max_index", &HostFourierD3Context::max_index)
      .def("set_decomposition", &HostFourierD3Context::set_decomposition, nb::arg("lam"), nb::arg("v"))
      .def(
          "set_start_cell",
          [](HostFourierD3Context& ctx, nb::object value) {
            FdF64 cell;
            ctx.set_start_cell(optional_cell(value, cell));
          },
          nb::arg("cell").none())
      .def(
          "compute_ptr",
          [](HostFourierD3Context& ctx, uintptr_t pos, FdF64 cell, std::vector<bool> periodic, uintptr_t energy,
             uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t /*charges*/,
             uintptr_t /*stream*/, bool accumulate) {
            const auto pbc = geometry(cell, periodic);
            nb::gil_scoped_release release;
            translate([&] {
              ctx.compute(reinterpret_cast<const double*>(pos), cell.data(), pbc.data(),
                          reinterpret_cast<double*>(energy), reinterpret_cast<double*>(forces),
                          reinterpret_cast<double*>(virial), reinterpret_cast<double*>(node_energy), accumulate);
            });
          },
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("energy"), nb::arg("forces"),
          nb::arg("virial"), nb::arg("node_energy"), nb::arg("charges") = 0, nb::arg("stream") = 0,
          nb::arg("accumulate") = false);
  m.def("_fourier_d3_setup", [](FdI32 elements, double rank_tol, int max_rank) {
    turbomace::FourierD3Setup s;
    translate([&] { s = turbomace::fourier_d3_setup(to_vector(elements), rank_tol, max_rank); });
    nb::dict out;
    out["rank"] = s.rank;
    out["lam"] = s.lam;
    out["v"] = s.v;
    out["rank_error"] = s.rank_error;
    return out;
  });
  m.def("_fourier_d3_mesh", [](nb::dict options, size_t n_atoms, FdF64 cell, nb::object start_cell) {
    auto o = options_from(options);
    FdF64 start;
    auto mesh = turbomace::fourier_d3_mesh(o, n_atoms, cell.data(), optional_cell(start_cell, start));
    return std::vector<int>(mesh.begin(), mesh.end());
  }, nb::arg("options"), nb::arg("n_atoms"), nb::arg("cell"), nb::arg("start_cell") = nb::none());
  // FFT testing hooks: real [n0, n1, n2] -> interleaved complex half spectrum, and back
  m.def("_fourier_d3_rfft3", [](FdF64 x) {
    if (x.ndim() != 3) throw nb::value_error("rfft3 needs a 3D array");
    const int dims[3] = {int(x.shape(0)), int(x.shape(1)), int(x.shape(2))};
    std::vector<double> out(2 * size_t(dims[0]) * dims[1] * (dims[2] / 2 + 1));
    turbomace::fourier_d3_testing_rfft3(dims, x.data(), out.data());
    return out;
  });
  m.def("_fourier_d3_irfft3", [](FdF64 spectrum, std::vector<int> dims) {
    if (dims.size() != 3) throw nb::value_error("dims needs three entries");
    if (spectrum.size() != 2 * size_t(dims[0]) * dims[1] * (dims[2] / 2 + 1))
      throw nb::value_error("spectrum has the wrong size");
    std::vector<double> out(size_t(dims[0]) * dims[1] * dims[2]);
    turbomace::fourier_d3_testing_irfft3(dims.data(), spectrum.data(), out.data());
    return out;
  });
}

#ifdef TURBOMACE_FOURIER_D3_CUDA
void bind_cuda_fourier_d3(nb::module_& m) {
  using turbomace::CudaFourierD3Context;
  nb::class_<CudaFourierD3Context>(m, "CudaFourierD3Context")
      .def(
          "__init__",
          [](CudaFourierD3Context* self, FdI32 numbers, nb::dict options, int device, nb::object indices) {
            auto idx = checked_indices(numbers, indices);
            auto o = options_from(options);
            auto z = to_vector(numbers);
            nb::gil_scoped_release release;
            translate([&] { new (self) CudaFourierD3Context(std::move(z), o, device, std::move(idx)); });
          },
          nb::arg("numbers"), nb::arg("options"), nb::arg("device") = 0, nb::arg("indices") = nb::none())
      .def_prop_ro("info", &CudaFourierD3Context::info)
      .def_prop_ro("size", &CudaFourierD3Context::size)
      .def_prop_ro("max_index", &CudaFourierD3Context::max_index)
      .def("set_decomposition", &CudaFourierD3Context::set_decomposition, nb::arg("lam"), nb::arg("v"))
      .def(
          "set_start_cell",
          [](CudaFourierD3Context& ctx, nb::object value) {
            FdF64 cell;
            ctx.set_start_cell(optional_cell(value, cell));
          },
          nb::arg("cell").none())
      .def(
          "compute_ptr",
          [](CudaFourierD3Context& ctx, uintptr_t pos, FdF64 cell, std::vector<bool> periodic, uintptr_t energy,
             uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t /*charges*/, uintptr_t stream,
             bool accumulate) {
            const auto pbc = geometry(cell, periodic);
            nb::gil_scoped_release release;
            translate([&] {
              ctx.compute_ptr(pos, cell.data(), pbc.data(), energy, forces, virial, node_energy, stream, accumulate);
            });
          },
          nb::arg("positions"), nb::arg("cell"), nb::arg("pbc"), nb::arg("energy"), nb::arg("forces"),
          nb::arg("virial"), nb::arg("node_energy"), nb::arg("charges") = 0, nb::arg("stream") = 0,
          nb::arg("accumulate") = false);
}
#endif
