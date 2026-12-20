// Python binding of the Metal engine (turbomace::MetalEngine). Same call signature as the CPU Engine:
// NumPy float64 / int32 arrays in, float64 arrays written in place.
#include "engine_binding.hpp"
#include <nanobind/stl/optional.h>

#include "turbomace/metal_engine.hpp"

using namespace turbomace;

// (buffer handle, byte offset) from Python, or None for "not wanted"
static MetalBufferRef buffer_ref(nb::handle h) {
  MetalBufferRef r;
  if (h.is_none()) return r;
  auto t = nb::cast<std::pair<uintptr_t, size_t>>(h);
  r.handle = t.first;
  r.offset = t.second;
  return r;
}

void bind_metal_engine(nb::module_& m) {
  m.def("metal_devices", [] { return MetalEngine::list_devices(); });
  m.def("metal_quintic_budget", &MetalEngine::default_quintic_budget);
  nb::class_<MetalEngine>(m, "MetalEngine")
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](MetalEngine& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](MetalEngine& e, bool spline, double tol, std::optional<int64_t> budget, double rmin) {
             e.set_options(make_options(spline, tol, budget.value_or(0), rmin), !budget.has_value());
           },
           nb::arg("spline"), nb::arg("tol"), nb::arg("budget").none(), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &MetalEngine::set_present_elements)
      .def("set_input",
           [](MetalEngine& e, int id, F64 a, bool per_system) {
             e.set_input(id, std::vector<double>(a.data(), a.data() + a.size()), per_system);
           },
           nb::arg("id"), nb::arg("values"), nb::arg("per_system") = false)
      .def_prop_ro("spline_error", &MetalEngine::spline_error)
      .def_prop_ro("notices", &MetalEngine::notices)
      .def_prop_ro("device_name", &MetalEngine::device_name)
      // long-range (polar) models, as on the CPU Engine
      .def(
          "set_system_inputs",
          [](MetalEngine& e, int64_t S, F64 cells, F64 pbc, F64 charge, F64 spin, F64 field) {
            auto ptr = [S](const F64& a, int64_t w, const char* what) -> const double* {
              if (a.size() == 0) return nullptr;
              if (int64_t(a.size()) != S * w) throw nb::value_error((std::string(what) + ": wrong size").c_str());
              return a.data();
            };
            e.set_system_inputs(S, ptr(cells, 9, "cells"), ptr(pbc, 3, "pbc"), ptr(charge, 1, "total_charge"),
                                ptr(spin, 1, "total_spin"), ptr(field, 3, "external_field"));
          },
          nb::arg("n_systems"), nb::arg("cells"), nb::arg("pbc"), nb::arg("total_charge"), nb::arg("total_spin"),
          nb::arg("external_field"))
      .def("set_sh_frame", &MetalEngine::set_sh_frame, nb::arg("yzx"))
      // per-atom virials: [N][9] float64 at host address ptr (0: off) for compute(); (buffer, offset) of a
      // float32 [N][9] Metal buffer (None: off) for compute_device
      .def("set_atom_virial_output",
           [](MetalEngine& e, uintptr_t p) { e.set_atom_virial_output(reinterpret_cast<double*>(p)); }, nb::arg("ptr"))
      .def("set_atom_virial_output_device",
           [](MetalEngine& e, nb::handle ref) { e.set_atom_virial_output_device(buffer_ref(ref)); }, nb::arg("ref").none())
      .def("release_workspace", &MetalEngine::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("memory_report", &MetalEngine::memory_report)
      .def("_mps_boundary_selftest", &MetalEngine::mps_boundary_selftest, nb::call_guard<nb::gil_scoped_release>())
      .def("add_output", &MetalEngine::add_output, nb::arg("id"))
      .def("add_grad_output", &MetalEngine::add_grad_output, nb::arg("id"))
      .def(
          "grad_system_sums",
          [](MetalEngine& e, int id, int64_t S, nb::object out) {
            // sums over each system's atoms of the gradient (kept by add_grad_output) of a node value, into out
            // [S, width] (float64): MACEField's dE/dfield
            if (S < 0) throw nb::value_error("grad_system_sums: negative system count");
            F64 o = require_output(out, {size_t(S), size_t(e.value_width(id))}, "out", "[S, width]");
            nb::gil_scoped_release release;
            e.grad_system_sums(id, S, o.data());
          },
          nb::arg("id"), nb::arg("n_systems"), nb::arg("out"))
      .def("value_width", &MetalEngine::value_width, nb::arg("id"))
      .def(
          "node_output",
          [](MetalEngine& e, int id, nb::object out, std::vector<int> cols) {
            // an output (add_output) of the last call, written into out [N, width] (float64, user atom order),
            // or its columns cols into out [N, len(cols)]
            if (!e.outputs_ready()) throw std::runtime_error("node_output: no values (no completed call)");
            const size_t N = size_t(e.n_nodes());
            const size_t w = cols.empty() ? size_t(e.value_width(id)) : cols.size();
            F64 o = require_output(out, {N, w}, "out", "[N, width] or [N, len(cols)]");
            nb::gil_scoped_release release;
            e.node_output(id, o.data(), cols);
          },
          nb::arg("id"), nb::arg("out"), nb::arg("cols") = std::vector<int>())
      .def(
          "compute_device",
          [](MetalEngine& e, int64_t N, int64_t E, int64_t S, nb::object pos, nb::object species, nb::object system,
             nb::object sender, nb::object receiver, nb::object shifts, int64_t nl_version, bool need_forces,
             bool need_virial, nb::object energy, nb::object forces, nb::object virial, nb::object node_energy) {
            if (N < 0 || E < 0 || S < 0) throw nb::value_error("sizes must be nonnegative");
            nb::gil_scoped_release release;
            e.compute_device(N, E, S, buffer_ref(pos), buffer_ref(species), buffer_ref(system), buffer_ref(sender),
                             buffer_ref(receiver), buffer_ref(shifts), nl_version, need_forces, need_virial,
                             buffer_ref(energy), buffer_ref(forces), buffer_ref(virial), buffer_ref(node_energy));
          })
      .def(
          "compute",
          [](MetalEngine& e, F64 pos, I32 species, I32 system, I32 sender, I32 receiver, F64 shifts,
             int64_t n_systems, int64_t nl_version, bool need_forces, bool need_virial, F64 energy,
             nb::object forces, nb::object virial, nb::object node_energy) {
            auto [n, out] = validate_compute_args(pos, species, system, sender, receiver, shifts, n_systems, energy,
                                                  forces, virial, node_energy, need_forces, need_virial,
                                                  ComputeChecks{EdgeLimit::Int32});
            nb::gil_scoped_release release;
            e.compute(n.N, n.E, n_systems, pos.data(), species.data(), system.data(), sender.data(),
                      receiver.data(), shifts.data(), nl_version, need_forces, need_virial, energy.data(),
                      data_or_null(out.forces), data_or_null(out.virial), data_or_null(out.node_energy));
          },
          nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("sender"),
          nb::arg("receiver"), nb::arg("shifts"), nb::arg("n_systems"), nb::arg("nl_version"),
          nb::arg("need_forces"), nb::arg("need_virial"), nb::arg("energy").noconvert(),
          nb::arg("forces").none(), nb::arg("virial").none(), nb::arg("node_energy").none());

  // ---- Metal device graph: engine-owned graphs and the GPU neighbour search (metal_graph.mm). Index arrays
  // are NumPy int32 arrays or (buffer handle, byte offset) pairs of MPS tensors, read in place (unified memory).
  // keep: the host copy of an MPS tensor in a private buffer (MetalEngine::contents)
  auto host_i32 = [](nb::handle h, size_t n, const char* what, std::vector<char>& keep) -> const int32_t* {
    if (h.is_none()) {
      if (n) throw nb::value_error((std::string(what) + ": missing array").c_str());
      return nullptr;
    }
    if (nb::isinstance<nb::tuple>(h))
      return static_cast<const int32_t*>(MetalEngine::contents(buffer_ref(h), n * 4, keep));
    I32 a = nb::cast<I32>(h, false);
    if (a.size() != n) throw nb::value_error((std::string(what) + ": wrong size").c_str());
    return a.data();
  };
  using U8 = nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu>;
  auto nl_input = [](int64_t N, int64_t S, int64_t total_bins, nb::handle positions, const I32& system, const U8& table,
                     double cutoff, bool self_interaction) {
    if (N < 0 || S < 0) throw nb::value_error("sizes must be nonnegative");
    if (system.size() != size_t(N)) throw nb::value_error("system must have shape [N]");
    if (table.size() != size_t(S) * 240) throw nb::value_error("table must hold one 240-byte row per system");
    MetalNlInput in;
    in.n_atoms = N;
    in.n_systems = S;
    in.total_bins = total_bins;
    if (nb::isinstance<nb::tuple>(positions)) {
      in.positions = buffer_ref(positions);
    } else {
      F64 p = nb::cast<F64>(positions, false);
      if (p.size() != size_t(3 * N)) throw nb::value_error("positions must have shape [N, 3]");
      in.positions_host = p.data();
    }
    in.system = system.data();
    in.table = table.data();
    in.cutoff = cutoff;
    in.self_interaction = self_interaction;
    return in;
  };
  nb::handle cls = nb::type<MetalEngine>();
  auto method = [&cls](const char* name, auto&& f, auto&&... extra) {
    nb::setattr(cls, name, nb::cpp_function(std::forward<decltype(f)>(f), nb::scope(cls), nb::name(name),
                                            nb::is_method(), extra...));
  };
  method("prepare_graph", [host_i32](MetalEngine& e, int64_t N, int64_t E, int64_t S, nb::handle species,
                                     nb::handle system, nb::handle sender, nb::handle receiver,
                                     nb::handle image_shifts, int64_t version) {
    if (N < 0 || E < 0 || S < 0) throw nb::value_error("sizes must be nonnegative");
    std::vector<char> keep[5];
    const int32_t* sp = host_i32(species, size_t(N), "species", keep[0]);
    const int32_t* sy = host_i32(system, size_t(N), "system", keep[1]);
    const int32_t* sn = host_i32(sender, size_t(E), "sender", keep[2]);
    const int32_t* rc = host_i32(receiver, size_t(E), "receiver", keep[3]);
    const int32_t* im = host_i32(image_shifts, size_t(3 * E), "image_shifts", keep[4]);
    nb::gil_scoped_release release;
    e.prepare_graph(N, E, S, sp, sy, sn, rc, im, version);
  });
  method("prepare_graph_search", [host_i32, nl_input](MetalEngine& e, int64_t N, int64_t S, int64_t total_bins,
                                                      nb::handle positions, I32 system, U8 table, double cutoff,
                                                      nb::handle species, int64_t version) {
    MetalNlInput in = nl_input(N, S, total_bins, positions, system, table, cutoff, false);
    std::vector<char> keep;
    const int32_t* sp = host_i32(species, size_t(N), "species", keep);
    nb::gil_scoped_release release;
    return e.prepare_graph_search(in, sp, version);
  });
  method("set_cells", [](MetalEngine& e, int64_t S, F64 cells) {
    if (S < 0 || cells.size() != size_t(9 * S)) throw nb::value_error("cells must have shape [S, 3, 3]");
    e.set_cells(S, cells.data());
  });
  method("set_cells_f32", [](MetalEngine& e, int64_t S, nb::handle cells) {
    if (S < 0) throw nb::value_error("n_systems must be nonnegative");
    std::vector<char> keep;
    e.set_cells_f32(S, static_cast<const float*>(MetalEngine::contents(buffer_ref(cells), size_t(36 * S), keep)));
  });
  method("owns_graph", [](const MetalEngine& e, int64_t version) { return e.owns_graph(version); });
  method("release_graph", [](MetalEngine& e) { e.release_graph(); });
  method(
      "compute_owned",
      [](MetalEngine& e, F64 pos, I32 species, I32 system, int64_t n_edges, int64_t n_systems, int64_t nl_version,
         bool need_forces, bool need_virial, F64 energy, nb::object forces, nb::object virial, nb::object node_energy) {
        // compute() on the graph prepare_graph / prepare_graph_search built: no edge arrays
        if (pos.ndim() != 2 || pos.shape(1) != 3) throw nb::value_error("positions must have shape [N, 3]");
        const size_t N = pos.shape(0);
        if (n_edges <= 0 || n_systems <= 0) throw nb::value_error("an owned graph has edges and systems");
        const size_t S = size_t(n_systems);
        require_shape(species, {N}, "species", "[N]");
        require_shape(system, {N}, "system", "[N]");
        require_shape(energy, {S}, "energy", "[S]");
        F64 f, v, ne;
        if (!forces.is_none()) f = require_output(forces, {N, 3}, "forces", "[N, 3]");
        if (!virial.is_none()) v = require_output(virial, {S, 3, 3}, "virial", "[S, 3, 3]");
        if (!node_energy.is_none()) ne = require_output(node_energy, {N}, "node_energy", "[N]");
        nb::gil_scoped_release release;
        e.compute(int64_t(N), n_edges, n_systems, pos.data(), species.data(), system.data(), nullptr, nullptr, nullptr,
                  nl_version, need_forces, need_virial, energy.data(), f.is_valid() ? f.data() : nullptr,
                  v.is_valid() ? v.data() : nullptr, ne.is_valid() ? ne.data() : nullptr);
      },
      nb::arg("positions"), nb::arg("species"), nb::arg("system"), nb::arg("n_edges"), nb::arg("n_systems"),
      nb::arg("nl_version"), nb::arg("need_forces"), nb::arg("need_virial"), nb::arg("energy").noconvert(),
      nb::arg("forces").none(), nb::arg("virial").none(), nb::arg("node_energy").none());

  // the GPU cell-list search on its own (turbomace.neighbors.metal_neighbor_list)
  nb::class_<MetalNeighborSearch>(m, "MetalNeighborSearch")
      .def(nb::init<int>(), nb::arg("device") = 0)
      .def("count",
           [nl_input](MetalNeighborSearch& s, int64_t N, int64_t S, int64_t total_bins, nb::handle positions,
                      I32 system, U8 table, double cutoff, bool self_interaction) {
             MetalNlInput in = nl_input(N, S, total_bins, positions, system, table, cutoff, self_interaction);
             nb::gil_scoped_release release;
             return s.count(in);
           })
      .def("fill",
           [](MetalNeighborSearch& s, nb::handle sender, nb::handle receiver, nb::handle shifts) {
             nb::gil_scoped_release release;
             s.fill(buffer_ref(sender), buffer_ref(receiver), buffer_ref(shifts));
           })
      .def("fill_host", [](MetalNeighborSearch& s, I32 sender, I32 receiver, I32 shifts) {
        if (shifts.size() != 3 * sender.size() || receiver.size() != sender.size())
          throw nb::value_error("sender [E], receiver [E] and shifts [E, 3]");
        nb::gil_scoped_release release;
        s.fill_host(sender.data(), receiver.data(), shifts.data());
      });
}
