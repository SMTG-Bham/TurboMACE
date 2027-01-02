#include "engine_binding.hpp"
#include "lowering_binding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#include <nanobind/stl/array.h>

#include "turbomace/neighbors.hpp"
#include "turbomace/relax_host.hpp"
#include "turbomace/cv_geometry.hpp"
#include "turbomace/hash_noise.hpp"
#include "turbomace/md_cell.hpp"
#include "turbomace/md_chain.hpp"
#include "turbomace/md_host.hpp"
#include "turbomace/pimd_ring.hpp"
#include "turbomace/band.hpp"
#include "turbomace/bonds.hpp"
#include "turbomace/internals.hpp"
#include "turbomace/md_couple.hpp"
#include "turbomace/symmetry.hpp"
#include "turbomace/symmetry_average.hpp"
#ifdef TURBOMACE_CUDA
#include "turbomace/cuda_engine.hpp"
#include "turbomace/cuda_preload.hpp"
#include "turbomace/cuda_md.hpp"
#include "md_args_binding.hpp"
#include "turbomace/cuda_relax.hpp"
#include "turbomace/cuda_neighbors.hpp"
#include "turbomace/nl_table.hpp"
#include "turbomace/cuda_repeated.hpp"
#endif
#include "turbomace/tmace_reader.hpp"
#ifdef TURBOMACE_HOST_DISPERSION
#include "dispersion_binding.hpp"
#include "fourier_d3_binding.hpp"
#endif
#include "turbomace_build_info.h"

// Build provenance: the string stays in the binary between its markers, where turbomace_doctor finds it
// without importing the module (`used`: the compiler keeps it although nothing refers to the array).
// (exported, so the linker's section collection keeps it)
extern "C" __attribute__((visibility("default"), used)) const char tm_build_info_marker[] =
    "TURBOMACE_BUILD_INFO_BEGIN" TM_BUILD_INFO_JSON "TURBOMACE_BUILD_INFO_END";

using namespace turbomace;

void bind_engine_f32(nb::module_& m);  // engine_f32_binding.cpp
void bind_bricks(nb::module_& m);      // bricks_binding.cpp
#ifdef TURBOMACE_METAL
void bind_metal_engine(nb::module_& m);  // metal_binding.cpp
#endif

// A 1-D (or [n, 3]) NumPy array that takes ownership of the vector ``v``. The first entry of ``shape``
// is replaced by the number of rows.
template <class Vec>
static nb::ndarray<nb::numpy, typename Vec::value_type> own_array(Vec&& v, std::initializer_list<size_t> shape) {
  using T = typename Vec::value_type;
  auto* owner_vec = new Vec(std::move(v));
  if (owner_vec->capacity() == 0) owner_vec->reserve(1);  // a non-null data pointer for empty arrays
  nb::capsule owner(owner_vec, [](void* p) noexcept { delete static_cast<Vec*>(p); });
  const size_t cols = shape.size() > 1 ? *(shape.begin() + 1) : 1;
  const size_t rows = owner_vec->size() / cols;
  if (shape.size() > 1) return nb::ndarray<nb::numpy, T>(owner_vec->data(), {rows, cols}, owner);
  return nb::ndarray<nb::numpy, T>(owner_vec->data(), {rows}, owner);
}

#ifdef TURBOMACE_CUDA
template <class Engine>
void bind_cuda_engine(nb::module_& m, const char* name) {
  auto cls = nb::class_<Engine>(m, name)
      .def(nb::init<int, int, int, double, int>(), nb::arg("n_values"), nb::arg("n_elements"),
           nb::arg("sh_lmax"), nb::arg("r_max"), nb::arg("device") = 0)
      .def("add_op",
           [](Engine& e, const std::string& kind, std::vector<int> in, int out,
              std::map<std::string, I64> ints, std::map<std::string, F64> reals) {
             e.add_op(kind, std::move(in), out, to_params(ints, reals));
           })
      .def("set_options",
           [](Engine& e, bool spline, double tol, int64_t budget, double rmin) {
             e.set_options(make_options(spline, tol, budget, rmin));
           },
           nb::arg("spline"), nb::arg("tol"), nb::arg("budget"), nb::arg("rmin") = 0.4)
      .def("set_present_elements", &Engine::set_present_elements)
      .def("prepare", &Engine::prepare, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("spline_error", &Engine::spline_error)
      .def_prop_ro("notices", &Engine::notices)
      .def("memory_report", &Engine::memory_report)
      .def_prop_rw("checkpointing", &Engine::checkpointing, &Engine::set_checkpointing)
      .def_prop_rw("auto_checkpoint", &Engine::auto_checkpoint, &Engine::set_auto_checkpoint)
      .def_prop_ro("checkpoint_active", &Engine::checkpoint_active)
      .def_prop_rw("host_offload", &Engine::host_offload, &Engine::set_host_offload)
      .def_prop_rw("reserve_external", &Engine::reserve_external, &Engine::set_reserve_external)
      .def_prop_ro("host_offload_active", &Engine::host_offload_active)
      .def_prop_rw("halo_overlap", &Engine::halo_overlap, &Engine::set_halo_overlap)
      .def_prop_rw("conv_ghbuf", &Engine::conv_ghbuf, &Engine::set_conv_ghbuf)
      .def_prop_ro("conv_ghbuf_active", &Engine::conv_ghbuf_active)
      .def_prop_rw("tile_rows", &Engine::tile_rows, &Engine::set_tile_rows)
      .def_prop_rw("auto_tile", &Engine::auto_tile, &Engine::set_auto_tile)
      .def_prop_rw("keep_tiles", &Engine::keep_tiles, &Engine::set_keep_tiles)
      .def_prop_rw("tile_geometry", &Engine::tile_geometry, &Engine::set_tile_geometry)
      .def_prop_ro("geometry_tiled", &Engine::geometry_tiled)
      .def_prop_rw("tf32", &Engine::tf32, &Engine::set_tf32)
      .def_prop_rw("mixed", &Engine::mixed, &Engine::set_mixed)
      .def("_set_forward_schedule", &Engine::set_forward_schedule, nb::arg("mode"), nb::arg("retain") = false)
      .def("_forward_schedule_info", &Engine::forward_schedule_info)
      .def_prop_rw("lazy_tile_lists", &Engine::lazy_tile_lists, &Engine::set_lazy_tile_lists)
      .def_prop_ro("tile_lists_lazy", &Engine::tile_lists_lazy)
      .def_prop_rw("keep_narrow", &Engine::keep_narrow, &Engine::set_keep_narrow)
      .def_prop_rw("recompute_inputs", &Engine::recompute_inputs, &Engine::set_recompute_inputs)
      .def_prop_rw("regrow_tiles", &Engine::regrow_tiles, &Engine::set_regrow_tiles)
      .def_prop_rw("sender_chunk_rows", &Engine::sender_chunk_rows, &Engine::set_sender_chunk_rows)
      .def_prop_rw("node_virial", &Engine::node_virial, &Engine::set_node_virial)
      .def_prop_rw("regen_edges", &Engine::regen_edges, &Engine::set_regen_edges)
      .def("set_owned_rows", &Engine::set_owned_rows, nb::arg("n_owned"), nb::arg("n_total"))
      // per-atom virials: [N][9] float64 at device address ptr (0: off), written by the calls while set
      .def("set_atom_virial_output", &Engine::set_atom_virial_output, nb::arg("ptr"))
      .def(
          "set_halo",
          [](Engine& e, const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
             uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
             nb::callable callback) {
            // the engine calls back with the GIL released (compute_ptr): take it for the Python call
            nb::object cb = callback;
            e.set_halo(send_off, send_idx, recv_off, recv_idx, sendbuf, recvbuf, capacity,
                       [cb](int kind, int64_t width) {
                         nb::gil_scoped_acquire gil;
                         cb(kind, width);
                       });
          })
      .def(
          "set_halo_allreduce",
          [](Engine& e, nb::callable callback, bool first) {
            nb::object cb = callback;  // called with the GIL released (compute_ptr): take it for the Python call
            e.set_halo_allreduce(
                [cb](uintptr_t ptr, int64_t n) {
                  nb::gil_scoped_acquire gil;
                  cb(ptr, n);
                },
                first);
          },
          nb::arg("callback"), nb::arg("first"))
      .def("clear_halo", &Engine::clear_halo)
      .def_prop_ro("halo_width", &Engine::halo_width)
      .def("set_cell_list", &Engine::set_cell_list, nb::call_guard<nb::gil_scoped_release>())
      .def("set_image_cells", &Engine::set_image_cells)
      .def("set_order_positions", &Engine::set_order_positions)
      .def("set_list_cutoff", &Engine::set_list_cutoff)
      .def("packs_rows", &Engine::packs_rows, nb::arg("n_atoms"), nb::arg("elements") = std::vector<int32_t>(),
           nb::call_guard<nb::gil_scoped_release>())
      .def(
          "set_system_inputs",
          [](Engine& e, int64_t S, F64 cells, F64 pbc, F64 charge, F64 spin, F64 field) {
            // polar models (see Engine::set_system_inputs): host arrays, an empty one leaves the default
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
      .def("set_sh_frame", &Engine::set_sh_frame, nb::arg("yzx"))
      .def(
          "set_alchemical_weights",
          [](Engine& e, F64 node_w, F64 edge_w) {
            // alchemical weights: host node_w [N] and edge_w [E] in the caller's order; two empty arrays clear
            if (node_w.ndim() != 1 || edge_w.ndim() != 1)
              throw nb::value_error("node_w and edge_w must be one-dimensional");
            e.set_alchemical_weights(node_w.data(), int64_t(node_w.size()), edge_w.data(), int64_t(edge_w.size()));
          },
          nb::arg("node_w"), nb::arg("edge_w"))
      .def_prop_ro("alchemical", &Engine::alchemical)
      .def("_set_repeated_weights", &Engine::set_repeated_weights)
      .def_prop_ro("_repeated_allowed", &Engine::repeated_allowed)
      .def(
          "alchemical_edge_grad",
          [](Engine& e, nb::ndarray<double, nb::c_contig, nb::device::cpu> out) {
            // dE/dedge_w of the last call with a backward pass into the host array out [E] (float64, caller's order)
            if (out.ndim() != 1) throw nb::value_error("out must be one-dimensional");
            nb::gil_scoped_release release;
            e.alchemical_edge_grad(out.data(), int64_t(out.size()));
          },
          nb::arg("out"))
      .def_prop_ro("long_range", &Engine::long_range)
      .def("add_output", &Engine::add_output, nb::arg("id"))
      .def("add_grad_output", &Engine::add_grad_output, nb::arg("id"))
      .def(
          "grad_system_sums",
          [](Engine& e, int id, int64_t S, nb::ndarray<double, nb::c_contig, nb::device::cpu> out) {
            // sums over each system's atoms of the gradient (kept by add_grad_output) of a node value of the last call
            // with a backward pass, into the host array out [S, width] (float64; MACEField's dE/dfield)
            if (S < 0) throw nb::value_error("grad_system_sums: negative system count");
            if (out.ndim() != 2 || int64_t(out.shape(0)) != S || int64_t(out.shape(1)) != e.value_width(id))
              throw nb::value_error("grad_system_sums: out must have shape [S, value_width]");
            nb::gil_scoped_release release;
            e.grad_system_sums(id, S, out.data());
          },
          nb::arg("id"), nb::arg("n_systems"), nb::arg("out"))
      .def("value_width", &Engine::value_width, nb::arg("id"))
      // an output of the last call into the device array out [N, value_width] (float64, user atom order), or its
      // columns cols into out [N, len(cols)]
      .def("node_output_ptr", &Engine::node_output, nb::arg("id"), nb::arg("out"), nb::arg("stream"),
           nb::arg("cols") = std::vector<int>(), nb::call_guard<nb::gil_scoped_release>())
      // per-system sums of the device array x [N, w] (float64, user order) into out [S, w], deterministic
      .def("system_sums_ptr", &Engine::system_sums, nb::arg("x"), nb::arg("w"), nb::arg("out"), nb::arg("stream"),
           nb::call_guard<nb::gil_scoped_release>())
      .def("prepare_graph", &Engine::prepare_graph, nb::call_guard<nb::gil_scoped_release>())
      .def("prepare_graph_counts", &Engine::prepare_graph_counts, nb::call_guard<nb::gil_scoped_release>())
      .def("prepare_graph_search",
           [](Engine& e, int64_t N, int64_t S, uintptr_t positions, uintptr_t system64, uintptr_t tab,
              int64_t total_bins, double cutoff, nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> species,
              nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> system, int64_t version,
              uintptr_t stream) {
             if (int64_t(species.shape(0)) != N || int64_t(system.shape(0)) != N)
               throw std::invalid_argument("prepare_graph_search: species and system must have one entry per atom");
             const int32_t *sp = species.data(), *sy = system.data();
             nb::gil_scoped_release release;
             return e.prepare_graph_search(N, S, positions, system64, tab, total_bins, cutoff, sp, sy, version, stream);
           })
      .def_prop_ro("graph_owned", &Engine::graph_owned)
      .def("set_static_io", &Engine::set_static_io)
      .def("release_workspace", &Engine::release_workspace, nb::call_guard<nb::gil_scoped_release>())
      .def("share_workspace", &Engine::share_workspace, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
      .def("set_input_ptr", &Engine::set_input_ptr, nb::arg("value_id"), nb::arg("ptr"), nb::arg("n"),
           nb::arg("per_system") = false)
      .def("check_geometry", &Engine::check_geometry, nb::call_guard<nb::gil_scoped_release>())
      .def("check_geometry_synced", &Engine::check_geometry_synced)
      .def("finish_io", &Engine::finish_io, nb::call_guard<nb::gil_scoped_release>())
      .def("compute_io", &Engine::compute_io, nb::call_guard<nb::gil_scoped_release>())
      .def(
          "compute_ptr",
          [](Engine& e, int64_t N, int64_t E, int64_t S, uintptr_t pos, uintptr_t species,
             uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
             int64_t version, bool need_forces, bool need_virial, uintptr_t energy,
             uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t stream) {
            nb::gil_scoped_release release;
            e.compute(N, E, S, pos, species, system, sender, receiver, shifts, version,
                      need_forces, need_virial, energy, forces, virial, node_energy, stream);
          });
#ifdef TURBOMACE_DISPERSION
  bind_dispersion_compute(cls);
#endif
}
#endif

// The CPU MD step's arithmetic (md_host.hpp) on NumPy views of the state: float64 and contiguous, never converted, so
// that in-place writes reach the state.
static void bind_md_host(nb::module_& m) {
  using Rows = nb::ndarray<double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
  using CRows = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
  using CVec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  using CIndex = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  using CAny = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
  auto same = [](size_t a, size_t b) {
    if (a != b) throw nb::value_error("arrays of different lengths");
  };
  m.def("_md_kick", [=](Rows v, CRows f, CVec inv_mass, double h) {
    same(f.shape(0), v.shape(0));
    same(inv_mass.shape(0), v.shape(0));
    md_host::kick(int64_t(v.shape(0)), v.data(), f.data(), inv_mass.data(), h);
  }, nb::arg("vel").noconvert(), nb::arg("forces").noconvert(), nb::arg("inv_mass").noconvert(), nb::arg("h"));
  m.def("_md_drift", [=](Rows x, CRows v, double h) {
    same(v.shape(0), x.shape(0));
    md_host::drift(int64_t(x.shape(0)), x.data(), v.data(), h);
  }, nb::arg("pos").noconvert(), nb::arg("vel").noconvert(), nb::arg("h"));
  m.def("_md_ou", [=](Rows v, double c1, CAny sigma, CRows xi) {
    same(sigma.size(), v.shape(0));
    same(xi.shape(0), v.shape(0));
    md_host::ou(int64_t(v.shape(0)), v.data(), c1, sigma.data(), xi.data());
  }, nb::arg("vel").noconvert(), nb::arg("c1"), nb::arg("sigma").noconvert(), nb::arg("xi").noconvert());
  m.def("_md_remove_com", [=](Rows v, CVec mass, CIndex system, CVec total_mass, CVec mask) {
    const size_t S = total_mass.shape(0);
    same(mass.shape(0), v.shape(0));
    same(system.shape(0), v.shape(0));
    if (mask.is_valid()) same(mask.shape(0), S);
    for (size_t i = 0; i < system.shape(0); ++i)
      if (system.data()[i] < 0 || size_t(system.data()[i]) >= S) throw nb::index_error("system index out of range");
    std::vector<double> p(3 * S);
    md_host::remove_com(int64_t(v.shape(0)), v.data(), mass.data(), system.data(), int64_t(S), total_mass.data(),
                        mask.is_valid() ? mask.data() : nullptr, p.data());
  }, nb::arg("vel").noconvert(), nb::arg("mass").noconvert(), nb::arg("system").noconvert(),
        nb::arg("total_mass").noconvert(), nb::arg("mask").noconvert().none());
  m.def("_md_max_norm", [=](CRows a, CRows b) {
    if (b.is_valid()) same(b.shape(0), a.shape(0));
    return md_host::max_norm(int64_t(a.shape(0)), a.data(), b.is_valid() ? b.data() : nullptr);
  }, nb::arg("a").noconvert(), nb::arg("b").noconvert().none() = nb::none());
  m.def("_md_all_finite", [](CAny a) { return md_host::all_finite(int64_t(a.size()), a.data()); },
        nb::arg("a").noconvert());
}

// The CPU relaxation step's loops (turbomace/relax_host.hpp) on NumPy views of the state.
static void bind_relax_host(nb::module_& m) {
  using Any = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
  using CAny = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
  using CIndex = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  using Index = nb::ndarray<int64_t, nb::c_contig, nb::device::cpu>;
  using CAnyIndex = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
  using Flags = nb::ndarray<bool, nb::c_contig, nb::device::cpu>;
  using CFlags = nb::ndarray<const bool, nb::c_contig, nb::device::cpu>;
  auto size = [](const auto& a, int64_t n) {
    if (int64_t(a.size()) != n) throw nb::value_error("array of unexpected size");
  };
  auto rows_of = [=](const CIndex& system, int64_t n_systems, const CAny& step_scale) {
    relax_host::Rows rows;
    rows.n = int64_t(system.shape(0));
    rows.n_systems = n_systems;
    rows.system = system.data();
    if (step_scale.is_valid()) {
      size(step_scale, rows.n);
      rows.step_scale = step_scale.data();
    }
    for (int64_t r = 0; r < rows.n; ++r)
      if (rows.system[r] < 0 || rows.system[r] >= n_systems) throw nb::index_error("system index out of range");
    return rows;
  };
  auto ring_of = [=](const relax_host::Rows& rows, Any& s, Any& y, Any& rho, Any& gamma, Flags& valid, Index& head) {
    relax_host::Ring ring;
    if (s.ndim() != 3 || s.shape(0) < 1) throw nb::value_error("the history has the shape (memory, rows, 3)");
    ring.m = int64_t(s.shape(0));
    for (Any* a : {&s, &y}) size(*a, 3 * ring.m * rows.n);
    for (Any* a : {&rho, &gamma}) size(*a, ring.m * rows.n_systems);
    size(valid, ring.m * rows.n_systems);
    size(head, rows.n_systems);
    ring.s = s.data(), ring.y = y.data(), ring.rho = rho.data(), ring.gamma = gamma.data();
    ring.valid = valid.data(), ring.head = head.data();
    for (int64_t i = 0; i < rows.n_systems; ++i)
      if (ring.head[i] < 0 || ring.head[i] >= ring.m) throw nb::index_error("history slot out of range");
    return ring;
  };
  const auto keep = nb::arg().noconvert();
  m.def("_relax_lbfgs", [=](CIndex system, CAny step_scale, CAny x, CAny f, CFlags live, Any s, Any y, Any rho,
                            Any gamma, Flags valid, Index head, Any prev_x, Any prev_g, Flags has_prev, Any dr,
                            double h0, double maxstep, double curvature_eps) {
    const auto rows = rows_of(system, int64_t(live.size()), step_scale);
    auto ring = ring_of(rows, s, y, rho, gamma, valid, head);
    for (const CAny* a : {&x, &f}) size(*a, 3 * rows.n);
    for (Any* a : {&prev_x, &prev_g, &dr}) size(*a, 3 * rows.n);
    size(has_prev, rows.n_systems);
    relax_host::lbfgs(rows, ring, x.data(), f.data(), live.data(), prev_x.data(), prev_g.data(), has_prev.data(), h0,
                      maxstep, curvature_eps, dr.data());
  }, keep, nb::arg().noconvert().none(), keep, keep, keep, keep, keep, keep, keep, keep, keep, keep, keep, keep, keep,
        nb::arg("h0"), nb::arg("maxstep"), nb::arg("curvature_eps"));
  m.def("_relax_laplacian", [=](CIndex snd, CIndex rcv, CAny off, CAny diag, CAny u, Any out) {
    const int64_t n = int64_t(diag.size()), edges = int64_t(snd.size());
    size(rcv, edges);
    size(off, edges);
    size(u, 3 * n);
    size(out, 3 * n);
    if (!relax_host::laplacian(n, edges, snd.data(), rcv.data(), off.data(), diag.data(), u.data(), out.data()))
      throw nb::index_error("preconditioner atom index out of range");
  }, keep, keep, keep, keep, keep, keep);
  m.def("_relax_two_loop", [=](CIndex system, CAny g, Any s, Any y, Any rho, Any gamma, Flags valid, Index head,
                               Any r, double h0) {
    const auto rows = rows_of(system, int64_t(head.size()), CAny());
    auto ring = ring_of(rows, s, y, rho, gamma, valid, head);
    size(g, 3 * rows.n);
    size(r, 3 * rows.n);
    relax_host::two_loop(rows, ring, g.data(), h0, r.data());
  }, keep, keep, keep, keep, keep, keep, keep, keep, keep, nb::arg("h0"));
  m.def("_relax_fire", [=](CIndex system, CAny step_scale, CAny f, CFlags live, Any v, Any dt, Any a, Index n,
                           Flags fresh, Any dr, double maxstep, double dtmax, int64_t n_min, double finc, double fdec,
                           double astart, double fa) {
    const auto rows = rows_of(system, int64_t(live.size()), step_scale);
    size(f, 3 * rows.n);
    for (Any* b : {&v, &dr}) size(*b, 3 * rows.n);
    for (Any* b : {&dt, &a}) size(*b, rows.n_systems);
    size(n, rows.n_systems);
    size(fresh, rows.n_systems);
    relax_host::fire(rows, f.data(), live.data(), v.data(), dt.data(), a.data(), n.data(), fresh.data(),
                     {maxstep, dtmax, finc, fdec, astart, fa, n_min}, dr.data());
  }, keep, nb::arg().noconvert().none(), keep, keep, keep, keep, keep, keep, keep, keep, nb::arg("maxstep"),
        nb::arg("dtmax"), nb::arg("n_min"), nb::arg("finc"), nb::arg("fdec"), nb::arg("astart"), nb::arg("fa"));
  m.def("_relax_expm", [=](CAny a, Any out) {
    const int64_t n = a.ndim() ? int64_t(a.shape(a.ndim() - 1)) : 0;
    if (a.ndim() < 2 || int64_t(a.shape(a.ndim() - 2)) != n || (n != 3 && n != 6))
      throw nb::value_error("expected 3 x 3 or 6 x 6 matrices");
    size(out, int64_t(a.size()));
    relax_host::expm(int64_t(a.size()) / (n * n), n, a.data(), out.data());
  }, keep, keep);
  m.def("_relax_exp_cell_forces", [=](double pressure, CAny x_cell, CAny c, CAny dE_dstrain, CAny cell, Any out,
                                      Any f_def, Any volume) {
    const int64_t S = int64_t(c.size());
    for (const CAny* a : {&x_cell, &dE_dstrain, &cell}) size(*a, 9 * S);
    for (Any* a : {&out, &f_def}) size(*a, 9 * S);
    size(volume, S);
    relax_host::exp_cell_forces(S, pressure, x_cell.data(), c.data(), dE_dstrain.data(), cell.data(), out.data(),
                                f_def.data(), volume.data());
  }, nb::arg("pressure"), keep, keep, keep, keep, keep, keep, keep);
  m.def("_relax_deform_rows", [=](CIndex system, CAny s, CAny f_def, bool transpose, Any pos) {
    if (f_def.size() % 9) throw nb::value_error("expected 3 x 3 matrices");
    const auto rows = rows_of(system, int64_t(f_def.size() / 9), CAny());
    size(s, 3 * rows.n);
    size(pos, 3 * rows.n);
    relax_host::deform_rows(rows, s.data(), f_def.data(), transpose, pos.data());
  }, keep, keep, keep, nb::arg("transpose"), keep);
  m.def("_relax_bookkeep", [=](CIndex system, CAny energy, CAny forces, CAny cell_force, bool relax_positions,
                               double fmax, int64_t max_steps, CAnyIndex steps, Flags done, Flags converged,
                               Flags failed, Any last_energy, Any last_forces, Flags live) {
    const auto atoms = rows_of(system, int64_t(energy.size()), CAny());
    size(forces, 3 * atoms.n);
    size(last_forces, 3 * atoms.n);
    if (cell_force.is_valid()) size(cell_force, atoms.n_systems);
    size(steps, atoms.n_systems);
    size(last_energy, atoms.n_systems);
    for (Flags* a : {&done, &converged, &failed, &live}) size(*a, atoms.n_systems);
    relax_host::Progress p{done.data(), converged.data(), failed.data(), last_energy.data(),
                           last_forces.data()};
    relax_host::bookkeep(atoms, energy.data(), forces.data(), cell_force.is_valid() ? cell_force.data() : nullptr,
                         relax_positions, fmax, steps.data(), max_steps, p, live.data());
  }, keep, keep, keep, nb::arg().noconvert().none(), nb::arg("relax_positions"), nb::arg("fmax"), nb::arg("max_steps"),
        keep, keep, keep, keep, keep, keep, keep);
  m.def("_relax_exp_cell_advance", [=](CAny x_cell, CAny dx, CAny c, CFlags live, double max_log_strain, double low,
                                       double high, Any out, Flags runaway) {
    const int64_t S = int64_t(c.size());
    for (const CAny* a : {&x_cell, &dx}) size(*a, 9 * S);
    size(out, 9 * S);
    size(live, S);
    size(runaway, S);
    relax_host::exp_cell_advance(S, x_cell.data(), dx.data(), c.data(), live.data(), max_log_strain, low, high,
                                 out.data(), runaway.data());
  }, keep, keep, keep, keep, nb::arg("max_log_strain"), nb::arg("low"), nb::arg("high"), keep, keep);
  m.def("_relax_all_finite", [](CAny a) { return relax_host::all_finite(int64_t(a.size()), a.data()); }, keep);
}

// Each ISA variant is its own extension module (see CMakeLists.txt): the module name is a macro.
#ifndef TM_MODULE_NAME
#define TM_MODULE_NAME _core
#endif
#define TM_NB_MODULE(name, var) NB_MODULE(name, var)
TM_NB_MODULE(TM_MODULE_NAME, m) {
  m.doc() = "TurboMACE engine (CPU backend)";
  bind_md_host(m);
  bind_relax_host(m);
  // fixed bond lengths (turbomace.constraints.bonds, TM_BONDS_FUSED); the addresses are those of float64 and int64 tensors
  nb::class_<BondArgs>(m, "BondArgs")
      .def(nb::init<>())
      .def_rw("n_groups", &BondArgs::n_groups)
      .def_rw("maxiter", &BondArgs::maxiter)
      .def_rw("tolerance", &BondArgs::tolerance)
      .def_rw("first", &BondArgs::first)
      .def_rw("pair", &BondArgs::pair)
      .def_rw("image", &BondArgs::image)
      .def_rw("d2", &BondArgs::d2)
      .def_rw("system", &BondArgs::system)
      .def_rw("weight", &BondArgs::weight)
      .def_rw("cell", &BondArgs::cell)
      .def_rw("missed", &BondArgs::missed);
  m.def("_bonds_host", [](const BondArgs& a, int field, uintptr_t x, uintptr_t u, double h) {
    return bonds_host(a, BondField(field), x, u, h);
  });
  // fixed internal coordinates (turbomace.constraints.native, TM_BONDS_FUSED); addresses as above
  nb::class_<InternalArgs>(m, "InternalArgs")
      .def(nb::init<>())
      .def_rw("n_groups", &InternalArgs::n_groups)
      .def_rw("n_keys", &InternalArgs::n_keys)
      .def_rw("maxiter", &InternalArgs::maxiter)
      .def_rw("tolerance", &InternalArgs::tolerance)
      .def_rw("group_con", &InternalArgs::group_con)
      .def_rw("group_row", &InternalArgs::group_row)
      .def_rw("system", &InternalArgs::system)
      .def_rw("colour", &InternalArgs::colour)
      .def_rw("target", &InternalArgs::target)
      .def_rw("period", &InternalArgs::period)
      .def_rw("unit", &InternalArgs::unit)
      .def_rw("con_term", &InternalArgs::con_term)
      .def_rw("con_key", &InternalArgs::con_key)
      .def_rw("term_atoms", &InternalArgs::term_atoms)
      .def_rw("term_key", &InternalArgs::term_key)
      .def_rw("term_image", &InternalArgs::term_image)
      .def_rw("term_coef", &InternalArgs::term_coef)
      .def_rw("key_con", &InternalArgs::key_con)
      .def_rw("key_atom", &InternalArgs::key_atom)
      .def_rw("key_row", &InternalArgs::key_row)
      .def_rw("row_atom", &InternalArgs::row_atom)
      .def_rw("row_first", &InternalArgs::row_first)
      .def_rw("row_key", &InternalArgs::row_key)
      .def_rw("weight", &InternalArgs::weight)
      .def_rw("cell", &InternalArgs::cell)
      .def_rw("work", &InternalArgs::work)
      .def_rw("missed", &InternalArgs::missed);
  m.def("_internals_host", [](const InternalArgs& a, int field, uintptr_t x, uintptr_t u, double h) {
    return internals_host(a, BondField(field), x, u, h);
  });
  // the step of elastic bands (turbomace._band, TM_NEB_FUSED)
  nb::class_<BandStepArgs>(m, "BandStepArgs")
      .def(nb::init<>())
      .def("set_cell", [](BandStepArgs& a, const std::array<double, 9>& cell, const std::array<double, 9>& reciprocal) {
        std::copy(cell.begin(), cell.end(), a.cell);
        std::copy(reciprocal.begin(), reciprocal.end(), a.reciprocal);
      })
      .def_rw("images", &BandStepArgs::images)
      .def_rw("atoms", &BandStepArgs::atoms)
      .def_rw("climb", &BandStepArgs::climb)
      .def_rw("e_first", &BandStepArgs::e_first)
      .def_rw("e_last", &BandStepArgs::e_last)
      .def_rw("radius", &BandStepArgs::radius)
      .def_rw("n_min", &BandStepArgs::n_min)
      .def_rw("dt", &BandStepArgs::dt)
      .def_rw("a", &BandStepArgs::a)
      .def_rw("maxstep", &BandStepArgs::maxstep)
      .def_rw("dtmax", &BandStepArgs::dtmax)
      .def_rw("finc", &BandStepArgs::finc)
      .def_rw("fdec", &BandStepArgs::fdec)
      .def_rw("astart", &BandStepArgs::astart)
      .def_rw("fa", &BandStepArgs::fa)
      .def_rw("pairs", &BandStepArgs::pairs)
      .def_rw("scale", &BandStepArgs::scale)
      .def_rw("first", &BandStepArgs::first)
      .def_rw("last", &BandStepArgs::last)
      .def_rw("springs", &BandStepArgs::springs)
      .def_rw("fixed", &BandStepArgs::fixed)
      .def_rw("x", &BandStepArgs::x)
      .def_rw("energy", &BandStepArgs::energy)
      .def_rw("forces", &BandStepArgs::forces)
      .def_rw("x_new", &BandStepArgs::x_new)
      .def_rw("v", &BandStepArgs::v)
      .def_rw("f", &BandStepArgs::f)
      .def_rw("anchor", &BandStepArgs::anchor)
      .def_rw("ds", &BandStepArgs::ds)
      .def_rw("df", &BandStepArgs::df)
      .def_rw("x_last", &BandStepArgs::x_last)
      .def_rw("f_last", &BandStepArgs::f_last)
      .def_rw("state", &BandStepArgs::state)
      .def_rw("scratch", &BandStepArgs::scratch)
      .def_rw("status", &BandStepArgs::status)
      .def_rw("ticket", &BandStepArgs::ticket);
  m.def("_band_step_host", [](const BandStepArgs& a) { band_step_host(a); });
  // averages over symmetry operations (turbomace.constraints.symmetry); addresses as above
  nb::class_<SymmetryArgs>(m, "SymmetryArgs")
      .def(nb::init<>())
      .def_rw("n_atoms", &SymmetryArgs::n_atoms)
      .def_rw("n_systems", &SymmetryArgs::n_systems)
      .def_rw("atom", &SymmetryArgs::atom)
      .def_rw("first", &SymmetryArgs::first)
      .def_rw("image", &SymmetryArgs::image)
      .def_rw("op", &SymmetryArgs::op)
      .def_rw("rotation", &SymmetryArgs::rotation)
      .def_rw("moves", &SymmetryArgs::moves)
      .def_rw("weight", &SymmetryArgs::weight)
      .def_rw("system", &SymmetryArgs::system)
      .def_rw("ops", &SymmetryArgs::ops);
  m.def("_symmetry_mean_host", [](const SymmetryArgs& a, int field, uintptr_t x, uintptr_t u, uintptr_t mean) {
    symmetry_mean_host(a, SymmetryField(field), x, u, mean);
  });
  m.def("_symmetry_cells_host", &symmetry_cells_host);
  m.def("_lower_program", [](const std::string& json, nb::dict sources, bool fuse, bool fold) {
    const auto np = nb::module_::import_("numpy");
    const auto contiguous = np.attr("ascontiguousarray");
    const auto f64 = np.attr("float64"), i64 = np.attr("int64");
    lowering_binding::NormalizedTensors tensors;
    auto shape = [](const auto& array) {
      std::vector<int64_t> dims;
      for (size_t d = 0; d < array.ndim(); ++d) dims.push_back(int64_t(array.shape(d)));
      return dims;
    };
    const tmace::TensorLookup lookup = [&](const std::string& name, bool integer) {
      const auto key = std::make_pair(name, integer);
      auto it = tensors.find(key);
      if (it == tensors.end()) {
        const nb::str tensor_name(name.data(), name.size());
        if (!sources.contains(tensor_name)) throw std::runtime_error("tmace: missing tensor " + name);
        // Resolve the accessor before argument packing: a missing lazy dict accessor can throw from
        // nanobind's noexcept argument caster instead of reaching its Python exception translator.
        const nb::object source = sources[tensor_name];
        it = tensors.emplace(key, contiguous(source, integer ? i64 : f64)).first;
      }
      if (integer) {
        const auto array = nb::cast<nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>>(it->second);
        return tmace::TensorView{nullptr, array.data(), array.size(), shape(array), true};
      }
      const auto array = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(it->second);
      return tmace::TensorView{array.data(), nullptr, array.size(), shape(array), false};
    };
    auto lowered = tmace::lower_borrowed(json, lookup, fuse);
    if (fold) tmace::fold_linears(lowered);  // composed weights are owned; the rest stay borrowed
    auto owner = lowering_binding::own(std::move(lowered), std::move(tensors));
    const auto& p = lowering_binding::get(owner);
    return nb::make_tuple(owner, nb::make_tuple(p.n_values, p.n_elements, p.sh_lmax, p.r_max),
                          lowering_binding::ids(p));
  }, nb::arg("json"), nb::arg("sources"), nb::arg("fuse"), nb::arg("fold") = false);
  m.def("_lowered_calls", &lowering_binding::calls);
  m.def("_fuse_nl_gate", [](nb::list calls, nb::dict ids) {
    tmace::Lowered program;
    program.n_values = 3;
    for (auto [name, id] : ids) {
      const int value = nb::cast<int>(id);
      if (value < 0) throw nb::value_error("negative value id");
      program.value_ids.emplace_back(nb::cast<std::string>(name), value);
    }
    for (auto call : calls) {
      const auto c = nb::cast<nb::tuple>(call);
      if (c.size() != 5) throw nb::value_error("an op call must contain five entries");
      tmace::OpCall op;
      op.kind = nb::cast<std::string>(c[0]);
      op.in = nb::cast<std::vector<int>>(c[1]);
      op.out = nb::cast<int>(c[2]);
      using ReadI64 = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
      using ReadF64 = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
      auto ints = nb::cast<std::map<std::string, ReadI64>>(c[3]);
      auto reals = nb::cast<std::map<std::string, ReadF64>>(c[4]);
      op.params = to_params(ints, reals);
      if (op.out < 0) throw nb::value_error("negative output value id");
      for (int value : op.in) {
        if (value < 0) throw nb::value_error("negative input value id");
      }
      program.ops.push_back(std::move(op));
    }
    tmace::fuse_nl_gate(program);
    if (program.ops.size() == calls.size()) return nb::make_tuple(calls, ids);
    auto owner = lowering_binding::own(std::move(program));
    return nb::make_tuple(lowering_binding::calls(owner), lowering_binding::ids(lowering_binding::get(owner)));
  });
  // The native .tmace reader (used by the LAMMPS library): its lowering, for tests against
  // turbomace.lowering.lower. Returns (meta, ops), ops = [(kind, inputs, output, ints, reals)] with
  // {name: (values, shape)}. With drop "fp32" or "fp64": after drop_dead_weights for that precision.
  m.def("_read_tmace", [](const std::string& path, nb::object head, const std::string& drop) {
    tmace::Lowered L = head.is_none() ? tmace::read(path) : tmace::read(path, nb::cast<std::string>(head).c_str());
    if (!drop.empty()) tmace::drop_dead_weights(L, drop == "fp64");
    nb::dict meta;
    meta["n_values"] = L.n_values;
    meta["n_elements"] = L.n_elements;
    meta["sh_lmax"] = L.sh_lmax;
    meta["r_max"] = L.r_max;
    nb::list zs;
    for (int z : L.atomic_numbers) zs.append(z);
    meta["atomic_numbers"] = zs;
    meta["node_inputs"] = L.node_inputs;
    meta["long_range"] = L.long_range;
    meta["sh_yzx"] = L.sh_yzx;
    nb::list ops;
    for (const auto& op : L.ops) {
      nb::list in;
      for (int v : op.in) in.append(v);
      nb::dict ints, reals;
      auto shape = [&](const std::string& k) {
        nb::list sh;
        for (int64_t d : op.params.shape.at(k)) sh.append(d);
        return sh;
      };
      for (const auto& [k, v] : op.params.I) {
        nb::list vals;
        for (int64_t x : v) vals.append(x);
        ints[k.c_str()] = nb::make_tuple(vals, shape(k));
      }
      for (const auto& [k, v] : op.params.F) {
        nb::list vals;
        for (double x : v) vals.append(x);
        reals[k.c_str()] = nb::make_tuple(vals, shape(k));
      }
      ops.append(nb::make_tuple(op.kind, in, op.out, ints, reals));
    }
    return nb::make_tuple(meta, ops);
  }, nb::arg("path"), nb::arg("head").none() = nb::none(), nb::arg("drop") = "");
#ifdef TURBOMACE_HOST_DISPERSION
  m.attr("has_host_dispersion") = true;
  bind_host_dispersion(m);
  bind_host_fourier_d3(m);  // native FourierD3
#ifdef TURBOMACE_FOURIER_D3_CUDA
  m.attr("has_cuda_fourier_d3") = true;
  bind_cuda_fourier_d3(m);
#else
  m.attr("has_cuda_fourier_d3") = false;
#endif
#else
  m.attr("has_host_dispersion") = false;
#endif
#ifdef TURBOMACE_DISPERSION
  m.attr("has_dispersion") = true;
  bind_dispersion(m);
#else
  m.attr("has_dispersion") = false;
#endif
#ifdef TURBOMACE_CUDA
  m.attr("has_cuda") = true;
  m.attr("_packed_host_output") = true;  // compute_io accepts a scratch output buffer at energy
  m.attr("nl_extent_mb") = true;  // nl_extent takes any number of atoms (multi-block above 4096)
#else
  m.attr("has_cuda") = false;
#endif
#ifdef TURBOMACE_METAL
  m.attr("has_metal") = true;
#else
  m.attr("has_metal") = false;
#endif
  // A local -march=native build still calls its only module _core ("base").
  // Report the vector instructions enabled for this module independently of the loader name.
  nb::list features;
#ifdef __AVX2__
  features.append("avx2");
#endif
#ifdef __AVX512F__
  features.append("avx512f");
#endif
#ifdef __FMA__
  features.append("fma");
#endif
#ifdef __ARM_NEON
  features.append("neon");
#endif
#ifdef __ARM_FEATURE_SVE
  features.append("sve");
#endif
  m.attr("cpu_compile_features") = nb::tuple(features);
  m.attr("build_info_json") = std::string(tm_build_info_marker + sizeof("TURBOMACE_BUILD_INFO_BEGIN") - 1,
                                         sizeof(tm_build_info_marker) - sizeof("TURBOMACE_BUILD_INFO_BEGIN") -
                                             sizeof("TURBOMACE_BUILD_INFO_END") + 1);
  m.def("num_threads", &tm_max_threads);
  // The calling thread's OpenMP count for the length of a `with` block: turbomace.model runs the neighbour
  // search and the host dispersion of a model with `num_threads` set inside it, as the engine's ThreadScope does for
  // the engine calls (the BLAS is not touched: neither of them calls it). n <= 0 or a build without OpenMP: nothing.
  struct OmpThreads {
    int want, saved = 0;
    bool set = false;
    explicit OmpThreads(int n) : want(n) {}
  };
  nb::class_<OmpThreads>(m, "OmpThreads")
      .def(nb::init<int>(), nb::arg("n"))
      .def(
          "__enter__",
          [](OmpThreads& s) -> OmpThreads& {
#ifdef TURBOMACE_OPENMP
            if (s.want > 0 && !s.set) {
              s.saved = omp_get_max_threads();
              if (s.saved != s.want) omp_set_num_threads(s.want);
              s.set = true;
            }
#endif
            return s;
          },
          nb::rv_policy::reference)
      .def("__exit__", [](OmpThreads& s, nb::args) {
#ifdef TURBOMACE_OPENMP
        if (s.set) {
          if (omp_get_max_threads() != s.saved) omp_set_num_threads(s.saved);
          s.set = false;
        }
#endif
        return false;
      });
  // the linked BLAS as detected at run time and how its threads are kept to one during engine calls
  m.def("blas_info", [] {
    const turbomace::blas::Info i = turbomace::blas::info();
    nb::dict d;
    d["name"] = i.name;
    d["path"] = i.path;
    d["version"] = i.version;
    d["control"] = i.control;
    d["openblas_threading"] = i.openblas_threading;
    d["threads"] = i.threads;
    return d;
  });
  using CvVectors = nb::ndarray<const double, nb::shape<-1, -1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using CvCells = nb::ndarray<const double, nb::shape<-1, 3, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using CvRanks = nb::ndarray<const int32_t, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using CvOutput = nb::ndarray<double, nb::shape<-1, -1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using ChainState = nb::ndarray<double, nb::ndim<2>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using ChainMasses = nb::ndarray<const double, nb::ndim<2>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using ChainValues = nb::ndarray<const double, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using ChainScale = nb::ndarray<double, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  m.def("_md_chain", [](ChainState xi, ChainState p, ChainMasses q, ChainValues ke2, ChainValues ndof, ChainValues kt,
                        int steps, const std::vector<double>& d, ChainScale scale) {
    const size_t S = xi.shape(0), M = xi.shape(1);
    if (M < 1 || d.empty() || p.shape(0) != S || p.shape(1) != M || q.shape(0) != S || q.shape(1) != M ||
        ke2.shape(0) != S || ndof.shape(0) != S || kt.shape(0) != S || scale.shape(0) != S)
      throw std::invalid_argument("incompatible Nose-Hoover chain arrays");
    md_chain::half_steps(int64_t(S), int(M), xi.data(), p.data(), q.data(), ke2.data(), ndof.data(), kt.data(), steps,
                         int(d.size()), d.data(), scale.data());
  }, nb::arg("xi").noconvert(), nb::arg("p").noconvert(), nb::arg("q").noconvert(), nb::arg("ke2").noconvert(),
      nb::arg("ndof").noconvert(), nb::arg("kt").noconvert(), nb::arg("steps"), nb::arg("d"),
      nb::arg("scale").noconvert());
  m.def("_md_cell", [](int op, CvCells a, nb::object b, nb::ndarray<double, nb::numpy, nb::device::cpu, nb::c_contig> out) {
    const size_t S = a.shape(0);
    if (op < 0 || op >= md_cell::kOps || (op == md_cell::kUnrotate) == b.is_none() ||
        out.size() != S * (op == md_cell::kDet ? 1 : 9))
      throw std::invalid_argument("incompatible 3x3 matrix function arguments");
    const double* other = nullptr;
    if (!b.is_none()) {
      const auto cells = nb::cast<CvCells>(b, false);
      if (cells.shape(0) != S) throw std::invalid_argument("incompatible 3x3 matrix function arguments");
      other = cells.data();
    }
    md_cell::apply_all(int64_t(S), op, a.data(), other, out.data());
  }, nb::arg("op"), nb::arg("a").noconvert(), nb::arg("b").none(), nb::arg("out").noconvert());
  // The propagation of a ring polymer (turbomace/pimd/_ring.py), which keeps the arrays it hands over as addresses.
  {
    using Ring = pimd_ring::Args;
    nb::class_<Ring> ring(m, "PimdRingArgs");
    ring.def("__init__", [](Ring* a) { new (a) Ring{}; })
        .def_rw("beads", &Ring::beads).def_rw("atoms", &Ring::atoms).def_rw("parts", &Ring::parts)
        .def_rw("half_dt", &Ring::half_dt).def_rw("seed", &Ring::seed).def_rw("counter", &Ring::counter);
    auto address = [&]<class T>(const char* name, T* Ring::* field) {
      ring.def_prop_rw(name, [field](const Ring& a) { return reinterpret_cast<uintptr_t>(a.*field); },
                       [field](Ring& a, uintptr_t x) { a.*field = reinterpret_cast<T*>(x); });
    };
    address("transform", &Ring::transform), address("q", &Ring::q), address("p", &Ring::p);
    address("force", &Ring::force), address("bias", &Ring::bias);
    address("a", &Ring::a), address("b", &Ring::b), address("c", &Ring::c);
    address("damp", &Ring::damp), address("kick", &Ring::kick), address("keys", &Ring::keys);
    address("heat", &Ring::heat), address("half_inv_mass", &Ring::half_inv_mass);
    address("mq", &Ring::mq), address("mp", &Ring::mp), address("mf", &Ring::mf);
    address("free", &Ring::free), address("hold", &Ring::hold), address("frozen", &Ring::frozen);
    address("along", &Ring::along), address("ratio", &Ring::ratio), address("com", &Ring::com);
    address("walker", &Ring::walker);
    m.def("pimd_ring", &pimd_ring::step, nb::call_guard<nb::gil_scoped_release>());
    m.def("pimd_ring_com", [](const Ring& a, uintptr_t out) { pimd_ring::com(a, reinterpret_cast<double*>(out)); },
          nb::call_guard<nb::gil_scoped_release>());
  }
  // thermostats and barostats of whole systems (turbomace.md._couple): the arrays as addresses, on the CPU or CUDA
  nb::class_<md_couple::Args>(m, "MdCoupleArgs")
      .def("__init__", [](md_couple::Args* p) { new (p) md_couple::Args{}; })
      .def("set_sub_steps", [](md_couple::Args& a, const std::vector<double>& d) {
        if (d.empty() || d.size() > size_t(md_chain::kMaxWeights)) throw std::invalid_argument("invalid chain sub-steps");
        a.n_sub = int64_t(d.size());
        std::copy(d.begin(), d.end(), a.sub);
      })
      .def_rw("kind", &md_couple::Args::kind)
      .def_rw("dims", &md_couple::Args::dims)
      .def_rw("n_systems", &md_couple::Args::n_systems)
      .def_rw("dt", &md_couple::Args::dt)
      .def_rw("pressure", &md_couple::Args::pressure)
      .def_rw("c", &md_couple::Args::c)
      .def_rw("compressibility", &md_couple::Args::compressibility)
      .def_rw("tau", &md_couple::Args::tau)
      .def_rw("chain_length", &md_couple::Args::chain_length)
      .def_rw("chain_steps", &md_couple::Args::chain_steps)
      .def_rw("chain_dof", &md_couple::Args::chain_dof)
      .def_rw("offsets", &md_couple::Args::offsets)
      .def_rw("mass", &md_couple::Args::mass)
      .def_rw("pos", &md_couple::Args::pos)
      .def_rw("vel", &md_couple::Args::vel)
      .def_rw("forces", &md_couple::Args::forces)
      .def_rw("normals", &md_couple::Args::normals)
      .def_rw("chi", &md_couple::Args::chi)
      .def_rw("kt", &md_couple::Args::kt)
      .def_rw("dof", &md_couple::Args::dof)
      .def_rw("virial", &md_couple::Args::virial)
      .def_rw("cell", &md_couple::Args::cell)
      .def_rw("volume", &md_couple::Args::volume)
      .def_rw("cell_ref", &md_couple::Args::cell_ref)
      .def_rw("mask", &md_couple::Args::mask)
      .def_rw("noise", &md_couple::Args::noise)
      .def_rw("kinetic", &md_couple::Args::kinetic)
      .def_rw("factor", &md_couple::Args::factor)
      .def_rw("momentum", &md_couple::Args::momentum)
      .def_rw("bath_mass", &md_couple::Args::bath_mass)
      .def_rw("xi", &md_couple::Args::xi)
      .def_rw("p_xi", &md_couple::Args::p_xi)
      .def_rw("q", &md_couple::Args::q)
      .def_rw("heat", &md_couple::Args::heat);
  m.def("_md_couple", &md_couple::apply);
  m.def("_cv_images", [](CvVectors d, CvCells cell, CvRanks rank, CvOutput out) {
    if (d.shape(0) != cell.shape(0) || rank.shape(0) != cell.shape(0) ||
        out.shape(0) != d.shape(0) || out.shape(1) != d.shape(1)) throw std::invalid_argument("incompatible CV batches");
    for (size_t s = 0; s < d.shape(0); ++s) {
      if (rank.data()[s] < 0 || rank.data()[s] > 3) throw std::invalid_argument("invalid periodic rank");
      for (size_t i = 0; i < d.shape(1); ++i) {
        size_t k = 3*(s*d.shape(1)+i);
        cv_image(d.data()+k, cell.data()+9*s, rank.data()[s], out.data()+k);
      }
    }
  }, nb::arg("vectors").noconvert(), nb::arg("cell").noconvert(), nb::arg("rank").noconvert(), nb::arg("output").noconvert());
  // Uniforms of the counter-based noise (turbomace/hash_noise.hpp): a row per key
  m.def("_hash_uniforms", [](nb::ndarray<const int64_t, nb::ndim<1>, nb::numpy, nb::device::cpu> keys, bool steps, int64_t add,
                             int64_t offset, nb::ndarray<double, nb::ndim<2>, nb::numpy, nb::device::cpu, nb::c_contig> out) {
    if (out.shape(0) != keys.shape(0)) throw std::invalid_argument("noise needs a row per key");
    const size_t width = out.shape(1);
    double* row = out.data();
    for (size_t i = 0; i < keys.shape(0); ++i, row += width) {
      const uint64_t c = hash_noise::counter(keys(i), steps ? hash_noise::kStepMul : 1, uint64_t(add), uint64_t(offset));
      for (size_t k = 0; k < width; ++k) row[k] = hash_noise::uniform(c + k * hash_noise::kStreamMul);
    }
  });
  // The atoms' images under space-group operations (turbomace.constraints.symmetry)
  using SymFrac = nb::ndarray<const double, nb::shape<-1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using SymCell = nb::ndarray<const double, nb::shape<3, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using SymInts = nb::ndarray<const int64_t, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using SymRotations = nb::ndarray<const int64_t, nb::shape<-1, 3, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using SymErrors = nb::ndarray<const double, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  m.def("_symmetry_search", [](SymFrac x, SymInts z, SymCell cell, int64_t anchor, double limit, SymRotations w,
                               SymErrors errors) {
    const int64_t n = int64_t(x.shape(0));
    if (int64_t(z.shape(0)) != n || anchor < 0 || anchor >= n || w.shape(0) != errors.shape(0))
      throw std::invalid_argument("incompatible symmetry search arrays");
    symmetry::Found f;
    {
      nb::gil_scoped_release nogil;
      f = symmetry::search(n, x.data(), z.data(), cell.data(), anchor, limit, int64_t(w.shape(0)), w.data(),
                           errors.data());
    }
    return nb::make_tuple(own_array(std::move(f.rotation), {0}), own_array(std::move(f.translation), {0, 3}),
                          own_array(std::move(f.perm), {0, size_t(n)}), own_array(std::move(f.error), {0}));
  });
  // The atom that each operation y = images[g] carries atom i onto, within tol, or the first operation without a map
  m.def("_symmetry_maps", [](SymFrac x, SymInts z, SymCell cell, CvVectors images, double tol,
                             nb::ndarray<int64_t, nb::ndim<2>, nb::numpy, nb::device::cpu, nb::c_contig> perm) {
    const int64_t n = int64_t(x.shape(0)), g = int64_t(images.shape(0));
    if (int64_t(z.shape(0)) != n || int64_t(images.shape(1)) != n || int64_t(perm.shape(0)) != g ||
        int64_t(perm.shape(1)) != n)
      throw std::invalid_argument("incompatible symmetry map arrays");
    symmetry::Sites sites(n, x.data(), z.data(), cell.data(), tol);
    std::vector<double> d(size_t(3 * n));
    for (int64_t k = 0; k < g; ++k)
      if (!sites.map(images.data() + 3 * n * k, perm.data() + n * k, d.data())) return k;
    return int64_t(-1);
  });
  m.def("_cv_rotation", [](CvCells cov, CvOutput out) {
    if (out.shape(0) != cov.shape(0) || out.shape(1) != 3) throw std::invalid_argument("incompatible RMSD batches");
    for (size_t s = 0; s < cov.shape(0); ++s) cv_rotation(cov.data()+9*s, out.data()+9*s);
  }, nb::arg("covariance").noconvert(), nb::arg("rotation").noconvert());
  using SkinPositions = nb::ndarray<const double, nb::shape<-1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  // Sufficient version of SkinGraphBuilder.reusable's changed-cell test.
  // A false result asks Python to run the full test, never to rebuild.
  m.def("_skin_strain_motion", [](SkinPositions pos, SkinPositions frac, SkinPositions cell,
                                   SkinPositions inv, SkinPositions old, double cutoff, double skin,
                                   double condition, double scale, double rounding) {
    const size_t n = pos.shape(0);
    if (n != frac.shape(0) || cell.shape(0) != 3 || inv.shape(0) != 3 || old.shape(0) != 3 ||
        !(64 <= n && n <= 8192 && 0. < skin && skin <= 1. && 0. < cutoff && cutoff <= 12. &&
          0. < condition && condition <= 1e3 && 0. <= scale && scale <= 1e4 &&
          0. < rounding && rounding <= 1e-9)) return false;
    const double *p = pos.data(), *q = frac.data(), *b = cell.data(), *c = inv.data(), *a = old.data();
    for (const double* ptr : {p, q, b, c, a})
      if (!ptr || reinterpret_cast<uintptr_t>(ptr) % alignof(double)) return false;
    for (int i = 0; i < 9; ++i)
      if (!(std::abs(b[i]) <= 1e4 && std::abs(a[i]) <= 1e4 && std::abs(c[i]) <= 100.)) return false;

    // Use exactly the two matrix products from the original strain rule.
    double f[9] = {}, eps2 = 0.;
    for (int i = 0; i < 9; i += 3) for (int j = 0; j < 3; ++j) {
      double dm = 0.;
      for (int k = 0; k < 3; ++k) {
        f[i + j] += c[i + k] * b[3 * k + j];
        dm += c[i + k] * (b[3 * k + j] - a[3 * k + j]);
      }
      if (!(std::abs(f[i + j]) <= 1.3)) return false;
      eps2 += dm * dm;
    }
    if (!(eps2 <= .05)) return false;
    // Gershgorin's theorem applied to F F^T gives a lower bound on
    // the square of the minimum stretch. Leave loose bounds to the SVD.
    double lower = 2.;
    for (int i = 0; i < 9; i += 3) {
      double row = 0.;
      for (int j = 0; j < 9; j += 3) {
        const double dot = f[i]*f[j] + f[i+1]*f[j+1] + f[i+2]*f[j+2];
        row += i == j ? dot : -std::abs(dot);
      }
      lower = std::min(lower, row);
    }
    if (!(lower > .25)) return false;
    // eps < .25 and twice the maximum residual < 4. With each dot product
    // term bounded by 2e6, reserve a further margin for double arithmetic.
    const double radius = cutoff + skin;
    const double guard = rounding * ((radius + scale) * 1.25 + 4.) + 1e-6;
    const double room = std::sqrt(lower) * radius - cutoff - guard;
    if (!(room > 0.)) return false;

    // Every centred residual lies in the translated coordinate bounds.
    // Twice the farthest corner distance bounds the two largest lengths.
    double sum[3] = {}, lo[3] = {1., 1., 1.}, hi[3] = {-1., -1., -1.};
    for (size_t i = 0; i < 3 * n; i += 3) {
      if (!(std::abs(q[i]) <= 128. && std::abs(q[i+1]) <= 128. && std::abs(q[i+2]) <= 128.))
        return false;
      for (int j = 0; j < 3; ++j) {
        const double d = p[i+j] - (q[i]*b[j] + q[i+1]*b[j+3] + q[i+2]*b[j+6]);
        if (!(std::abs(d) < 1.)) return false;
        sum[j] += d;
        lo[j] = std::min(lo[j], d);
        hi[j] = std::max(hi[j], d);
      }
    }
    double box2 = 0.;
    for (int j = 0; j < 3; ++j) {
      const double mean = sum[j] / double(n);
      const double x = std::max(hi[j] - mean, mean - lo[j]);
      box2 += x * x;
    }
    return 4. * box2 < room * room;
  }, nb::arg("positions").noconvert(), nb::arg("fractional").noconvert(), nb::arg("cell").noconvert(),
     nb::arg("inverse").noconvert(), nb::arg("old_cell").noconvert(), nb::arg("cutoff"), nb::arg("skin"),
     nb::arg("condition"), nb::arg("scale"), nb::arg("roundoff"));

  // A sufficient fixed-cell reuse test. Each component is below skin/4,
  // so twice the largest Euclidean displacement is below sqrt(3)*skin/2.
  // Keep the original norm test for all other cases, including NaNs.
  m.def("_skin_small_motion", [](SkinPositions pos, SkinPositions ref, double skin) {
    if (pos.shape(0) != ref.shape(0) || !(skin > 0.0 && skin < 1e150)) return false;
    const double limit = 0.25 * skin;
    const double *p = pos.data(), *q = ref.data();
    int ok = 1;
    if ((reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(q)) % alignof(double)) return false;
    const size_t count = 3 * pos.shape(0);
    for (size_t i = 0; i < count; ++i) ok &= std::abs(p[i] - q[i]) < limit;
    return ok != 0;
  }, nb::arg("positions").noconvert(), nb::arg("reference").noconvert(), nb::arg("skin"));
  // Test the actual Verlet bound for fixed cells before falling back to
  // SkinGraphBuilder.reusable. Leave near-boundary cases to that test.
  auto fixed_motion = [](const SkinPositions& pos, const SkinPositions& ref, double skin) {
    if (pos.shape(0) != ref.shape(0) || !(skin > 0.0 && skin < 1e150)) return false;
    const double *p = pos.data(), *q = ref.data();
    if ((reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(q)) % alignof(double)) return false;
    const double limit = (0.25 - 1e-12) * skin * skin;
    int ok = 1;
    for (size_t i = 0; i < 3 * pos.shape(0); i += 3) {
      const double x = p[i] - q[i], y = p[i + 1] - q[i + 1], z = p[i + 2] - q[i + 2];
      ok &= x * x + y * y + z * z < limit;
    }
    return ok != 0;
  };
  m.def("_skin_fixed_motion", fixed_motion, nb::arg("positions").noconvert(),
        nb::arg("reference").noconvert(), nb::arg("skin"));

  // Fixed cell only. Return 1 for reuse, -1 for expiry and 0 to defer.
  // Keep the uncentred check as either bound alone can suffice for reuse.
  m.def("_skin_centred", [](SkinPositions pos, SkinPositions ref, double skin, double limit, double roundoff) {
    const size_t n = pos.shape(0);
    const double *p = pos.data(), *q = ref.data();
    if (n != ref.shape(0) || n < 2 || n > 65536 || !(skin > 0. && skin < 1e150) ||
        (reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(q)) % alignof(double)) return 0;
    double x = 0., y = 0., z = 0., largest = 0.;
    for (size_t i = 0; i < 3 * n; i += 3) {
      const double u = p[i] - q[i], v = p[i + 1] - q[i + 1], w = p[i + 2] - q[i + 2];
      x += u;
      y += v;
      z += w;
      largest = std::max(largest, u * u + v * v + w * w);
    }
    if (!(largest > (.25 + 1e-9) * skin * skin && std::isfinite(largest) &&
          std::isfinite(x) && std::isfinite(y) && std::isfinite(z))) return 0;
    x /= n;
    y /= n;
    z /= n;
    double first = 0., second = 0.;
    for (size_t i = 0; i < 3 * n; i += 3) {
      const double u = (p[i] - q[i]) - x, v = (p[i + 1] - q[i + 1]) - y, w = (p[i + 2] - q[i + 2]) - z;
      const double r2 = u * u + v * v + w * w;
      second = std::max(second, std::min(first, r2));
      first = std::max(first, r2);
    }
    // The mean can accumulate O(n * eps * peak) error. Leave a margin
    // on both sides, including for a large common translation.
    const double peak = std::sqrt(largest), margin = 1e-9 * (skin + peak);
    const double relative = std::sqrt(first) + std::sqrt(second);
    if (relative > skin + margin) return -1;
    // limit already accounts for the cutoff, skin and reference scale.
    // Include the actual displacement in the full guard as reusable does.
    if (0. < limit && limit <= skin && roundoff > 0. &&
        relative + margin + 2. * roundoff * peak < limit) return 1;
    return 0;
  }, nb::arg("positions").noconvert(), nb::arg("reference").noconvert(), nb::arg("skin"),
        nb::arg("limit"), nb::arg("roundoff"));

  // A projected centre is a search hint only. The caller still applies
  // the complete displacement bound at the actual geometry.
  using SkinCentre = nb::ndarray<double, nb::shape<-1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  m.def("_skin_project", [](SkinPositions pos, SkinPositions prev, SkinPositions ref, double lead, SkinCentre out) {
    const size_t n = pos.shape(0);
    const double *p = pos.data(), *q = prev.data(), *r = ref.data();
    double* target = out.data();
    if (ref.shape(0) != n || prev.shape(0) != n || out.shape(0) != n ||
        (reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(r) |
         reinterpret_cast<uintptr_t>(target)) % alignof(double)) return -1.;
    double dot = 0., step2 = 0., drift2 = 0., scale = 0.;
    for (size_t i = 0; i < 3 * n; ++i) {
      const double step = p[i] - q[i], drift = p[i] - r[i];
      dot += step * drift;
      step2 += step * step;
      drift2 += drift * drift;
      // Match the separate NumPy multiply and add in the search hint.
      const volatile double offset = lead * step;
      target[i] = p[i] + offset;
      scale = std::max(scale, std::abs(target[i]));
    }
    return dot > 0. && std::isfinite(dot) && dot * dot >= .49 * step2 * drift2 ? scale : -1.;
  }, nb::arg("positions").noconvert(), nb::arg("previous").noconvert(), nb::arg("reference").noconvert(),
     nb::arg("lead"), nb::arg("centre").noconvert());
#ifdef TURBOMACE_CUDA
  // Capture the invariant arguments of a synchronous skin submission. Keep the
  // pinned views alive and take the current engine, positions and stream on each hit.
  using SkinBuffer = nb::ndarray<double, nb::shape<-1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  m.def("_bind_fixed_io", [fixed_motion](int64_t n, int64_t edges, int64_t systems, uintptr_t pos, uintptr_t species,
                             uintptr_t system, uintptr_t snd, uintptr_t rcv, uintptr_t shifts, int64_t version,
                             bool forces, bool stress, uintptr_t energy, uintptr_t force, uintptr_t virial,
                             uintptr_t in, uintptr_t dev, int64_t bytes, uintptr_t out, uintptr_t target,
                             int64_t size, uintptr_t cells, SkinBuffer xyz, SkinBuffer box,
                             SkinPositions reference, SkinPositions cell) {
    if (n < 1 || size_t(n) != xyz.shape(0) || size_t(n) != reference.shape(0) ||
        cell.shape(0) != 3 || box.shape(0) != 3)
      throw nb::value_error("invalid fixed submission shape");
    return nb::cpp_function([=](CudaEngineF32& engine, SkinPositions current, double skin,
                                uintptr_t stream, bool static_io) {
      if (!fixed_motion(current, reference, skin)) return false;
      std::memcpy(xyz.data(), current.data(), 3 * n * sizeof(double));
      std::memcpy(box.data(), cell.data(), 9 * sizeof(double));
      nb::gil_scoped_release release;
      engine.compute_io(n, edges, systems, pos, species, system, snd, rcv, shifts, version,
                        forces, stress, energy, force, virial, stream, in, dev, bytes, out,
                        target, size, static_io, cells, true);
      return true;
    });
  });
#endif
  // The automatic CUDA list is compacted once at a fixed-cell rebuild.
  // Take only writable, contiguous host copies of the integer edge rows.
  using SkinRadii = nb::ndarray<const double, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using SkinRows = nb::ndarray<int32_t, nb::ndim<1>, nb::numpy, nb::device::cpu, nb::c_contig>;
  using SkinImages = nb::ndarray<int32_t, nb::shape<-1, 3>, nb::numpy, nb::device::cpu, nb::c_contig>;
  // Retain the original list after widening if no omitted image has
  // entered the cutoff. The caller checks the wider skin on every hit.
  // Store both endpoints, even for an asymmetric input. If both move by
  // less than half the original skin, their pair needs no distance test.
  m.def("_skin_shell", [](SkinPositions ref, SkinPositions cell, double cutoff, double skin,
                          SkinRows snd, SkinRows rcv, SkinImages images) {
    const size_t n = ref.shape(0), count = snd.shape(0);
    if (cell.shape(0) != 3 || count != rcv.shape(0) || count != images.shape(0) ||
        !(skin > 4e-6 && skin <= 1 && cutoff > 0 && cutoff < 1e4) ||
        (reinterpret_cast<uintptr_t>(ref.data()) | reinterpret_cast<uintptr_t>(cell.data())) % alignof(double) ||
        (reinterpret_cast<uintptr_t>(snd.data()) | reinterpret_cast<uintptr_t>(rcv.data()) |
         reinterpret_cast<uintptr_t>(images.data())) % alignof(int32_t))
      throw nb::value_error("invalid skin shell arrays");
    // Index each shell entry at both endpoints. Even a single directed image
    // must be visited if either of its endpoints moves beyond its local bound.
    struct Row { size_t begin; double limit2; };
    struct Contact { int32_t i, j; uint32_t forward, reverse; };
    struct Edge { int32_t other; uint32_t shift; };
    struct Shift { double x, y, z; };
    std::vector<Row> rows(n + 1, {0, (cutoff + 1.) * (cutoff + 1.)});
    std::vector<Contact> shell;
    shell.reserve(count);
    const double start = cutoff + skin - 1e-6;
    const double lx = cell(0, 0), ly = cell(1, 1), lz = cell(2, 2);
    // Reuse the 27 adjacent cell shifts. One base-3 index addresses
    // each shift, and reversing all three signs changes id to 26 - id.
    std::vector<Shift> shifts;
    shifts.reserve(27);
    for (int x = -1; x <= 1; ++x)
      for (int y = -1; y <= 1; ++y)
        for (int z = -1; z <= 1; ++z) shifts.push_back({x * lx, y * ly, z * lz});
    // Copy the anchor, as a later mutation must not change the test.
    std::vector<double> anchor(3 * n);
    if (n) std::memcpy(anchor.data(), ref.data(), anchor.size() * sizeof(double));
    const double* q = anchor.data();
    const int32_t* image = images.data();
    for (size_t e = 0; e < count; ++e) {
      const int32_t i = snd.data()[e], j = rcv.data()[e];
      if (size_t(i) >= n || size_t(j) >= n) throw nb::value_error("invalid skin shell endpoint");
      const int32_t x = image[3 * e], y = image[3 * e + 1], z = image[3 * e + 2];
      const double* u = q + 3 * size_t(i);
      const double* v = q + 3 * size_t(j);
      const double sx = x * lx, sy = y * ly, sz = z * lz;
      const double a = v[0] - u[0] + sx, b = v[1] - u[1] + sy, c = v[2] - u[2] + sz;
      const double d2 = a * a + b * b + c * c;
      if (d2 < start * start) continue;
      if (!std::isfinite(d2)) throw nb::value_error("invalid skin shell distance");
      uint32_t f, rev;
      if (x >= -1 && x <= 1 && y >= -1 && y <= 1 && z >= -1 && z <= 1) {
        f = uint32_t(13 + 9 * x + 3 * y + z);
        rev = 26 - f;
      } else {
        // Multiple cell crossings and unwrapped coordinates. Avoid negating INT32_MIN.
        if (shifts.size() > std::numeric_limits<uint32_t>::max() - 1) throw std::bad_alloc();
        f = uint32_t(shifts.size());
        rev = f + 1;
        shifts.push_back({sx, sy, sz});
        shifts.push_back({-sx, -sy, -sz});
      }
      shell.push_back({i, j, f, rev});
      ++rows[i].begin;
      ++rows[j].begin;
      rows[i].limit2 = std::min(rows[i].limit2, d2);
      rows[j].limit2 = std::min(rows[j].limit2, d2);
    }
    // If neither endpoint triggers a check, the sum of their motions
    // is below this image's initial gap minus 3e-6. This leaves 2e-6
    // slack relative to the guarded radius. Cap the initial gap at 1 A.
    size_t offset = 0;
    for (auto& r : rows) {
      offset += r.begin;
      r.begin = offset;
      const double half = .5 * (std::sqrt(r.limit2) - cutoff - 3e-6);
      r.limit2 = half * half;
    }
    // Fill backwards from the cumulative row ends. The sentinel
    // row is untouched by the scatter and records the end of the last row.
    std::vector<Edge> edges(offset);
    for (const auto& e : shell) {
      edges[--rows[e.i].begin] = {e.j, e.forward};
      edges[--rows[e.j].begin] = {e.i, e.reverse};
    }
    const double radius = cutoff + 1e-6;
    return nb::cpp_function([rows = std::move(rows), edges = std::move(edges), shifts = std::move(shifts),
                             anchor = std::move(anchor), radius, n](SkinPositions pos) {
      if (pos.shape(0) != n || reinterpret_cast<uintptr_t>(pos.data()) % alignof(double)) return false;
      const double* p = pos.data();
      const double* q = anchor.data();
      for (size_t i = 0; i < n; ++i) {
        const double* u = p + 3 * i;
        const double* v0 = q + 3 * i;
        const double x = u[0] - v0[0], y = u[1] - v0[1], z = u[2] - v0[2];
        const double u2 = x * x + y * y + z * z;
        if (u2 < rows[i].limit2) continue;
        if (!std::isfinite(u2)) return false;
        for (size_t k = rows[i].begin; k < rows[i + 1].begin; ++k) {
          const auto& e = edges[k];
          const auto& s = shifts[e.shift];
          const double* v = p + 3 * size_t(e.other);
          const double a = v[0] - u[0] + s.x, b = v[1] - u[1] + s.y, c = v[2] - u[2] + s.z;
          if (!(a * a + b * b + c * c > radius * radius)) return false;
        }
      }
      return true;
    }, nb::arg("positions").noconvert());
  }, nb::arg("ref").noconvert(), nb::arg("cell").noconvert(), nb::arg("cutoff"), nb::arg("skin"),
     nb::arg("snd").noconvert(), nb::arg("rcv").noconvert(), nb::arg("images").noconvert());
  m.def("_skin_compact", [](SkinPositions pos, SkinPositions cell, SkinRadii radii, double cutoff,
                            SkinRows snd, SkinRows rcv, SkinImages images) {
    const size_t n = pos.shape(0), count = snd.shape(0);
    if (n != radii.shape(0) || cell.shape(0) != 3 || count != rcv.shape(0) || count != images.shape(0) ||
        (reinterpret_cast<uintptr_t>(pos.data()) | reinterpret_cast<uintptr_t>(cell.data()) |
         reinterpret_cast<uintptr_t>(radii.data())) % alignof(double) ||
        (reinterpret_cast<uintptr_t>(snd.data()) | reinterpret_cast<uintptr_t>(rcv.data()) |
         reinterpret_cast<uintptr_t>(images.data())) % alignof(int32_t))
      throw nb::value_error("invalid skin list arrays");
    size_t kept = 0;
    for (size_t e = 0; e < count; ++e) {
      const size_t s = snd(e), r = rcv(e);
      if (s >= n || r >= n) throw nb::value_error("invalid skin list endpoint");
      double d2 = 0;
      for (int j = 0; j < 3; ++j) {
        const double v = pos(r, j) - pos(s, j) + images(e, j) * cell(j, j);
        d2 += v * v;
      }
      // Bounded, orthorhombic cells only. Leave slack for fp64 rounding.
      const double limit = cutoff + radii(s) + radii(r) + 1e-6;
      if (d2 > limit * limit) continue;
      snd(kept) = int32_t(s);
      rcv(kept) = int32_t(r);
      for (int j = 0; j < 3; ++j) images(kept, j) = images(e, j);
      ++kept;
    }
    return kept;
  }, nb::arg("pos").noconvert(), nb::arg("cell").noconvert(), nb::arg("radii").noconvert(), nb::arg("cutoff"),
     nb::arg("snd").noconvert(), nb::arg("rcv").noconvert(), nb::arg("images").noconvert());
  m.def("_skin_radii_motion", [](SkinPositions pos, SkinPositions ref, SkinRadii limits) {
    if (pos.shape(0) != ref.shape(0) || pos.shape(0) != limits.shape(0) ||
        (reinterpret_cast<uintptr_t>(pos.data()) | reinterpret_cast<uintptr_t>(ref.data()) |
         reinterpret_cast<uintptr_t>(limits.data())) % alignof(double)) return false;
    for (size_t i = 0; i < pos.shape(0); ++i) {
      const double x = pos(i, 0) - ref(i, 0), y = pos(i, 1) - ref(i, 1), z = pos(i, 2) - ref(i, 2);
      if (!(x * x + y * y + z * z <= limits(i))) return false;
    }
    return true;
  }, nb::arg("positions").noconvert(), nb::arg("reference").noconvert(), nb::arg("limits").noconvert());
  m.def("neighbor_list", [](F64 pos, F64 cell, std::vector<bool> pbc, double cutoff) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
      throw nb::value_error("neighbour list: positions must have shape [N, 3]");
    if (cell.ndim() != 2 || cell.shape(0) != 3 || cell.shape(1) != 3)
      throw nb::value_error("neighbour list: cell must have shape [3, 3]");
    if (pbc.size() != 3)
      throw nb::value_error("neighbour list: pbc must contain exactly three flags");
    NlVec s, r, sh;
    bool p[3] = {pbc.at(0), pbc.at(1), pbc.at(2)};
    {
      nb::gil_scoped_release release;
      neighbor_list(int64_t(pos.shape(0)), pos.data(), cell.data(), p, cutoff, s, r, sh);
    }
    // NumPy arrays that own the vectors (no per-element Python objects: converting 100k+ ints to a
    // list and back cost more than the search itself)
    return std::make_tuple(own_array(std::move(s), {size_t(0)}), own_array(std::move(r), {size_t(0)}),
                           own_array(std::move(sh), {size_t(0), size_t(3)}));
  });
  // the native search's image-point admission limit (neighbors.hpp): images x atoms per system, the lower one
  // when thin (a periodic direction needs more than one image on each side)
  m.def("nl_point_limit", &nl_point_limit, nb::arg("thin") = false);
  // Neighbour lists of a batch of systems (see neighbor_list_batch); used by
  // turbomace.neighbors.batched_neighbor_list on the CPU. Returns sender, receiver (atom indices of `pos`),
  // shifts [E, 3] and the edge offsets [S + 1] of the systems.
  m.def("neighbor_list_batch", [](F64 pos, F64 cells, nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> pbc,
                                  double cutoff, nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu> atom_off) {
    if (pos.ndim() != 2 || pos.shape(1) != 3)
      throw nb::value_error("neighbour list: positions must have shape [N, 3]");
    if (cells.ndim() != 3 || cells.shape(1) != 3 || cells.shape(2) != 3)
      throw nb::value_error("neighbour list: cells must have shape [S, 3, 3]");
    const int64_t nsys = int64_t(cells.shape(0));
    if (pbc.ndim() != 2 || int64_t(pbc.shape(0)) != nsys || pbc.shape(1) != 3)
      throw nb::value_error("neighbour list: pbc must have shape [S, 3]");
    if (atom_off.ndim() != 1 || int64_t(atom_off.shape(0)) != nsys + 1)
      throw nb::value_error("neighbour list: atom offsets must have shape [S + 1]");
    const int64_t* off = atom_off.data();
    for (int64_t k = 0; k < nsys; ++k)
      if (off[k] < 0 || off[k + 1] < off[k])
        throw nb::value_error("neighbour list: atom offsets must be nondecreasing and nonnegative");
    if (off[nsys] > int64_t(pos.shape(0)) || off[nsys] > std::numeric_limits<int32_t>::max() || off[0] < 0)
      throw nb::value_error("neighbour list: atom offsets exceed the positions or the int32 index range");
    NlVec s, r, sh;
    std::vector<int64_t> eoff;
    {
      nb::gil_scoped_release release;
      neighbor_list_batch(nsys, off, pos.data(), cells.data(), pbc.data(), cutoff, s, r, sh, eoff);
    }
    return std::make_tuple(own_array(std::move(s), {size_t(0)}), own_array(std::move(r), {size_t(0)}),
                           own_array(std::move(sh), {size_t(0), size_t(3)}), own_array(std::move(eoff), {size_t(0)}));
  });

  nb::class_<KeptList>(m, "_KeptList");  // Engine.keep_list
  bind_engine(m, "Engine");
  bind_engine_f32(m);
  bind_bricks(m);
#ifdef TURBOMACE_METAL
  bind_metal_engine(m);
#endif

#ifdef TURBOMACE_CUDA
  m.def("_repeated_lattice", &cuda_repeated_lattice, nb::call_guard<nb::gil_scoped_release>());
  m.def("_repeated_changed", &cuda_repeated_changed, nb::call_guard<nb::gil_scoped_release>());
  m.def("_repeated_lift", &cuda_repeated_lift, nb::call_guard<nb::gil_scoped_release>());
  m.def("_repeated_axis_compact", &cuda_repeated_compact, nb::call_guard<nb::gil_scoped_release>());
  m.def("_repeated_axis_classes", &cuda_repeated_classes, nb::call_guard<nb::gil_scoped_release>());
  // batched CUDA cell list; driven by turbomace.neighbors.cuda_neighbor_list (device pointers)
  m.def("nl_assign",
        [](int64_t n, uintptr_t pos, uintptr_t system, uintptr_t tab, uintptr_t bin_id, uintptr_t wrap,
           uintptr_t xw, uintptr_t err, uintptr_t stream) {
          nb::gil_scoped_release release;
          cuda_nl_assign(n, pos, system, tab, bin_id, wrap, xw, err, stream);
        });
  m.def("nl_pairs",
        [](bool fill, int64_t n, uintptr_t pos, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
           uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start, double cutoff,
           bool self_interaction, uintptr_t counts_or_offsets, uintptr_t snd, uintptr_t rcv,
           uintptr_t shift, uintptr_t err, uintptr_t bad_pair, uintptr_t stream, int64_t receiver_limit) {
          nb::gil_scoped_release release;
          cuda_nl_pairs(fill, n, pos, system, tab, bin_id, wrap, xw, order, bin_start, cutoff,
                        self_interaction, counts_or_offsets, snd, rcv, shift, err, bad_pair, stream,
                        receiver_limit);
        }, nb::arg("fill"), nb::arg("n"), nb::arg("pos"), nb::arg("system"), nb::arg("tab"), nb::arg("bin_id"),
        nb::arg("wrap"), nb::arg("xw"), nb::arg("order"), nb::arg("bin_start"), nb::arg("cutoff"),
        nb::arg("self_interaction"), nb::arg("counts_or_offsets"), nb::arg("snd"), nb::arg("rcv"), nb::arg("shift"),
        nb::arg("err"), nb::arg("bad_pair"), nb::arg("stream"), nb::arg("receiver_limit") = -1);

  m.def("nl_prep_small",
        [](int64_t n, uintptr_t pos, uintptr_t system, uintptr_t tab, int64_t total_bins, uintptr_t bin_id,
           uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start, uintptr_t status, uintptr_t stream) {
          nb::gil_scoped_release release;
          cuda_nl_prep_small(n, pos, system, tab, total_bins, bin_id, wrap, xw, order, bin_start, status, stream);
        });
  m.def("_nl_radix", &cuda_nl_radix, nb::call_guard<nb::gil_scoped_release>());
  m.def("nl_scan", [](int64_t n, uintptr_t counts, uintptr_t starts, uintptr_t status, uintptr_t stream) {
    nb::gil_scoped_release release;
    cuda_nl_scan(n, counts, starts, status, stream);
  });
  m.def("nl_extent", [](int64_t n, uintptr_t pos, uintptr_t system, uintptr_t cinv, int64_t n_systems, uintptr_t out,
                        uintptr_t stream) {
    nb::gil_scoped_release release;
    cuda_nl_extent(n, pos, system, cinv, n_systems, out, stream);
  });
  // The search's per-system bin table in one host call instead of ~40 small numpy operations (0.15-0.25 ms
  // per relaxation rebuild), written into the caller's zeroed NlSys rows. Returns (code, total_bins): code 1 = no
  // finite search box, 2 = periodic image count beyond 2^20 along a direction or more than 2^31 - 1 bin offsets per
  // atom, 3 = call again with ``shrink`` = np.cbrt(max_bins /
  // total_bins). TM_NL_TABLE=0 keeps the numpy code (A/B).
  m.def("nl_table", [](F64 frame, F64 cinv, nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> pbc, F64 fmin,
                       F64 fmax, nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> used, double cutoff,
                       int64_t n_atoms, double shrink, nb::ndarray<uint8_t, nb::c_contig, nb::device::cpu> tab) {
    const int64_t S = int64_t(used.size());
    auto rows3 = [&](size_t n) { return n == size_t(3 * S); };
    if (frame.size() != size_t(9 * S) || cinv.size() != size_t(9 * S) || !rows3(pbc.size()) || !rows3(fmin.size()) ||
        !rows3(fmax.size()) || tab.size() != size_t(S) * sizeof(NlSys))
      throw nb::value_error("nl_table: frame/cinv (S, 3, 3), pbc/fmin/fmax (S, 3), used (S,), tab of S rows");
    int64_t total = 0;
    const int code = nl_table_host(S, n_atoms, frame.data(), cinv.data(), pbc.data(), fmin.data(), fmax.data(),
                                   used.data(), cutoff, shrink, reinterpret_cast<NlSys*>(tab.data()), &total);
    return std::make_tuple(code, total);
  });

  // fused integrator halves of the MD step graphs (turbomace.md._stepgraph, TM_MD_FUSED)
  bind_md_pre_args<MdPreArgs>(m);
  m.def("md_pre_split", &cuda_md_pre_split);
  m.def("_cuda_cv_rotation", &cuda_cv_rotation);
  m.def("_cuda_cv_images", &cuda_cv_images);
  m.def("md_flags", &cuda_md_flags);
  m.def("md_status", &cuda_md_status);
  m.def("md_twice_ke", &cuda_md_twice_ke);
  m.def("md_log", &cuda_md_log);
  m.def("md_sum", &cuda_md_sum);
  m.def("_md_stretch", &cuda_md_stretch);
  m.def("_cuda_hash_normals", &cuda_hash_normals);
  m.def("md_begin", &cuda_md_begin);
  m.def("_cuda_md_cell", &cuda_md_cell);
  m.def("_cuda_md_couple", &md_couple::cuda_apply);
  m.def("_cuda_md_reference", &md_couple::cuda_reference);
  m.def("_cuda_md_chain", [](int64_t n_systems, int length, uintptr_t xi, uintptr_t p, uintptr_t q, uintptr_t ke2,
                             uintptr_t ndof, uintptr_t kt, int steps, const std::vector<double>& d, uintptr_t scale,
                             uintptr_t stream) {
    cuda_md_chain(n_systems, length, xi, p, q, ke2, ndof, kt, steps, int(d.size()), d.data(), scale, stream);
  });
  m.def("md_com", &cuda_md_com);
  m.def("md_com_split", &cuda_md_com_split);
  m.def("md_pre", [](const MdPreArgs& a, uintptr_t stream) { cuda_md_pre(a, stream); });
  m.def("md_post", [](int64_t n, double half, uintptr_t vel, uintptr_t forces, uintptr_t inv_mass, uintptr_t nstep,
                      uintptr_t stream) { cuda_md_post(n, half, vel, forces, inv_mass, nstep, stream); });

  // the fused optimiser step of relaxations (turbomace.relax._fused, TM_RELAX_FUSED)
  nb::class_<RelaxCellArgs>(m, "RelaxCellArgs")
      .def_rw("on", &RelaxCellArgs::on)
      .def_rw("hydrostatic", &RelaxCellArgs::hydrostatic)
      .def_rw("constant_volume", &RelaxCellArgs::constant_volume)
      .def_rw("pressure", &RelaxCellArgs::pressure)
      .def_rw("max_log_strain", &RelaxCellArgs::max_log_strain)
      .def_rw("volume_low", &RelaxCellArgs::volume_low)
      .def_rw("volume_high", &RelaxCellArgs::volume_high)
      .def_rw("list_cutoff", &RelaxCellArgs::list_cutoff)
      .def_rw("virial", &RelaxCellArgs::virial)
      .def_rw("stress_virial", &RelaxCellArgs::stress_virial)
      .def_rw("ref_cell", &RelaxCellArgs::ref_cell)
      .def_rw("mask", &RelaxCellArgs::mask)
      .def_rw("scale", &RelaxCellArgs::scale)
      .def_rw("conv_scale", &RelaxCellArgs::conv_scale)
      .def_rw("step_scale", &RelaxCellArgs::step_scale)
      .def_rw("x_cell", &RelaxCellArgs::x_cell)
      .def_rw("stress", &RelaxCellArgs::stress)
      .def_rw("f_def", &RelaxCellArgs::f_def)
      .def_rw("cell", &RelaxCellArgs::cell)
      .def_rw("pos", &RelaxCellArgs::pos)
      .def_rw("rows", &RelaxCellArgs::rows)
      .def_rw("frac", &RelaxCellArgs::frac)
      .def_rw("list_cinv", &RelaxCellArgs::list_cinv)
      .def_rw("list_cell", &RelaxCellArgs::list_cell);
  nb::class_<RelaxFireArgs>(m, "RelaxFireArgs")
      .def_rw("kind", &RelaxFireArgs::kind)
      .def_rw("n_min", &RelaxFireArgs::n_min)
      .def_rw("initial_delay", &RelaxFireArgs::initial_delay)
      .def_rw("reevaluate", &RelaxFireArgs::reevaluate)
      .def_rw("dtmax", &RelaxFireArgs::dtmax)
      .def_rw("dtmin", &RelaxFireArgs::dtmin)
      .def_rw("finc", &RelaxFireArgs::finc)
      .def_rw("fdec", &RelaxFireArgs::fdec)
      .def_rw("astart", &RelaxFireArgs::astart)
      .def_rw("fa", &RelaxFireArgs::fa)
      .def_rw("v", &RelaxFireArgs::v)
      .def_rw("last", &RelaxFireArgs::last)
      .def_rw("dt", &RelaxFireArgs::dt)
      .def_rw("a", &RelaxFireArgs::a)
      .def_rw("n", &RelaxFireArgs::n)
      .def_rw("i", &RelaxFireArgs::i)
      .def_rw("fresh", &RelaxFireArgs::fresh)
      .def_rw("pend", &RelaxFireArgs::pend);
  nb::class_<RelaxStepArgs>(m, "RelaxStepArgs")
      .def("__init__", [](RelaxStepArgs* p) { new (p) RelaxStepArgs{}; })
      .def_rw("n_atoms", &RelaxStepArgs::n_atoms)
      .def_rw("n_systems", &RelaxStepArgs::n_systems)
      .def_rw("n_rows", &RelaxStepArgs::n_rows)
      .def_rw("pairs", &RelaxStepArgs::pairs)
      .def_rw("max_steps", &RelaxStepArgs::max_steps)
      .def_rw("fmax", &RelaxStepArgs::fmax)
      .def_rw("h0", &RelaxStepArgs::h0)
      .def_rw("maxstep", &RelaxStepArgs::maxstep)
      .def_rw("curvature_eps", &RelaxStepArgs::curvature_eps)
      .def_rw("offsets", &RelaxStepArgs::offsets)
      .def_rw("energy", &RelaxStepArgs::energy)
      .def_rw("forces", &RelaxStepArgs::forces)
      .def_rw("x", &RelaxStepArgs::x)
      .def_rw("last_energy", &RelaxStepArgs::last_energy)
      .def_rw("last_forces", &RelaxStepArgs::last_forces)
      .def_rw("steps", &RelaxStepArgs::steps)
      .def_rw("done", &RelaxStepArgs::done)
      .def_rw("converged", &RelaxStepArgs::converged)
      .def_rw("failed", &RelaxStepArgs::failed)
      .def_rw("s", &RelaxStepArgs::s)
      .def_rw("y", &RelaxStepArgs::y)
      .def_rw("sy", &RelaxStepArgs::sy)
      .def_rw("gamma", &RelaxStepArgs::gamma)
      .def_rw("valid", &RelaxStepArgs::valid)
      .def_rw("rinv", &RelaxStepArgs::rinv)
      .def_rw("yy", &RelaxStepArgs::yy)
      .def_rw("head", &RelaxStepArgs::head)
      .def_rw("prev_x", &RelaxStepArgs::prev_x)
      .def_rw("prev_g", &RelaxStepArgs::prev_g)
      .def_rw("has_prev", &RelaxStepArgs::has_prev)
      .def_rw("anchor", &RelaxStepArgs::anchor)
      .def_rw("work", &RelaxStepArgs::work)
      .def_rw("status", &RelaxStepArgs::status)
      .def_rw("scratch", &RelaxStepArgs::scratch)
      .def_rw("ticket", &RelaxStepArgs::ticket)
      .def_rw("cell", &RelaxStepArgs::cell)
      .def_rw("fire", &RelaxStepArgs::fire);
  m.def("relax_step", [](const RelaxStepArgs& a, uintptr_t stream) { cuda_relax_step(a, stream); });
  m.def("_band_step_cuda", [](const BandStepArgs& a, uintptr_t stream) { band_step_cuda(a, stream); });
  m.def("_bonds_cuda", [](const BondArgs& a, int field, uintptr_t x, uintptr_t u, double h, uintptr_t stream) {
    bonds_cuda(a, BondField(field), x, u, h, stream);
  });
  m.def("_internals_cuda", [](const InternalArgs& a, int field, uintptr_t x, uintptr_t u, double h, uintptr_t stream) {
    internals_cuda(a, BondField(field), x, u, h, stream);
  });
  m.def("_symmetry_mean_cuda", [](const SymmetryArgs& a, int field, uintptr_t x, uintptr_t u, uintptr_t mean,
                                  uintptr_t stream) {
    symmetry_mean_cuda(a, SymmetryField(field), x, u, mean, stream);
  });
  m.def("_symmetry_cells_cuda", &symmetry_cells_cuda);

  m.def("cuda_pimd_ring", &pimd_ring::cuda_step);
  m.def("cuda_pimd_ring_com", &pimd_ring::cuda_com);

  m.def("_cuda_preload", [](int device, bool single) {
    if (single) f32::preload_modules(device);
    else d64::preload_modules(device);
  }, nb::call_guard<nb::gil_scoped_release>());
  bind_cuda_engine<CudaEngine>(m, "CudaEngine");
  bind_cuda_engine<CudaEngineF32>(m, "CudaEngineF32");
  // NVRTC cubin cache (TM_KERNEL_CACHE), for tests
  m.def("_kernel_cache_dir", &cuda_kernel_cache_dir);
  m.def("_kernel_cache_key", &cuda_kernel_cache_key, nb::arg("source"), nb::arg("name"), nb::arg("architecture"),
        nb::arg("header_name"), nb::arg("header_source"), nb::arg("extra_options") = std::vector<std::string>());
  m.def("_kernel_cache_stats", &cuda_kernel_cache_stats);
  m.def("_nvrtc_drain", &cuda_nvrtc_drain, nb::call_guard<nb::gil_scoped_release>());
  m.def("_nvrtc_library", &cuda_nvrtc_library);
  // The engines' device allocator: alloc(nbytes) -> int pointer (0 or an exception: out of memory) and
  // free(pointer), e.g. PyTorch's caching allocator (turbomace.set_cuda_allocator); None, None: cudaMalloc/cudaFree.
  m.def("_set_device_allocator", [](nb::object alloc, nb::object free) {
    if (alloc.is_none() || free.is_none()) {
      cuda_set_device_allocator(nullptr, nullptr);
      return;
    }
    // held for the process lifetime (a block may be freed after the module's objects are gone; see py_free)
    static nb::object* fa = new nb::object();
    static nb::object* ff = new nb::object();
    *fa = alloc;
    *ff = free;
    struct T {
      static void* py_alloc(size_t bytes) {
        nb::gil_scoped_acquire gil;
        try {
          return reinterpret_cast<void*>(nb::cast<uintptr_t>((*fa)(bytes)));
        } catch (...) {
          return nullptr;  // (PyTorch's OutOfMemoryError, or anything else: reported as out of memory)
        }
      }
      static void py_free(void* p) {
        if (!Py_IsInitialized() || tm_py_finalizing()) return;  // (at exit the CUDA context goes with the process)
        nb::gil_scoped_acquire gil;
        try {
          (*ff)(reinterpret_cast<uintptr_t>(p));
        } catch (...) {
        }
      }
      static bool tm_py_finalizing() {
#if PY_VERSION_HEX >= 0x030D0000
        return Py_IsFinalizing();
#else
        return _Py_IsFinalizing();
#endif
      }
    };
    cuda_set_device_allocator(&T::py_alloc, &T::py_free);
  }, nb::arg("alloc").none(), nb::arg("free").none());
#endif
}
