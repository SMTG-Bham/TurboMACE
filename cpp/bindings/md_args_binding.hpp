#pragma once

#include <nanobind/nanobind.h>
#include <new>

namespace turbomace {

// Keep the Python field names identical for each backend's native argument type.
template <typename Args>
void bind_md_pre_args(nanobind::module_& m) {
  namespace nb = nanobind;
  nb::class_<Args>(m, "MdPreArgs")
      .def("__init__", [](Args* p) { new (p) Args{}; })
      .def_rw("n_atoms", &Args::n_atoms)
      .def_rw("n_systems", &Args::n_systems)
      .def_rw("blob_numel", &Args::blob_numel)
      .def_rw("has_w", &Args::has_w)
      .def_rw("langevin", &Args::langevin)
      .def_rw("fix_com", &Args::fix_com)
      .def_rw("half", &Args::half)
      .def_rw("dt", &Args::dt)
      .def_rw("c1", &Args::c1)
      .def_rw("offsets", &Args::offsets)
      .def_rw("pos", &Args::pos)
      .def_rw("vel", &Args::vel)
      .def_rw("forces", &Args::forces)
      .def_rw("energy", &Args::energy)
      .def_rw("virial", &Args::virial)
      .def_rw("ring", &Args::ring)
      .def_rw("slot", &Args::slot)
      .def_rw("inv_mass", &Args::inv_mass)
      .def_rw("mass", &Args::mass)
      .def_rw("total_mass", &Args::total_mass)
      .def_rw("sigma", &Args::sigma)
      .def_rw("noise", &Args::noise)
      .def_rw("anchor", &Args::anchor)
      .def_rw("extra", &Args::extra)
      .def_rw("chk", &Args::chk)
      .def_rw("scratch", &Args::scratch)
      .def_rw("ticket", &Args::ticket);
}

}  // namespace turbomace
