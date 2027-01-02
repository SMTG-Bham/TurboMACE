#pragma once
#include "engine_binding.hpp"
#include "turbomace/dispersion.hpp"
#include "turbomace/dispersion_host.hpp"

using DispersionF64 = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using DispersionI32 = nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>;
using DispersionBools = nb::ndarray<const bool, nb::c_contig, nb::device::cpu>;

void bind_dispersion(nb::module_& m);       // CUDA contexts (TURBOMACE_DISPERSION)
void bind_host_dispersion(nb::module_& m);  // host contexts (TURBOMACE_HOST_DISPERSION)

template <class Engine>
void bind_dispersion_compute(nb::class_<Engine>& cls) {
  // Like compute_ptr, this is a trusted raw-buffer interface. The caller must
  // supply contexts on the engine's device whose index maps partition system
  // exactly. _DispersionState constructs and caches that partition for Python.
  cls.def(
    "compute_dispersion_ptr",
    [](Engine& e, int64_t N, int64_t E, int64_t S, uintptr_t pos, uintptr_t species,
       uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
       int64_t version, bool need_forces, bool need_virial, uintptr_t energy,
       uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t stream,
       const std::vector<turbomace::DispersionContext*>& contexts,
       DispersionF64 cells, DispersionBools pbc) {
      if (S < 0 || static_cast<int64_t>(contexts.size()) != S)
        throw nb::value_error("one dispersion context is required per system");
      turbomace::require_shape(cells, {size_t(S), 3, 3}, "cells", "[S, 3, 3]");
      turbomace::require_shape(pbc, {size_t(S), 3}, "pbc", "[S, 3]");
      int64_t atoms = 0;
      for (auto* ctx : contexts) {
        if (!ctx) throw nb::value_error("null dispersion context");
        atoms += ctx->size();
        if (ctx->max_index() >= N) throw nb::value_error("dispersion index is outside positions");
      }
      if (atoms != N) throw nb::value_error("dispersion contexts must cover every atom");
      nb::gil_scoped_release release;
      // The evaluations begin before the engine's, and run beside it.
      for (int64_t s = 0; s < S; ++s) contexts[s]->prepare_ptr(pos, cells.data() + 9 * s, pbc.data() + 3 * s, stream);
      e.compute(N, E, S, pos, species, system, sender, receiver, shifts, version, need_forces,
                need_virial, energy, forces, virial, node_energy, stream);
      for (int64_t s = 0; s < S; ++s) {
        contexts[s]->compute_ptr(
            pos, cells.data() + 9 * s, pbc.data() + 3 * s,
            energy + sizeof(double) * s, need_forces ? forces : 0,
            need_virial ? virial + sizeof(double) * 9 * s : 0,
            node_energy, 0, stream, true, true, true);
      }
      for (auto* ctx : contexts) ctx->check();
    });
}
