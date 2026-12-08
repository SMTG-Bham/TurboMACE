// Metal backend: the resident-MPS-tensor path (compute_device: float32 geometry, spline location, energies,
// forces and virial as GPU kernels from kernels.hpp::kDevice) and its device graph (see metal_engine_impl.h).

#include "graph_kernels.hpp"
#include "metal_engine_impl.h"

namespace turbomace {

namespace metal_impl {

// shader library, permutations, per-system lists and float32 edge buffers of the device kernels
void ensure_device_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S) {
  MGraph& g = E.g;
  E.dvec.ensure(size_t(3 * Ne));
  E.dunit.ensure(size_t(3 * Ne));
  E.dgvec.ensure(size_t(3 * Ne));
  if (!E.dlib) {
      std::ostringstream src;
      src << metal_src::kDevice << metal_src::kGraphGeom;
      std::string t = src.str();
      const std::string head = "typedef float fp;\n";  // the spherical harmonics go after the typedef
      t.insert(t.find(head) + head.size(), metal_src::kSph);
      E.dlib = E.compile(t, "device geometry");
    }
    if (!g.dev_ready) {  // permutations and per-system lists for the device kernels
      const Graph& hg = E.hg;
      g.node_perm32.upload(E.node_perm);
      if (!g.host_edges) {  // a GPU-built graph (metal_graph.mm): its edge lists are built there too
        sys_edge_lists_device(E);
        g.dev_ready = true;
        return;
      }
      g.edge_perm32.upload(E.edge_perm);
      std::vector<int32_t> snp(size_t(S + 1), 0), sep(size_t(S + 1), 0), sn_list(static_cast<size_t>(N)), se_list(static_cast<size_t>(Ne));
      for (int64_t j = 0; j < N; ++j) snp[size_t(hg.system[size_t(j)]) + 1]++;
      for (int64_t e = 0; e < Ne; ++e) sep[size_t(hg.system[size_t(hg.receiver[size_t(e)])]) + 1]++;
      for (int64_t k = 0; k < S; ++k) {
        snp[size_t(k) + 1] += snp[size_t(k)];
        sep[size_t(k) + 1] += sep[size_t(k)];
      }
      std::vector<int32_t> cn(snp.begin(), snp.end() - 1), ce(sep.begin(), sep.end() - 1);
      for (int64_t j = 0; j < N; ++j) sn_list[size_t(cn[size_t(hg.system[size_t(j)])]++)] = int32_t(j);
      for (int64_t e = 0; e < Ne; ++e) se_list[size_t(ce[size_t(hg.system[size_t(hg.receiver[size_t(e)])])]++)] = int32_t(e);
      g.sys_node_ptr.upload(snp);
      g.sys_edge_ptr.upload(sep);
      g.sys_nodes.upload(sn_list);
      g.sys_edges.upload(se_list);
      g.dev_ready = true;
    }
}

}  // namespace metal_impl

void MetalEngine::compute_device(int64_t N, int64_t Ne, int64_t S, MetalBufferRef positions, MetalBufferRef species,
                                 MetalBufferRef system, MetalBufferRef sender, MetalBufferRef receiver,
                                 MetalBufferRef shifts, int64_t nl_version, bool need_forces, bool need_virial,
                                 MetalBufferRef energy, MetalBufferRef forces, MetalBufferRef virial,
                                 MetalBufferRef node_energy) {
  auto& E = *impl;
  MGraph& g = E.g;
  if (E.halo.on) fail("compute_device does not run with a halo (set_halo): use compute");
  @autoreleasepool {
    static const bool prof = env_flag("TM_PROFILE");
    auto buf = [&](MetalBufferRef r, const char* what, size_t bytes, bool required) -> id<MTLBuffer> {
      if (!r.handle) {
        if (required) fail(std::string(what) + ": missing buffer");
        return nil;
      }
      id<MTLBuffer> b = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(r.handle);
      if ([b device] != E.dev) fail(std::string(what) + " lives on a different Metal device than the engine");
      if (r.offset + bytes > [b length]) fail(std::string(what) + ": buffer is smaller than the array");
      return b;
    };
    auto sl = [](id<MTLBuffer> b, MetalBufferRef r) { return Slice{b, r.offset}; };
    auto hostp = [](id<MTLBuffer> b, MetalBufferRef r) -> const char* {
      return b ? static_cast<const char*>([b contents]) + r.offset : nullptr;  // nil: an empty edge list
    };
    if (N > INT32_MAX || Ne > INT32_MAX) fail("graph exceeds the int32 index range");
    // no edge arrays: the engine-owned graph of this version (prepare_graph*, metal_graph.mm)
    const bool owned = !sender.handle && !receiver.handle && !shifts.handle && Ne > 0;
    id<MTLBuffer> bpos = buf(positions, "positions", size_t(N) * 12, true);
    id<MTLBuffer> bsp = buf(species, "species", size_t(N) * 4, true);
    id<MTLBuffer> bsy = buf(system, "system", size_t(N) * 4, true);
    id<MTLBuffer> bsn = buf(sender, "sender", size_t(Ne) * 4, Ne > 0 && !owned);
    id<MTLBuffer> brc = buf(receiver, "receiver", size_t(Ne) * 4, Ne > 0 && !owned);
    id<MTLBuffer> bsh = buf(shifts, "shifts", size_t(Ne) * 12, Ne > 0 && !owned);
    id<MTLBuffer> ben = buf(energy, "energy", size_t(S) * 4, true);
    id<MTLBuffer> bfo = need_forces ? buf(forces, "forces", size_t(N) * 12, true) : nil;
    id<MTLBuffer> bvi = need_virial ? buf(virial, "virial", size_t(S) * 36, true) : nil;
    id<MTLBuffer> bne = buf(node_energy, "node_energy", size_t(N) * 4, false);
    id<MTLBuffer> bav = buf(E.atom_vir_dev, "per-atom virial", size_t(N) * 36, false);
    if (bav && !(need_forces || need_virial)) bav = nil;  // written by calls with forces or the virial only

    if (E.polar || E.sh_yzx) {
      if (bav && polar_long_range(E))
        fail("per-atom virials are not available for polar models: the long-range strain terms belong to no atom");  // polar models: float64 host geometry, forces and virial (metal_polar.mm)
      const float* fp = reinterpret_cast<const float*>(hostp(bpos, positions));
      const float* fs = reinterpret_cast<const float*>(hostp(bsh, shifts));
      std::vector<double> pos(fp, fp + 3 * N), sh(fs ? fs : fp, fs ? fs + 3 * Ne : fp), en(static_cast<size_t>(S)),
          fo(need_forces ? size_t(3 * N) : 0), vi(need_virial ? size_t(9 * S) : 0), ne(bne ? size_t(N) : 0),
          av(bav ? size_t(9 * N) : 0);
      // per-atom virials of a model whose host ops read no positions (MACEField, #641): the host compute() forms
      // them in float64 (set_atom_virial_output), here into av for the device buffer
      struct AtomVir {
        double*& slot;
        double* kept;
        AtomVir(double*& s, double* v) : slot(s), kept(s) { if (v) slot = v; }
        ~AtomVir() { slot = kept; }
      } atom_vir(E.atom_vir, bav ? av.data() : nullptr);
      compute(N, Ne, S, pos.data(), reinterpret_cast<const int32_t*>(hostp(bsp, species)),
              reinterpret_cast<const int32_t*>(hostp(bsy, system)), reinterpret_cast<const int32_t*>(hostp(bsn, sender)),
              reinterpret_cast<const int32_t*>(hostp(brc, receiver)), owned ? nullptr : sh.data(), nl_version,
              need_forces, need_virial,
              en.data(), need_forces ? fo.data() : nullptr, need_virial ? vi.data() : nullptr,
              bne ? ne.data() : nullptr);
      auto put = [&](id<MTLBuffer> b, MetalBufferRef r, const std::vector<double>& v) {
        if (!b) return;
        float* d = reinterpret_cast<float*>(static_cast<char*>([b contents]) + r.offset);
        for (size_t i = 0; i < v.size(); ++i) d[i] = float(v[i]);
      };
      put(ben, energy, en);
      put(bfo, forces, fo);
      put(bvi, virial, vi);
      put(bne, node_energy, ne);
      put(bav, E.atom_vir_dev, av);
      return;
    }

    static const bool timing = env_flag("TM_TIMING");
    const auto t_host0 = std::chrono::steady_clock::now();
    stage_graph(E, N, Ne, S, reinterpret_cast<const int32_t*>(hostp(bsp, species)),
                reinterpret_cast<const int32_t*>(hostp(bsy, system)),
                reinterpret_cast<const int32_t*>(hostp(bsn, sender)),
                reinterpret_cast<const int32_t*>(hostp(brc, receiver)), nl_version, owned);
    // explicit edges: validated on the host; an owned graph's geometry is checked on the GPU (k_geom_img) and an
    // invalid edge or atom raises the host validation's message after the call (check_owned_geometry)
    if (!owned)
      validate_geometry(E, N, Ne, reinterpret_cast<const float*>(hostp(bpos, positions)),
                        reinterpret_cast<const float*>(hostp(bsh, shifts)), true);
    ensure_device_graph(E, N, Ne, S);
    const int nY = int(E.values[0].cols);
    const int L_ = E.sh_lmax;
    const MBuf<float>& Yv = E.values[0].data;
    const MBuf<float>& rv = E.values[1].data;
    if (owned) {
      E.geo_bad.ensure(2);
      E.geo_bad.p()[0] = E.geo_bad.p()[1] = INT32_MAX;
      // beyond every cutoff of the model: an invalid edge gets no weight while the call completes
      const float r_safe = float(4.0 * E.r_max + 16.0);
      E.run_1d(E.pso("k_geom_pos", E.dlib), N, L(N), sl(bpos, positions), E.geo_bad);
      E.run_1d(E.pso("k_geom_img", E.dlib), Ne, L(Ne), I(L_), I(nY), sl(bpos, positions), E.cells32, g.node_perm32,
               g.node_sys, g.sender, g.receiver, g.img, E.dvec, E.dunit, rv, Yv, E.geo_bad, F(r_safe));
    } else {
      E.run_1d(E.pso("k_geom", E.dlib), Ne, L(Ne), I(L_), I(nY), sl(bpos, positions), sl(bsh, shifts), g.node_perm32,
               g.edge_perm32, g.sender, g.receiver, E.dvec, E.dunit, rv, Yv);
    }
    const double host_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host0).count();
    for (auto& op : E.ops)
      if (auto* r = dynamic_cast<MRadialOp*>(op.get()); r && !r->R.exact) {
        MRadial& R = r->R;
        R.loc_idx.ensure(size_t(Ne));
        R.loc_t.ensure(size_t(Ne));
        R.loc_ih.ensure(size_t(Ne));
        E.run_1d(E.pso("k_locate", E.dlib), Ne, L(Ne), R.sploc, R.pair_table, g.sender, g.receiver, g.species, rv,
                 R.loc_idx, R.loc_t, R.loc_ih, R.pseg);
      }

    std::vector<std::pair<std::string, double>> times;
    const bool want_grad = encode_network(E, N, Ne, need_forces || need_virial, prof, times);
    const MBuf<float>& node_e = E.values[size_t(E.E_id)].data;
    E.run_groups(E.pso("k_sys_energy", E.dlib), S, 256, 0, g.sys_node_ptr, g.sys_nodes, node_e,
                 sl(ben, energy), g.species, E.energy_offset_hi, E.energy_offset_lo);
    if (bne) E.run_1d(E.pso("k_node_scatter", E.dlib), N, L(N), g.node_perm32, node_e,
                      sl(bne, node_energy), g.species, E.energy_offset_hi, E.energy_offset_lo);
    if (want_grad) {
      const MBuf<float>& gY = E.values[0].grad;
      const MBuf<float>& gr = E.values[1].grad;
      E.run_1d(E.pso("k_dvec", E.dlib), Ne, L(Ne), I(L_), I(nY), E.dunit, rv, gY, gr, E.dgvec);
      if (need_forces)
        E.run_1d(E.pso("k_forces", E.dlib), N, L(N), g.row_ptr, g.send_ptr, g.send_edges, g.node_perm32, E.dgvec,
                 sl(bfo, forces));
      if (need_virial)
        E.run_groups(E.pso("k_sys_virial", E.dlib), S, 256, 0, g.sys_edge_ptr, g.sys_edges, E.dvec, E.dgvec,
                     sl(bvi, virial));
      if (bav)  // per-atom virials (#513), float32 on the GPU
        E.run_1d(E.pso("k_atom_virial", E.dlib), N, L(N), g.row_ptr, g.send_ptr, g.send_edges, g.node_perm32,
                 E.dvec, E.dgvec, sl(bav, E.atom_vir_dev));
    } else {  // energy independent of positions
      if (need_forces) E.run_1d(E.pso("k_zero"), 3 * N, sl(bfo, forces), L(3 * N));
      if (need_virial) E.run_1d(E.pso("k_zero"), 9 * S, sl(bvi, virial), L(9 * S));
      if (bav) E.run_1d(E.pso("k_zero"), 9 * N, sl(bav, E.atom_vir_dev), L(9 * N));
    }
    const auto t_gpu0 = std::chrono::steady_clock::now();
    E.flush();
    if (owned) check_owned_geometry(E, N, reinterpret_cast<const float*>(hostp(bpos, positions)));
    if (timing)
      fprintf(stderr, "metal device timing: host-prep %.2f ms (%s graph) | commit+wait %.2f ms (GPU busy %.2f ms)\n",
              host_ms, owned ? "owned" : "explicit",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu0).count(),
              E.last_gpu_ms);
    if (prof) {
      for (auto& [n, t] : times) fprintf(stderr, "metal %-18s %8.3f ms\n", n.c_str(), t);
    }
  }
}

}  // namespace turbomace
