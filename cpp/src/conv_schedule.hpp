#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace turbomace::detail {

// Device tables packed from ConvOp's existing, stable (M, m1) pair schedule.
// The backends own their uploads and offset representation; only coefficients
// are converted here, once, to the device's feature precision.
template <class Real>
struct PackedConvSchedule {
  int nT = 0, nci = 0, nco = 0, slabs = 0;
  std::vector<int32_t> tptr{0}, pm2, gk{0}, gM, gt{0}, tm1, sk{0}, sm1, sg{0}, sord_t, sord_M;
  std::vector<Real> pcg;
  std::vector<int32_t> comp_ptr{0}, grp_k, grp_t0, grp_t1, ic_d, ic_m, oc_d, oc_m;
  std::vector<int64_t> ic_off, oc_off;
};

template <class Real, class Conv>
PackedConvSchedule<Real> pack_conv_schedule(const Conv& host) {
  PackedConvSchedule<Real> p;
  p.nT = int(host.n_pairs_total);
  p.nci = int(host.ir_in.dim / host.C);
  p.nco = int(host.ir_out.dim / host.C);
  p.slabs = int((host.C + 31) / 32);
  // Output components retain instruction order; triples within a pair retain
  // their original order, so the device sums follow the old map-based packing.
  std::vector<std::vector<std::array<int32_t, 3>>> by_comp(static_cast<std::size_t>(p.nco));
  for (std::size_t k = 0; k < host.ins.size(); ++k) {
    const auto& ins = host.ins[k];
    const int32_t t0 = int32_t(host.t_off[k]);
    const int64_t ibase = host.ir_in.b[ins.in_block].off / host.C;
    for (std::size_t pair = 0; pair < ins.pM.size(); ++pair) {
      for (int32_t q = ins.pair_k[pair]; q < ins.pair_k[pair + 1]; ++q) {
        p.pm2.push_back(int32_t(ins.sh_off + ins.tm2[q]));
        p.pcg.push_back(Real(ins.tcg[q]));
      }
      p.tptr.push_back(int32_t(p.pm2.size()));
      p.tm1.push_back(int32_t(ibase + ins.pm1[pair]));
    }
    const int32_t obase = int32_t(host.ir_out.b[ins.out_block].off / host.C);
    for (std::size_t g = 0; g < ins.grp_M.size(); ++g) {
      p.gM.push_back(ins.grp_M[g]);
      p.gt.push_back(t0 + ins.grp_p[g + 1]);
      by_comp[obase + ins.grp_M[g]].push_back({int32_t(k), t0 + ins.grp_p[g], t0 + ins.grp_p[g + 1]});
    }
    p.gk.push_back(int32_t(p.gM.size()));
    for (int m = 0; m < ins.d1; ++m) {
      if (ins.mm_ptr[m] == ins.mm_ptr[m + 1]) continue;
      p.sm1.push_back(m);
      for (int32_t q = ins.mm_ptr[m]; q < ins.mm_ptr[m + 1]; ++q) {
        const int32_t pair = ins.mm_pairs[q];
        p.sord_t.push_back(t0 + pair);
        p.sord_M.push_back(ins.pM[pair]);
      }
      p.sg.push_back(int32_t(p.sord_t.size()));
    }
    p.sk.push_back(int32_t(p.sm1.size()));
  }
  for (const auto& groups : by_comp) {
    for (const auto& group : groups) {
      p.grp_k.push_back(group[0]);
      p.grp_t0.push_back(group[1]);
      p.grp_t1.push_back(group[2]);
    }
    p.comp_ptr.push_back(int32_t(p.grp_k.size()));
  }
  auto components = [](const auto& ir, auto& off, auto& dim, auto& component) {
    for (const auto& block : ir.b)
      for (int m = 0; m < 2 * block.l + 1; ++m) {
        off.push_back(block.off);
        dim.push_back(2 * block.l + 1);
        component.push_back(m);
      }
  };
  components(host.ir_in, p.ic_off, p.ic_d, p.ic_m);
  components(host.ir_out, p.oc_off, p.oc_d, p.oc_m);
  return p;
}

}  // namespace turbomace::detail
