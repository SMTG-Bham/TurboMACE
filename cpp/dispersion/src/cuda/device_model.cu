#include <cfloat>
#include <utility>

#include "../common/d3_math.hpp"
#include "../core/d2_data.hpp"
#include "vanderfast/error.hpp"
#include "device_model.cuh"
#include "pair_constants.cuh"

namespace vanderfast::cuda {

static_assert(D3SpeciesTables::kPad == kRefPad, "the D3 tables use the device padding");

DeviceModel::DeviceModel(const ReferenceData& reference, const std::vector<int>& species_z,
                         const D3Parameters& parameters, cudaMemPool_t pool, cudaStream_t stream,
                         AllocationCounters* counters)
    : nref_(pool, stream, counters),
      cnref_(pool, stream, counters),
      maxmask_(pool, stream, counters),
      c6ref_(pool, stream, counters),
      pair_(pool, stream, counters),
      single_(pool, stream, counters) {
  host_.species_z = species_z;
  d2_tables_ = parameters.damping == D3Parameters::kD2;
  D3SpeciesTables tables = d2_tables_ ? make_d2_species(species_z) : make_d3_species(reference, species_z);
  host_.nref = std::move(tables.nref);
  host_.cnref = std::move(tables.cnref);
  host_.maxmask = std::move(tables.maxmask);
  host_.c6ref = std::move(tables.c6ref);
  host_.max_nref = tables.max_nref;
  nref_.upload_async(host_.nref.data(), host_.nref.size());
  cnref_.upload_async(host_.cnref.data(), host_.cnref.size());
  maxmask_.upload_async(host_.maxmask.data(), host_.maxmask.size());
  c6ref_.upload_async(host_.c6ref.data(), host_.c6ref.size());
  update_parameters(reference, parameters);
}

void DeviceModel::update_parameters(const ReferenceData& reference, const D3Parameters& parameters) {
  if ((parameters.damping == D3Parameters::kD2) != d2_tables_) {
    fail(ErrorCode::InvalidParameter, "the model was built for another damping family (D2 or D3); make a new context");
  }
  host_.pair = device_pair_constants(make_d3_pair_constants(reference, host_.species_z, parameters),
                                     parameters.atm_exponent() / 3.0);
  pair_.upload_async(host_.pair.data(), host_.pair.size());
  host_.single.clear();
  for (const PairConst& p : host_.pair) {
    host_.single.push_back({static_cast<float>(math::kKcn * p.rc_cn), static_cast<float>(parameters.s8 * p.kappa),
                            static_cast<float>(p.r0_6), static_cast<float>(p.r0_8)});
  }
  single_.upload_async(host_.single.data(), host_.single.size());
}

ModelView DeviceModel::view(const D3Parameters& parameters) const {
  ModelView view{};
  view.n_species = static_cast<int>(host_.species_z.size());
  view.max_nref = host_.max_nref;
  view.nref = nref_.data();
  view.cnref = cnref_.data();
  view.maxmask = maxmask_.data();
  view.c6ref = c6ref_.data();
  view.pair = pair_.data();
  view.single = single_.data();
  view.s6 = parameters.s6;
  view.s8 = parameters.s8;
  view.s9 = parameters.s9;
  view.alp_eff = parameters.atm_exponent();
  view.alp3 = parameters.atm_exponent() / 3.0;
  view.cn_cutoff2 = parameters.cutoffs.cn * parameters.cutoffs.cn;
  view.disp2_cutoff2 = parameters.cutoffs.disp2 * parameters.cutoffs.disp2;
  view.disp3_cutoff2 = parameters.cutoffs.disp3 * parameters.cutoffs.disp3;
  view.atm_c6_floor = DBL_EPSILON;  // upstream skips triangles with any |C6| < eps
  view.damping = parameters.damping;
  view.alpha6 = parameters.alp;
  view.alpha8 = parameters.alp + 2.0;
  view.steep = parameters.d;
  return view;
}

}  // namespace vanderfast::cuda
