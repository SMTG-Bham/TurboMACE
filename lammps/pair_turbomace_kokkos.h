/* LAMMPS pair style for TurboMACE, KOKKOS variant.

   pair_style turbomace/kk model.tmace [precision fp32|fp64] [chunk N]     (run with -k on g N -sf kk)

   On AMD use device hip and -pk kokkos gpu/aware off. Positions stay on the device, packed into row-major
   order only if needed. The edges are built on the GPU
   from the KOKKOS neighbour list (rebuilt only with it), and forces and per-atom energies stay on the device.
   The per-layer exchange with other ranks goes through device buffers when the MPI is GPU-aware
   (-pk kokkos gpu/aware on, the KOKKOS default when detected) and through pinned host memory otherwise.
   Only the halo discovery at neighbour-list rebuilds runs on the host. */
#ifdef PAIR_CLASS
// clang-format off
PairStyle(turbomace/kk,PairTurboMACEKokkos<LMPDeviceType>);
PairStyle(turbomace/kk/device,PairTurboMACEKokkos<LMPDeviceType>);
// clang-format on
#else

#ifndef LMP_PAIR_TURBOMACE_KOKKOS_H
#define LMP_PAIR_TURBOMACE_KOKKOS_H

#include "kokkos_type.h"
#include "pair_turbomace.h"

namespace LAMMPS_NS {

template <class DeviceType>
class PairTurboMACEKokkos : public PairTurboMACE {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  PairTurboMACEKokkos(class LAMMPS *);
  ~PairTurboMACEKokkos() override;
  void compute(int, int) override;
  void init_style() override;
  void build_edges();  // public: nvcc's device lambdas need a public enclosing function
  void set_species(int64_t N);
  bool refresh_species(int64_t N);

 protected:
  // the engine reads the KOKKOS arrays in place, so it must run on their GPU (-k on g 1 with several ranks and GPUs)
  int kokkos_device() const override
  {
    return std::is_same_v<DeviceType, LMPDeviceType> && !std::is_same_v<LMPDeviceType, LMPHostType> ? Kokkos::device_id()
                                                                                                    : -1;
  }
  DAT::ttransform_kkacc_1d k_eatom;
  Kokkos::View<int *, DeviceType> d_species_of_type, d_active_of_type, d_species, d_sender, d_receiver;
  Kokkos::View<double *, DeviceType> d_frc, d_ne;
#ifdef TM_KOKKOS_HIP
  Kokkos::View<double *, DeviceType> d_xyz;
#endif
  int64_t n_edges = 0;
};

}    // namespace LAMMPS_NS

#endif
#endif
