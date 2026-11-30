/* LAMMPS pair style for TurboMACE (#40).

   pair_style turbomace model.tmace [head NAME] [precision fp32|fp64] [chunk N] [device cuda|metal|cpu|auto]
              [gpu_aware yes|no|auto] [ghbuf yes|no|auto] [charge Q] [spin S]
   pair_coeff * * El1 El2 ...      (one element symbol per atom type; NULL for a type another style of pair_style
                                    hybrid handles: it has no edges and no energy here)
   Needs units metal.

   charge and spin (the whole structure's total charge and spin multiplicity) are for polar models (#429), which
   run on CUDA in a box periodic in all three directions, without an external field; the box is read every step.

   The .tmace file is read natively (libturbomace_lammps.so, no Python) onto the rank's GPU; each step runs the
   CUDA engine on the rank's owned and ghost atoms through the C table of turbomace/lammps_api.h. Before every
   interaction layer after the first the ghosts' features arrive from their owners (periodic images of the
   rank's own atoms are copied on the GPU, other ranks' rows go by MPI) and their gradients go back after that
   layer's backward. On macOS, device metal runs the Metal engine: on one rank the ghosts folded onto their owners
   (no exchange), on several the same exchange through host memory (#513). pair_turbomace_kokkos.h is the device-resident variant (turbomace/kk). */
#ifdef PAIR_CLASS
// clang-format off
PairStyle(turbomace,PairTurboMACE);
// clang-format on
#else

#ifndef LMP_PAIR_TURBOMACE_H
#define LMP_PAIR_TURBOMACE_H

#include "pair.h"

#include <cstdint>
#include <string>
#include <vector>

struct tm_lammps_api;

namespace LAMMPS_NS {

class PairTurboMACE : public Pair {
 public:
  PairTurboMACE(class LAMMPS *);
  ~PairTurboMACE() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;

  // called by the engine through the C table: move one column chunk of layer features or gradients
  void exchange(int reverse, int64_t width, int elem_size, const void *send, void *recv);
  // a polar model's long-range sums over the ranks (#429): MPI_Allreduce in place (host, or device with gpu_aware)
  void allreduce(double *buf, int64_t n);

 protected:
  void allocate();
  void load_model();
  void remap_species();
  int64_t chunk_width() const;

  std::string model_path, model_head, precision = "fp32", device_kind = "auto", gpu_aware_opt = "no", ghbuf_opt = "auto";
  bool on_cpu = false, on_metal = false, gpu_aware = false;
  bool kokkos_variant = false;  // turbomace/kk: the exchange follows -pk kokkos gpu/aware
  bool long_range = false;      // a polar model (#429): set_polar every step (any engine; CPU and Metal on one rank)
  bool field_model = false;     // a MACEField model (#545): set_field every step (CPU, any number of ranks)
  double total_charge = 0.0, total_spin = 1.0;  // the structure's, for polar models (charge, spin keywords)
  double efield[3] = {0.0, 0.0, 0.0};           // the external field, V/Angstrom (efield keyword, #554)
  bool charge_given = false, field_given = false;
  int64_t chunk = 256;     // columns per message, at most (exchange buffers hold rows x chunk)
  double r_max = 0.0;
  int64_t halo_cols = 1;   // widest exchanged layer input
  const tm_lammps_api *api = nullptr;
  void *state = nullptr;
  int device = 0;
  std::vector<int> z_of_type;        // atomic number per LAMMPS type (1-based)
  std::vector<int> species_of_type;  // model species index per LAMMPS type
  std::vector<int> model_z;          // atomic numbers of the model, in species order

  // per step
  std::vector<double> pos, node_e, frc, avir;  // avir: per-atom virials, [rows][6] (#429)
  std::vector<int32_t> species, sender, receiver;
  int64_t version = 0, last_rows = -1;
  // owner discovery at rebuild: (rank, row) per atom, LAMMPS order
  std::vector<double> feat;
  int64_t width = 0;
  // the engine halo, rebuilt with the neighbour lists (build_halo): peers with rank -1 (images of own rows,
  // copied on the device) first, then one peer per (owning rank, image number), exchanged with MPI
  std::vector<int32_t> peer_rank, peer_tag, send_rows, recv_rows;
  std::vector<int64_t> send_off, recv_off;
  int64_t n_self = 0;
  MPI_Comm halo_comm = MPI_COMM_NULL;
  int discovering = 0;  // 2: carry (owner rank, owner row) to the ghosts
  void build_halo();
};

}    // namespace LAMMPS_NS

#endif
#endif
