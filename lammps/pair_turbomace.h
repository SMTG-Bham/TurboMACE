/* LAMMPS pair style for TurboMACE.

   pair_style turbomace model.tmace [head NAME] [precision fp32|fp64|mixed] [chunk N] [device cuda|hip|metal|cpu|auto]
              [gpu_aware yes|no|auto] [ghbuf yes|no|auto] [charge Q] [spin S]
   pair_coeff * * El1 El2 ...      (one element symbol per atom type; NULL for a type another style of pair_style
                                    hybrid handles: it has no edges and no energy here)
   Needs units metal.

   Opt-in FourierD3, the reciprocal-space D3(BJ) of arXiv:2607.15103 for boxes periodic in all three
   directions, added to the model: fourier_d3 S6 S8 A1 A2 (the BJ parameters, atomic units, a2 in bohr; PBE is
   1.0 0.7875 0.4289 4.4407) [fd3_mesh N | fd3_mesh N0 N1 N2 | fd3_spacing DX] [fd3_cn_cutoff R] [fd3_order P].
   Rank 0 evaluates it on its device for every atom (gathered by atom ID) and scatters the forces; not with
   pair_style turbomace/kk.

   charge and spin (the whole structure's total charge and spin multiplicity) are for polar models, which
   run on CUDA in a box periodic in all three directions, without an external field; the box is read every step.

   The .tmace file is read natively (libturbomace_lammps.so, no Python) onto the rank's GPU; each step runs the
   selected engine on the rank's owned and ghost atoms through the C table of turbomace/lammps_api.h. Before every
   interaction layer after the first the ghosts' features arrive from their owners (periodic images of the
   rank's own atoms are copied on the GPU, other ranks' rows go by MPI) and their gradients go back after that
   layer's backward. On macOS, device metal runs the Metal engine: on one rank the ghosts folded onto their owners
   (no exchange), on several the same exchange through host memory. pair_turbomace_kokkos.h is the device-resident variant (turbomace/kk). */
#ifdef PAIR_CLASS
// clang-format off
PairStyle(turbomace,PairTurboMACE);
// clang-format on
#else

#ifndef LMP_PAIR_TURBOMACE_H
#define LMP_PAIR_TURBOMACE_H

#include "pair.h"

#include <chrono>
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
  // a polar model's long-range sums over the ranks: MPI_Allreduce in place (host, or device with gpu_aware)
  void allreduce(double *buf, int64_t n);

  // compute turbomace/timing: this rank's sums since the last call, in ms (TimingSlot order, kTimingSlots
  // values), then cleared; returns the number of pair calls they cover. Zeros while no such compute is defined.
  enum TimingSlot { TmTotal, TmGraph, TmH2D, TmForward, TmBackward, TmD2H, TmCommFwd, TmCommRev, kTimingSlots };
  int64_t take_timing(double *ms);

 protected:
  virtual int kokkos_device() const { return -1; }  // the GPU of this rank's KOKKOS arrays (turbomace/kk), -1: none
  // compute turbomace/timing: on while one is defined (init_style looks at every run); the pair call's total
  // and its edge and halo build, timed only then
  struct Timing {
    using clk = std::chrono::steady_clock;
    bool on = false;
    double total = 0.0, graph = 0.0;
    int64_t calls = 0;
    clk::time_point t0, tg;
    static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
  } timing;
  void apply_timing();

  void allocate();
  void load_model();
  void remap_species();
  int64_t chunk_width() const;
  void give_box();  // this step's box to the engine, before every compute

  std::string model_path, model_head, precision = "fp32", device_kind = "auto", gpu_aware_opt = "no", ghbuf_opt = "auto";
  bool on_cpu = false, on_metal = false, on_hip = false, gpu_aware = false;
  bool kokkos_variant = false;  // turbomace/kk: the exchange follows -pk kokkos gpu/aware
  bool long_range = false;      // a polar model: set_polar every step (any engine; CPU and Metal on one rank)
  bool engine_search = false;   // the engine finds the neighbours, LAMMPS builds no list (init_style decides)
  bool field_model = false;     // a MACEField model: set_field every step (CPU, any number of ranks)
  bool les = false;             // a MACELES model: long_range too; refused by turbomace/kk
  double total_charge = 0.0, total_spin = 1.0;  // the structure's, for polar models (charge, spin keywords)
  double efield[3] = {0.0, 0.0, 0.0};           // the external field, V/Angstrom (efield keyword)
  bool charge_given = false, field_given = false;
  int64_t chunk = 0;       // columns per message, at most (exchange buffers hold rows x chunk); 0: chunk_width()
  double r_max = 0.0;
  int64_t halo_cols = 1;   // widest exchanged layer input
  const tm_lammps_api *api = nullptr;
  void *state = nullptr;
  int device = 0;
  std::vector<int> z_of_type;        // atomic number per LAMMPS type (1-based)
  std::vector<int> species_of_type;  // model species index per LAMMPS type
  std::vector<int> model_z;          // atomic numbers of the model, in species order

  // per step
  std::vector<double> pos, node_e, frc, avir;  // avir: per-atom virials, [rows][6]
  std::vector<int32_t> species, sender, receiver;
  int64_t version = 0, last_rows = -1;
  double near_skin = 0.5;        // A, TM_LAMMPS_SKIN
  bool near_only = false;        // leave out the pairs beyond r_max + near_skin: on a CPU with a wider LAMMPS skin
  std::vector<double> near_pos;  // the positions that take_pairs chose the pairs for; empty: it took all
  std::vector<int32_t> kept;     // its scratch memory
  void take_pairs();
  bool pairs_moved() const;
  // owner discovery at rebuild: (rank, row) per atom, LAMMPS order
  std::vector<double> feat;
  int64_t width = 0;
  // the engine halo, rebuilt with the neighbour lists (build_halo): peers with rank -1 (images of own rows,
  // copied on the device) first, then one peer per (owning rank, image number), exchanged with MPI
  std::vector<int32_t> peer_rank, peer_tag, send_rows, recv_rows;
  std::vector<int64_t> send_off, recv_off;
  int64_t n_self = 0;
  MPI_Comm halo_comm = MPI_COMM_NULL;
  // the exchange from GPU to GPU between the ranks of one machine (open_peers)
  bool peer_gpus = false, peers_open = false;
  std::vector<int64_t> far_off;  // per peer the first of its send rows and of its ghosts in its own buffer
  void find_peers(bool able);
  void open_peers(int64_t bytes);
  void close_peers();
  // one copy of the CPU engine's spline tables per NUMA node (share_tables, after the first compute): an MPI
  // shared-memory window of the ranks of the node, which the engine reads in place of its own copy
  MPI_Win table_win = MPI_WIN_NULL;
  MPI_Comm table_comm = MPI_COMM_NULL;
  bool tables_tried = false;
  void share_tables();
  void free_shared_tables();
  int discovering = 0;  // 2: carry (owner rank, owner row) to the ghosts
  void build_halo();
  void take_halo();  // build_halo, unless the engine needs no ghosts

  // opt-in FourierD3 (fourier_d3 keyword): reciprocal-space D3(BJ) of the whole periodic box, added to the
  // model. Rank 0 gathers every mapped atom (in atom-ID order), evaluates it and scatters the forces back.
  bool fd3_on = false;
  double fd3_real[7] = {0, 0, 0, 0, 6.0, 0.0, 1e-4};  // s6 s8 a1 a2 cn_cutoff mesh_spacing rank_tol
  int32_t fd3_int[5] = {0, 0, 0, 6, 0};               // mesh0 mesh1 mesh2 order max_rank
  void *fd3 = nullptr;
  std::vector<tagint> fd3_tags;    // atom IDs of the context's atoms (rank 0), ascending
  std::vector<int32_t> fd3_z;      // their atomic numbers
  void compute_fourier_d3(int eflag, int vflag);
  void parse_fourier_d3(int narg, char **arg, int &i);
};

}    // namespace LAMMPS_NS

#endif
#endif
