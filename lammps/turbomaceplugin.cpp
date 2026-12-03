/* LAMMPS plugin registration for pair_style turbomace (#40): `plugin load turbomaceplugin.so`. A build with
   KOKKOS (TURBOMACE_KOKKOS=ON) also registers turbomace/kk and turbomace/kk/device. Both register compute
   turbomace/timing (#669). */
#include "lammpsplugin.h"
#include "version.h"

#include "compute_turbomace_timing.h"
#include "pair_turbomace.h"
#ifdef TM_LAMMPS_KOKKOS
#include "pair_turbomace_kokkos.h"
#endif

using namespace LAMMPS_NS;

static Pair *turbomace_creator(LAMMPS *lmp)
{
  return new PairTurboMACE(lmp);
}
static Compute *turbomace_timing_creator(LAMMPS *lmp, int narg, char **arg)
{
  return new ComputeTurboMACETiming(lmp, narg, arg);
}
#ifdef TM_LAMMPS_KOKKOS
static Pair *turbomace_kk_creator(LAMMPS *lmp)
{
  return new PairTurboMACEKokkos<LMPDeviceType>(lmp);
}
#endif

extern "C" void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  lammpsplugin_t plugin;
  auto register_plugin = (lammpsplugin_regfunc) regfunc;
  plugin.version = LAMMPS_VERSION;
  plugin.style = "pair";
  plugin.name = "turbomace";
  plugin.info = "TurboMACE MACE potentials on CUDA, Metal or the CPU (native .tmace reader, per-layer ghost exchange)";
  plugin.author = "TurboMACE developers";
  plugin.creator.v1 = (lammpsplugin_factory1 *) &turbomace_creator;
  plugin.handle = handle;
  (*register_plugin)(&plugin, lmp);
#ifdef TM_LAMMPS_KOKKOS
  for (const char *name : {"turbomace/kk", "turbomace/kk/device"}) {
    plugin.name = name;
    plugin.info = "TurboMACE MACE potentials, KOKKOS device-resident variant";
    plugin.creator.v1 = (lammpsplugin_factory1 *) &turbomace_kk_creator;
    (*register_plugin)(&plugin, lmp);
  }
#endif
  plugin.style = "compute";  // compute turbomace/timing (#669)
  plugin.name = "turbomace/timing";
  plugin.info = "Wall time per call of pair_style turbomace by stage (graph, transfers, forward, backward, halo "
                "exchange), slowest rank";
  plugin.creator.v2 = (lammpsplugin_factory2 *) &turbomace_timing_creator;
  (*register_plugin)(&plugin, lmp);
}
