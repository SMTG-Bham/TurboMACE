/* LAMMPS plugin registration for pair_style turbomace (#40): `plugin load turbomaceplugin.so`. */
#include "lammpsplugin.h"
#include "version.h"

#include "pair_turbomace.h"

using namespace LAMMPS_NS;

static Pair *turbomace_creator(LAMMPS *lmp)
{
  return new PairTurboMACE(lmp);
}

extern "C" void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  lammpsplugin_t plugin;
  auto register_plugin = (lammpsplugin_regfunc) regfunc;
  plugin.version = LAMMPS_VERSION;
  plugin.style = "pair";
  plugin.name = "turbomace";
  plugin.info = "TurboMACE MACE potentials on CUDA, per-layer ghost exchange through LAMMPS communication";
  plugin.author = "TurboMACE developers";
  plugin.creator.v1 = (lammpsplugin_factory1 *) &turbomace_creator;
  plugin.handle = handle;
  (*register_plugin)(&plugin, lmp);
}
