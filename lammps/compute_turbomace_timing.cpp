/* compute turbomace/timing (#669); see compute_turbomace_timing.h. */
#include "compute_turbomace_timing.h"

#include "comm.h"
#include "error.h"
#include "force.h"
#include "pair.h"
#include "update.h"

#include "pair_turbomace.h"

#include <mpi.h>

#include <algorithm>

using namespace LAMMPS_NS;

static_assert(int(PairTurboMACE::kTimingSlots) == int(ComputeTurboMACETiming::kOther) &&
                  int(PairTurboMACE::TmCommRev) == int(ComputeTurboMACETiming::kCommRev),
              "the pair style's slots are the vector's first values");

ComputeTurboMACETiming::ComputeTurboMACETiming(LAMMPS *lmp, int narg, char **arg) : Compute(lmp, narg, arg)
{
  if (narg != 3) error->all(FLERR, "Illegal compute turbomace/timing command: compute ID group turbomace/timing");
  vector_flag = 1;
  size_vector = kSize;
  extvector = 0;
  vector = new double[kSize];
  std::fill(vector, vector + kSize, 0.0);
}

ComputeTurboMACETiming::~ComputeTurboMACETiming()
{
  delete[] vector;
}

// The pair style is looked up whenever it is needed, never kept: a later pair_style command may replace it.
PairTurboMACE *ComputeTurboMACETiming::find_pair(bool required) const
{
  auto *p = dynamic_cast<PairTurboMACE *>(force->pair_match("^turbomace", 0));
  if (!p && required)
    error->all(FLERR, "compute turbomace/timing needs pair_style turbomace or turbomace/kk (one, also as a sub-style "
                      "of pair_style hybrid)");
  return p;
}

void ComputeTurboMACETiming::init()
{
  find_pair(true);
}

void ComputeTurboMACETiming::compute_vector()
{
  invoked_vector = update->ntimestep;
  PairTurboMACE *pair = find_pair(true);
  double ms[PairTurboMACE::kTimingSlots];
  const long long calls = pair->take_timing(ms);
  long long most = 0;  // every rank calls the pair style alike; a rank without atoms still has calls
  MPI_Allreduce(&calls, &most, 1, MPI_LONG_LONG, MPI_MAX, world);
  if (most == 0) return;  // nothing new: the values stay
  for (double &v : ms) v = calls ? v / double(calls) : 0.0;
  // the slowest rank's breakdown, so the stages add up to the total it reports
  struct {
    double v;
    int r;
  } mine{ms[PairTurboMACE::TmTotal], comm->me}, slowest{0.0, 0};
  MPI_Allreduce(&mine, &slowest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, world);
  double sum = 0.0;
  MPI_Allreduce(&ms[PairTurboMACE::TmTotal], &sum, 1, MPI_DOUBLE, MPI_SUM, world);
  MPI_Bcast(ms, PairTurboMACE::kTimingSlots, MPI_DOUBLE, slowest.r, world);
  double parts = 0.0;
  for (int k = 0; k < PairTurboMACE::kTimingSlots; ++k) {
    vector[k] = ms[k];
    if (k != PairTurboMACE::TmTotal) parts += ms[k];
  }
  vector[kOther] = ms[PairTurboMACE::TmTotal] - parts;
  const double mean = sum / double(comm->nprocs);
  vector[kImbalance] = mean > 0.0 ? slowest.v / mean : 1.0;
  vector[kCalls] = double(most);
  vector[kRank] = double(slowest.r);
}
