#!/bin/bash
# rankpin.sh T cmd...: run cmd for this MPI rank on T cores of socket 0 (rank r gets cores r*T .. r*T+T-1 of the
# list in $SOCKET0), OpenMP threads on those cores, memory allocated locally.
T=$1; shift
r=${OMPI_COMM_WORLD_LOCAL_RANK:-0}
IFS=, read -r -a cores <<< "$SOCKET0"
mine=$(IFS=,; echo "${cores[*]:$((r * T)):$T}")
export OMP_NUM_THREADS=$T OMP_PLACES=cores OMP_PROC_BIND=close
exec numactl --physcpubind=$mine --localalloc "$@"
