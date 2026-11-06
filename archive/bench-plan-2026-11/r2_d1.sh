#!/bin/bash
# D1 CPU MD throughput, 1000 atoms SrTiO3 OMAT-0, 16 threads, dt 1 fs: turbomace.md vs ASE MD + TurboMACECalculator vs ASE MD + Symmetrix
source $(dirname $0)/r2_lib.sh
c0=${CORE0:-0}
for pr in fp64 fp32; do for ens in nve langevin; do for drv in tm_md ase_tm ase_sx; do
  echo "=== $(date +%T) D1 $drv $ens $pr"
  if [ $drv = ase_sx ]; then ev=sx; else ev=tm; fi
  ( source $D/r2_env.sh $ev; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16; unset OMP_PROC_BIND OMP_PLACES
    cd $D; timeout 1500 taskset -c $c0-$((c0+15)) python md_case.py --driver $drv --ens $ens --prec $pr --atoms 1000 --steps ${STEPS:-40} --out $O/D1-$drv.jsonl --tag run2 2>&1 | grep -E "^\{|Error|rror:" | cut -c1-400 )
done; done; done; echo D1 DONE
