#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=03:30:00
#SBATCH --job-name=tm-cpu-312
#SBATCH --dependency=singleton
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/cpu-312-lammps-cpu/timing_lmp-%j.out
# #312 on one exclusive Ice Lake node, socket 0: pair_style turbomace (CPU engine) against the bare engine,
# MACE-OMAT-0 medium on SrTiO3 (1080 and 10985 atoms), fp32 and fp64, ranks x threads = 16 (1x16 2x8 4x4 8x2),
# libraries built by build_lmp.sbatch (x86-64-v4 base and candidate, portable candidate); interleaved rounds.
# Then: engine time records inside LAMMPS (TM_LAMMPS_PROFILE=1), the graph replay (breakdown.py), and 36 cores.
#   ROUNDS (default 3)   PART (all | main | extra)
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-312-lammps-cpu
WB=$P/wt/cpu-w3-base
C=$P/cache/cpu-312-lammps
D=$P/scratch/2026-11/cpu-wave1/cpu-312-lammps-cpu
R=$D/runs-$SLURM_JOB_ID
mkdir -p $R
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
MODEL=$P/omat.tmace
PY=$W/.venv-cluster/bin/python
BENCH=$P/scratch/2026-11/supervisor/cpu_case_bench.py
LENV="bash $W/scripts/cluster/lammps_env.sh"
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
echo "cand $(git -C $W rev-parse --short HEAD) (dirty: $(git -C $W status --porcelain -uno | wc -l) files)  base $(git -C $WB rev-parse --short HEAD)"
lscpu | grep -E "Model name|Socket|Core|Thread|NUMA node"
export SOCKET0=$(lscpu -p=CPU,SOCKET | grep -v '^#' | awk -F, '$2==0{print $1}' | paste -sd,)
echo "socket 0 cpus: $SOCKET0"
for v in base-v4 cand-v4 cand-port base-port; do ls -la --time-style=+%FT%T $C/plug-$v/turbomaceplugin.so; done
ls -la --time-style=+%FT%T $C/lib-*/libturbomace_lammps.so $W/build/cpu/libturbomace_lammps.so
$LENV bash -c 'lmp -h | grep -m1 "Large-scale"; mpirun --version | head -1'
for n in 1080 10985; do [ -f $D/data.sto.$n ] || $PY $D/mkdata.py $n $D/data.sto.$n; done
first() { echo "$SOCKET0" | cut -d, -f1-$1; }
bare() {  # T mode prec size tag
  OMP_NUM_THREADS=$1 OMP_PLACES=cores OMP_PROC_BIND=close numactl --physcpubind=$(first $1) --localalloc \
    $PY $BENCH --mode $2 --precision $3 --sizes $4 --tag $5 2>/dev/null | grep '^RESULT' | sed "s/^RESULT /BARE /"
}
runlmp() {  # lib prec size ranks threads tag [env...]
  local lib=$1 prec=$2 n=$3 k=$4 t=$5 tag=$6; shift 6
  local warm=5 steps=40; [ $n -gt 5000 ] && warm=2 steps=10
  local log=$R/$tag-$lib-$prec-$n-${k}x$t.log
  env "$@" $LENV mpirun --oversubscribe --bind-to none -np $k bash $D/rankpin.sh $t lmp -in $D/in.tmpl \
    -var data $D/data.sto.$n -var plugin $C/plug-$lib/turbomaceplugin.so -var model $MODEL -var prec $prec \
    -var warm $warm -var steps $steps -log $log -screen none > $log.stdout 2> $log.stderr
  local loop=$(grep "^Loop time" $log | tail -1)
  local sec=$(echo "$loop" | awk '{print $4}')
  local pair=$(grep "^Pair " $log | tail -1 | awk -F'|' '{print $3}' | tr -d ' ')
  local neigh=$(grep "^Neigh " $log | tail -1 | awk -F'|' '{print $3}' | tr -d ' ')
  local comm=$(grep "^Comm " $log | tail -1 | awk -F'|' '{print $3}' | tr -d ' ')
  local builds=$(grep "Neighbor list builds" $log | tail -1 | awk -F= '{print $2}' | tr -d ' ')
  local pe=$(grep -A1 "^ *Step" $log | tail -1 | awk '{print $3}')
  if [ -z "$sec" ]; then echo "LMP FAILED $tag $lib $prec $n ${k}x$t: $(grep -m2 -i error $log $log.stderr | head -2)"; return; fi
  echo "LMP tag=$tag lib=$lib prec=$prec atoms=$n ranks=$k threads=$t steps=$steps loop_s=$sec pair_s=$pair neigh_s=$neigh comm_s=$comm builds=$builds pe_last=$pe $(awk -v l=$sec -v n=$n -v s=$steps 'BEGIN{printf "atom_steps_s=%.4e ms_per_step=%.3f", n*s/l, 1e3*l/s}') env=$*"
  grep -h "turbomace lammps profile" $log.stderr | sed "s/^/PROF tag=$tag lib=$lib prec=$prec atoms=$n ranks=$k threads=$t: /"
}
LAYOUTS="1x16 2x8 4x4 8x2"
PART=${PART:-all}
if [ $PART = all ] || [ $PART = main ]; then
  echo "##### main: ${ROUNDS:-3} interleaved rounds $(date +%T)"
  for rep in $(seq 1 ${ROUNDS:-3}); do for prec in fp32 fp64; do for n in 1080 10985; do
    bare 16 graph $prec $n r$rep
    bare 16 compute $prec $n r$rep
    for L in $LAYOUTS; do k=${L%x*}; t=${L#*x}
      runlmp base-v4 $prec $n $k $t r$rep
      runlmp cand-v4 $prec $n $k $t r$rep
    done
    runlmp cand-port $prec $n 1 16 r$rep
    runlmp base-port $prec $n 1 16 r$rep
  done; done; done
fi
if [ $PART = all ] || [ $PART = extra ]; then
  echo "##### engine time records inside LAMMPS (TM_LAMMPS_PROFILE=1, candidate v4) $(date +%T)"
  for prec in fp32 fp64; do for n in 1080 10985; do
    for L in $LAYOUTS; do k=${L%x*}; t=${L#*x}; runlmp cand-v4 $prec $n $k $t prof TM_LAMMPS_PROFILE=1; done
    runlmp cand-v4 $prec $n 1 16 profold TM_LAMMPS_PROFILE=1 TM_LAMMPS_GLUE=0
  done; done
  echo "##### graph replay on the bare engine, 16 threads $(date +%T)"
  for rep in 1 2; do for prec in fp32 fp64; do
    OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close numactl --physcpubind=$(first 16) --localalloc \
      $PY $D/breakdown.py --precision $prec --tag r$rep 2>&1 | grep -E "^BREAK|Error|error"
  done; done
  for prec in fp32 fp64; do
    TM_CONV_FUSE=0 OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close numactl --physcpubind=$(first 16) --localalloc \
      $PY $D/breakdown.py --precision $prec --variants A,C --tag nofuse 2>&1 | grep -E "^BREAK|Error|error"
  done
  echo "##### 36 cores (socket 0), 10985 atoms, candidate v4 $(date +%T)"
  for prec in fp32 fp64; do
    bare 36 graph $prec 10985 c36
    for L in 1x36 2x18 4x9 6x6 9x4; do k=${L%x*}; t=${L#*x}; runlmp cand-v4 $prec 10985 $k $t c36; done
  done
fi
du -sh $R
echo "DONE $(date)"
