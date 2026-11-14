#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=tm-cpu-312
#SBATCH --dependency=singleton
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/cpu-312-lammps-cpu/timing_halo-%j.out
# #312 follow-up on one exclusive Ice Lake node, socket 0: the parallel halo exchange (TM_HALO_PAR) and
# first-writer overwrite under a halo (TM_HALO_OVW), each off against on, interleaved, in the candidate x86-64-v4
# library built by build_lmp.sbatch (configs: off = both 0, par = TM_HALO_OVW=0, ovw = TM_HALO_PAR=0, both =
# defaults). LAMMPS 1x16 2x8 4x4, 1080 and 10985 atoms, fp32 and fp64; the bare engine on a halo graph and on a
# periodic graph (halo_bench.py, 16 threads); then the engine time records inside LAMMPS for off and both.
#   ROUNDS (default 3)
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-312-lammps-cpu
C=$P/cache/cpu-312-lammps
D=$P/scratch/2026-11/cpu-wave1/cpu-312-lammps-cpu
R=$D/runs-$SLURM_JOB_ID
mkdir -p $R
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
MODEL=$P/omat.tmace
PY=$W/.venv-cluster/bin/python
LENV="bash $W/scripts/cluster/lammps_env.sh"
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
echo "cand $(git -C $W rev-parse --short HEAD) (dirty: $(git -C $W status --porcelain -uno | wc -l) files)"
export SOCKET0=$(lscpu -p=CPU,SOCKET | grep -v '^#' | awk -F, '$2==0{print $1}' | paste -sd,)
lscpu | grep -E "Model name|Socket"
ls -la --time-style=+%FT%T $C/plug-cand-v4/turbomaceplugin.so $C/lib-cand-v4/libturbomace_lammps.so $W/build/cpu/*.so 2>/dev/null | head
first() { echo "$SOCKET0" | cut -d, -f1-$1; }
cfg() {  # config name -> environment
  case $1 in off) echo "TM_HALO_PAR=0 TM_HALO_OVW=0";; par) echo "TM_HALO_OVW=0";; ovw) echo "TM_HALO_PAR=0";; both) echo "TM_HALO_DEFAULTS=1";; esac
}
runlmp() {  # cfg prec size ranks threads tag [env...]
  local c=$1 prec=$2 n=$3 k=$4 t=$5 tag=$6; shift 6
  local warm=5 steps=40; [ $n -gt 5000 ] && warm=2 steps=10
  local log=$R/$tag-$c-$prec-$n-${k}x$t.log
  env $(cfg $c) "$@" $LENV mpirun --oversubscribe --bind-to none -np $k bash $D/rankpin.sh $t lmp -in $D/in.tmpl \
    -var data $D/data.sto.$n -var plugin $C/plug-cand-v4/turbomaceplugin.so -var model $MODEL -var prec $prec \
    -var warm $warm -var steps $steps -log $log -screen none > $log.stdout 2> $log.stderr
  local sec=$(grep "^Loop time" $log | tail -1 | awk '{print $4}')
  local pe=$(grep -A1 "^ *Step" $log | tail -1 | awk '{print $3, $6}')
  if [ -z "$sec" ]; then echo "LMP FAILED $tag $c $prec $n ${k}x$t: $(grep -m2 -i error $log $log.stderr | head -2)"; return; fi
  echo "LMP tag=$tag cfg=$c prec=$prec atoms=$n ranks=$k threads=$t steps=$steps loop_s=$sec $(awk -v l=$sec -v n=$n -v s=$steps 'BEGIN{printf "atom_steps_s=%.4e ms_per_step=%.3f", n*s/l, 1e3*l/s}') last=[$pe]"
  grep -h "turbomace lammps profile" $log.stderr | sed "s/^/PROF tag=$tag cfg=$c prec=$prec atoms=$n ranks=$k threads=$t: /"
}
bench() {  # cfg graph prec tag
  env $(cfg $1) OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close numactl --physcpubind=$(first 16) --localalloc \
    $PY $D/halo_bench.py --graph $2 --precision $3 --sizes 1080,10985 --tag $4-$1 2>/dev/null | grep '^RESULT' \
    | sed "s/^RESULT /HB /"
}
echo "##### main: ${ROUNDS:-3} interleaved rounds $(date +%T)"
for rep in $(seq 1 ${ROUNDS:-3}); do for prec in fp32 fp64; do
  for c in off par ovw both; do bench $c halo $prec r$rep; done
  for c in off both; do bench $c periodic $prec r$rep; done
  for n in 1080 10985; do for L in 1x16 2x8 4x4; do k=${L%x*}; t=${L#*x}
    for c in off par ovw both; do runlmp $c $prec $n $k $t r$rep; done
  done; done
done; done
echo "##### engine time records inside LAMMPS $(date +%T)"
for prec in fp32 fp64; do for n in 1080 10985; do for c in off both; do
  runlmp $c $prec $n 1 16 prof TM_LAMMPS_PROFILE=1
done; done; done
du -sh $R
echo "DONE $(date)"
