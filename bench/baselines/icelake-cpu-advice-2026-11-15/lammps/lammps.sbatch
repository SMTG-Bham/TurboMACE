#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=80G
#SBATCH --time=05:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: the #312 LAMMPS CPU measurement (bench/baselines/cpu-lammps-2026-11/inputs: build_lmp.sbatch steps 2-3 and
# timing_lmp.sbatch part main, same inputs and harness) on main 30d33575 (wt/m318-icl): an x86-64-v4 and the
# portable libturbomace_lammps, their plugins against the BEAR LAMMPS 22Jul2025, then the bare engine (16 threads,
# graph and compute) against LAMMPS 1x16 2x8 4x4 8x2 (v4) and 1x16 (portable), 1080 and 10985 atoms, fp32/fp64,
# three interleaved rounds, socket 0.
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
I=$SETS/cpu-lammps-2026-11/inputs
C=$P/cache/m318-lammps; mkdir -p $C
HDR=$P/wt/lammps_src/src
LENV="bash $W/scripts/cluster/lammps_env.sh"
BENCH=$P/scratch/2026-11/supervisor/cpu_case_bench.py
MODEL=$P/omat.tmace
RUN=$R/lammps-runs-$SLURM_JOB_ID; mkdir -p $RUN
echo "##### build $(date +%T)"
ls -la $W/build/cpu/libturbomace_lammps.so || { echo "no portable library in the pip build"; }
cmake -S $W -B $C/lib-v4 -DPython_EXECUTABLE=$PY -DTURBOMACE_CUDA=OFF -DTURBOMACE_LAMMPS_MARCH=x86-64-v4 \
  -DTURBOMACE_ISA_VARIANTS=OFF -DTURBOMACE_DISPERSION=OFF -DBLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" \
  -DCMAKE_BUILD_TYPE=Release > $C/cfg-v4.log 2>&1 && cmake --build $C/lib-v4 --target turbomace_lammps -j 32 > $C/bld-v4.log 2>&1 \
  || { echo "v4 library build failed"; tail -20 $C/bld-v4.log $C/cfg-v4.log; echo DONE; exit 1; }
plug() {
  $LENV cmake -S $W/lammps -B $C/plug-$1 -DLAMMPS_HEADER_DIR=$HDR -DTURBOMACE_LAMMPS_LIBRARY=$2 -DCMAKE_BUILD_TYPE=Release > $C/pcfg-$1.log 2>&1 \
    && $LENV cmake --build $C/plug-$1 -j 8 > $C/pbld-$1.log 2>&1 || { echo "plugin $1 failed"; tail -20 $C/pbld-$1.log $C/pcfg-$1.log; return 1; }
  ls -la $C/plug-$1/turbomaceplugin.so
}
plug v4 $C/lib-v4/libturbomace_lammps.so || { echo DONE; exit 1; }
plug port $W/build/cpu/libturbomace_lammps.so || { echo DONE; exit 1; }
$LENV bash -c 'lmp -h | grep -m1 "Large-scale"; mpirun --version | head -1'
export SOCKET0=$(lscpu -p=CPU,SOCKET | grep -v '^#' | awk -F, '$2==0{print $1}' | paste -sd,)
for n in 1080 10985; do [ -f $C/data.sto.$n ] || $PY $I/mkdata.py $n $C/data.sto.$n; done
first() { echo "$SOCKET0" | cut -d, -f1-$1; }
bare() {
  (cd $W && OMP_NUM_THREADS=$1 OMP_PLACES=cores OMP_PROC_BIND=close numactl --physcpubind=$(first $1) --localalloc \
    $PY $BENCH --mode $2 --precision $3 --sizes $4 --tag $5 2>/dev/null) | grep '^RESULT' | sed "s/^RESULT /BARE /"
}
runlmp() {
  local lib=$1 prec=$2 n=$3 k=$4 t=$5 tag=$6; shift 6
  local warm=5 steps=40; [ $n -gt 5000 ] && warm=2 steps=10
  local log=$RUN/$tag-$lib-$prec-$n-${k}x$t.log
  env "$@" $LENV mpirun --oversubscribe --bind-to none -np $k bash $I/rankpin.sh $t lmp -in $I/in.tmpl \
    -var data $C/data.sto.$n -var plugin $C/plug-$lib/turbomaceplugin.so -var model $MODEL -var prec $prec \
    -var warm $warm -var steps $steps -log $log -screen none > $log.stdout 2> $log.stderr
  local sec=$(grep "^Loop time" $log | tail -1 | awk '{print $4}')
  if [ -z "$sec" ]; then echo "LMP FAILED $tag $lib $prec $n ${k}x$t: $(grep -m2 -i error $log $log.stderr | head -2)"; return; fi
  echo "LMP tag=$tag lib=$lib prec=$prec atoms=$n ranks=$k threads=$t steps=$steps loop_s=$sec $(awk -v l=$sec -v n=$n -v s=$steps 'BEGIN{printf "atom_steps_s=%.4e ms_per_step=%.3f", n*s/l, 1e3*l/s}')"
}
echo "##### timing, 3 interleaved rounds $(date +%T)"
for rep in 1 2 3; do for prec in fp32 fp64; do for n in 1080 10985; do
  bare 16 graph $prec $n r$rep
  bare 16 compute $prec $n r$rep
  for L in 1x16 2x8 4x4 8x2; do runlmp v4 $prec $n ${L%x*} ${L#*x} r$rep; done
  runlmp port $prec $n 1 16 r$rep
done; done; echo "round $rep done $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"; done
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
