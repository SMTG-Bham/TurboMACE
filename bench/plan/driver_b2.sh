#!/bin/bash
# Unattended B2 driver (run: nohup srun --jobid=60592734 --overlap -n 1 -c 32 --cpu-bind=none bash bench/plan/driver_b2.sh > bench/baselines/plan-2026-11/driver_b2.log 2>&1 &)
# Steps skip themselves when they would start after the deadline (21:45). One result file per step in bench/baselines/plan-2026-11.
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b; cd $W
O=$W/bench/baselines/plan-2026-11; DEADLINE=${DEADLINE:-2145}
run() { # run <name> <env> <cmd...>
  name=$1; e=$2; shift 2
  if [ $(date +%H%M) -ge $DEADLINE ] && [ $(date +%H) -lt 23 ]; then echo "$(date +%H:%M) SKIP $name (after deadline)"; return; fi
  echo "$(date +%H:%M) START $name"; bash $W/bench/plan/run.sh $e "$@"; echo "$(date +%H:%M) END $name rc=$?"; }
cap() { run "C1 $2 $3" $1 python -m bench.plan.capacity --package $2 --precision $3 --start $4 --out $O/C1-$2.jsonl "${@:5}"; }
fill() { run "$3 $2 $4" $1 python -m bench.plan.fill --package $2 --precision fp32 --row $3 "${@:5}"; }
lmp() { if [ $(date +%H%M) -ge $DEADLINE ]; then echo "SKIP $1"; return; fi; echo "$(date +%H:%M) START $1"; bash $W/bench/plan/sx_lmp.sh $2 1 capacity fp32 $3 0.5; }
# 1. Symmetrix capacity (ASE, default capacity / speed profiles; fp32 first, then fp64)
cap sx sx-cap fp32 250000
cap sx sx-thr fp32 250000
# 2. C2: memory at fixed sizes, fp32, all packages (sizes above a package's C1 maximum are recorded as oom)
for p in tm tm-tiled mt mt-cueq sx-cap sx-thr; do e=tm; case $p in mt|mt-cueq) e=cueq;; sx*) e=sx;; esac
  fill $e $p C2 sizes --atoms 5000 50000 500000 --calls 3; done
# 3. C3: speed at 50/70/85/95% of each package's own maximum
for p in tm tm-tiled sx-cap; do e=tm; case $p in sx*) e=sx;; esac
  fill $e $p C3 fractions --fractions 0.5 0.7 0.85 0.95 --calls 3; done
# 4. C4: radial tables, tm only (3 vs 8 elements, tolerance, per-pair grid on/off, exact fallback), reference = fp64 exact
C4=$O/C4-tm.jsonl; T=$W/build/c4; mkdir -p $T
c4() { run "C4 $*" tm python bench/plan/c4_worker.py "$@" 2>&1 | grep -a "^C4_JSON" | sed 's/^C4_JSON //' >> $C4; }
for el in 3 8; do
  c4 --elements $el --precision fp64 --exact --save-ref $T/ref$el.npz
  for prec in fp64 fp32; do
    c4 --elements $el --precision $prec --exact --ref $T/ref$el.npz
    for tol in 1e-5 1e-7 1e-10; do
      c4 --elements $el --precision $prec --tol $tol --ref $T/ref$el.npz
      TM_PAIR_GRID=0 c4 --elements $el --precision $prec --tol $tol --ref $T/ref$el.npz
    done
  done
done
# 5. Symmetrix fp64 capacity
cap sx sx-cap fp64 100000
cap sx sx-thr fp64 100000
# 6. LAMMPS Kokkos cross-check of Symmetrix fp32 (capacity profile, skin 0.5, 1 step; tiled option recorded)
for n in 58 60 62 64; do lmp "LMP cap n=$n" $n no >> $O/C1-sx-lammps-crosscheck.log 2>&1; done
lmp "LMP tiled n=74" 74 yes >> $O/C1-sx-lammps-crosscheck.log 2>&1
echo "$(date +%H:%M) B2 DRIVER DONE"
