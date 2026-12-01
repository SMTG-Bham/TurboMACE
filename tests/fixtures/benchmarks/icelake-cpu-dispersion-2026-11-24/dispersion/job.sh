S=<project>/scratch/2026-11/issues-1123b/w4-512
P=<project>
export PYTHONPATH=$PWD:${PYTHONPATH:-} OPENBLAS_NUM_THREADS=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "host $(hostname) job $SLURM_JOB_ID $(date -u +%FT%TZ)"
echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg)   cpus: $(nproc)"
top -b -n1 | sed -n 7,12p
lscpu | grep -E "Model name|Socket|Core\(s\)|NUMA node[0-9]"
echo "clone $(git -c safe.directory='*' rev-parse HEAD) changes: $(git -c safe.directory='*' status --porcelain | wc -l)"
cat /sys/kernel/mm/transparent_hugepage/enabled; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
n0=$(numactl --cpunodebind=0 nproc); echo "cpus on socket 0: $n0"; [ "$n0" -ge 16 ] || { echo "too few cpus on socket 0"; exit 1; }
mkdir -p $S/disp; OUT=$S/disp/disp-$SLURM_JOB_ID.jsonl; HOST=$(hostname)
export OMP_PLACES=cores OMP_PROC_BIND=close
for rep in 1 2 3; do for T in 1 16; do
  echo "##### dispersion round $rep t$T $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  OMP_NUM_THREADS=$T numactl --cpunodebind=0 --membind=0 python -m bench.dispersion_cpu --sizes 2 4 8 \
     --model $P/omat.tmace --repeat 5 > $S/disp/d-$SLURM_JOB_ID.log 2>&1
  tail -3 $S/disp/d-$SLURM_JOB_ID.log | cut -c1-200
  grep -E "Error|Traceback" $S/disp/d-$SLURM_JOB_ID.log
  grep '^{' $S/disp/d-$SLURM_JOB_ID.log | sed "s/^{/{\"round\": $rep, \"threads\": $T, \"node\": \"$HOST\", /" >> $OUT
done; done
echo "rows: $(wc -l < $OUT) (expected 18)"
echo "DONE $(date -u +%FT%TZ)"