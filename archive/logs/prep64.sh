cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
source /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/scripts/cluster/env.sh >/dev/null 2>&1
source /rds/projects/s/scanlodo-sse-workflows/TurboMACE/sxl/venv/bin/activate
export CUDA_VISIBLE_DEVICES=1 SYMMETRIX_JIT_CACHE=$HOME/.cache/symmetrix-jit
for p in float64 float32; do symmetrix_prepare_jit_device_artifact --cache-root $HOME/.cache/symmetrix-jit --model /rds/projects/s/scanlodo-sse-workflows/TurboMACE/sxl/omat.json --precision $p --lammps-arguments > logs/jit_args_$p.txt 2> logs/prep_$p.err; echo "$p rc=$?"; cat logs/jit_args_$p.txt; tail -3 logs/prep_$p.err; done
