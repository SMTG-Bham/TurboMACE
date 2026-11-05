cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-k
export CUDA_VISIBLE_DEVICES=0
exec taskset -c $(bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/core_slice.sh 0 16) bash bench/plan/envs/tm.sh python bench/plan/${2:-k_probe.py} "$1"
