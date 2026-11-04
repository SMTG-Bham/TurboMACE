R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; WT=$R/bench-run2-cpu
source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1; source $R/tiling/.venv-cluster/bin/activate
export PYTHONPATH=$WT/build/wtsite:$WT/build/cpupy:$WT/build/pyextra TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=
cd $WT; python -m turbomace.export.cli $R/models/mace-mpa-0-medium.model -o $R/models/mpa0.tmace 2>&1 | tail -3
