#!/bin/bash
# #486: MACE-OMOL-0 XL on CUDA after the receiver fix: accuracy (CUDA copy of osoulas's accuracy.py) and speed
# (speed.py, CUDA tools only; CPU speed is in checkpoints-cpu-2026-11-29 on a quiet M1 Max).
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8
M=$HOME/.cache/mace/MACE-omol-0-extra-large-1024.model
D=build/claude-1129b/omol; S=bench/baselines/checkpoints-metal-2026-11-29/speed.py
T=turbomace:cuda:fp64,turbomace:cuda:fp32
nvidia-smi --query-gpu=name,memory.total --format=csv > $D/gpu.txt; hostname >> $D/gpu.txt
echo "== accuracy $(date +%T)"
timeout 30m python bench/baselines/checkpoints-cuda-a100-2026-11-29/accuracy_cuda.py $M -o $D/accuracy-omol0-xl-cuda.json > $D/accuracy.log 2>&1; echo "acc rc=$?"
echo "== speed $(date +%T)"
timeout 20m python $S $M --system diamond --sizes 64,216,512 --tools $T -o $D/speed-omol0-xl-diamond.json > $D/speed-diamond.log 2>&1; echo "diamond rc=$?"
timeout 20m python $S $M --system water --sizes 81,192,648 --tools $T -o $D/speed-omol0-xl-water.json > $D/speed-water.log 2>&1; echo "water rc=$?"
echo "== done $(date +%T)"
