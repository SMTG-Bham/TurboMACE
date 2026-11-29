#!/bin/bash
# #486 CUDA speed rows: bench/baselines/checkpoints-metal-2026-11-29/speed.py (osoulas's protocol) with CUDA tools,
# A100-PCIE-40GB pcg053, ls_dev 04d98efb, OMP 8 threads for the CPU engine.
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8
D=build/claude-1129/speed486; S=bench/baselines/checkpoints-metal-2026-11-29/speed.py
T=turbomace:cuda:fp64,turbomace:cuda:fp32,turbomace:cpu:fp64,turbomace:cpu:fp32
git rev-parse HEAD > $D/HEAD
python $S ~/.cache/mace/macemh1model --head omat_pbe --system diamond --sizes 64,216,512 --tools $T -o $D/speed-mh1-omat_pbe.json > $D/speed-mh1-omat_pbe.log 2>&1
echo "mh1 rc=$?"
python $S ~/.cache/mace/MACE-OFF23_small.model --system water --sizes 81,192,648 --tools $T -o $D/speed-off23-small-water.json > $D/speed-off23-small-water.log 2>&1
echo "off23 rc=$?"
