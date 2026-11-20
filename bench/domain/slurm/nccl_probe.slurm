#!/bin/bash
#SBATCH --partition=gpu-devel
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --time=00:45:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 NCCL transport probe. Nodes/tasks/GPUs from the command line:
#   one node, 3 GPUs (intra-node: SHM vs PCIe P2P):
#     sbatch --job-name=nccl_probe_1n3g --nodes=1 --ntasks-per-node=3 --gres=gpu:ampere_a100:3 nccl_probe.slurm intra
#   two nodes, 1 GPU each (InfiniBand, GPU Direct RDMA):
#     sbatch --job-name=nccl_probe_2n1g --nodes=2 --ntasks-per-node=1 --gres=gpu:ampere_a100:1 nccl_probe.slurm inter
# Each NCCL environment runs the bandwidth probe (nccl_probe.py) with NCCL_DEBUG=INFO, and the transport lines
# ("via ...") are printed per variant. `intra` also runs the 345k-atom 3-GPU MD case (dd.py --prof) under the
# default and the forced-P2P environment, so the halo exchange time can be compared end to end.
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
mode=${1:-intra}
echo "job $SLURM_JOB_ID mode $mode nodes $SLURM_JOB_NODELIST start $(date)"
nvidia-smi -L
echo "=== nvidia-smi topo -m ==="
nvidia-smi topo -m
echo "=== lscpu (sockets / NUMA) ==="
lscpu | grep -E "^Socket|^NUMA|^Model name"
ibv_devinfo 2>/dev/null | grep -E "hca_id|state|active_mtu|link_layer" | head -8

if [ "$mode" = intra ]; then
  VARIANTS=("default:" "p2p_sys:NCCL_P2P_LEVEL=SYS" "p2p_sys_ce:NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1"
            "shm_off_p2p_off:NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1")
else
  VARIANTS=("default:" "gdr_sys:NCCL_NET_GDR_LEVEL=SYS" "gdr_sys_read:NCCL_NET_GDR_LEVEL=SYS NCCL_NET_GDR_READ=1")
fi

port=$((20000 + SLURM_JOB_ID % 20000))
for v in "${VARIANTS[@]}"; do
  tag=${v%%:*}; envs=${v#*:}
  port=$((port + 1))
  echo "=== probe $tag ($envs) ==="
  env $envs MASTER_PORT=$port NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,SHM,NET \
    srun --export=ALL python bench/domain/nccl_probe.py --tag "$tag" > bench/domain/logs/probe-$SLURM_JOB_ID-$tag.txt 2>&1
  echo "rc $?"
  grep -h " via " bench/domain/logs/probe-$SLURM_JOB_ID-$tag.txt | sed 's/^[^ ]* //' | sed 's/.*NCCL INFO //' | sort | uniq -c | head -12
  grep -h "^PROBE" bench/domain/logs/probe-$SLURM_JOB_ID-$tag.txt
done

if [ "$mode" = intra ]; then
  for v in "default:" "p2p_sys:NCCL_P2P_LEVEL=SYS"; do
    tag=${v%%:*}; envs=${v#*:}
    port=$((port + 1))
    echo "=== dd.py 345k atoms, 3 GPUs, --prof, $tag ==="
    env $envs MASTER_PORT=$port srun --export=ALL python bench/domain/dd.py 41 60 --prof --tag "probe-$tag" 2>&1 \
      | grep -E "^DD|^DDPROF|Error|error" | head -20
  done
fi
echo "end $(date)"
