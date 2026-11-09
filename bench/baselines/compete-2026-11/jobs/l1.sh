#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=03:00:00
#SBATCH --job-name=cm-l1
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
# L1: LAMMPS single GPU (A100-80), MACE-OMAT-0 medium on SrTiO3 (5 n^3 atoms), fp32, NVE 300 K, 1 rank, Kokkos.
# Same input and method as compete/l1_lammps.sbatch (6 Nov); here TurboMACE's KOKKOS plugin of this worktree (main 6f4caaf), and
# with PKGS="tm sx" the Symmetrix-XL 0.1.2 control. Loop time excludes the setup force call; peak GPU memory from nvidia-smi sampling.
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/wt/compete-matrix
D=$R/scratch/2026-11/dev/compete-matrix/lmp; mkdir -p $D
M=$R/cache/mliap
SIZES=${SIZES:-"20 58 126"}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname
source $T/scripts/cluster/env.sh >/dev/null 2>&1
source $T/scripts/cluster/envs/_caches.sh
export OMP_NUM_THREADS=4
for n in $SIZES; do
  [ -s $D/data.sto.$n ] || cp $R/scratch/2026-11/compete/lmp/data.sto.$n $D/ 2>/dev/null || [ -s $D/data.sto.$n ] || $T/.venv-cluster/bin/python - <<PY
from ase.spacegroup import crystal
from ase.io import write
a = crystal(["Sr","Ti","O"], basis=[(0,0,0),(0.5,0.5,0.5),(0.5,0.5,0)], spacegroup=221, cellpar=[3.905]*3+[90]*3)
write("$D/data.sto.$n", a.repeat(($n,$n,$n)), format="lammps-data", specorder=["O","Ti","Sr"], masses=True)
PY
done
SYMMETRIX_JIT_CACHE=/tmp/$USER-sxjit012-${SLURM_JOB_ID}; export SYMMETRIX_JIT_CACHE; mkdir -p -m 700 $SYMMETRIX_JIT_CACHE
SXJ=$T/bench/plan/cache/sxjson012/omat0.json
if echo "$PKGS" | grep -q "sx"; then
  SXARGS=$(unset PYTHONPATH; source $R/venvs/sx012/bin/activate; symmetrix_prepare_jit_device_artifact --model $SXJ --precision float32 --lammps-arguments 2>$D/sx_prepare.err)
fi
peak() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $1 & echo $!; }
run() { # pkg n steps
  pkg=$1; n=$2; steps=$3; tag=${pkg}_n$n; in=$D/in.$tag; PRE=""
  case $pkg in
    tm) PS="plugin load $T/build/lammps-kk/turbomaceplugin.so
pair_style turbomace/kk $R/omat.tmace precision fp32
pair_coeff * * O Ti Sr"; LMP=$R/sxl/install-cuda-sm80/bin/lmp;;
    sx) PS="pair_style symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct profile capacity allow_fixed_workspace yes $SXARGS
pair_coeff * * $SXJ O Ti Sr"; LMP=$R/sxl/install-cuda-sm80-012/bin/lmp;;
    sxt) PS="pair_style symmetrix/mace/float32/kk mpi_message_passing streamed_edges direct profile capacity allow_fixed_workspace yes $SXARGS
pair_coeff * * $SXJ O Ti Sr"; LMP=$R/sxl/install-cuda-sm80-012/bin/lmp;;
    mliap) PS="pair_style mliap unified $M/mace-omat-0-medium.model-mliap_lammps.pt 0
pair_coeff * * O Ti Sr"; LMP=$R/competitors/lammps-mliap/build/lmp; PRE="unset PYTHONPATH; source $R/venvs/mliap/bin/activate;";;
    mm) PS="pair_style mliap unified $M/omat0.threepass-mliap_lammps.pt 0
pair_coeff * * O Ti Sr"; LMP=$R/competitors/lammps-mmillion/build/lmp; MM=$R/competitors/mace-million
        PRE="unset PYTHONPATH; source $R/venvs/mliap/bin/activate; export PYTHONPATH=$MM MACE3P_GRAPHS=1 MACE3P_CHUNK=${MMCHUNK:-16384} MACE3P_LOG=$D/mace3p_n$n.jsonl;";;
  esac
  cat > $in <<EOT
units metal
atom_style atomic
boundary p p p
atom_modify map yes
newton on
read_data $D/data.sto.$n
$PS
neighbor 0.5 bin
velocity all create 300.0 1 mom yes rot no
timestep 0.001
fix nve all nve
thermo $steps
thermo_style custom step pe ke etotal press
thermo_modify format float %.10g
run $steps
EOT
  pf=$D/mem_$tag.txt; pid=$(peak $pf)
  ( eval "$PRE" timeout 2400 $EBROOTOPENMPI/bin/mpirun --oversubscribe -np 1 $LMP -k on g 1 -sf kk -pk kokkos neigh half newton on -in $in ) > $D/run_$tag.log 2>&1
  rc=$?; kill $pid 2>/dev/null
  atoms=$((5*n*n*n)); loop=$(grep -a "^Loop time" $D/run_$tag.log | awk '{print $4}')
  mem=$(sort -n $pf | tail -1)
  if [ -n "$loop" ]; then
    awk -v p=$pkg -v a=$atoms -v s=$steps -v l=$loop -v m=$mem 'BEGIN{printf "L1 %-6s atoms=%9d steps=%4d loop=%9.3fs  %10.0f atom-steps/s  %8.2f us/atom/step  peak=%6d MB\n",p,a,s,l,a*s/l,1e6*l/(a*s),m}'
  else
    echo "L1 $pkg atoms=$atoms FAILED rc=$rc: $(grep -a -m2 -E 'ERROR|out of memory|illegal|Error' $D/run_$tag.log | cut -c1-200 | tr '\n' ' ')"
  fi
}
for n in $SIZES; do
  case $n in 6|10|14|20) st=100;; 58) st=20;; *) st=${STEPS_BIG:-5};; esac
  for pkg in ${PKGS:-tm}; do run $pkg $n $st; done
done
echo end
