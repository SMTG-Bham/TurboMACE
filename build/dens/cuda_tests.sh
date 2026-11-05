set -x
python -m pytest -q -W ignore -p no:cacheprovider tests/test_node_div.py tests/test_cuda_memory.py tests/test_cuda_tiling.py tests/test_cuda_exact_radial.py tests/test_cuda_halo.py 2>&1 | tail -3
python -m pytest -q -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py -k "density or no_apply_cutoff or nonlinear" 2>&1 | tail -3
TM_JIT=0 TM_GRAPH=0 python -m pytest -q -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py tests/test_node_div.py -k "density or no_apply_cutoff or nonlinear or node_div" 2>&1 | tail -3
python -m pytest -q -W ignore -p no:cacheprovider tests/test_cuda.py 2>&1 | tail -3
TM_MPA0_MODEL=/rds/homes/o/ogs353/sse-project/.cache/mace/macempa0mediummodel python -m pytest -q -W ignore -p no:cacheprovider tests/test_mace_mpa.py 2>&1 | tail -3
bash build/dens/san.sh
