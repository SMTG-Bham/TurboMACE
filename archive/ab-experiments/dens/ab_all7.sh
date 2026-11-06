D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-density
S=$D/build/snap3
echo "bench affinity $(python -c 'import os;print(len(os.sched_getaffinity(0)))') OMP=$OMP_NUM_THREADS"
V="base=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base,nd2=$S"
python $D/build/dens/ab.py 5 20 "dens:cpu:fp32:5,dens:cpu:fp64:5,nonlin:cpu:fp32:5,nonlin:cpu:fp64:5" "$V"
