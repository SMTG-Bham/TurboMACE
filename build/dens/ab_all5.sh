D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-density
S=$D/build/snap3
echo "bench affinity $(python -c 'import os;print(len(os.sched_getaffinity(0)))') OMP=$OMP_NUM_THREADS"
V="base=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base,nd0=$S|TM_NODE_DIV=0,nd2=$S"
python $D/build/dens/ab.py 4 20 "mpa0:cpu:fp64:5,mpa0:cpu:fp32:5" "$V"
python $D/build/dens/prof_ab.py 2 "mpa0:cpu:fp64:5,mpa0:cpu:fp32:5" "$V" "fwd node_div,bwd node_div,fwd edge_sum,bwd edge_sum"
