D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-density
S=$D/build/snap2
V="base=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base,nd0=$S|TM_NODE_DIV=0,nd1=$S|TM_NODE_DIV=1,nd2=$S"
python $D/build/dens/ab.py 3 20 "mpa0:cuda:fp64:6,mpa0:cuda:fp32:6" "$V"
python $D/build/dens/prof_ab.py 2 "mpa0:cuda:fp64:6,mpa0:cuda:fp32:6" "$V" "fwd node_div,bwd node_div,fwd edge_sum,bwd edge_sum"
