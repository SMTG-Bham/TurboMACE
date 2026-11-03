D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-density
S=$D/build/snap2
V="base=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base,nd0=$S|TM_NODE_DIV=0,nd2=$S"
python $D/build/dens/ab.py 3 20 "dens:cuda:fp64:6,dens:cuda:fp32:6,dens_nocut:cuda:fp32:6,nonlin:cuda:fp64:6,nonlin:cuda:fp32:6,dens:cpu:fp32:5,nonlin:cpu:fp32:5" "$V"
