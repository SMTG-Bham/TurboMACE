D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-density
S=$D/build/snap3
V="base=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base,nd0=$S|TM_NODE_DIV=0,nd1=$S|TM_NODE_DIV=1,nd2=$S"
python $D/build/dens/ab.py 5 30 "mpa0:cuda:fp64:6,mpa0:cuda:fp32:6" "$V"
