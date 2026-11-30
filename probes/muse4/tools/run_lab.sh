#!/bin/bash
# layer_ab at CTX=$1: ov7 vs ov8 (first layer launch's workspaces), W1, login GPU.
RM=/checkpoint/pytorch/eche/rm; D=/home/eche/local/fin/par/muse4; O=$D/gluon_ew/out/lab; mkdir -p $O
source $RM/venvmain/bin/activate
for t in ${TAGS:-ov7 ov8}; do
  H=$RM/pkgs/helion-par-opf2; [ "$t" = ov8L ] && H=$D/wtl
  S=${t%L}
  env CUDA_HOME=$RM/cuda-13.1 PYTHONHASHSEED=0 PYTHONPATH=$D/draft/$S/python:$H \
    TRITON_CACHE_DIR=/tmp/eche_lab/$t/triton CTX=$1 timeout 1200 python $D/gluon_ew/tools/layer_ab.py $O/${t}_c$1.pt 2>&1 | grep -v "Warning\|warn" | tail -${TAILN:-2}
done
python $D/gluon_ew/tools/layer_ab.py --cmp $O/ov7_c$1.pt $O/${CMP:-ov8}_c$1.pt
