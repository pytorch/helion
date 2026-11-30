#!/bin/bash
# modab.sh: same-node TP4 module-main A/B (check + cold timing) over TREES (glm8moe/snap/) x MODS, A B A B, then
# sgl-nvidia-mega's mega_layer_bench MEGA modes as the ref column.
S=/home/eche/local/fin/par/glm8moe/snap; O=/home/eche/local/fin/par/glm8moe/runs/modab_${SLURM_JOB_ID}; mkdir -p $O
W=/checkpoint/pytorch/eche/q35cw
export PATH=$W/venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export TORCH_SYMM_MEM_DISABLE_MULTICAST=0 HF_HUB_OFFLINE=1 NVSHMEM_DISABLE_CUDA_VMM=1 HELION_PERSISTENT_RESERVED_SMS=0
export LAYERS=8 REPS=4 ROUTER_SUPPORT=32
echo "$(date -Is) node $SLURM_JOB_NODELIST trees $TREES mods $MODS" | tee $O/meta.txt
for i in 1 2; do for m in $MODS; do for t in $TREES; do tag=${t}_$(basename $m)_$i
  (cd $S/$t && TRITON_CACHE_DIR=/tmp/$USER/mab_tc_$t HELION_CACHE_DIR=/tmp/$USER/mab_hc_$t PYTHONPATH=$S/$t \
    timeout -k 30 1200 torchrun --nproc-per-node=4 --master-port=$((29500 + RANDOM % 400)) \
    pretuned_kernels/megakernels/$m.py) > $O/$tag.log 2>&1
  echo "$(date -Is) $tag rc=$?" | tee -a $O/meta.txt
  grep -iE "us/|PASS|FAIL|differ" $O/$tag.log | grep -v "Warning:" | sort -u | head -8 | sed "s/^/  /" | tee -a $O/meta.txt
done; done; done
if [ -n "$MEGA" ]; then
  (cd $W/megabench && OUT=$O timeout -k 30 1200 torchrun --nproc-per-node=4 --master-port=$((29500 + RANDOM % 400)) mega_layer_bench.py --modes=$MEGA) > $O/mega.log 2>&1
  echo "$(date -Is) mega: $(grep -hE '^\[mega\]' $O/mega.log | tr '\n' ' ')" | tee -a $O/meta.txt
fi
