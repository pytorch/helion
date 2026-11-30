#!/bin/bash
# qab_lay.sh: copy of xl harness/qab.sh on my layout snaps (base vs fix2), A B x3, mega moe/pair ref.
# HELION_LOGS=timeline run each (worker count), and sgl-nvidia-mega's moe / pair chains (mega_layer_bench) as the ref.
X=/checkpoint/pytorch/eche/rm; O=/home/eche/local/fin/par/muse4/stage/out/qab_${SLURM_JOB_ID}; mkdir -p $O
W=/checkpoint/pytorch/eche/q35cw
TREES=${TREES:-"lay_base_q lay_fix2_q"}
export PATH=$W/venv/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export TORCH_SYMM_MEM_DISABLE_MULTICAST=0 HF_HUB_OFFLINE=1 NVSHMEM_DISABLE_CUDA_VMM=1 HELION_PERSISTENT_RESERVED_SMS=0
export LAYERS=8 REPS=4 ROUTER_SUPPORT=32
echo "$(date -Is) node $SLURM_JOB_NODELIST trees $TREES" | tee $O/meta.txt
TR() { timeout -k 30 1200 torchrun --nproc-per-node=4 --master-port=$((29500 + RANDOM % 400)) "$@"; }
MODS="qwen3_5_moe_tp4/qwen3_5_moe_tp4 qwen3_5_moe_tp4/qwen3_5_layer_tp4"
run() { local tag=$1 t=$2 m=$3; shift 3
  (cd $X/snap/$t && TRITON_CACHE_DIR=/tmp/$USER/qab_tc_$t HELION_CACHE_DIR=/tmp/$USER/qab_hc_$t PYTHONPATH=$X/snap/$t \
    "$@" timeout -k 30 1200 torchrun --nproc-per-node=4 --master-port=$((29500 + RANDOM % 400)) \
    pretuned_kernels/megakernels/$m.py) > $O/$tag.log 2>&1
  echo "$(date -Is) $tag rc=$?" | tee -a $O/meta.txt
  grep -iE "us/|latency|PASS|FAIL|differ|drops" $O/$tag.log | grep -v "Warning:" | sort -u | head -8 | sed "s/^/  /" | tee -a $O/meta.txt; }
for i in 1 2 3; do for m in $MODS; do for t in $TREES; do run ${t}_$(basename $m)_$i $t $m env; done; done; done
for m in $MODS; do for t in $TREES; do
  mkdir -p $O/tl_${t}_$(basename $m); run tl_${t}_$(basename $m) $t $m env HELION_LOGS=timeline
  mv $X/snap/$t/helion_timeline/* $O/tl_${t}_$(basename $m)/ 2>/dev/null; rm -rf $X/snap/$t/helion_timeline
  grep -h "workers" $O/tl_${t}_$(basename $m)/*rank0* 2>/dev/null | head -3 | sed "s/^/  /" | tee -a $O/meta.txt
done; done
(cd $W/megabench && OUT=$O LAYERS=8 REPS=4 TR mega_layer_bench.py --modes=moe,pair) > $O/mega.log 2>&1
echo "$(date -Is) mega: $(grep -hE '^\[mega\]' $O/mega.log | tr '\n' ' ')" | tee -a $O/meta.txt
