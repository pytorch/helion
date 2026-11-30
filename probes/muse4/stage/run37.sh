#!/bin/bash
# split: hp1n = hp1 with its prefetches predicated off at runtime (PF root structure only) vs hp1 vs opf2:
# unstamped ssss chains SEQ 576 pool 40, interleaved x3, + ref probe2 D 35 ctx 576.
#
M=/checkpoint/pytorch/eche/mb_muse; P=/home/eche/local/fin/par/muse4/probe; T=/home/eche/local/fin/par/muse4/tools
export MBC=/tmp/$USER/mbm2/${SLURM_JOB_ID:-local}; RM=/checkpoint/pytorch/eche/rm
O=/home/eche/local/fin/par/muse4/stage/out/${SLURM_JOB_ID:-local}; mkdir -p $O
echo "$(date -Is) node $(hostname) $(tr "\n" " " < $P/opf2/SNAPSHOT_SHA)" | tee $O/meta.txt
clean() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 $p 2>/dev/null; done; sleep 3; }
ours() {  # tag tree label [env...]
  local tag=$1 tree=$2 label=$3; shift 3; mkdir -p $O/$tag
  ( source /home/eche/local/fin/bench/env.sh $tree $label
    cd $O/$tag && env "$@" NCCL_DEBUG=WARN NVSHMEM_DISABLE_CUDA_VMM=1 timeout -k 30 1500 \
      torchrun --standalone --nproc-per-node=4 /home/eche/local/fin/par/muse4/stage/muse_chain_pool.py $O/$tag > $O/$tag/log.txt 2>&1
    echo "$(date +%T) $tag rc=$? $(cat $O/$tag/chain.json 2>/dev/null | tr -d '\n ' | cut -c1-120)" )
  clean
}
ref() {  # tag distinct ctx
  ( source $RM/venv523/bin/activate
    export CUDA_HOME=$RM/cuda-13.1 PATH=$RM/cuda-13.1/bin:$PATH HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
    export TRITON_CACHE_DIR=$MBC/ref/triton TORCHINDUCTOR_CACHE_DIR=$MBC/ref/inductor CUDA_CACHE_PATH=$MBC/ref/nv
    export REF_ROOT=$M/ref_probe2 SGLANG_CACHE_DIR=$M/sglcache2 MB_PROBE=1
    cd /tmp && timeout -k 30 2400 torchrun --standalone --nproc-per-node 4 $M/mb_ref2.py --distinct $2 --ctx $3 --passes 4 \
      --out $O/$1.json > $O/$1.log 2>&1
    echo "$(date +%T) $1 rc=$? $(grep -h '^ref verify8' $O/$1.log)"
    python3 $T/stages.py --ref $O/$1.json 2>&1 | grep -E "^  (swa|global) " | cut -c1-330 | sed 's/^/   /' )
  clean
}
for r in a b c; do
  ours c576_ssss_base_$r $P/opf2 opf2 PATTERN=ssss SEQ=576 MB_POOL=40
  ours c576_ssss_hp1_$r $P/hp1 hp1 PATTERN=ssss SEQ=576 MB_POOL=40
  ours c576_ssss_hp1n_$r $P/hp1n hp1n PATTERN=ssss SEQ=576 MB_POOL=40
done
ref ref35_c576 35 576
python3 $T/refper.py $O/ref35_c576.json
echo "$(date +%T) done"
