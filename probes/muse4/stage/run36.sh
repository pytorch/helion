#!/bin/bash
# hp2 = hp1 + hot-first expert order (PF root publishes the launch hot set; W13/W2 order those experts first = the front)
# (hp1: prev step 4 most-routed experts of the layer L2-prefetched by every CTA after attention, SWA NVFP4) vs opf2: muse_wrap checks + output hashes, then unstamped chains
# SEQ 576 pool 40, ssss/gggg, interleaved x3, + ref probe2 D 35 ctx 576.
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
wrap() {  # tag tree label
  local tag=$1; mkdir -p $O/$tag
  ( source /home/eche/local/fin/bench/env.sh $2 $3; cd $2 && env NVSHMEM_DISABLE_CUDA_VMM=1 HANG_S=600 timeout -k 30 1500 \
      torchrun --standalone --nproc-per-node=4 /home/eche/local/fin/bench/lib/muse_wrap.py $O/$tag 21 > $O/$tag/log.txt 2>&1
    echo "$(date +%T) $tag rc=$? $(grep -hE 'PASS|FAIL|mismatch|us' $O/$tag/log.txt | tail -6 | tr '\n' '|' | cut -c1-400)" )
  clean
}
wrap wrap_base $P/opf2 opf2
wrap wrap_hp2 $P/hp2 hp2
for r in 0 1 2 3; do cmp -s $O/wrap_base/hash_rank$r.json $O/wrap_hp2/hash_rank$r.json && echo "hash rank$r same" || echo "hash rank$r DIFF"; done
for r in a b c; do
  for pat in ssss gggg; do
    ours c576_${pat}_base_$r $P/opf2 opf2 PATTERN=$pat SEQ=576 MB_POOL=40
    ours c576_${pat}_hp2_$r $P/hp2 hp2 PATTERN=$pat SEQ=576 MB_POOL=40
  done
done
for pat in ssss gggg; do for r in a b c; do for g in 0 1 2 3; do
  cmp -s $O/c576_${pat}_base_$r/hash_rank$g.json $O/c576_${pat}_hp2_$r/hash_rank$g.json || echo "chain hash $pat $r rank$g DIFF"; done; done; done
echo "chain hash compare done"
ref ref35_c576 35 576
python3 $T/refper.py $O/ref35_c576.json
echo "$(date +%T) done"
