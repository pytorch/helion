#!/bin/bash
# jab.sh: GLM-5.3 TP8 joint out + MoE A/B per tree in $B/snap (sbatch -N2 --segment=2 --ntasks-per-node=1).
# RUNS: space-separated TAG:TREE:KIND[:TL[:WIN]]; KIND out = fuse/attn_out_cmp8k.py (T=6, ctx 576 + 2048, stock chain on
# the same inputs), moe = fuse/moe_cmp8x.py (windows D25/D32/D40, or WIN only). TL: HELION_LOGS=timeline, cwd $O/tl_TAG.
# KEEPTC=1: node 0's Triton cache to $O/tc_TAG. Logs: runs/jab_<job>/<TAG>.log.
B=/home/eche/local/fin/par/glm8moe; O=$B/runs/jab_${SLURM_JOB_ID}; mkdir -p $O
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
nn=${SLURM_JOB_NUM_NODES:-1}
echo "$(date -Is) nodes $SLURM_JOB_NODELIST head $head" | tee $O/meta.txt
WD=/checkpoint/pytorch/eche/glm/runs_moe/win
filt() { grep -v "Warning\|warn(\|^\s*$\|UserWarning\|warnings.warn\|AutoTuner\|Tuning"; }
i=0
for spec in $RUNS; do
  i=$((i+1))
  IFS=: read -r tag tree kind tl win <<< "$spec"
  TREE=$B/snap/$tree
  if [[ $kind == out ]]; then
    cmd="$B/fuse/attn_out_cmp8k.py"; ex="export PYTHONHASHSEED=0 TOKENS=6 CONTEXTS=576,2048 PROF=0 ROUNDS=2"
  else
    wins="6:$WD/w_T6_D25.pt 6:$WD/w_T6_D32.pt 6:$WD/w_T6_D40.pt"; [[ -n "$win" ]] && wins="6:$WD/w_T6_$win.pt"
    cmd="$B/fuse/moe_cmp8x.py $wins"; ex="export PYTHONHASHSEED=0"
  fi
  echo "$(date -Is) $tag tree $tree ($(cat $TREE/SNAPSHOT_SHA)) $kind tl=${tl:-0} ${win:-}" | tee -a $O/meta.txt
  cwd=/tmp
  if [[ "$tl" == "TL" ]]; then cwd=$O/tl_$tag; mkdir -p $cwd; ex="$ex HELION_LOGS=timeline"; fi
  srun --nodes=$nn --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c "TREE=$TREE source /home/eche/local/fin/microbench/glm53attn/env.sh; \
    export TRITON_CACHE_DIR=/tmp/$USER/jab_tc_$tree HELION_CACHE_DIR=/tmp/$USER/jab_hc_$tree; $ex; cd $cwd && \
    timeout -k 30 1500 python -m torch.distributed.run --nnodes $nn --nproc-per-node 4 --rdzv-backend c10d \
    --rdzv-endpoint $head:29617 --rdzv-id $SLURM_JOB_ID-$i $cmd; rc=\$?; \
    [[ -n \"$KEEPTC\" && \$SLURM_NODEID == 0 ]] && cp -r \$TRITON_CACHE_DIR $O/tc_$tag; exit \$rc" 2>&1 | filt > $O/$tag.log
  echo "$(date -Is) $tag rc=${PIPESTATUS[0]}" | tee -a $O/meta.txt
  grep -E "^\[T=" $O/$tag.log | head -20
done
