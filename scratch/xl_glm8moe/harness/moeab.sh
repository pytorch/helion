#!/bin/bash
# moeab.sh: GLM-5.3 MoE module A/B (stock SGLang chain vs our MK, glm8's tools/moe_cmp8.py read-only) per tree in
# $B/snap. sbatch -N2 --segment=2 --ntasks-per-node=1 (TP8) or -N1 (TP4). RUNS: space-separated TAG:TREE[:TL[:WIN]] (WIN e.g. D32: that window only; TL:
# HELION_LOGS=timeline, cwd $O/tl_TAG). KEEPTC=1: node 0's Triton cache to $O/tc_TAG. Windows D25/D32/D40 at T=6. Logs: runs/moeab_<job>/<TAG>.log.
B=/home/eche/local/fin/par/glm8moe; P8=/home/eche/local/fin/par/glm8; O=$B/runs/moeab_${SLURM_JOB_ID}; mkdir -p $O
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
nn=${SLURM_JOB_NUM_NODES:-1}
echo "$(date -Is) nodes $SLURM_JOB_NODELIST head $head" | tee $O/meta.txt
WD=/checkpoint/pytorch/eche/glm/runs_moe/win
filt() { grep -v "Warning\|warn(\|^\s*$\|UserWarning\|warnings.warn\|AutoTuner\|Tuning"; }
i=0
for spec in $RUNS; do
  i=$((i+1))
  IFS=: read -r tag tree tl win <<< "$spec"
  wins="6:$WD/w_T6_D25.pt 6:$WD/w_T6_D32.pt 6:$WD/w_T6_D40.pt"; [[ -n "$win" ]] && wins="6:$WD/w_T6_$win.pt"
  TREE=$B/snap/$tree
  echo "$(date -Is) $tag tree $tree ($(cat $TREE/SNAPSHOT_SHA)) tl=${tl:-0}" | tee -a $O/meta.txt
  cwd=/tmp; ex="export PYTHONHASHSEED=0"
  if [[ "$tl" == "TL" ]]; then cwd=$O/tl_$tag; mkdir -p $cwd; ex="$ex HELION_LOGS=timeline"; fi
  srun --nodes=$nn --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c "TREE=$TREE source /home/eche/local/fin/microbench/glm53attn/env.sh; \
    export TRITON_CACHE_DIR=/tmp/$USER/mab_tc_$tree HELION_CACHE_DIR=/tmp/$USER/mab_hc_$tree; $ex; cd $cwd && \
    timeout -k 30 1800 python -m torch.distributed.run --nnodes $nn --nproc-per-node 4 --rdzv-backend c10d \
    --rdzv-endpoint $head:29613 --rdzv-id $SLURM_JOB_ID-$i ${SDIR:-$P8/tools}/${SCRIPT:-moe_cmp8.py} \
    $wins; rc=\$?; [[ -n \"$KEEPTC\" && \$SLURM_NODEID == 0 ]] && cp -r \$TRITON_CACHE_DIR $O/tc_$tag; exit \$rc" 2>&1 | filt > $O/$tag.log
  echo "$(date -Is) $tag rc=${PIPESTATUS[0]}" | tee -a $O/meta.txt
  grep -E "^\[T=" $O/$tag.log | head -20
done
