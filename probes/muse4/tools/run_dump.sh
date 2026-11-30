#!/bin/bash
# TTGIR dumps of the gluon-backend pretuned megakernels (compile only, login GPU), cgrun's environment:
# $1 = tree, $2 = out label, $3.. = builder keys (default: the gluon list).
T=$(realpath $1); O=$(realpath -m out/$2); mkdir -p $O; shift 2
KEYS=${*:-muse_spark_layer_tp4 muse_spark_lm_head qwen3_5_layer_tp4 qwen3_5_attn_mixer_tp4 qwen3_5_moe_tp4 qwen3_5_gdn_mixer_tp4 inkling2_layer_local_nvfp4 inkling2_moe_nvfp4 inkling2_attn_local deepseek_v3_moe_nvfp4_tp_verify gpt_oss_120b_verify_layer llama32_1b_verify_layer_bf16 qwen3_verify_layer_bf16 kda_mtp muse_spark_layer_tp8}
V=/checkpoint/pytorch/eche/q35cw/venv; C=/usr/local/cuda-13.0; D=$(dirname $(realpath $0))
for k in $KEYS; do
  ( cd $T && env PATH=$V/bin:$C/bin:$PATH CUDA_HOME=$C PYTHONHASHSEED=0 PYTHONPATH=$T HELION_CACHE_DIR=/tmp/$USER/ttg_hc_$(basename $O) \
      timeout 1800 $V/bin/python $D/tools/ttgirdump.py $T $O $k 2>&1 | grep --line-buffered "^OK\|^FAIL" )
done
