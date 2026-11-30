#!/bin/bash
# fab.sh A/B, then the ring tests on $TEST_TREE (GPU node).
bash /home/eche/local/fin/par/glm8moe/harness/fab.sh
T=/home/eche/local/fin/par/glm8moe/snap/$TEST_TREE; O=/home/eche/local/fin/par/glm8moe/runs/fab_${SLURM_JOB_ID}
source /home/eche/local/fin/microbench/glm53attn/env.sh
cd $T && TRITON_CACHE_DIR=/tmp/$USER/fabt_tc HELION_CACHE_DIR=/tmp/$USER/fabt_hc PYTHONPATH=$T timeout 2400 python -m pytest -q test/test_gluon_ring.py test/test_gluon_units.py 2>&1 | tail -15 > $O/tests_$TEST_TREE.txt
tail -3 $O/tests_$TEST_TREE.txt
