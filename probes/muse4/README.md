# muse4 probes (Muse Spark TP4 parity vs sgl-muse-mega), 11-29..30

Patches are `diff -ruN opf2 <probe>` against the bb7418050 tree (this branch's base). Apply: `patch -p1 < patches/X.patch`
in a bb7418050 checkout. Journal: /home/eche/local/fin/par/muse4/PLAN.md.

| probe | what | ssss chain (us/layer, opf2 ~96.0) |
|---|---|---|
| hp1  | ref-faithful hot-expert L2 prefetch (prev step 4 most-routed experts, all regions, every CTA after attention, SWA NVFP4) | +8.1 |
| hp2  | hp1 + hot-first expert order (PF root publishes pf_hot[4]; W13/W2 map j via _hot_first) | +8.1 |
| hp1n | hp1 with prefetches predicated off (never-true guard) | +6.0..6.5 |
| hpE  | PF root with an empty body | -0.2 |
| hpC  | count/top-4 compute only | +5.8..6.1 |
| hpS  | 32 guarded prefetch blocks, compute = one max | +1.7 |
| hpCr | hpC + rl10 (10b4d9c9a + b246992a4 gluon_layout) | +1.56 |

Findings: the 5.9 us PF task = lane-spread i64 row reduction lowered as per-row shuffle trees (fixed by rl10: 5.92 -> 1.44
us/task); source parts: int64 promotion, 144 redundant computations, 32-block static ladder (inline cold SASS). Open:
~1 us slowdown of the next root after any non-empty PF body.

Config notes: the PF root shifts per-root/per-op config lists: range_warp_specializes insert None at 2 (all 5 images),
SWA indexing realigned by tensor identity (tools/facts.py dumps memory_op_facts), cross_loop_dsmem insert False at 1.

Served packages (/checkpoint/pytorch/eche/rm/pkgs): helion-par-lay2 = helion-par-opf2 + gluon_layout.py of 429a2c8d2;
helion-par-rl10 = helion-par-lay2 + gluon_layout.py of eche/par/muse4-rl10; helion-par-hp1 = opf2 pkg + hp1 files.
Served A/B: cd /checkpoint/pytorch/eche/rm/harness_par; sbatch -J par-muse-X --export=ALL,ARMS="ours~pf8~<pkg>~main ref
ours~pf8~<pkg>~main ref",N=200,LABEL=par_muse4_X gsm8k3.sbatch (sglang-pf8 == sglfold 55f49c6).
Stage scripts: stage/run35..39.sh (chains via muse_chain_pool.py + mb_ref2 ref, refper.py), qab_lay.sh (Qwen3.5 vs mega).
