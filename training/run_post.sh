#!/bin/bash
# After all 17 seed-supplement runs: Nigerian Clinical (PT002) features + readouts, extended tasks (BrainLat, Tao Wu,
# held-out B4 incl. missing-contrast), 499-case validation features. Same code and protocol as the seed-1 runs.
D=${EXPERIMENTS}/seed_scaling_20261111; X=${EXPERIMENTS}; PY=python
G0=${GPU_UUID}; T=$D/logs/timeline.log
until [ $(grep -l '"state": "complete"' $D/runs/*/summary.json 2>/dev/null | wc -l) -ge 17 ]; do [ -f $D/STOP ] && exit 1; sleep 600; done
echo "post start $(date '+%F %T')" >> $T
TAGS=$(ls $D/runs)
for t in $TAGS; do
  (cd $D/code && CUDA_VISIBLE_DEVICES=$G0 $PY downstream.py extract --arm $t --pace 0 >> $D/logs/downstream_$t.log 2>&1)
  for task in 3class binary; do (cd $X/eval_full768_20261105/code && TASK=$task OUTTAG=sscale_$t OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= $PY eval_tasks.py sscale_$t=$D/features/${t}_fp16.pt >> $D/logs/downstream_$t.log 2>&1); done
done
echo "pt002 done $(date '+%F %T')" >> $T
cd $X/extended_tasks_20261106
M=""; L="V0"; for t in $TAGS; do n=ss_${t//_/}; M="$M,$n=$D/runs/$t/vision_encoder.pt"; L="$L,$n"; done
export EXT_MODELS="${M#,}"
for S in b4 ood; do CUDA_VISIBLE_DEVICES=$G0 $PY code/extract_ext.py $S >> $D/logs/extract_ext.log 2>&1; done
unset EXT_MODELS
for t in brainlat brainlat_am brainlat_ftd taowu b4_missing; do EXT_MODEL_LIST=$L EXT_SUFFIX=_sscale OMP_NUM_THREADS=2 $PY code/eval_ext.py $t >> $D/logs/eval_ext.log 2>&1; echo "eval $t rc=$?" >> $T; done
(cd $D/code && CUDA_VISIBLE_DEVICES=$G0 $PY extract_val499.py >> $D/logs/extract_val499.log 2>&1)
echo "POST_DONE $(date '+%F %T')" >> $T
