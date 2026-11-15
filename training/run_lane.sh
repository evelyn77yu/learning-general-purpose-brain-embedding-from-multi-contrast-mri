#!/bin/bash
# Seed supplement for scaling points (user-approved 2026-11-11): seeds 20261107 (s2) / 20261108 (s3), otherwise identical to the seed-1 runs.
# usage: run_lane.sh GPU_UUID job ...   job = kind:scale:tag:seed   kind in case|lr|mae
D=${EXPERIMENTS}/seed_scaling_20261111; PY=python
U=$1; shift; T=$D/logs/timeline.log
for job in "$@"; do IFS=: read kind S tag seed <<< "$job"
  case $kind in
    case) cmd="train_epoch.py --scale $S --tag $tag --epochs 10 --pace 0 --gpu-uuid $U --mem-gib 32 --min-start-gib 34";;
    lr)   cmd="train_epoch.py --scale $S --tag $tag --epochs 10 --lowres --pace 0 --gpu-uuid $U --mem-gib 32 --min-start-gib 34";;
    mae)  cmd="train_mae.py --scale $S --tag $tag --gpu-uuid $U --mem-gib 24 --min-start-gib 26";;
  esac
  echo "[$(date '+%F %T')] start $tag seed=$seed gpu=$U" >> $T
  until grep -q '"state": "complete"' $D/runs/$tag/summary.json 2>/dev/null; do
    [ -f $D/STOP ] && { echo "stopped $tag" >> $T; exit 1; }
    $D/code/resource_check.sh "$tag attempt"
    (cd $D/code && RERUN_SEED=$seed CUDA_VISIBLE_DEVICES=$U $PY $cmd >> $D/logs/train_$tag.log 2>&1); rc=$?
    echo "[$(date '+%F %T')] $tag rc=$rc" >> $D/logs/train_$tag.log
    [ $rc -eq 0 ] || sleep 300
  done; echo "[$(date '+%F %T')] done $tag" >> $T
done
