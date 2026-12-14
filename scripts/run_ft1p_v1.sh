#!/bin/bash
# 1% labels (about 48 images): families none/spectral/mixing + scratch control; FT seed = pretraining seed (0,1,2).
# One lane, one run at a time. Skips a run if its result.json exists. DRY=1 prints the commands only.
set -u
cd /workspace/data/ohs_unlabeled || exit 1
R=/workspace/runs; WHU=/workspace/data/whu_ohs/extracted; T=$R/ft1p_timing.csv; DRY=${DRY:-0}
go() {
  F=$1; S=$2
  if [ "$F" = scratch ]; then INIT=scratch; else
    if [ "$S" = 0 ]; then INIT=$R/ssl_f_${F}/last.pt; else INIT=$R/ssl_f_${F}_p${S}/last.pt; fi; fi
  OUT=$R/ft1p_f_${F}_s${S}
  [ -f $OUT/result.json ] && { echo "skip $F s$S (done)"; return; }
  CMD="python3 -I finetune_whuohs_v2.py --root $WHU --out $OUT --init $INIT --label-frac 0.01 --epochs 150 --workers 0 --seed $S"
  if [ "$DRY" = 1 ]; then echo "$CMD"; return; fi
  T0=$(date +%s); $CMD > $OUT.log 2>&1; RC=$?; echo "$F,$S,ft1p,$(( $(date +%s)-T0 )),rc=$RC" >> $T
}
lane() { for S in 0 1 2; do for F in none spectral mixing scratch; do go $F $S; done; done; }
if [ "$DRY" = 1 ]; then lane; exit 0; fi
[ -f $T ] || echo "family,seed,stage,seconds,status" > $T
nohup bash -c "$(declare -f go lane); cd /workspace/data/ohs_unlabeled; R=$R; WHU=$WHU; T=$T; DRY=0; lane" > $R/ft1p_lane.log 2>&1 &
echo "started 1% lane (log $R/ft1p_lane.log, timing $T)"
