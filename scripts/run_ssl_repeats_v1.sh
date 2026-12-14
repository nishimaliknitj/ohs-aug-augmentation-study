#!/bin/bash
# Limited SSL repeats: conditions none, spectral, mixing; pretraining seeds 1 and 2 (seed 0 already exists).
# Lane A: SSL pretraining. Lane B: fine-tuning (10% labels, FT seed = PT seed), starts when its checkpoint is done.
# Settings copied from the saved args of ssl_f_none/last.pt (seed 0). Nothing else is changed.
# Usage:  bash run_ssl_repeats_v1.sh            (launch both lanes in background)
#         DRY=1 bash run_ssl_repeats_v1.sh      (print commands only)
#         RUN_1P=1 bash run_ssl_repeats_v1.sh   (also fine-tune at 1% labels)
set -u
cd /workspace/data/ohs_unlabeled || exit 1
R=/workspace/runs
DATA=/workspace/data/ohs_unlabeled
IDX=/workspace/data/ohs_index_v2
WHU=/workspace/data/whu_ohs/extracted
FAMS="none spectral mixing"
SEEDS="1 2"
TIMING=$R/repeat_timing.csv
DRY=${DRY:-0}
RUN_1P=${RUN_1P:-0}

run() { LOG=$1; shift; if [ "$DRY" = 1 ]; then echo "$@"; else "$@" > "$LOG" 2>&1; fi; }

ssl_lane() {
  for S in $SEEDS; do for F in $FAMS; do
    OUT=$R/ssl_f_${F}_p${S}
    [ -f $OUT/DONE ] && continue
    T0=$(date +%s)
    run $R/ssl_f_${F}_p${S}.log python3 -I ssl_pretrain_v2.py --data $DATA --index $IDX --out $OUT --families $F \
      --p-aug 0.5 --drop-mode interp --crop 128 --block 16 --mask-ratio 0.75 --epochs 150 \
      --batch 64 --lr 0.001 --base 64 --threads 48 --prefetch 4 --seed $S
    RC=$?
    T1=$(date +%s)
    [ "$DRY" = 1 ] && continue
    echo "$F,$S,ssl,$((T1-T0)),rc=$RC" >> $TIMING
    if [ $RC -ne 0 ]; then touch $OUT/FAILED; continue; fi
    # check saved args equal the seed-0 run except out and seed
    python3 -I - "$R/ssl_f_none/last.pt" "$OUT/last.pt" "$F" <<'PY' && touch $OUT/DONE || touch $OUT/MISMATCH
import sys, torch
a = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['args']
b = torch.load(sys.argv[2], map_location='cpu', weights_only=False)['args']
bad = [k for k in a if k not in ('out', 'seed', 'families') and a[k] != b.get(k)]
print('args mismatch:', bad) if bad else print('args match')
sys.exit(1 if bad or b.get('families') != sys.argv[3] else 0)
PY
  done; done
}

ft_one() {  # $1 family, $2 seed, $3 label-frac, $4 tag
  F=$1; S=$2; LF=$3; TAG=$4
  OUT=$R/${TAG}_f_${F}_p${S}_s${S}
  [ -f $OUT/DONE ] && return
  T0=$(date +%s)
  run $R/${TAG}_f_${F}_p${S}_s${S}.log python3 -I finetune_whuohs_v2.py --root $WHU --out $OUT --init $R/ssl_f_${F}_p${S}/last.pt \
    --label-frac $LF --epochs 150 --workers 0 --seed $S
  RC=$?; T1=$(date +%s)
  [ "$DRY" = 1 ] && return
  echo "$F,$S,$TAG,$((T1-T0)),rc=$RC" >> $TIMING
  [ $RC -eq 0 ] && touch $OUT/DONE
}

ft_lane() {
  for S in $SEEDS; do for F in $FAMS; do
    CK=$R/ssl_f_${F}_p${S}
    if [ "$DRY" != 1 ]; then
      while [ ! -f $CK/DONE ] && [ ! -f $CK/FAILED ] && [ ! -f $CK/MISMATCH ]; do sleep 120; done
      [ -f $CK/DONE ] || { echo "skip $F p$S (no valid checkpoint)"; continue; }
    fi
    ft_one $F $S 0.1 ft
    [ "$RUN_1P" = 1 ] && ft_one $F $S 0.01 ft1p
  done; done
}

if [ "$DRY" = 1 ]; then ssl_lane; ft_lane; exit 0; fi
echo "family,seed,stage,seconds,status" > $TIMING.tmp; [ -f $TIMING ] || mv $TIMING.tmp $TIMING
nohup bash -c "$(declare -f run ssl_lane); R=$R; DATA=$DATA; IDX=$IDX; FAMS='$FAMS'; SEEDS='$SEEDS'; TIMING=$TIMING; DRY=0; ssl_lane" > $R/repeat_ssl_lane.log 2>&1 &
nohup bash -c "$(declare -f run ft_one ft_lane); R=$R; WHU=$WHU; FAMS='$FAMS'; SEEDS='$SEEDS'; TIMING=$TIMING; DRY=0; RUN_1P=$RUN_1P; ft_lane" > $R/repeat_ft_lane.log 2>&1 &
echo "started: SSL lane and FT lane (logs: $R/repeat_*_lane.log, timing: $TIMING)"
